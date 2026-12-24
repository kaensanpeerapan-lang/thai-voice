"""Thai Voice: a local voice-over studio. Runs only on this Mac (127.0.0.1); nothing is sent out."""
import json
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field

import engine as E
import gemini as G

ROOT = Path(__file__).parent
VOICES, LIB = ROOT / "voices", ROOT / "library"
LIB.mkdir(exist_ok=True)
ID = re.compile(r"^[a-z0-9_]{1,40}$")
GPU = ThreadPoolExecutor(1)  # every model call runs on this one thread
LOCK = threading.Lock()
JOBS = {}

TONES = {
    "normal": None,
    "bright": "cheerful, bright and smiling tone",
    "serious": "serious, firm and confident tone",
    "soft": "soft, gentle and calm tone",
    "excited": "excited, energetic and enthusiastic tone",
}
SEX = {"ชาย": "man", "หญิง": "woman"}
AGE = {"วัยรุ่น": "young, in the early 20s", "ผู้ใหญ่": "in the 30s", "อาวุโส": "mature, in the 50s"}
STYLE = {
    "อบอุ่น": "warm, trustworthy narrator, steady pace",
    "สดใส": "cheerful, bright and lively presenter, quick pace",
    "ทุ้มลึก": "deep low voice, calm and confident, slow pace",
    "นุ่มนวล": "soft, gentle and soothing, slow pace",
    "เป็นทางการ": "formal news anchor, crisp and precise, steady pace",
    "เป็นกันเอง": "friendly and relaxed, natural conversational tone, medium pace",
}
SAMPLE = "สวัสดี{p} วันนี้มีเรื่องใกล้ตัวมาเล่าให้ฟัง เข้าใจง่าย ใช้เวลาแค่ไม่กี่นาที แล้วคุณจะมองเรื่องนี้ไม่เหมือนเดิม"


def load(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1))


STYLES = {"normal": "professional voice-over narration, warm and natural", "bright": "cheerful, bright and smiling",
          "serious": "serious, firm and confident", "soft": "soft, gentle and calm", "excited": "excited and energetic"}
FLAT = [0.35] * 56


def gemini_voices():
    """Studio voices plus any Thai library voices fetched earlier. A preview exists only after first play."""
    out = []
    lib = [dict(v, use=["ไทยแท้"]) for v in load(VOICES / "gemini_thai.json", [])]
    for v in lib + [dict(voice=n, name=n, sex=s, desc=d, use=["สตูดิโอ"]) for n, s, d in G.PREBUILT]:
        vid = "g_" + re.sub(r"[^a-z0-9]", "_", v["voice"].lower())[:36]
        meta = load(VOICES / f"{vid}.json", {})
        out.append(dict(id=vid, name=v["name"], sex=v["sex"], desc=v["desc"], use=v["use"], engine="gemini", voice=v["voice"],
                        builtin=True, ready=bool(meta), peaks=meta.get("peaks", FLAT)))
    return out


def voices():
    local = [dict(v, engine="local", ready=True, use=v["use"]) for v in load(VOICES / "voices.json", []) + load(VOICES / "custom.json", [])]
    return gemini_voices() + local


def check_id(x):
    if not ID.match(x or ""):
        raise HTTPException(400, "รหัสไม่ถูกต้อง")
    return x


def apply_dict(text):
    for w, r in sorted(load(LIB / "dict.json", {}).items(), key=lambda kv: -len(kv[0])):
        text = re.sub(re.escape(w), r, text, flags=re.I)
    return text


def split_long(text, limit=3000):
    """For Gemini: one long piece where possible, because the free tier allows only 10 requests a day."""
    out, cur = [], ""
    for line in (l.strip() for l in text.splitlines() if l.strip()):
        if cur and len(cur) + len(line) + 1 > limit:
            out.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}".strip()
    return [(i, c) for i, c in enumerate(out + [cur]) if c]


def split(text, limit=110):
    """Lines the user typed, cut further at sentence ends and spaces so each piece stays short."""
    out = []
    for li, line in enumerate(l.strip() for l in text.splitlines()):
        for sent in re.split(r"(?<=[.!?…])\s+", line):
            cur = ""
            for word in sent.split():
                if cur and len(cur) + len(word) + 1 > limit:
                    out.append((li, cur))
                    cur = word
                else:
                    cur = f"{cur} {word}".strip()
            if cur:
                out.append((li, cur))
    return out


def take(spoken, v, tone, seed, tries, path):
    """Speak one line, listen back, and keep the take that matches the script best."""
    best = None
    for k in range(1 if v["engine"] == "gemini" else tries):  # no automatic retakes on Gemini: each costs daily quota
        if v["engine"] == "gemini":
            a = E.trim(G.speak(spoken, v["voice"], STYLES[tone]))
        else:
            a = E.speak(spoken, ref=str(VOICES / f"{v['id']}.wav"), instruct=TONES[tone], seed=seed + k)
        heard = E.listen(E.write(path.with_suffix(".try.wav"), a))
        s = E.score(spoken, heard)
        if best is None or s > best[0]:
            best = (s, a, heard, seed + k)
        if s >= 0.97:
            break
    path.with_suffix(".try.wav").unlink(missing_ok=True)
    E.write(path, best[1])
    return dict(score=round(best[0], 3), heard=best[2], seed=best[3], sec=round(len(best[1]) / E.SR, 2))


def mix(job):
    d = LIB / job["id"]
    parts = []
    for i, ln in enumerate(job["lines"]):
        a, _ = sf.read(d / f"line{i}.wav", dtype="float32")
        if i:
            gap = 0.5 if ln["para"] != job["lines"][i - 1]["para"] else 0.22
            parts.append(np.zeros(int(gap * E.SR), np.float32))
        parts.append(a)
    E.write(d / "raw.wav", np.concatenate(parts))
    af = f"atempo={job['speed']},loudnorm=I=-16:TP=-1.5:LRA=11"
    E.ffmpeg("-i", d / "raw.wav", "-af", af, "-ar", E.SR, "-c:a", "pcm_s16le", d / "out.wav")
    E.ffmpeg("-i", d / "out.wav", "-b:a", "192k", d / "out.mp3")
    (d / "raw.wav").unlink()
    a, _ = sf.read(d / "out.wav", dtype="float32")
    job.update(sec=round(len(a) / E.SR, 1), peaks=E.peaks(a, 120), rev=job.get("rev", 0) + 1,
               score=round(min(l["score"] for l in job["lines"]), 3))


def run(job):
    try:
        d = LIB / job["id"]
        d.mkdir()
        v = next(v for v in voices() if v["id"] == job["voice"])
        for i, ln in enumerate(job["lines"]):
            ln.update(take(ln["spoken"], v, job["tone"], 1000 + i * 10, job["tries"], d / f"line{i}.wav"))
            job["done"] = i + 1
        mix(job)
        job["state"] = "done"
    except Exception as e:  # shown to the user in the page
        job.update(state="error", error=str(e))
    save(LIB / job["id"] / "meta.json", job) if (LIB / job["id"]).exists() else None


app = FastAPI(title="Thai Voice")
OWN_ORIGINS = {"http://127.0.0.1:8787", "http://localhost:8787"}


@app.middleware("http")
async def own_pages_only(request, call_next):
    """Refuse changes asked for by another website open in the user's browser.

    The app has no login, so any page could otherwise spend Gemini quota, replace the key or delete
    files by posting to this port. Browsers label such requests; tools like cli.py send no label.
    """
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin, site = request.headers.get("origin"), request.headers.get("sec-fetch-site")
        if (origin and origin not in OWN_ORIGINS) or site in ("cross-site", "same-site"):
            return JSONResponse({"detail": "คำขอนี้มาจากเว็บอื่น จึงถูกปฏิเสธ"}, status_code=403)
    return await call_next(request)


# A page on another domain that re-points its name at 127.0.0.1 still sends its own Host header.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.on_event("startup")
def warm():
    GPU.submit(E.tts)


class Gen(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    voice: str
    tone: str = "normal"
    speed: float = Field(1.0, ge=0.8, le=1.3)
    tries: int = Field(2, ge=1, le=4)


@app.get("/api/voices")
def api_voices():
    return voices()


@app.post("/api/generate")
def api_generate(g: Gen):
    check_id(g.voice)
    v = next((v for v in voices() if v["id"] == g.voice), None)
    if not v or g.tone not in TONES:
        raise HTTPException(400, "ไม่พบเสียงหรือโทนที่เลือก")
    if v["engine"] == "gemini" and not G.key():
        raise HTTPException(400, "ยังไม่ได้ใส่ Gemini API key ดูที่หัวข้อเครื่องมือ")
    lines = [dict(para=p, text=t, spoken=apply_dict(t)) for p, t in (split_long(g.text) if v["engine"] == "gemini" else split(g.text))]
    if not lines:
        raise HTTPException(400, "ยังไม่มีข้อความ")
    job = dict(id=uuid.uuid4().hex[:12], state="running", done=0, text=g.text, voice=g.voice, voice_name=v["name"],
               tone=g.tone, speed=g.speed, tries=g.tries, lines=lines, created=time.time())
    JOBS[job["id"]] = job
    GPU.submit(run, job)
    return job


def get_job(jid):
    check_id(jid)
    job = JOBS.get(jid) or load(LIB / jid / "meta.json", None)
    if not job:
        raise HTTPException(404, "ไม่พบงานนี้")
    JOBS[jid] = job
    return job


@app.get("/api/jobs/{jid}")
def api_job(jid: str):
    return get_job(jid)


@app.post("/api/jobs/{jid}/lines/{i}/redo")
def api_redo(jid: str, i: int):
    job = get_job(jid)
    if job["state"] != "done" or not 0 <= i < len(job["lines"]):
        raise HTTPException(409, "งานยังไม่เสร็จ")
    job["state"] = "running"

    def work():
        try:
            ln, d = job["lines"][i], LIB / jid
            ln["spoken"] = apply_dict(ln["text"])
            v = next(v for v in voices() if v["id"] == job["voice"])
            ln.update(take(ln["spoken"], v, job["tone"], ln["seed"] + 1, 3, d / f"line{i}.wav"))
            mix(job)
            job["state"] = "done"
        except Exception as e:
            job.update(state="error", error=str(e))
        save(LIB / jid / "meta.json", job)

    GPU.submit(work)
    return job


@app.get("/api/history")
def api_history():
    items = [load(p, None) for p in LIB.glob("*/meta.json")]
    keep = ("id", "text", "voice_name", "sec", "created", "score", "peaks", "rev")
    return sorted(({k: j.get(k) for k in keep} for j in items if j and j["state"] == "done"), key=lambda j: -j["created"])


@app.delete("/api/jobs/{jid}")
def api_delete(jid: str):
    check_id(jid)
    JOBS.pop(jid, None)
    shutil.rmtree(LIB / jid, ignore_errors=True)
    return {"ok": True}


@app.get("/api/jobs/{jid}/audio.{ext}")
def api_audio(jid: str, ext: str, dl: int = 0):
    check_id(jid)
    p = LIB / jid / f"out.{ext}"
    if ext not in ("wav", "mp3") or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, filename=f"thai-voice-{jid}.{ext}" if dl else None)


@app.get("/api/dict")
def api_dict():
    return load(LIB / "dict.json", {})


@app.put("/api/dict")
def api_dict_put(d: dict[str, str]):
    clean = {k.strip()[:60]: v.strip()[:120] for k, v in d.items() if k.strip() and v.strip()}
    save(LIB / "dict.json", clean)
    return clean


class Design(BaseModel):
    sex: str
    age: str
    style: str
    seed: int = 1


@app.get("/api/design/options")
def api_options():
    return dict(sex=list(SEX), age=list(AGE), style=list(STYLE))


@app.post("/api/design")
def api_design(q: Design):
    if q.sex not in SEX or q.age not in AGE or q.style not in STYLE:
        raise HTTPException(400, "ตัวเลือกไม่ถูกต้อง")
    ins = f"A Thai {SEX[q.sex]}, {AGE[q.age]}, {STYLE[q.style]}"
    text = SAMPLE.format(p="ครับ" if q.sex == "ชาย" else "ค่ะ")

    def work():
        best = None
        for k in range(3):
            a = E.speak(text, instruct=ins, seed=q.seed * 10 + k)
            hz, s = E.pitch(a), E.score(text, E.listen(E.write(VOICES / "_draft.try.wav", a)))
            fit = (75 < hz < 175) if q.sex == "ชาย" else (165 < hz < 330)
            good = s - (0 if fit else 0.3)
            if best is None or good > best[0]:
                best = (good, a, s, hz)
            if good > 0.97:
                break
        (VOICES / "_draft.try.wav").unlink(missing_ok=True)
        E.write(VOICES / "_draft.raw.wav", best[1])
        E.ffmpeg("-i", VOICES / "_draft.raw.wav", "-af", "loudnorm=I=-18:TP=-2:LRA=11", "-ar", E.SR, VOICES / "_draft.wav")
        (VOICES / "_draft.raw.wav").unlink()
        meta = dict(sex=q.sex, desc=f"{q.style} · {q.age}", use=["ของฉัน"], peaks=E.peaks(best[1]),
                    sec=round(len(best[1]) / E.SR, 1), hz=round(best[3]), score=round(best[2], 3), builtin=False)
        save(VOICES / "_draft.json", meta)
        return meta

    return GPU.submit(work).result()


class Keep(BaseModel):
    name: str = Field(min_length=1, max_length=24)


@app.post("/api/voices")
def api_keep(k: Keep):
    meta = load(VOICES / "_draft.json", None)
    if not meta or not (VOICES / "_draft.wav").exists():
        raise HTTPException(409, "ยังไม่มีเสียงตัวอย่าง")
    with LOCK:
        vid = "my_" + uuid.uuid4().hex[:8]
        (VOICES / "_draft.wav").rename(VOICES / f"{vid}.wav")
        (VOICES / "_draft.json").unlink()
        save(VOICES / "custom.json", load(VOICES / "custom.json", []) + [dict(id=vid, name=k.name.strip(), **meta)])
    return {"id": vid}


@app.delete("/api/voices/{vid}")
def api_voice_delete(vid: str):
    check_id(vid)
    with LOCK:
        mine = load(VOICES / "custom.json", [])
        if not any(v["id"] == vid for v in mine):
            raise HTTPException(404, "ลบได้เฉพาะเสียงที่สร้างเอง")
        save(VOICES / "custom.json", [v for v in mine if v["id"] != vid])
        (VOICES / f"{vid}.wav").unlink(missing_ok=True)
    return {"ok": True}


class Key(BaseModel):
    key: str = Field(min_length=10, max_length=200)


@app.get("/api/settings")
def api_settings():
    return dict(gemini=bool(G.key()), thai=len(load(VOICES / "gemini_thai.json", [])), used=G.used_today(), per_day=G.PER_DAY)


@app.put("/api/settings/gemini")
def api_key(k: Key):
    try:
        G.check(k.key.strip())
    except G.GeminiError as e:
        raise HTTPException(400, str(e))
    G.save_key(k.key)
    try:
        save(VOICES / "gemini_thai.json", G.thai_library())
    except G.GeminiError:
        pass  # the studio voices still work without the Thai library list
    return api_settings()


@app.delete("/api/settings/gemini")
def api_key_delete():
    G.KEY_FILE.unlink(missing_ok=True)
    return api_settings()


@app.post("/api/voices/{vid}/preview")
def api_preview(vid: str):
    """Make and cache the sample clip of a Gemini voice the first time it is played."""
    check_id(vid)
    v = next((v for v in gemini_voices() if v["id"] == vid), None)
    if not v:
        raise HTTPException(404, "ไม่พบเสียงนี้")
    if not v["ready"]:
        if not G.key():
            raise HTTPException(400, "ยังไม่ได้ใส่ Gemini API key ดูที่หัวข้อเครื่องมือ")
        try:
            a = E.trim(G.speak(SAMPLE.format(p="ครับ" if v["sex"] == "ชาย" else "ค่ะ"), v["voice"], STYLES["normal"]))
        except G.GeminiError as e:
            raise HTTPException(502, str(e))
        E.write(VOICES / f"{vid}.raw.wav", a)
        E.ffmpeg("-i", VOICES / f"{vid}.raw.wav", "-af", "loudnorm=I=-18:TP=-2:LRA=11", "-ar", E.SR, VOICES / f"{vid}.wav")
        (VOICES / f"{vid}.raw.wav").unlink()
        save(VOICES / f"{vid}.json", dict(peaks=E.peaks(a)))
    return dict(peaks=load(VOICES / f"{vid}.json", {})["peaks"])


LAB = ROOT / "lab"
LAB.mkdir(exist_ok=True)


@app.get("/api/lab")
def api_lab():
    """Clips for the blind listening test. The method behind each clip is left out on purpose."""
    m = load(LAB / "manifest.json", {"groups": []})
    groups = [dict(voice=g["voice"], text=g["text"], clips=[dict(id=c["id"], peaks=c["peaks"], new=c["mode"] in "GH") for c in g["clips"]]) for g in m["groups"]]
    return dict(groups=groups, ratings=load(LAB / "ratings.json", {}))


@app.put("/api/lab/ratings")
def api_lab_rate(r: dict):
    save(LAB / "ratings.json", r)
    return {"ok": True}


app.mount("/lab", StaticFiles(directory=LAB), name="lab")
app.mount("/voices", StaticFiles(directory=VOICES), name="voices")
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
