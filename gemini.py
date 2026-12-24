"""Gemini 3.8 TTS through the user's own Google AI Studio key. Text is sent to Google."""
import base64
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

API = "https://generativelanguage.googleapis.com/v1beta"
MODEL = "gemini-3.8-flash-tts"
KEY_FILE = Path(__file__).parent / ".gemini_key"
SR = 48000

# The 30 studio voices. Each speaks every supported language, Thai included.
PREBUILT = [
    ("Charon", "ชาย", "ให้ข้อมูล ชัดเจน"), ("Algieba", "ชาย", "นุ่ม ฟังสบาย"), ("Alnilam", "ชาย", "หนักแน่น มั่นคง"),
    ("Orus", "ชาย", "เด็ดขาด มั่นใจ"), ("Iapetus", "ชาย", "ชัดถ้อยชัดคำ"), ("Rasalgethi", "ชาย", "มืออาชีพ ให้ข้อมูล"),
    ("Sadaltager", "ชาย", "รอบรู้ น่าเชื่อถือ"), ("Schedar", "ชาย", "เรียบ สมดุล"), ("Achird", "ชาย", "เป็นมิตร เข้าถึงง่าย"),
    ("Puck", "ชาย", "สดใส มีพลัง"), ("Fenrir", "ชาย", "ตื่นเต้น มีชีวิตชีวา"), ("Sadachbia", "ชาย", "ร่าเริง มีสีสัน"),
    ("Umbriel", "ชาย", "สบาย ๆ"), ("Zubenelgenubi", "ชาย", "เป็นกันเอง"), ("Enceladus", "ชาย", "นุ่ม มีลมหายใจ"),
    ("Algenib", "ชาย", "แหบ มีเนื้อเสียง"),
    ("Sulafat", "หญิง", "อบอุ่น ต้อนรับ"), ("Kore", "หญิง", "หนักแน่น มั่นใจ"), ("Erinome", "หญิง", "ชัดเจน แม่นยำ"),
    ("Despina", "หญิง", "นุ่ม ลื่นไหล"), ("Gacrux", "หญิง", "สุขุม มากประสบการณ์"), ("Callirrhoe", "หญิง", "สบาย ๆ ผ่อนคลาย"),
    ("Vindemiatrix", "หญิง", "อ่อนโยน ใจดี"), ("Aoede", "หญิง", "เป็นธรรมชาติ โปร่ง"), ("Achernar", "หญิง", "นุ่ม อ่อนโยน"),
    ("Autonoe", "หญิง", "สดใส มองโลกบวก"), ("Laomedeia", "หญิง", "ร่าเริง มีชีวิตชีวา"), ("Leda", "หญิง", "อ่อนเยาว์ มีพลัง"),
    ("Pulcherrima", "หญิง", "แสดงออกชัด"), ("Zephyr", "หญิง", "สดใส ร่าเริง"),
]


PER_MINUTE, PER_DAY = 3, 10  # free tier limits Google reported for this model on 2026-12-23
USAGE = Path(__file__).parent / "library" / "gemini_usage.json"
_calls, _lock = [], threading.Lock()


class GeminiError(Exception):
    pass


def _today():
    from zoneinfo import ZoneInfo  # Google resets daily quota at midnight Pacific time
    from datetime import datetime
    return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d")


def used_today(add=0, full=False):
    """Requests this app has sent today. Other apps on the same key are not counted."""
    try:
        d = json.loads(USAGE.read_text())
    except (OSError, ValueError):
        d = {}
    n = PER_DAY if full else d.get(_today(), 0) + add
    if add or full:
        USAGE.parent.mkdir(exist_ok=True)
        USAGE.write_text(json.dumps({_today(): n}))
    return n


def _wait_turn():
    """Hold back so no more than PER_MINUTE speech requests start within any 60 seconds."""
    with _lock:
        now = time.time()
        _calls[:] = [c for c in _calls if now - c < 60]
        if len(_calls) >= PER_MINUTE:
            time.sleep(max(0, 60 - (now - _calls[0])) + 1)
        _calls.append(time.time())


def key():
    return os.environ.get("GEMINI_API_KEY") or (KEY_FILE.read_text().strip() if KEY_FILE.exists() else "")


def save_key(k):
    tmp = KEY_FILE.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # private from the first byte
    with os.fdopen(fd, "w") as f:
        f.write(k.strip())
    os.replace(tmp, KEY_FILE)


def _call(path, body=None, k=None, timeout=120):
    req = urllib.request.Request(f"{API}/{path}", data=json.dumps(body).encode() if body else None,
                                 headers={"x-goog-api-key": k or key(), "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            msg = json.load(e).get("error", {}).get("message", "")
        except Exception:
            msg = ""
        hint = {400: "คำขอไม่ถูกต้อง หรือ key ใช้ไม่ได้", 401: "key ไม่ถูกต้อง", 403: "key ไม่มีสิทธิ์ใช้บริการนี้",
                404: "ไม่พบรุ่นเสียงนี้", 429: "เกินโควตาฟรี รอสักครู่แล้วลองใหม่"}.get(e.code, f"Google ตอบรหัส {e.code}")
        raise GeminiError(f"{hint}{' · ' + msg[:160] if msg else ''}") from None
    except urllib.error.URLError as e:
        raise GeminiError(f"ต่อ Google ไม่ได้: {e.reason}") from None


def check(k):
    """Raises GeminiError unless the key can list voices."""
    _call("voices?page_size=1", k=k, timeout=30)


def audio_from(resp):
    """Pull the last audio block out of an interactions response and return 48 kHz mono float32."""
    blocks = [c for s in resp.get("steps", []) if s.get("type") == "model_output"
              for c in s.get("content", []) if c.get("type") == "audio" and c.get("data")]
    if not blocks:
        raise GeminiError("Google ไม่ได้ส่งเสียงกลับมา")
    a, sr = sf.read(io.BytesIO(base64.b64decode(blocks[-1]["data"])), dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    return resample_poly(a, SR, sr).astype(np.float32) if sr != SR else a


def speak(text, voice, style=""):
    part = {"type": "text", "text": text}
    if style:
        part["annotations"] = [{"type": "speech_metadata", "style": style}]
    body = {"model": MODEL, "input": [{"type": "user_input", "content": [part]}],
            "response_format": {"type": "audio"}, "generation_config": {"speech_config": [{"voice": voice}]}}
    for attempt in range(4):
        _wait_turn()
        try:
            a = audio_from(_call("interactions", body))
            used_today(add=1)
            return a
        except GeminiError as e:
            if "per day" in str(e):
                used_today(full=True)
                raise GeminiError(f"โควตาฟรีของ Gemini วันนี้หมดแล้ว ({PER_DAY} คำขอต่อวัน) ใช้ได้อีกครั้งพรุ่งนี้ราวบ่ายสามโมง") from None
            m = re.search(r"per minute.*retry in (\d+)s", str(e))
            if not m or attempt == 3:
                raise
            time.sleep(min(int(m.group(1)), 65) + 2)


def thai_library():
    """Voices in Google's extended library that are tagged Thai. Empty if the library has none."""
    q = urllib.parse.urlencode([("language_code", "th-TH"), ("type", "prebuilt"), ("page_size", 200)])
    out = []
    for v in _call(f"voices?{q}", timeout=30).get("voices", []):
        g = (v.get("gender") or "").lower()
        out.append(dict(voice=v.get("id") or v.get("name"), name=v.get("display_name") or v.get("displayName") or v.get("id"),
                        sex={"male": "ชาย", "female": "หญิง"}.get(g, "กลาง"), desc=(v.get("description") or v.get("persona") or "")[:60]))
    return [v for v in out if v["voice"]]
