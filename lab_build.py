"""Listening test: the same lines made five ways, so a person can judge which way sounds best."""
import json, random, time
import mlx.core as mx, numpy as np
from pythainlp.tokenize import word_tokenize
import engine as E

M = "สวัสดีครับ วันนี้ผมมีเรื่องใกล้ตัวมาเล่าให้ฟัง เข้าใจง่าย ใช้เวลาแค่ไม่กี่นาที แล้วคุณจะมองเรื่องนี้ไม่เหมือนเดิม"
F = "สวัสดีค่ะ วันนี้มีเรื่องใกล้ตัวมาเล่าให้ฟัง เข้าใจง่าย ใช้เวลาแค่ไม่กี่นาที แล้วคุณจะมองเรื่องนี้ไม่เหมือนเดิม"
VO = {"ton": (M, "A young Thai man, friendly teacher, clear articulation, natural and relaxed, medium pace"),
      "prae": (F, "A Thai woman in her 30s, soft, elegant, soothing luxury brand voice, slow pace")}
LINES = ["เปิดร้านกาแฟ เลือกเมล็ดไม่ถูกใช่ไหม ลองเมล็ดคั่วกลางของเรา หอมกลิ่นผลไม้ ไม่ขม",
         "ดาวเคราะห์ทั้งแปดดวงโคจรรอบดวงอาทิตย์ แต่ละดวงมีขนาดและอุณหภูมิต่างกัน",
         "ลดราคาพิเศษ 20 เปอร์เซ็นต์ ถึงวันที่ 31 ธันวาคมนี้เท่านั้น"]
MODES = {"A": "แบบปัจจุบัน (อ้างอิงเสียงตัวอย่าง)", "B": "อ้างอิง + ต่อเนื่องจากตัวอย่างพร้อมบท",
         "C": "สร้างจากคำบรรยายตรง ๆ ทุกท่อน", "D": "อ้างอิง, cfg 1.5, 16 ขั้น", "E": "อ้างอิง + ตัดคำด้วยช่องว่าง"}

def gen(mode, v, text, seed):
    ref, (ptxt, ins) = f"voices/{v}.wav", VO[v]
    kw = dict(text=text, inference_timesteps=10, cfg_value=2.0, max_tokens=int(60 + len(text) * 1.6))
    if mode == "A": kw.update(ref_audio=ref)
    if mode == "B": kw.update(ref_audio=ref, prompt_audio=ref, prompt_text=ptxt)
    if mode == "C": kw.update(instruct=ins)
    if mode == "D": kw.update(ref_audio=ref, cfg_value=1.5, inference_timesteps=16)
    if mode == "E": kw.update(ref_audio=ref, text=" ".join(w for w in word_tokenize(text, engine="newmm") if w.strip()))
    mx.random.seed(seed)
    a = np.concatenate([np.array(r.audio, dtype=np.float32).reshape(-1) for r in E.tts().generate(**kw)])
    mx.clear_cache()
    return E.trim(a)

random.seed(4)
groups = []
for v in VO:
    for li, text in enumerate(LINES):
        clips = []
        for mode in MODES:
            t = time.time(); a = gen(mode, v, text, 40 + li); took = time.time() - t
            cid = f"{v}{li}{mode}"
            E.write(f"lab/{cid}.raw.wav", a)
            heard = E.listen(f"lab/{cid}.raw.wav")
            E.ffmpeg("-i", f"lab/{cid}.raw.wav", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", E.SR, f"lab/{cid}.wav")
            clips.append(dict(id=cid, mode=mode, score=round(E.score(text, heard), 3), heard=heard, hz=round(E.pitch(a)),
                              sec=round(len(a) / E.SR, 1), took=round(took, 1), peaks=E.peaks(a, 64)))
            print(cid, clips[-1]["score"], clips[-1]["hz"], clips[-1]["sec"], clips[-1]["took"], heard, flush=True)
        random.shuffle(clips)
        groups.append(dict(voice=v, text=text, clips=clips))
        json.dump(dict(modes=MODES, groups=groups), open("lab/manifest.json", "w"), ensure_ascii=False, indent=1)
import glob, os
for f in glob.glob("lab/*.raw.wav"): os.remove(f)
print("DONE")
