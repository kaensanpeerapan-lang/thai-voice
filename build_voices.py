"""Create the built-in voices once. Each is designed from a description, never cloned from a person."""
import json
from pathlib import Path
import engine as E

M = "สวัสดีครับ วันนี้ผมมีเรื่องใกล้ตัวมาเล่าให้ฟัง เข้าใจง่าย ใช้เวลาแค่ไม่กี่นาที แล้วคุณจะมองเรื่องนี้ไม่เหมือนเดิม"
F = "สวัสดีค่ะ วันนี้มีเรื่องใกล้ตัวมาเล่าให้ฟัง เข้าใจง่าย ใช้เวลาแค่ไม่กี่นาที แล้วคุณจะมองเรื่องนี้ไม่เหมือนเดิม"
V = [
 ("phum", "ภูมิ", "ชาย", "อบอุ่น น่าเชื่อถือ", ["เล่าเรื่อง", "การศึกษา"], "A Thai man in his late 30s, warm, trustworthy documentary narrator, medium-low pitch, steady pace"),
 ("ton", "ต้น", "ชาย", "เป็นกันเอง สอนเข้าใจง่าย", ["การศึกษา", "พอดแคสต์"], "A young Thai man, friendly teacher, clear articulation, natural and relaxed, medium pace"),
 ("tham", "ธาม", "ชาย", "ทุ้ม ลึก พรีเมียม", ["โฆษณา", "เล่าเรื่อง"], "A Thai man in his 40s, deep low voice, premium commercial voice-over, calm and confident, slow pace"),
 ("ken", "เคน", "ชาย", "สดใส มีพลัง", ["โซเชียล", "โฆษณา"], "An energetic young Thai man, upbeat and lively social media presenter, bright tone, quick pace"),
 ("nat", "ณัฐ", "ชาย", "ชัด หนักแน่น", ["ข่าว", "การศึกษา"], "A Thai male news anchor in his 30s, formal, crisp and precise, neutral tone, steady pace"),
 ("fah", "ฟ้า", "หญิง", "สดใส ร่าเริง", ["โซเชียล", "โฆษณา"], "A cheerful young Thai woman, bright and lively presenter, smiling tone, quick pace"),
 ("mint", "มินท์", "หญิง", "เป็นกันเอง สอนเข้าใจง่าย", ["การศึกษา", "พอดแคสต์"], "A young Thai woman, friendly teacher, clear articulation, natural and relaxed, medium pace"),
 ("prae", "แพร", "หญิง", "นุ่ม หรู ผ่อนคลาย", ["โฆษณา", "เล่าเรื่อง"], "A Thai woman in her 30s, soft, elegant, soothing luxury brand voice, slow pace"),
 ("dao", "ดาว", "หญิง", "ชัด น่าเชื่อถือ", ["ข่าว", "การศึกษา"], "A Thai female news anchor in her 30s, formal, crisp and confident, steady pace"),
 ("im", "อิ่ม", "หญิง", "อบอุ่น ใจดี", ["เล่าเรื่อง", "พอดแคสต์"], "A mature Thai woman in her 50s, warm and kind storyteller, gentle low voice, slow pace"),
]
out = []
for i, (id, name, sex, desc, use, ins) in enumerate(V):
    text, best = (M if sex == "ชาย" else F), None
    for take in range(4):
        a = E.speak(text, instruct=ins, seed=100 * i + take + 1)
        tmp = E.write(f"voices/{id}.tmp.wav", a)
        s, hz, sec = E.score(text, E.listen(tmp)), E.pitch(a), len(a) / E.SR
        fit = (75 < hz < 175) if sex == "ชาย" else (165 < hz < 330)
        good = s - (0 if fit else .3) - (0 if 5 < sec < 16 else .3)
        print(f"{id} take{take} score={s:.3f} hz={hz:.0f} sec={sec:.1f}", flush=True)
        if best is None or good > best[0]:
            best = (good, a, s, hz)
        if good > .985: break
    Path(f"voices/{id}.tmp.wav").unlink()
    _, a, s, hz = best
    E.write(f"voices/{id}.raw.wav", a)
    E.ffmpeg("-i", f"voices/{id}.raw.wav", "-af", "loudnorm=I=-18:TP=-2:LRA=11", "-ar", E.SR, f"voices/{id}.wav")
    Path(f"voices/{id}.raw.wav").unlink()
    out.append(dict(id=id, name=name, sex=sex, desc=desc, use=use, peaks=E.peaks(a), sec=round(len(a) / E.SR, 1), hz=round(hz), score=round(s, 3), builtin=True))
    json.dump(out, open("voices/voices.json", "w"), ensure_ascii=False, indent=1)
