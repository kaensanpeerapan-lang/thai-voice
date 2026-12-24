"""Add Confucius4-TTS takes of the same lines to the listening test."""
import json, random, time
import numpy as np, soundfile as sf
from mlx_audio.tts.utils import load_model
import engine as E

t = time.time(); m = load_model("mlx-community/Confucius4-TTS-mlx-int8"); print("load %.0fs" % (time.time() - t), flush=True)
man = json.load(open("lab/manifest.json"))
man["modes"]["F"] = "Confucius4-TTS (อ้างอิงเสียงตัวอย่างเดิม)"
random.seed(9)
for gi, g in enumerate(man["groups"]):
    g["clips"] = [c for c in g["clips"] if c["mode"] != "F"]
    cid = f"{g['voice']}{gi % 3}F"
    t = time.time()
    r = list(m.generate(text=g["text"], ref_audio=f"voices/{g['voice']}.wav", lang="th", seed=3))
    a = np.concatenate([np.array(x.audio, dtype=np.float32).reshape(-1) for x in r]); sr = r[0].sample_rate; took = time.time() - t
    sf.write(f"lab/{cid}.raw.wav", a, sr)
    heard = E.listen(f"lab/{cid}.raw.wav")
    E.ffmpeg("-i", f"lab/{cid}.raw.wav", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", E.SR, f"lab/{cid}.wav")
    import os; os.remove(f"lab/{cid}.raw.wav")
    a48, _ = sf.read(f"lab/{cid}.wav", dtype="float32")
    c = dict(id=cid, mode="F", score=round(E.score(g["text"], heard), 3), heard=heard, hz=round(E.pitch(a48)), sec=round(len(a) / sr, 1), took=round(took, 1), peaks=E.peaks(a48, 64))
    print(cid, sr, c["score"], c["hz"], c["sec"], c["took"], heard, flush=True)
    g["clips"].insert(random.randrange(len(g["clips"]) + 1), c)
    json.dump(man, open("lab/manifest.json", "w"), ensure_ascii=False, indent=1)
print("DONE")
