"""Local Thai speech engine: VoxCPM2 speaks, Whisper listens back and scores the reading.

Every function that touches a model must run on one thread, because MLX streams
belong to the thread that created them. server.py uses a single worker for this.
"""
import difflib
import re
import subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf

TTS_MODEL = "mlx-community/VoxCPM2-8bit"
ASR_MODEL = "mlx-community/whisper-large-v3-turbo"
SR = 48000
_tts = None


def tts():
    global _tts
    if _tts is None:
        from mlx_audio.tts.utils import load_model
        _tts = load_model(TTS_MODEL)
    return _tts


def speak(text, ref=None, instruct=None, seed=0, steps=10):
    mx.random.seed(seed)
    # About 6 audio patches per second; the cap stops a runaway take.
    cap = int(60 + len(text) * 1.6)
    parts = [np.array(r.audio, dtype=np.float32).reshape(-1) for r in tts().generate(
        text=text, ref_audio=ref, instruct=instruct, inference_timesteps=steps,
        cfg_value=2.0, max_tokens=cap)]
    mx.clear_cache()
    return trim(np.concatenate(parts)) if parts else np.zeros(1, np.float32)


def trim(a, pad=0.06):
    n = SR // 100
    if len(a) < n * 4:
        return a
    rms = np.sqrt((a[: len(a) // n * n].reshape(-1, n) ** 2).mean(1))
    loud = np.where(rms > max(rms.max() * 0.02, 1e-4))[0]
    if not len(loud):
        return a
    p = int(pad * SR)
    a = a[max(0, loud[0] * n - p): min(len(a), (loud[-1] + 1) * n + p)].copy()
    f = min(480, len(a) // 4)
    a[:f] *= np.linspace(0, 1, f)
    a[-f:] *= np.linspace(1, 0, f)
    return a


def listen(path):
    import mlx_whisper
    return mlx_whisper.transcribe(str(path), path_or_hf_repo=ASR_MODEL, language="th",
                                  condition_on_previous_text=False)["text"].strip()


def _norm(s):
    return re.sub(r"[^0-9a-z\u0e01-\u0e3a\u0e40-\u0e4e]", "", s.lower())


def _ratio(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def score(want, heard):
    """0-1. English may come back in Thai letters, so also compare the Thai part alone."""
    w, h = _norm(want), _norm(heard)
    thai = lambda s: re.sub(r"[0-9a-z]", "", s)
    full = _ratio(w, h)
    if thai(w) and len(thai(w)) >= len(w) * 0.5:
        return max(full, _ratio(thai(w), thai(h)))
    return full


def pitch(a):
    """Median voice pitch in Hz, by autocorrelation."""
    x = a[::6]
    sr, n, out = SR // 6, 512, []
    for i in range(0, len(x) - n * 2, n):
        w = x[i:i + n * 2] - x[i:i + n * 2].mean()
        if np.sqrt((w ** 2).mean()) < 0.02:
            continue
        c = np.correlate(w, w, "full")[len(w) - 1:]
        lo, hi = sr // 400, sr // 70
        k = lo + int(np.argmax(c[lo:hi]))
        if c[k] > 0.45 * c[0]:
            out.append(sr / k)
    return float(np.median(out)) if out else 0.0


def peaks(a, n=56):
    s = np.array([np.sqrt((c ** 2).mean()) for c in np.array_split(a, n)])
    return [round(float(v), 3) for v in s / (s.max() or 1)]


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def write(path, a):
    sf.write(str(path), a, SR, subtype="PCM_16")
    return Path(path)
