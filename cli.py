"""Make a Thai voice-over from the command line through the Thai Voice app.

    cli.py --list
    cli.py --voice g_th_th_storyteller_1 --out ~/Desktop/vo.wav "บทพากย์"
    cli.py --voice g_charon --tone bright --file script.txt --out vo.mp3

Starts the app if it is not running. Uses only the standard library.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
BASE = "http://127.0.0.1:8787"


def call(path, body=None, method=None):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"error: {json.load(e).get('detail', e.code)}")


def up():
    try:
        urllib.request.urlopen(BASE + "/api/settings", timeout=3)
        return True
    except OSError:
        return False


def ensure_server():
    if up():
        return
    log = open(ROOT / "server.log", "a")
    subprocess.Popen([str(ROOT / ".venv/bin/python"), "-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", "8787"],
                     cwd=ROOT, stdout=log, stderr=log, start_new_session=True)
    for _ in range(60):
        time.sleep(2)
        if up():
            return
    sys.exit("error: the Thai Voice server did not start; see server.log")


def main():
    p = argparse.ArgumentParser(description="Thai voice-over through the Thai Voice app")
    p.add_argument("text", nargs="?", help="script; a new line makes a longer pause")
    p.add_argument("--file", help="read the script from a text file")
    p.add_argument("--voice", help="voice id from --list")
    p.add_argument("--tone", default="normal", choices=["normal", "bright", "serious", "soft", "excited"])
    p.add_argument("--speed", type=float, default=1.0, help="0.8 to 1.3")
    p.add_argument("--tries", type=int, default=2, help="takes per piece, 1 to 4")
    p.add_argument("--out", help="output path ending in .wav or .mp3")
    p.add_argument("--list", action="store_true", help="list voices and exit")
    a = p.parse_args()
    ensure_server()

    if a.list:
        s = call("/api/settings")
        print(f"gemini key: {'yes' if s['gemini'] else 'no'} · requests used today by this app: {s['used']} of {s['per_day']}")
        for v in call("/api/voices"):
            print(f"{v['id']:28} {v['engine']:7} {v['sex']:5} {v['name']} · {v['desc']} · {', '.join(v['use'])}")
        return

    text = Path(a.file).expanduser().read_text() if a.file else a.text
    if not text or not a.voice or not a.out:
        p.error("need a script (text or --file), --voice and --out")
    out = Path(a.out).expanduser().resolve()
    if out.suffix not in (".wav", ".mp3"):
        p.error("--out must end in .wav or .mp3")

    job = call("/api/generate", dict(text=text, voice=a.voice, tone=a.tone, speed=a.speed, tries=a.tries))
    while job["state"] == "running":
        time.sleep(2)
        job = call(f"/api/jobs/{job['id']}")
    if job["state"] != "done":
        sys.exit(f"error: {job.get('error')}")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "library" / job["id"] / f"out{out.suffix}", out)
    print(json.dumps(dict(file=str(out), seconds=job["sec"], voice=job["voice_name"],
                          pieces=[dict(score=l["score"], heard=l["heard"]) for l in job["lines"]]), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
