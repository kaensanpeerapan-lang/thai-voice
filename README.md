# Thai Voice

แอปพากย์เสียงภาษาไทยที่รันบน Mac ของคุณเอง เลือกเสียง พิมพ์บท แล้วได้ไฟล์ WAV หรือ MP3

A local Thai voice-over studio for Apple Silicon Macs: pick a voice, type a script, download the audio.

## What it does

- **Two engines.** Gemini 3.8 TTS through your own Google AI Studio key, or VoxCPM2 running fully on the Mac.
- **Reading check.** Whisper listens to every take and scores it against the script, so dropped or swapped words show up per line.
- **Fixes for misreads.** A pronunciation list (for brand names and English words) and a redo button per line.
- **Voice design.** Create a new local voice from sex, age and character. Nothing is cloned from a real person.
- **Blind listening page** (`/listen.html`) for rating takes by ear.
- **Command line** (`cli.py`) so scripts and coding agents can make a voice-over.

## What to expect

In a blind test by the author (48 clips, December 2026) the Gemini voices were rated good or fair, and every
local take (VoxCPM2 in five settings, Confucius4-TTS) was rated poor. Treat the local engine as an offline
fallback. The Whisper score catches missing words, but it did not predict which clips sounded good.

Gemini's free tier allowed 10 requests a day and 3 a minute when measured on 2026-12-23. The app sends a
whole script (up to about 3,000 characters) as one request and shows how many it has used today. Scripts
sent to Gemini leave your machine, and Google may use free-tier content to improve its products.

## Requirements

- Apple Silicon Mac, 16 GB RAM, about 6 GB of free disk for models
- Python 3.12, [uv](https://docs.astral.sh/uv/), ffmpeg (`brew install ffmpeg`)

## Setup

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

```bash
.venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8787
```

Open http://127.0.0.1:8787. The first local generation downloads VoxCPM2 (3.2 GB) and Whisper large-v3-turbo
from Hugging Face. On macOS you can also double-click `start.command`.

To use Gemini voices, create a key at https://aistudio.google.com/apikey and paste it under "เครื่องมือ" in the
app. The key is stored in `.gemini_key` in this folder, which git ignores.

## Command line

```bash
.venv/bin/python cli.py --list
```

```bash
.venv/bin/python cli.py --voice g_charon --out voiceover.wav "สวัสดีครับ นี่คือเสียงทดสอบ"
```

## Files

| File | Purpose |
|---|---|
| `server.py` | FastAPI app: voices, jobs, pronunciation list, settings |
| `engine.py` | VoxCPM2 speech, Whisper check, audio helpers |
| `gemini.py` | Gemini TTS client with rate pacing and a daily counter |
| `cli.py` | Command-line front end; starts the server if needed |
| `web/` | The single-page app and the listening page |
| `voices/` | Ten built-in local voices, designed from text descriptions |
| `build_voices.py`, `lab_build.py`, `lab_c4.py` | Scripts that made the voices and the listening-test clips |

## Credits

VoxCPM2 by OpenBMB (Apache-2.0), run through [mlx-audio](https://github.com/Blaizzy/mlx-audio).
Whisper by OpenAI (MIT), run through mlx-whisper. Gemini TTS by Google.

## Contributing

Fork the repository, make your change on a branch, and open a pull request. Please say what you tested.
Never commit a `.gemini_key` file or any API key.

## License

MIT. See [LICENSE](LICENSE). The models and services it uses keep their own licences and terms.
