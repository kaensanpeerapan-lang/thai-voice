#!/bin/bash
# Double-click to start Thai Voice, then use it at http://127.0.0.1:8787
cd "$(dirname "$0")" || exit 1
(sleep 6; open http://127.0.0.1:8787) &
exec .venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8787
