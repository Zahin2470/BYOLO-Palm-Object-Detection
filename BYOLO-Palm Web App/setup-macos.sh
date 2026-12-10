#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  interpreter=""
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] not in {(3,11),(3,12)})'; then
      interpreter="$candidate"
      break
    fi
  done
  if [ -z "$interpreter" ]; then
    echo "Install Python 3.12 or 3.11 for Apple Silicon, reopen the terminal, then run this script again." >&2
    exit 1
  fi
  "$interpreter" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python manage.py check
echo "Setup complete. Put your detector at weights/best.pt, then run: .venv/bin/python manage.py runserver 127.0.0.1:8000"
