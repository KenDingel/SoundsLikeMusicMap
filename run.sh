#!/usr/bin/env bash
# ./run.sh ~/Music
set -e
cd "$(dirname "$0")"

command -v python3 >/dev/null || { echo "Python 3 is not installed."; exit 1; }
command -v ffmpeg  >/dev/null || { echo "ffmpeg is not installed.  macOS: brew install ffmpeg   Linux: sudo apt install ffmpeg"; exit 1; }

if [ ! -d .venv ]; then
  echo "First run. Downloading what this needs. Takes a few minutes and about 3 GB."
  python3 -m venv .venv
  . .venv/bin/activate
  pip install -q --upgrade pip
  pip install -r requirements.txt
else
  . .venv/bin/activate
fi

MUSIC="$1"
[ -z "$MUSIC" ] && read -r -p "Path to your music folder: " MUSIC
python musicmap.py "$MUSIC"
