#!/bin/zsh
set -e

cd "$(dirname "$0")/.."

if [ ! -x "venv/bin/python" ]; then
  echo "Virtual environment not found. Create it first with:"
  echo "python3 -m venv venv && venv/bin/pip install -r requirements.txt"
  exit 1
fi

echo "Setting up DogLens presentation environment..."
venv/bin/python scripts/setup_presentation.py

echo ""
echo "Running quick preflight..."
venv/bin/python scripts/preflight_check.py

echo ""
echo "Starting DogLens on http://127.0.0.1:5000"
echo "Demo login: demo / doglens123"
echo ""

DOGLENS_DEBUG=0 DOGLENS_HOST=127.0.0.1 DOGLENS_PORT=5000 venv/bin/python app.py
