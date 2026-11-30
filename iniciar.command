#!/bin/zsh
set -e
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  echo "Primero instala el entorno siguiendo README.md."
  exit 1
fi
exec .venv/bin/python -m uvicorn bankflow.api:app --host 127.0.0.1 --port 8000
