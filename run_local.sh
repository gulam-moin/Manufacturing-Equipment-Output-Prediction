#!/usr/bin/env bash
# Run without Docker (Linux/macOS):  bash run_local.sh
# Creates .venv, installs dependencies, trains the model if needed,
# then starts the API (port 8000) and the Streamlit app (port 8501).
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  echo "Creating virtual environment..."
  "$PY" -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi

if [ ! -f models/model.joblib ]; then
  echo "Training the model (about a minute)..."
  .venv/bin/python train.py
fi

.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000 &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT

echo "API docs:      http://localhost:8000/docs"
echo "Streamlit app: http://localhost:8501  (Ctrl+C stops both)"
.venv/bin/streamlit run streamlit_app.py --server.port 8501
