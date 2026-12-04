#!/usr/bin/env bash
# One-click Docker build + run (Linux/macOS):  bash build_and_run.sh
# Add "ngrok" as an argument to also open a public ngrok URL:  bash build_and_run.sh ngrok
set -euo pipefail
cd "$(dirname "$0")"

if [ "${1:-}" = "ngrok" ]; then
  if [ ! -f .env ] || grep -q "paste-your-token-here" .env; then
    echo "Create .env from .env.example and set NGROK_AUTHTOKEN first."
    exit 1
  fi
  docker compose --profile ngrok up -d --build
  echo "Waiting for the ngrok URL..."
  for _ in $(seq 1 20); do
    url=$(curl -s http://localhost:4040/api/tunnels | grep -o 'https://[^"]*' | head -n1 || true)
    [ -n "$url" ] && break
    sleep 2
  done
  echo "Public URL: ${url:-not ready yet, open http://localhost:4040}"
else
  docker compose up -d --build
fi

echo "Streamlit app: http://localhost:8501"
echo "API docs:      http://localhost:8000/docs"
echo "Stop with:     docker compose --profile ngrok down"
