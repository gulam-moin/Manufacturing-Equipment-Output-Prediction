@echo off
REM One-click Docker build + run (Windows): double-click, or run "build_and_run.bat ngrok" for a public URL.
cd /d "%~dp0"

if /I "%1"=="ngrok" (
    if not exist .env (
        echo Create .env from .env.example and set NGROK_AUTHTOKEN first.
        pause
        exit /b 1
    )
    docker compose --profile ngrok up -d --build
    echo The public URL is shown at http://localhost:4040
) else (
    docker compose up -d --build
)

echo Streamlit app: http://localhost:8501
echo API docs:      http://localhost:8000/docs
echo Stop with:     docker compose --profile ngrok down
pause
