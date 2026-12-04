@echo off
REM Run without Docker (Windows): double-click this file.
REM Creates .venv, installs dependencies, trains the model if needed,
REM then starts the API (port 8000) and the Streamlit app (port 8501).
cd /d "%~dp0"

if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv || goto :error
    .venv\Scripts\python -m pip install --upgrade pip
    .venv\Scripts\pip install -r requirements.txt || goto :error
)

if not exist models\model.joblib (
    echo Training the model, about a minute...
    .venv\Scripts\python train.py || goto :error
)

start "Parts Predictor API" .venv\Scripts\uvicorn app:app --host 0.0.0.0 --port 8000
echo API docs:      http://localhost:8000/docs
echo Streamlit app: http://localhost:8501
.venv\Scripts\streamlit run streamlit_app.py --server.port 8501
goto :eof

:error
echo Setup failed. Check that Python 3.12 or newer is installed and on PATH.
pause
exit /b 1
