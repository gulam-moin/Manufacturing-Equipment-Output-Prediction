FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY manufacturing/ manufacturing/
COPY models/ models/
COPY data/ data/
COPY .streamlit/ .streamlit/
COPY app.py streamlit_app.py train.py ./

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501

# Default: FastAPI. docker-compose.yml overrides the command for the Streamlit service.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
