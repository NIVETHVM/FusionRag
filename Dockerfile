FROM python:3.11-slim

WORKDIR /app

# System deps needed by PyMuPDF / spaCy
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# spaCy model used by rag/ingest.py (falls back to en_core_web_sm if _lg missing)
RUN python -m spacy download en_core_web_sm

COPY . .

# Chroma persists here — mount a volume to this path in docker-compose
RUN mkdir -p /app/data/chroma_db

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]