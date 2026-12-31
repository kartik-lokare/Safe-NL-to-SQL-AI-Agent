FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8501

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

RUN python -m app.db.seed_db && \
    python evals/run_eval.py

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; p=os.getenv('PORT','8501'); urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); urllib.request.urlopen(f'http://127.0.0.1:{p}/_stcore/health', timeout=3)" || exit 1

CMD ["python", "run.py"]
