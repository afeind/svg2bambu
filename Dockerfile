FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY converter.py app.py ./
COPY templates/ templates/

EXPOSE 5000
# single worker: jobs live in process memory; threads for concurrent polling
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "8", \
     "--timeout", "300", "app:app"]
