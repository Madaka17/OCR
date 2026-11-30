FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY server ./server
COPY site ./site
COPY OpenThai2.1-OCR-Text ./OpenThai2.1-OCR-Text

USER 1000:1000

CMD ["python", "-m", "server"]
