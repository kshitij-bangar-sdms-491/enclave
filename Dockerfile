FROM python:3.9-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY multilingual_agent.py .
COPY app_multilingual.py app.py
COPY app_enhanced.html .

RUN mkdir -p /app/data /tmp

EXPOSE 8000

CMD ["python", "app.py"]
