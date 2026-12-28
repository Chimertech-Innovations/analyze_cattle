FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Resolve any Git LFS pointer stubs in models/*.onnx (e.g. Railway Docker builds)
RUN for f in models/*.onnx; do \
      size=$(stat -c%s "$f"); \
      if [ "$size" -lt 10000 ]; then \
        name=$(basename "$f"); \
        echo "Downloading Git LFS model: $name"; \
        curl -fSL "https://media.githubusercontent.com/media/Chimertech-Innovations/analyze_cattle/main/models/$name" -o "$f"; \
      fi; \
    done && ls -lh models/*.onnx

EXPOSE 8000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
