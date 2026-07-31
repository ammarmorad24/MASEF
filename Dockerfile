FROM python:3.11-slim

LABEL maintainer="MASEF Team" \
      description="Multi-Agent System Evaluation Framework" \
      version="1.0"

# Prevent interactive prompts & buffer Python output
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HOME=/app/.cache/huggingface

# Install minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create runtime directories
RUN mkdir -p /app/traces /app/evaluation_output /app/.cache/huggingface

# Install dependencies (requirements.txt copied first for layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY . .

EXPOSE 8501

# Launch Streamlit dashboard
CMD ["streamlit", "run", "dashboard/main.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true"]
