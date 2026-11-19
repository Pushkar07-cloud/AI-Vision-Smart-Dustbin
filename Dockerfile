# Production Dockerfile for AI Vision Smart Dustbin on Render
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PORT=10000

# Install system dependencies for OpenCV and networking (Debian 12 compatible)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements (CPU-optimized PyTorch builds fast and fits Render memory limits)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code, models, and dashboard
COPY src/ ./src/
COPY config/ ./config/
COPY models/ ./models/
COPY dashboard/ ./dashboard/
COPY app.py ./app.py

EXPOSE 10000

# Launch Streamlit dashboard on dynamic Render port
CMD ["sh", "-c", "streamlit run dashboard/app.py --server.port=${PORT:-10000} --server.address=0.0.0.0 --server.headless=true"]
