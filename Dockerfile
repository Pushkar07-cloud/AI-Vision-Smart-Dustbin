# Production Dockerfile for AI Vision Smart Dustbin Edge API
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for OpenCV and networking (Debian 12 compatible)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and assets
COPY src/ ./src/
COPY config/ ./config/
COPY models/ ./models/
COPY dashboard/ ./dashboard/
COPY app.py ./app.py

EXPOSE 7860

# Default command launches Streamlit on port 7860 (Hugging Face standard)
CMD ["streamlit", "run", "dashboard/app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
