# Use Python 3.10 slim as base image to keep it lightweight
FROM python:3.10-slim

# Install system dependencies for OpenCV and FFmpeg
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements file first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
# We use CPU-only PyTorch to keep the Docker image size small (around 2GB instead of 6GB)
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Create folders for uploads, outputs, results and models if they don't exist
RUN mkdir -p uploads outputs results models

# Set environment variables
ENV PORT=5000

# Expose port
EXPOSE 5000

# Start the Flask app using Gunicorn (production WSGI server)
CMD gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 600 app:app
