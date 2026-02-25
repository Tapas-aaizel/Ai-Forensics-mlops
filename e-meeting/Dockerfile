# Use lightweight Python image (No GPU required for this gateway)
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies (minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY ./main.py /app/main.py
COPY ./services /app/services

# Expose port 4005
EXPOSE 4005

# Run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "4005"]