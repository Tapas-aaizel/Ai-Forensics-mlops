ARG CUDA_TAG=12.8.0-runtime-ubuntu22.04
ARG TORCH_CHANNEL=cu128
ARG TORCH_PACKAGES="torch torchvision"

# Use the specified NVIDIA CUDA runtime as a parent image
FROM nvidia/cuda:${CUDA_TAG}

# Pass ARGs to be available in subsequent stages
ARG TORCH_CHANNEL
ARG TORCH_PACKAGES

# Prevent interactive prompts
ENV DEBIAN_FRONTEND=noninteractive

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3-pip \
    poppler-utils \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install --no-cache-dir --pre \
        --extra-index-url https://download.pytorch.org/whl/${TORCH_CHANNEL} \
        ${TORCH_PACKAGES}

# Copy requirements first (for better caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create cache directory
RUN mkdir -p .hf_cache

# Expose port
EXPOSE 7000

# Run the application
CMD ["python3", "main.py"]
