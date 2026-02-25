ARG CUDA_TAG=12.6.2-cudnn-devel-ubuntu22.04
ARG TORCH_CHANNEL=cu126
ARG TORCH_PACKAGES="torch torchvision"

# Use the specified NVIDIA CUDA runtime as a parent image
FROM nvidia/cuda:${CUDA_TAG}

# Pass ARGs to be available in subsequent stages
ARG TORCH_CHANNEL
ARG TORCH_PACKAGES

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-dev \
    build-essential \
    cmake \
    ffmpeg \
    libsm6 \
    libxext6 \
    libgl1 \
    libglib2.0-0 \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3 /usr/bin/python

# Upgrade pip and install PyTorch packages for the correct CUDA version
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/${TORCH_CHANNEL} \
        ${TORCH_PACKAGES}

# Copy and install the rest of the Python dependencies
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir -r requirements.txt

# Pre-download default detection models to speed up boot (using CPU to avoid OOM during build)
RUN python3 -c "from insightface.app import FaceAnalysis; app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider']); app.prepare(ctx_id=-1, det_size=(640, 640))"

# Copy application code
COPY api/ /app/api/
COPY models/ /app/models/

# Expose the port
EXPOSE 6003

# Command to run the Uvicorn server
CMD ["python3", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "6003"]