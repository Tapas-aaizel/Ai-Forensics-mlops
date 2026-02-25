ARG CUDA_TAG=12.8.0-runtime-ubuntu22.04
ARG TORCH_CHANNEL=cu128
ARG TORCH_PACKAGES="torch torchvision torchaudio"

FROM nvidia/cuda:${CUDA_TAG}

ARG TORCH_CHANNEL
ARG TORCH_PACKAGES

WORKDIR /app
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-dev \
    build-essential \
    ffmpeg \
    libsndfile1 \
    libfreetype6-dev \
    pkg-config \
    fonts-dejavu-core \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set matplotlib cache directory to a writable location
ENV MPLCONFIGDIR=/tmp/mpl

# Install PyTorch for the correct CUDA version
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install --no-cache-dir --pre \
        --extra-index-url https://download.pytorch.org/whl/${TORCH_CHANNEL} \
        ${TORCH_PACKAGES}

# Install other Python dependencies (now includes matplotlib & scipy)
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir -r requirements.txt

# Copy application code and model checkpoints
COPY ./api /app/api
COPY ./core /app/core
COPY ./models /app/models
COPY ./preprocessing /app/preprocessing
COPY ./model_checkpoints /app/model_checkpoints

# Expose the correct port
EXPOSE 4003

# Run the Uvicorn server
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "4003"]