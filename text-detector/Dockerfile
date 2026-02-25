ARG CUDA_TAG=12.8.0-runtime-ubuntu22.04
ARG TORCH_CHANNEL=cu128
ARG TORCH_PACKAGES="torch torchvision"

FROM nvidia/cuda:${CUDA_TAG}

ARG TORCH_CHANNEL
ARG TORCH_PACKAGES

WORKDIR /app
ENV DEBIAN_FRONTEND=noninteractive

# Install base system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-dev \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch for the correct CUDA version
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install --no-cache-dir --pre \
        --extra-index-url https://download.pytorch.org/whl/${TORCH_CHANNEL} \
        ${TORCH_PACKAGES}

# Install other Python dependencies
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY ./api /app/api
COPY ./core /app/core
COPY ./models /app/models
COPY ./preprocessing /app/preprocessing
COPY ./model_checkpoints /app/model_checkpoints

# Expose the correct port
EXPOSE 4004

# Run the Uvicorn server on the correct port
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "4004"]