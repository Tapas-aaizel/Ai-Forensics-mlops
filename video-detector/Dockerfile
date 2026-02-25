ARG CUDA_TAG=12.8.0-runtime-ubuntu22.04
ARG TORCH_CHANNEL=cu128
ARG TORCH_PACKAGES="torch torchvision"

FROM nvidia/cuda:${CUDA_TAG}

ARG TORCH_CHANNEL
ARG TORCH_PACKAGES

WORKDIR /app
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies, including essential libraries for PyAV (FFmpeg) and OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-dev \
    build-essential \
    pkg-config \
    # --- NEW: Add FFmpeg development libraries required by PyAV ---
    libavformat-dev \
    libavcodec-dev \
    libavdevice-dev \
    libavutil-dev \
    libswscale-dev \
    libswresample-dev \
    libavfilter-dev \
    # --- End of PyAV dependencies ---
    libx264-dev \
    # Libraries for OpenCV and Matplotlib
    libgl1 \
    libglib2.0-0 \
    libfreetype6 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# Set matplotlib cache directory to a writable location
ENV MPLCONFIGDIR=/tmp/mpl

# Install PyTorch for the correct CUDA version
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install --no-cache-dir --pre \
        --extra-index-url https://download.pytorch.org/whl/${TORCH_CHANNEL} \
        ${TORCH_PACKAGES}

# Install other Python dependencies from requirements.txt
# This will now correctly install 'transformers' and 'av'
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY ./api /app/api
COPY ./core /app/core
COPY ./models /app/models
COPY ./preprocessing /app/preprocessing
COPY ./model_checkpoints/fusion /app/model_checkpoints/fusion

# Expose the correct port for the video service
EXPOSE 4002

# Run the Uvicorn server on the correct port
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "4002"]