ARG CUDA_TAG=12.8.0-runtime-ubuntu22.04
ARG TORCH_CHANNEL=cu128
ARG TORCH_PACKAGES="torch torchvision"

# Use the specified NVIDIA CUDA runtime as a parent image
FROM nvidia/cuda:${CUDA_TAG}

# Pass ARGs to be available in subsequent stages
ARG TORCH_CHANNEL
ARG TORCH_PACKAGES

# Set the working directory inside the container
WORKDIR /app

# Set environment variables to prevent interactive prompts during installation
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies required for Python, dlib, and OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-dev \
    build-essential \
    cmake \
    libgl1 \
    libglib2.0-0 \
    libfreetype6 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

ENV MPLCONFIGDIR=/tmp/mpl
# Upgrade pip and install the specified PyTorch packages for the correct CUDA version
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install --no-cache-dir --pre \
        --extra-index-url https://download.pytorch.org/whl/${TORCH_CHANNEL} \
        ${TORCH_PACKAGES}

# Copy and install the rest of the Python dependencies
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir -r requirements.txt

# Copy the dlib model and all application code directories
COPY . .

# Expose the port the app will run on
EXPOSE 4001

# Command to run the Uvicorn server, pointing to the main app in the api directory
CMD ["python3", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "4001", "--log-level", "info"]