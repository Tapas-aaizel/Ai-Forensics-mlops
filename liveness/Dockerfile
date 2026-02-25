ARG CUDA_TAG=12.8.0-runtime-ubuntu22.04
ARG TORCH_CHANNEL=cu128
ARG TORCH_PACKAGES="torch torchvision"

FROM nvidia/cuda:${CUDA_TAG}

ARG TORCH_CHANNEL
ARG TORCH_PACKAGES

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-dev \
    build-essential \
    cmake \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install --no-cache-dir --pre \
        --extra-index-url https://download.pytorch.org/whl/${TORCH_CHANNEL} \
        ${TORCH_PACKAGES}

RUN python3 -m pip install --no-cache-dir \
    opencv-python-headless \
    numpy \
    mediapipe \
    fastapi \
    uvicorn[standard] \
    websockets

COPY src/ /app/src/
COPY resources/ /app/resources/
COPY landmarks_detector.py /app/
COPY server_ws.py /app/

EXPOSE 6001

CMD ["python3", "-m", "uvicorn", "server_ws:app", "--host", "0.0.0.0", "--port", "6001"]
