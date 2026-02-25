FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive
ENV COQUI_TOS_AGREED=1

# 1. Install System Dependencies
# 'espeak-ng' and 'libsndfile1' are critical for Audio/TTS
# 'build-essential' and 'python3-dev' are needed to compile some Coqui deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-dev \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    espeak-ng \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# 2. Upgrade pip
RUN python3 -m pip install --upgrade pip

# 3. Copy Requirements
COPY requirements.txt .

# 4. Install Everything (Let pip resolve versions)
# This will pull the correct Torch, Deepspeed, and Pandas versions automatically
RUN python3 -m pip install --no-cache-dir -r requirements.txt

# 5. Copy Application Code
COPY . .

EXPOSE 6004

CMD ["python3", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "6004"]