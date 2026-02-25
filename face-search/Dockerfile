FROM tensorflow/tensorflow:latest-gpu

# Set the working directory
WORKDIR /app

# Set environment variables to prevent interactive prompts
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

# Install system dependencies: Python, Pip, and essential libraries for OpenCV.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3-pip \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Add the user's local bin directory to the system's PATH.
# This ensures 'gunicorn' and 'uvicorn' can be found and executed.
ENV PATH="/root/.local/bin:${PATH}"

# Upgrade pip and install all Python dependencies from requirements.txt.
COPY requirements.txt .
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install --no-cache-dir --user -r requirements.txt

# Pre-download and cache the models during the build process.
RUN python3 -c "from deepface import DeepFace; DeepFace.build_model('VGG-Face')"

# Copy the application source code (using the correct filename)
COPY main.py .

# Expose the port
EXPOSE 6002

# MODIFIED: Command to run Gunicorn with 4 Uvicorn workers
# -w 4: Spawns 4 worker processes. Adjust based on your server's CPU cores.
# -k uvicorn.workers.UvicornWorker: Tells Gunicorn to use Uvicorn for handling requests.
# --bind 0.0.0.0:6002: Binds to the specified port.
CMD ["gunicorn", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "main:app", "--bind", "0.0.0.0:6002", "--timeout", "120"]