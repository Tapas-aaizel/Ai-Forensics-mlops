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
# This ensures 'uvicorn' can be found and executed.
ENV PATH="/root/.local/bin:${PATH}"

# Upgrade pip and install all Python dependencies from requirements.txt.
# We use --user to avoid conflicts with system packages.
COPY requirements.txt .
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install --no-cache-dir --user -r requirements.txt

# Pre-download and cache the models during the build process.
RUN python3 -c "from deepface import DeepFace; DeepFace.build_model('VGG-Face')"

# Copy the application source code
COPY main.py .

# Expose the port
EXPOSE 6000

# Command to run the Uvicorn server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "6000"]