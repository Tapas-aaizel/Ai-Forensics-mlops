# Use an official lightweight Python image.
FROM python:3.10-slim

# Set the working directory
WORKDIR /app

# Install system dependencies. ffmpeg is required by yt-dlp for merging formats.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
 && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- NEW/IMPROVED SECTION ---
# Install or update yt-dlp and gallery-dl to the latest versions using pip.
# This ensures we have the most recent patches for site changes (e.g., on YouTube).
# This is more reliable than relying on system packages or requirements.txt versions.
RUN pip install --no-cache-dir --upgrade yt-dlp gallery-dl
# --- END NEW/IMPROVED SECTION ---

# Copy the application code directories
COPY ./api /app/api
COPY ./services /app/services
COPY ./url_analyzer /app/url_analyzer

# Expose the port the app runs on
EXPOSE 4000

# Command to run the application
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "4000"]