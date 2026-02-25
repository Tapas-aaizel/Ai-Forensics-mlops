# AI Forensix

AI Forensix is a powerful, microservices-based platform dedicated to ensuring the integrity and authenticity of digital media. It provides a suite of robust, containerized APIs designed for developers and organizations to tackle the challenges of modern media manipulation.

The platform offers a holistic approach to digital forensics by:
*   **Detecting Sophisticated Deepfakes**: Analyzing images, videos, audio, and text with state-of-the-art AI models.
*   **Verifying Human Identity**: Providing real-time liveness detection and high-performance facial recognition.
*   **Establishing a Chain of Trust**: Creating and validating a cryptographic chain of custody for digital assets using C2PA content provenance.

Every component is orchestrated via a single Docker Compose file, ensuring a seamless setup and scalable deployment on GPU-accelerated infrastructure.

## Table of Contents
1.  [High-Level Architecture](#high-level-architecture)
2.  [Core Services Overview](#core-services-overview)
3.  [Technology Stack](#technology-stack)
4.  [Project Structure](#project-structure)
5.  [Prerequisites](#prerequisites)
6.  [Setup and Installation](#setup-and-installation)
    *   [Step 1: Clone the Repository](#step-1-clone-the-repository)
    *   [Step 2: Configure Environment Variables](#step-2-configure-environment-variables)
    *   [Step 3: Set Up Certificates for Provenance](#step-3-set-up-certificates-for-provenance)
    *   [Step 4: Place Model Checkpoints](#step-4-place-model-checkpoints)
7.  [Running the AI Forensix Platform](#running-the-ai-forensix-platform)
8.  [API Usage & Endpoints](#api-usage--endpoints)
    *   [1. API Gateway (Deepfake Detection)](#1-api-gateway-deepfake-detection)
    *   [2. E-Meeting Detector](#2-e-meeting-detector)
    *   [3. Provenance (C2PA) Service](#3-provenance-c2pa-service)
    *   [4. Face Matching Service](#4-face-matching-service)
    *   [5. Liveness Detection Service](#5-liveness-detection-service)
    *   [6. Face Search Service](#6-face-search-service)
9.  [Key Design Decisions](#key-design-decisions)

---

## High-Level Architecture

AI Forensix is designed as a distributed network of microservices communicating over a private Docker network. This architecture ensures modularity, independent scalability, and resilience.

-   **Docker Compose**: A single `docker-compose.yml` file at the root orchestrates the entire stack, managing services, networks, and volumes.
-   **Service Access**: A central `api-gateway` serves as the entry point for the multi-modal detection suite. Specialized services (like `liveness`, `face-search`, etc.) are exposed directly on their own ports for dedicated, high-performance tasks.
-   **GPU Acceleration**: All deep learning services are configured to leverage NVIDIA GPUs via the NVIDIA Container Toolkit, ensuring production-grade inference speed.
-   **Shared Model Caching**: A named Docker volume (`huggingface-cache`) is shared across services to prevent redundant downloads of large AI models, speeding up initial startup.

## Core Services Overview

| Service Name | Port | Description | Key Models / Tech |
| :--- | :--- | :--- | :--- |
| **api-gateway** | `4000` | Central routing point for deepfake detection tasks. | FastAPI |
| **image-detector** | `4001` | Detects deepfakes in images and provides XAI heatmaps. | SigLIP ViT |
| **video-detector**| `4002` | Detects deepfakes in videos and provides XAI heatmaps. | ViViT |
| **audio-detector** | `4003` | Detects deepfakes and manipulations in audio clips. | Audio Spectrogram Transformer |
| **text-detector** | `4004` | Detects AI-generated text and predicts the source model. | RoBERTa |
| **e-meeting-detector** | `4005` | Specialized endpoint to analyze video and audio from e-meetings. | ViViT, AST |
| **provenance-api** | `5000` | Establishes content authenticity by reading and embedding C2PA manifests. | C2PA, FastAPI |
| **face-matching** | `6000` | Performs 1:1 face verification between two images. | DeepFace |
| **liveness-detector** | `6001` | Real-time anti-spoofing and liveness detection via WebSockets. | MiniFASNet, MediaPipe |
| **face-search** | `6002` | Enrolls (1-to-N) faces and searches an image against an embedding database. | DeepFace (VGG-Face) |

---

## Project Structure

```
ai-forensix/
├── .env
├── .env.example
├── docker-compose.yml      # <-- Universal orchestrator for all services
├── README.md               # <-- This file
│
├── certs/                  # (Must be created) For C2PA service certificates
├── cookies/                # (Must be created) For API Gateway cookie storage
│
├── api-gateway/
├── audio-detector/
├── e-meeting/
├── face-matching/
├── face-search/
├── image-detector/
├── liveness/
├── provenance/
├── text-detector/
└── video-detector/
```

---

## Prerequisites

-   **NVIDIA GPU**: A CUDA-enabled NVIDIA graphics card is required.
-   **NVIDIA GPU Drivers**: The latest proprietary drivers for your GPU.
-   **Docker Engine**: [Install Docker](https://docs.docker.com/engine/install/)
-   **NVIDIA Container Toolkit**: Allows Docker to access the host's GPU. [Installation Guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
-   **Docker Compose**: [Install Docker Compose](https://docs.docker.com/compose/install/)
-   **Git**: For cloning the repository.

---

## Setup and Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/your-username/ai-forensix.git
cd ai-forensix
```

### Step 2: Configure Environment Variables
Copy the environment template to create your local configuration file.
```bash
cp .env.example .env
```
Now, **edit the `.env` file** and provide your secrets, especially the AWS credentials required for XAI visualization uploads and the C2PA service.

### Step 3: Set Up Certificates for Provenance
The C2PA `provenance-api` service requires a private key and certificate to sign images.

**For development**, a helper script is provided to generate self-signed certificates. Run it from the project root:
```bash
python provenance/generate_local_certs.py
```
This will populate the `certs/` directory with the necessary files.

### Step 4: Place Model Checkpoints
The large AI model files are not version-controlled. You must download the fine-tuned models and place them into the correct `model_checkpoints` or `resources` directory within each respective service folder.

---

## Running the AI Forensix Platform

With the platform configured, you can launch the entire AI Forensix suite with a single command from the root directory.

**Start all services:**
```bash
# The --build flag is only necessary on the first run or after code changes.
# The -d flag runs containers in the background.
docker-compose up --build -d
```

**Monitor logs for a specific service:**
```bash
docker-compose logs -f liveness-detector
```

**Stop all services and remove containers:**
```bash
docker-compose down
```

---

## API Usage & Endpoints

### 1. API Gateway (Deepfake Detection)
-   **Base URL**: `http://localhost:4000`
-   **Purpose**: The primary entry point for the multi-modal deepfake detection suite.

#### **Endpoint: `POST /analyze`** (File Upload)
-   **Request**: `multipart/form-data` with fields `file` and `modality` (`"image"`, `"video"`, etc.).
-   **Example `curl`**:
    ```bash
    curl -X POST 'http://localhost:4000/analyze' -F 'file=@/path/to/image.jpg' -F 'modality="image"'
    ```

#### **Endpoint: `POST /analyze-url`** (URL Analysis)
-   **Request**: `application/json` with a `"url"` key.
-   **Example `curl`**:
    ```bash
    curl -X POST 'http://localhost:4000/analyze-url' -H 'Content-Type: application/json' --data '{"url": "https://example.com/media.mp4"}'
    ```

### 2. E-Meeting Detector
-   **Base URL**: `http://localhost:4005`
-   **Purpose**: A dedicated service for analyzing e-meeting media streams.

#### **Endpoint: `POST /analyze`**
-   **Request**: `multipart/form-data` with a required `video` file and an optional `audio` file.
-   **Example `curl`**:
    ```bash
    curl -X POST 'http://localhost:4005/analyze' -F 'video=@/path/to/meeting.mp4' -F 'audio=@/path/to/audio.wav"'
    ```

### 3. Provenance (C2PA) Service
-   **Base URL**: `http://localhost:5000`
-   **Purpose**: To read and write C2PA manifests for content authenticity.

#### **Endpoint: `POST /signing/sign`**
-   **Description**: Signs an image and uploads it to S3.
-   **Request**: `multipart/form-data` with a `file` and metadata like `creator_name`.
-   **Example `curl`**:
    ```bash
    curl -X POST "http://localhost:5000/signing/sign" -F "file=@image.jpg" -F "creator_name=John Doe"
    ```

### 4. Face Matching Service
-   **Base URL**: `http://localhost:6000`
-   **Purpose**: 1-to-1 facial verification. 

### 5. Liveness Detection Service
-   **WebSocket URL**: `ws://localhost:6001/ws/liveness`
-   **Purpose**: Real-time anti-spoofing via a live video stream.

### 6. Face Search Service
-   **Base URL**: `http://localhost:6002`
-   **Purpose**: 1-to-many facial identification.

#### **Endpoint: `POST /enroll`**
-   **Description**: Generates a facial embedding vector from an image.
-   **Example `curl`**:
    ```bash
    curl -X POST -F "file=@/path/to/your/image.jpg" http://localhost:6002/enroll
    ```

#### **Endpoint: `POST /search`**
-   **Description**: Searches an image against a provided list of known embeddings.
-   **Request**: `multipart/form-data` with a `file` and a JSON string `db_data`.

---

## Key Design Decisions

-   **Microservices Architecture**: Each core function is a dedicated service. This allows for independent development, deployment, and scaling, and ensures that a failure in one component does not bring down the entire system.
-   **Containerization First**: The entire platform is built around Docker and Docker Compose. This guarantees environment consistency, simplifies setup, and makes the platform highly portable across different machines.
-   **GPU-Accelerated Inference**: Deep learning workloads are computationally expensive. By leveraging the NVIDIA Container Toolkit, we push inference tasks to the GPU, enabling real-time performance.
-   **Explainable AI (XAI)**: For image and video detection, the system doesn't just return a "real" or "fake" label. It can generate and upload heatmap visualizations, showing *which* parts of the media influenced the model's decision. This builds user trust and provides valuable forensic insights.
-   **State-of-the-Art Models**: Each service employs a modern, transformer-based architecture appropriate for its modality (e.g., Vision Transformers for images/videos, Audio Spectrogram Transformers for audio) to achieve high accuracy.
-   **Clean Architecture Principles**: Service code is separated into distinct layers (API, services, infrastructure, domain), making it more maintainable, testable, and easier to modify or extend.