# Liveness Detection & Anti-Spoofing System

This repository implements a real-time liveness detection pipeline designed for KYC and identity verification.  
It integrates anti-spoofing deep models and facial action-based challenges (like blink, head-turn, and smile detection).  
The backend is built on **FastAPI + WebSockets**, optimized for **GPU inference** using **Docker + NVIDIA Runtime**.

---

## Features

### Passive Anti-Spoofing Detection
- Uses two **MiniFASNet** models for spoof detection (**MiniFASNetV1SE**, **MiniFASNetV2**).
- Analyzes frames to detect presentation attacks like printed photos or screen replays.

### Active Challenge Verification
- Confirms real user presence through random challenges:
  - Blink  
  - Turn Head Left / Right  
  - Look Up / Look Down  
  - Smile  
- Uses **Mediapipe FaceMesh** for landmark and head-pose tracking.

### WebSocket-based Real-Time Stream
- Two-phase system:
  - **Passive phase** – anti-spoofing model evaluation  
  - **Active phase** – live user action verification  
- All processed frame results are streamed back to the client in JSON.

### GPU-Accelerated & Containerized
- Runs on CUDA-enabled systems using **nvidia-docker**.  
- Lightweight and portable via **Docker Compose**.

---

## Repository Structure

```

.
├── resources/
│   ├── anti_spoof_models/
│   │   ├── 2.7_80x80_MiniFASNetV2.pth
│   │   └── 4_0_0_80x80_MiniFASNetV1SE.pth
│   └── detection_model/
│       ├── Widerface-RetinaFace.caffemodel
│       └── deploy.prototxt
│
├── src/
│   ├── anti_spoof_predict.py
│   ├── generate_patches.py
│   └── utility.py
│
├── landmarks_detector.py      # Handles blink, head turn, and pose-based verification
├── server_ws.py               # FastAPI WebSocket server
├── Dockerfile                 # GPU-enabled Docker build
├── docker-compose.yml         # Launch configuration
├── .gitignore
└── README.md

````

---

## How It Works

### 1. Anti-Spoofing Stage
- The models under `resources/anti_spoof_models` are loaded by `AntiSpoofPredict`.
- Each incoming frame is evaluated for **"REAL" vs "FAKE"** confidence.

**Models:** MiniFASNetV1SE & MiniFASNetV2  
**Framework:** PyTorch  
**Output:** Confidence score ∈ [0, 1]

---

### 2. Facial Landmark & Challenge Detection
- `landmarks_detector.py` uses **Mediapipe FaceMesh** to detect:
  - Blinks (eye aspect ratio)
  - Head rotation (yaw, pitch, roll)
  - Smile (mouth openness)

- When a user is asked to perform a random challenge, their facial motion is verified against thresholds.

---

### 3. FastAPI WebSocket Flow
`server_ws.py` handles:
- `/ws/liveness` WebSocket endpoint
- Passive + active phase transitions
- Real-time JSON feedback for each frame
- Final verdict (REAL / FAKE + confidence)

**Example message types:**
```json
{ "type": "phase", "value": "passive" }
{ "type": "frame_result", "confidence": 0.82, "label": "REAL" }
{ "type": "challenge_start", "action": "BLINK" }
{ "type": "challenge_result", "action": "BLINK", "status": "passed" }
{ "type": "final_result", "label": "REAL", "passed": ["BLINK", "LOOK_RIGHT"] }
````

---

## Running with Docker

### 1. Build & Run Container

```bash
docker-compose up --build
```

### 2. Service

Once running:
**WebSocket endpoint:** `ws://localhost:6001/ws/liveness`
GPU will be automatically allocated (NVIDIA runtime).

---

## Dockerfile Breakdown

The Dockerfile sets up:

* **CUDA 12.8 (runtime)** with **Ubuntu 22.04**
* **Python 3.10**

Installs dependencies:

```
opencv-python-headless
numpy
mediapipe
fastapi
uvicorn[standard]
websockets
torch
torchvision
```

Copies all source and model files into `/app`

Runs:

```bash
uvicorn server_ws:app --host 0.0.0.0 --port 6001
```

---

## Example WebSocket Client (Python)

```python
import asyncio, websockets, base64, cv2, json

async def run_liveness():
    uri = "ws://localhost:6001/ws/liveness"
    async with websockets.connect(uri) as ws:
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            _, buffer = cv2.imencode('.jpg', frame)
            payload = base64.b64encode(buffer).decode('utf-8')
            await ws.send(json.dumps({"type": "frame", "payload": payload}))
            res = await ws.recv()
            print(res)

asyncio.run(run_liveness())
```

---

## Tech Stack

| Component             | Description             |
| --------------------- | ----------------------- |
| **Framework**         | FastAPI + Uvicorn       |
| **Face Landmarks**    | Mediapipe FaceMesh      |
| **Anti-Spoof Models** | MiniFASNet (PyTorch)    |
| **Face Detection**    | RetinaFace (Caffe)      |
| **Runtime**           | CUDA 12.8 + Python 3.10 |
| **Container**         | Docker + NVIDIA Runtime |
| **Protocol**          | WebSocket JSON Stream   |

---

## Output Example

```
[CLIENT] Connected
[PASSIVE] avg=0.874 → REAL
[ACTIVE] Started BLINK
[POSE] BLINK: detected=True conf=0.87
[ACTIVE] BLINK PASSED
[FINAL] REAL | Passed: ['BLINK', 'LOOK_RIGHT']
```

```
```
