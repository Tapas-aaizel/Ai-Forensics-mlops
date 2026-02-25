import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import uvicorn
import os
import tempfile
import shutil
import contextlib
from fastapi import FastAPI, File, UploadFile, HTTPException
from transformers import AutoModel
from safetensors.torch import load_file
from torchvision import transforms
from torchvision.models.video import r3d_18

# --- Constants ---
NUM_FRAMES = 32
IMG_SIZE = 224
CLASS_NAMES = ['real', 'ai_generated', 'face_swap', 'face_reenactment']
MODEL_PATH = "./model_checkpoints/fusion/model.safetensors"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- 1. Model Definition (Fixed to match trained R3D-18 architecture) ---
class DeepfakeDetectionModel(nn.Module):
    def __init__(self, num_classes=4, dropout=0.5, num_frames=32):
        super().__init__()
        
        # FORCE usage of R3D_18 because your checkpoint has 1280 fusion dim
        # (512 from R3D + 768 from ViViT = 1280)
        self.temporal_stream = r3d_18(weights=None)
        self.temporal_stream.fc = nn.Identity()
        
        # Stream 2: ViViT
        self.vivit = AutoModel.from_pretrained("google/vivit-b-16x2")

        # Dimensions fixed to match the R3D fallback
        x3d_dim = 512 
        vivit_dim = 768
            
        fusion_dim = x3d_dim + vivit_dim # Result: 1280
        
        self.fusion = nn.Sequential(
            nn.BatchNorm1d(fusion_dim), nn.Linear(fusion_dim, 1024), nn.GELU(), nn.Dropout(dropout),
            nn.BatchNorm1d(1024), nn.Linear(1024, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x3d_in = x.permute(0, 2, 1, 3, 4)
        x3d_feat = self.temporal_stream(x3d_in)
        vivit_out = self.vivit(pixel_values=x).last_hidden_state[:, 0, :]
        return self.fusion(torch.cat([x3d_feat, vivit_out], dim=1))

# --- 2. Helper Functions ---
def get_transform():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def load_video_frames(video_path, num_frames=32):
    frames_list = []
    # Try Decord first
    try:
        from decord import VideoReader, cpu
        vr = VideoReader(video_path, ctx=cpu(0))
        total_frames = len(vr)
        if total_frames > 0:
            indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
            frames = vr.get_batch(indices).asnumpy()
            return frames
    except Exception:
        pass

    # OpenCV Fallback
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        all_frames = []
        while True:
            ret, frame = cap.read()
            if not ret: break
            all_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        total_frames = len(all_frames)
        if total_frames == 0:
             return np.zeros((num_frames, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        final_frames = [all_frames[i] for i in indices]
        return np.array(final_frames)
        
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    for i in range(total_frames):
        ret, frame = cap.read()
        if not ret: break
        if i in indices:
            frames_list.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    
    frames_arr = np.array(frames_list)
    if len(frames_arr) < num_frames:
        diff = num_frames - len(frames_arr)
        if len(frames_arr) > 0:
             padding = np.tile(frames_arr[-1:], (diff, 1, 1, 1))
             frames_arr = np.concatenate([frames_arr, padding], axis=0)
        else:
             frames_arr = np.zeros((num_frames, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    return frames_arr[:num_frames]

# --- 3. FastAPI App with Lifespan ---
# Global model variable
models = {}

@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    # --- Startup ---
    print(f"Loading model from {MODEL_PATH}...")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    
    model = DeepfakeDetectionModel(num_classes=len(CLASS_NAMES), num_frames=NUM_FRAMES)
    state_dict = load_file(MODEL_PATH)
    
    # Load weights
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        print("Detailed Error Loading State Dict:", e)
        raise e
        
    model.to(DEVICE)
    model.eval()
    models["net"] = model
    print("Model loaded successfully!")
    
    yield
    
    # --- Shutdown ---
    models.clear()
    print("Model unloaded.")

app = FastAPI(title="Deepfake Detection API", lifespan=lifespan)

@app.post("/predict/")
async def predict_video(file: UploadFile = File(...)):
    if "net" not in models:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # Save temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
        shutil.copyfileobj(file.file, tmp_file)
        tmp_path = tmp_file.name

    try:
        raw_frames = load_video_frames(tmp_path, num_frames=NUM_FRAMES)
        
        transform_pipeline = get_transform()
        transformed_frames = []
        for frame in raw_frames:
            t_frame = transform_pipeline(frame)
            transformed_frames.append(t_frame)
        
        input_tensor = torch.stack(transformed_frames).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = models["net"](input_tensor)
            probs = F.softmax(outputs, dim=1)
            confidences, predictions = torch.max(probs, dim=1)
            
            pred_idx = predictions.item()
            confidence = confidences.item()
            all_probs = {name: float(prob) for name, prob in zip(CLASS_NAMES, probs[0].cpu().numpy())}

        return {
            "filename": file.filename,
            "prediction": CLASS_NAMES[pred_idx],
            "confidence": round(confidence, 4),
            "probabilities": all_probs
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)