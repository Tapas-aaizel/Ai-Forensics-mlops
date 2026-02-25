from fastapi import FastAPI, File, UploadFile, HTTPException
import logging
from core.predictor import predictor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="Video Deepfake Detection Service")

@app.post("/detect")
async def detect_deepfake(file: UploadFile = File(...)):
    if not file.content_type.startswith('video/'):
        raise HTTPException(status_code=400, detail="File provided is not a video file.")
    
    try:
        video_bytes = await file.read()
        result_json = predictor.predict(video_bytes=video_bytes, filename=file.filename)
        return result_json
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error during processing.")

@app.get("/")
def read_root():
    return {"message": "Video Detection Service (Fusion R3D+ViViT) is running."}