from fastapi import FastAPI, File, UploadFile, HTTPException
import logging
from core.predictor import predictor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="Audio Deepfake Detection Service (SonixNet)")

@app.post("/detect")
async def detect_deepfake(file: UploadFile = File(...)):
    if not file.content_type.startswith('audio/') and not file.filename.endswith(('.wav', '.mp3', '.ogg', '.flac', '.m4a')):
        # Relaxed check as content-type can sometimes be octet-stream
        pass 
    
    try:
        audio_bytes = await file.read()
        filename = file.filename if file.filename else "audio.wav"
        
        result_json = predictor.predict(audio_bytes=audio_bytes, filename=filename)
        return result_json
    except Exception as e:
        logger.error(f"An unhandled exception occurred: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An internal error occurred during prediction.")

@app.get("/")
def read_root():
    return {"message": "Audio Detection Service (SonixNet) is running."}