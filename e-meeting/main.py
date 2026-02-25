import logging
import asyncio
from fastapi import FastAPI, File, UploadFile, HTTPException
from typing import Dict, Optional, List, Any
from services.proxy_service import proxy_service

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="E-Meeting Deepfake Detection Gateway")

@app.get("/")
def read_root():
    return {"message": "E-Meeting Gateway is running. Use /analyze to detect deepfakes."}

@app.post("/analyze")
async def analyze_media(
    video: UploadFile = File(...),
    audio: Optional[UploadFile] = File(None)
) -> List[Dict[str, Any]]:
    """
    Accepts a video and an optional audio file.
    Routes them simultaneously to video-detector and audio-detector.
    Returns an array of results objects.
    """
    
    # 1. Validate Inputs
    if not video.content_type.startswith('video/'):
        raise HTTPException(status_code=400, detail="Invalid video file type.")
    if audio and not audio.content_type.startswith('audio/'):
        raise HTTPException(status_code=400, detail="Invalid audio file type.")

    try:
        # 2. Read file bytes concurrently to minimize I/O blocking
        # If audio is None, we just pass None to the gather
        video_bytes, audio_bytes = await asyncio.gather(
            video.read(),
            audio.read() if audio else asyncio.sleep(0, result=None)
        )

        # 3. Prepare Parallel Tasks
        tasks = []
        
        # Task 1: Video Analysis
        tasks.append(
            proxy_service.get_video_prediction(video_bytes, video.filename)
        )

        # Task 2: Audio Analysis (only if file provided)
        if audio_bytes:
            tasks.append(
                proxy_service.get_audio_prediction(audio_bytes, audio.filename)
            )

        # 4. Execute requests simultaneously
        results_raw = await asyncio.gather(*tasks)

        # 5. Format the Output
        formatted_response = []

        # --- Process Video Response ---
        video_res = results_raw[0]
        video_label = video_res.get("label", "unknown")

        video_obj = {
            "modality": "video",
            "label": video_label,
            "score": video_res.get("score", 0.0)
        }

        # CONDITIONAL: Only add heatmap_url if the label is "fake"
        if video_label.lower() == "fake":
            video_obj["heatmap_url"] = video_res.get("heatmap_url")

        formatted_response.append(video_obj)

        # --- Process Audio Response (if it exists) ---
        if audio_bytes and len(results_raw) > 1:
            audio_res = results_raw[1]
            formatted_response.append({
                "modality": "audio",
                "label": audio_res.get("label", "unknown"),
                "score": audio_res.get("score", 0.0)
            })

        return formatted_response

    except Exception as e:
        logger.error(f"An unhandled exception occurred during analysis: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal gateway error: {str(e)}")