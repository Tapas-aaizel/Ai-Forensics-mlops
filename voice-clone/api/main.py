import os
import uuid
import shutil
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from services.cloning_service import cloning_engine
from services.s3_service import S3Service

app = FastAPI()
s3_service = S3Service()

TEMP_DIR = "/tmp/voice_processing"
os.makedirs(TEMP_DIR, exist_ok=True)

@app.post("/clone")
async def clone_voice_endpoint(
    text: str = Form(...),
    reference_audio: UploadFile = File(...)
):
    unique_id = str(uuid.uuid4())
    ref_path = os.path.join(TEMP_DIR, f"{unique_id}_ref.wav")
    out_path = os.path.join(TEMP_DIR, f"{unique_id}_cloned.wav")

    try:
        # Save Reference Audio
        with open(ref_path, "wb") as buffer:
            shutil.copyfileobj(reference_audio.file, buffer)

        # Generate Audio
        # FIXED: Calling with 'speaker_wav' to match the updated service definition
        cloning_engine.generate_audio(
            text=text, 
            speaker_wav=ref_path, 
            output_path=out_path, 
            language="en"
        )

        # Upload to S3
        url = s3_service.upload_file(out_path)

        return {
            "status": "success",
            "s3_url": url,
            "original_text": text
        }

    except Exception as e:
        # Log the actual error to the container logs for easier debugging
        print(f"ERROR: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        # Cleanup
        if os.path.exists(ref_path): os.remove(ref_path)
        if os.path.exists(out_path): os.remove(out_path)
