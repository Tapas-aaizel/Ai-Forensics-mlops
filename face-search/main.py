import os
import json
import uuid
import time
import aiofiles
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from deepface import DeepFace

app = FastAPI(
    title="Face Search API",
    description="An API for enrolling and searching faces using DeepFace."
)

UPLOAD_FOLDER = 'temp_uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MODEL_NAME = 'VGG-Face'
DISTANCE_METRIC = 'cosine'
CONFIDENCE_THRESHOLD = 70.0  # Minimum confidence threshold for matches

def is_allowed_file(filename: str):
    """Checks if the uploaded file has an allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.post("/enroll")
async def enroll(file: UploadFile = File(...)):
    if not is_allowed_file(file.filename):
        raise HTTPException(status_code=400, detail="Invalid file type. Allowed are png, jpg, jpeg")

    request_id = str(uuid.uuid4())
    temp_filename = f"{request_id}{os.path.splitext(file.filename)[1]}"
    temp_path = os.path.join(UPLOAD_FOLDER, temp_filename)

    try:
        async with aiofiles.open(temp_path, 'wb') as out_file:
            content = await file.read()
            await out_file.write(content)

        representation_result = DeepFace.represent(
            img_path=temp_path,
            model_name=MODEL_NAME,
            enforce_detection=True
        )
        embedding = representation_result[0]['embedding']
        return JSONResponse(content={"embeddings": embedding})

    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Could not process image: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/search")
async def search(file: UploadFile = File(...), db_data: str = Form(...)):
    if not is_allowed_file(file.filename):
        raise HTTPException(status_code=400, detail="A valid image file is required (png, jpg, jpeg)")

    try:
        db_data_list = json.loads(db_data)
        if not isinstance(db_data_list, list): raise TypeError
    except (json.JSONDecodeError, TypeError):
        raise HTTPException(status_code=400, detail="db_data must be a valid JSON string of a list.")

    request_id = str(uuid.uuid4())
    temp_filename = f"{request_id}{os.path.splitext(file.filename)[1]}"
    temp_path = os.path.join(UPLOAD_FOLDER, temp_filename)
    
    try:
        async with aiofiles.open(temp_path, 'wb') as out_file:
            content = await file.read()
            await out_file.write(content)
        
        input_embedding_obj = DeepFace.represent(img_path=temp_path, model_name=MODEL_NAME, enforce_detection=True)
        input_embedding = input_embedding_obj[0]['embedding']
        
        matches = []
        
        for record in db_data_list:
            db_embedding = record.get('embedding')
            record_id = record.get('id')

            if not (db_embedding and record_id):
                continue

            result = DeepFace.verify(
                img1_path=input_embedding,
                img2_path=db_embedding,
                model_name=MODEL_NAME,
                distance_metric=DISTANCE_METRIC,
                enforce_detection=False
            )

            if result['verified']:
                confidence = result.get('confidence', 0.0)
                distance = result.get('distance', 0.0)
                
                # Only include matches with confidence >= 70%
                if confidence >= CONFIDENCE_THRESHOLD:
                    matches.append({
                        "id": record_id, 
                        "distance": round(distance, 4), 
                        "confidence": round(confidence, 4)
                    })

        matches.sort(key=lambda x: x['confidence'], reverse=True)
        return JSONResponse(content=matches)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Could not process image: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)