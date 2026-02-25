from fastapi import APIRouter, File, UploadFile, HTTPException
from core.models import DetectionResponse
from services.inference import inference_service

router = APIRouter()

@router.post("/detect", response_model=DetectionResponse, response_model_exclude_none=True)
async def detect_image(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        result = inference_service.detect(image_bytes)
        return DetectionResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))