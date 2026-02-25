import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from deepface import DeepFace
from PIL import Image
import io

# Initialize the FastAPI app
app = FastAPI(title="Face Verification API")

@app.post("/verify-faces")
async def verify_faces(
    source_image: UploadFile = File(...), 
    target_image: UploadFile = File(...)
):
    """
    Verify if two faces (source and target) belong to the same person using DeepFace.
    
    Images are processed directly in memory.
    """
    try:
        # Read image contents into memory
        source_bytes = await source_image.read()
        target_bytes = await target_image.read()

        # Convert image bytes to NumPy arrays
        # DeepFace expects images in BGR format, whereas PIL opens them in RGB.
        # We convert from RGB to BGR for compatibility.
        source_np = np.array(Image.open(io.BytesIO(source_bytes)))
        source_np = source_np[:, :, ::-1]  # Convert RGB to BGR

        target_np = np.array(Image.open(io.BytesIO(target_bytes)))
        target_np = target_np[:, :, ::-1]  # Convert RGB to BGR

        # Perform face verification directly on the NumPy arrays
        result = DeepFace.verify(
            img1_path=source_np,
            img2_path=target_np,
            model_name="VGG-Face",
            detector_backend="mtcnn",
            enforce_detection=False
        )

        # Prepare the simplified response
        response_data = {
            "similar": result.get("verified"),
            "distance": result.get("distance"),
            "score": result.get("confidence")
        }

        return JSONResponse(content=response_data)

    except Exception as e:
        # This will catch errors from DeepFace if a face is not detected
        # or any other processing issue.
        raise HTTPException(status_code=400, detail=f"An error occurred: {str(e)}")