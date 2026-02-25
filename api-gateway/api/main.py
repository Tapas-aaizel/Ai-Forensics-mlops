from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Literal
from services.router_service import router_service
from pydantic import BaseModel
from url_analyzer.processor import process_url_in_memory

app = FastAPI(title="Deepfake Detection Gateway")

# CORS middleware allows the frontend to communicate with this API
origins = ["http://localhost", "http://localhost:3000", "https://yourdomain.com"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# The only required input from the user, defining the type of file.
ModalityType = Literal["image", "video", "audio", "text"]

@app.get("/")
def read_root():
    """Root endpoint for basic API health check."""
    return {"message": "Welcome to the Multi-Modal Detection API Gateway."}

@app.post("/analyze")
async def analyze_file(
    file: UploadFile = File(...),
    modality: ModalityType = Form(...)
):
    """
    Analyzes a user-uploaded file for deepfakes. The model is determined
    automatically based on the specified modality.
    """
    # The router service will forward the request to the appropriate detector.
    result = await router_service.forward_request(
        file=file,
        modality=modality
    )
    return result

class URLRequest(BaseModel):
    url: str

@app.post("/analyze-url")
async def analyze_url(request: URLRequest):
    """
    Downloads and analyzes media from a supported URL. The model is
    determined automatically based on the detected modality (image or video).
    """
    try:
        # process_url_in_memory downloads the content and identifies its type
        media = await process_url_in_memory(request.url)
        file_content = media["content"]
        filename = media["filename"]
        modality = media["modality"].lower()
        content_type = media["content_type"]

        # Forward the downloaded content to the appropriate service
        result = await router_service.forward_request_from_buffer(
            file_content=file_content,
            filename=filename,
            modality=modality,
            content_type=content_type,
        )
        return result
    except Exception as e:
        # Propagate exceptions as HTTP errors
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"Error analyzing URL: {str(e)}")