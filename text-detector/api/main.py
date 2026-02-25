from fastapi import FastAPI, File, UploadFile, HTTPException
import logging
from core.predictor import predictor
 
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
 
app = FastAPI(title="Text Deepfake Detection Service")
 
# Define allowed content types
ALLOWED_CONTENT_TYPES = [
    "text/plain",
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
]
 
@app.post("/detect")
async def detect_deepfake(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Please upload a .txt, .pdf, .json, or .docx file. (MIME type: {file.content_type})"
        )
   
    try:
        # Read the file content as bytes
        file_bytes = await file.read()
       
        # Pass both bytes and filename to the predictor
        result_json = predictor.predict(text_bytes=file_bytes, filename=file.filename)
       
        return result_json
       
    except HTTPException as e:
        # Re-raise HTTP exceptions to return specific error messages to the client
        raise e
    except Exception as e:
        logger.error(f"An unhandled exception occurred for file '{file.filename}': {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An internal error occurred during prediction.")
 
@app.get("/")
def read_root():
    return {"message": "Text Detection Service is running."}
 