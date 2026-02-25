from fastapi import APIRouter, UploadFile, File
from fastapi.responses import JSONResponse
from services.extraction_service import ExtractionService

router = APIRouter()
extraction_service = None


def init_routes(extractor):
    """Initialize routes with extractor instance."""
    global extraction_service
    extraction_service = ExtractionService(extractor)


@router.post("/extract")
async def extract_document(file: UploadFile = File(...)):
    """Extract fields from a single document (image or PDF)."""
    result = await extraction_service.process_single_file(file)
    return JSONResponse(content=result)