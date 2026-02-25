from fastapi import APIRouter, UploadFile, File, Depends
from fastapi.responses import JSONResponse
from services.manifest_service import ManifestService
from api.dependencies import get_manifest_service
from utils.file_validator import FileValidator
from core.exceptions import C2PAException, ManifestNotFoundException
import tempfile
import os

router = APIRouter(prefix="/manifest", tags=["manifest"])


@router.post("/read")
async def read_manifest(
    file: UploadFile = File(...),
    manifest_service: ManifestService = Depends(get_manifest_service)
):
    """
    Read and verify C2PA manifest from an uploaded image.
    Returns the complete manifest data directly.
    """
    try:
        # Validate file
        FileValidator.validate_image(file)
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_path = tmp_file.name
        
        try:
            # Read manifest - returns the complete manifest data
            manifest_data = manifest_service.read_manifest(tmp_path)
            
            # Return manifest data directly
            return JSONResponse(content=manifest_data)
        
        finally:
            # Cleanup temp file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    
    except ManifestNotFoundException:
        return JSONResponse(
            content={"error": "No C2PA manifest found in image"},
            status_code=404
        )
    except C2PAException as e:
        return JSONResponse(
            content={"error": str(e)},
            status_code=400
        )
    except Exception as e:
        return JSONResponse(
            content={"error": f"Internal server error: {str(e)}"},
            status_code=500
        )