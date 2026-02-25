from fastapi import APIRouter, UploadFile, File, Depends, Form
from fastapi.responses import JSONResponse
from domain.schemas import SigningResponseSchema
from domain.models import SigningRequest, ActionType
from services.signing_service import SigningService
from services.manifest_service import ManifestService
from services.storage_service import StorageService
from api.dependencies import (
    get_signing_service,
    get_manifest_service,
    get_storage_service
)
from utils.file_validator import FileValidator
from core.exceptions import C2PAException, ManifestNotFoundException
import tempfile
import os

router = APIRouter(prefix="/signing", tags=["signing"])


@router.post("/sign", response_model=SigningResponseSchema)
async def sign_image(
    file: UploadFile = File(...),
    creator_name: str = Form(...),
    title: str = Form(None),
    copyright_year: int = Form(None),
    copyright_notice: str = Form(None),
    include_exif: bool = Form(False),
    include_location: bool = Form(False),
    action_type: str = Form("c2pa.created"),
    action_description: str = Form(None),
    signing_service: SigningService = Depends(get_signing_service),
    manifest_service: ManifestService = Depends(get_manifest_service),
    storage_service: StorageService = Depends(get_storage_service)
):
    """
    Sign an image with C2PA manifest and upload to S3.
    Returns only the S3 URL under provenance_url field.
    """
    try:
        # Validate file
        FileValidator.validate_image(file)
        
        # Parse action type
        try:
            action_enum = ActionType(action_type)
        except ValueError:
            action_enum = ActionType.CREATED
        
        # Create signing request
        signing_request = SigningRequest(
            creator_name=creator_name,
            title=title,
            copyright_year=copyright_year,
            copyright_notice=copyright_notice,
            include_exif=include_exif,
            include_location=include_location,
            action_type=action_enum,
            action_description=action_description
        )
        
        # Save uploaded file to temp location
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp_input:
            content = await file.read()
            tmp_input.write(content)
            tmp_input_path = tmp_input.name
        
        # Create temp output file
        output_extension = os.path.splitext(file.filename)[1]
        tmp_output_fd, tmp_output_path = tempfile.mkstemp(suffix=output_extension)
        os.close(tmp_output_fd)
        
        # Check for existing manifest
        existing_manifest = None
        try:
            existing_manifest = manifest_service.read_manifest(tmp_input_path)
        except ManifestNotFoundException:
            existing_manifest = None
        except Exception:
            existing_manifest = None
        
        try:
            # Create manifest JSON and get flag for existing manifest
            manifest_json, has_existing = signing_service.create_manifest(
                tmp_input_path,
                signing_request,
                existing_manifest
            )
            
            # Sign the image (will add ingredient if has_existing is True)
            signing_service.c2pa_client.sign_image(
                input_path=tmp_input_path,
                output_path=tmp_output_path,
                manifest_json=manifest_json,
                has_existing_manifest=has_existing
            )
            
            # Upload to S3
            with open(tmp_output_path, 'rb') as signed_file:
                s3_url = storage_service.upload_signed_image(
                    signed_file,
                    file.filename
                )
            
            return SigningResponseSchema(provenance_url=s3_url)
        
        finally:
            # Cleanup temp files
            if os.path.exists(tmp_input_path):
                os.unlink(tmp_input_path)
            if os.path.exists(tmp_output_path):
                os.unlink(tmp_output_path)
    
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