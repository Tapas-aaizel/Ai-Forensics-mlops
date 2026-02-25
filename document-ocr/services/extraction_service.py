import os
import tempfile
from fastapi import UploadFile, HTTPException
from config.settings import ALLOWED_IMAGE_TYPES, ALLOWED_PDF_TYPE, MAX_PDF_PAGES
from utils.pdf_utils import pdf_to_images
from utils.file_utils import is_valid_image, cleanup_files


class ExtractionService:
    def __init__(self, extractor):
        self.extractor = extractor
    
    async def process_single_file(self, file: UploadFile) -> dict | list[dict]:
        """Process a single file (image or PDF)."""
        if self.extractor is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        content_type = file.content_type
        is_pdf = content_type == ALLOWED_PDF_TYPE
        is_image = content_type in ALLOWED_IMAGE_TYPES

        if not (is_pdf or is_image):
            raise HTTPException(status_code=400, detail="Unsupported file type")

        temp_files = []

        try:
            suffix = ".pdf" if is_pdf else os.path.splitext(file.filename)[-1] or ".jpg"
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            temp_files.append(temp_file.name)

            temp_file.write(await file.read())
            temp_file.close()

            if is_pdf:
                image_paths = pdf_to_images(temp_file.name, max_pages=MAX_PDF_PAGES)
                temp_files.extend(image_paths)

                results = []
                for image_path in image_paths:
                    results.append(self.extractor.extract_document(image_path))

                return results

            if not is_valid_image(temp_file.name):
                raise HTTPException(status_code=400, detail="Invalid image file")

            result = self.extractor.extract_document(temp_file.name)
            return result

        finally:
            cleanup_files(temp_files)
            self.extractor.clear_memory()