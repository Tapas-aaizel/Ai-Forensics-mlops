from fastapi import UploadFile
from core.config import settings
from core.exceptions import InvalidFileFormatException


class FileValidator:
    @staticmethod
    def validate_image(file: UploadFile) -> None:
        """Validate uploaded image file"""
        # Check file extension
        if not file.filename:
            raise InvalidFileFormatException("No filename provided")
        
        extension = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else ''
        
        if extension not in settings.allowed_extensions:
            raise InvalidFileFormatException(
                f"Invalid file format. Allowed: {', '.join(settings.allowed_extensions)}"
            )
        
        # Check file size
        file.file.seek(0, 2)  # Seek to end
        file_size = file.file.tell()
        file.file.seek(0)  # Reset to beginning
        
        if file_size > settings.max_file_size:
            raise InvalidFileFormatException(
                f"File too large. Max size: {settings.max_file_size / 1024 / 1024}MB"
            )
    
    @staticmethod
    def get_content_type(filename: str) -> str:
        """Get content type from filename"""
        extension = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
        
        content_types = {
            'jpg': 'image/jpeg',
            'jpeg': 'image/jpeg',
            'png': 'image/png'
        }
        
        return content_types.get(extension, 'application/octet-stream')