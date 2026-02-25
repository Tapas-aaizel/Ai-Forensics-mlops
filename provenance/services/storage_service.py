from infrastructure.s3_client import S3Client
from typing import BinaryIO


class StorageService:
    def __init__(self, s3_client: S3Client):
        self.s3_client = s3_client
    
    def upload_signed_image(
        self,
        file_data: BinaryIO,
        original_filename: str
    ) -> str:
        """Upload signed image to S3 and return URL"""
        
        # Generate unique filename
        object_name = self.s3_client.generate_unique_filename(original_filename)
        
        # Detect content type
        from utils.file_validator import FileValidator
        content_type = FileValidator.get_content_type(original_filename)
        
        # Upload to S3
        url = self.s3_client.upload_file(file_data, object_name, content_type)
        
        return url