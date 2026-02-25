import boto3
from botocore.exceptions import ClientError
from typing import BinaryIO
from core.config import settings
from core.exceptions import StorageException


class S3Client:
    def __init__(self):
        self.s3_client = boto3.client(
            's3',
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
            region_name=settings.aws_region
        )
        self.bucket_name = settings.s3_bucket_name
    
    def upload_file(
        self,
        file_data: BinaryIO,
        object_name: str,
        content_type: str
    ) -> str:
        """Upload file to S3 and return URL"""
        try:
            self.s3_client.upload_fileobj(
                file_data,
                self.bucket_name,
                object_name,
                ExtraArgs={
                    'ContentType': content_type,
                }
            )
            
            url = f"https://{self.bucket_name}.s3.{settings.aws_region}.amazonaws.com/{object_name}"
            return url
        
        except ClientError as e:
            raise StorageException(f"Failed to upload to S3: {str(e)}")
    
    def generate_unique_filename(self, original_filename: str) -> str:
        """Generate unique filename with timestamp"""
        from datetime import datetime
        import uuid
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = str(uuid.uuid4())[:8]
        extension = original_filename.rsplit('.', 1)[1] if '.' in original_filename else 'jpg'
        
        return f"signed/{timestamp}_{unique_id}.{extension}"