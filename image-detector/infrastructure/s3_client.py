import boto3
import cv2
import uuid
from datetime import datetime
from botocore.exceptions import ClientError
from core.config import settings
import logging

logger = logging.getLogger(__name__)

class S3Client:
    _instance = None
    _client = None
    _enabled = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._client is None:
            # Check if S3 is configured
            if all([settings.AWS_ACCESS_KEY_ID, settings.AWS_SECRET_ACCESS_KEY, settings.S3_BUCKET_NAME]):
                try:
                    self._client = boto3.client(
                        's3',
                        aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
                        aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
                        region_name=settings.AWS_REGION
                    )
                    self.bucket = settings.S3_BUCKET_NAME
                    self._enabled = True
                    logger.info("✓ S3 client initialized")
                except Exception as e:
                    logger.warning(f"⚠ S3 initialization failed: {str(e)}")
                    self._enabled = False
            else:
                logger.warning("⚠ S3 credentials not configured - heatmap upload will be disabled")
                self._enabled = False
    
    @property
    def is_enabled(self):
        return self._enabled
    
    def upload_image(self, image_array, prefix="heatmap"):
        """Upload numpy array as PNG to S3"""
        if not self._enabled:
            logger.error("S3 upload attempted but S3 is not configured")
            return None  # Return None instead of raising exception
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = str(uuid.uuid4())[:8]
        filename = f"{prefix}_{timestamp}_{unique_id}.png"
        
        _, buffer = cv2.imencode('.png', image_array)
        image_bytes = buffer.tobytes()
        
        try:
            self._client.put_object(
                Bucket=self.bucket,
                Key=filename,
                Body=image_bytes,
                ContentType='image/png'
            )
            
            url = f"https://{self.bucket}.s3.{settings.AWS_REGION}.amazonaws.com/{filename}"
            logger.info(f"✓ Uploaded to S3: {url}")
            return url
        except ClientError as e:
            logger.error(f"S3 upload failed: {str(e)}")
            return None

# Create singleton instance (no longer raises exception)
s3_client = S3Client()