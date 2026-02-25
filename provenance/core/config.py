from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    # AWS Configuration
    aws_access_key_id: str
    aws_secret_access_key: str
    aws_region: str = "ap-south-1"
    s3_bucket_name: str
    
    # C2PA Configuration
    cert_path: str
    private_key_path: str
    claim_generator: str = "AIForensix/1.0"
    
    # Application Configuration
    max_file_size: int = 10485760  # 10MB
    allowed_extensions: List[str] = ["jpg", "jpeg", "png"]
    
    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()