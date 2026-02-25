import boto3
import os
import uuid
from botocore.exceptions import NoCredentialsError

class S3Service:
    def __init__(self):
        self.bucket_name = os.getenv("S3_BUCKET_NAME")
        self.region = os.getenv("AWS_REGION")
        self.s3 = boto3.client(
            's3',
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=self.region
        )

    def upload_file(self, file_path: str, folder="voice-clones") -> str:
        """
        Uploads a file to S3 and returns the public URL.
        """
        file_name = os.path.basename(file_path)
        s3_key = f"{folder}/{uuid.uuid4()}_{file_name}"

        try:
            self.s3.upload_file(
                file_path, 
                self.bucket_name, 
                s3_key, 
                ExtraArgs={'ContentType': 'audio/wav'}
            )
            
            # Construct URL (Assuming standard bucket config)
            url = f"https://{self.bucket_name}.s3.{self.region}.amazonaws.com/{s3_key}"
            return url
        except NoCredentialsError:
            raise Exception("AWS Credentials not found.")
        except Exception as e:
            raise Exception(f"S3 Upload failed: {str(e)}")