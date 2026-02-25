import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    # AWS Configuration
    AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
    AWS_REGION = os.getenv("AWS_REGION")
    S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME")
    
    # Model Configuration
    MODEL_CHECKPOINT_PATH = "/app/model_checkpoints/forensixnet/best_model_calibrated.pth"
    INSIGHTFACE_MODEL_ROOT = "/app/model_checkpoints/insightface"  # Root directory
    SIGLIP_MODEL_NAME = "google/siglip-so400m-patch14-224"
    
    # Inference Configuration
    DEVICE = "cuda"
    IMG_SIZE = 224
    CONTEXT_EXPANSION = 0.40
    SEGMENTATION_THRESHOLD = 0.5
    
    # Service Configuration
    PORT = 4001
    HOST = "0.0.0.0"

settings = Settings()