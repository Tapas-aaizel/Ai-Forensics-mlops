from fastapi import FastAPI
from api.routes import detection
from core.config import settings
import logging
import sys

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ForensixNet-V2.1 Image Detector",
    description="AI-Generated Content Detection & Face Manipulation Localization",
    version="2.1.0"
)

@app.on_event("startup")
async def startup_event():
    logger.info("="*60)
    logger.info("FORENSIXNET-V2.1 IMAGE DETECTOR - STARTUP")
    logger.info("="*60)
    logger.info(f"Device: {settings.DEVICE}")
    logger.info(f"Model path: {settings.MODEL_CHECKPOINT_PATH}")
    logger.info(f"InsightFace root: {settings.INSIGHTFACE_MODEL_ROOT}")
    logger.info(f"Port: {settings.PORT}")
    logger.info("Initializing models...")
    
    try:
        # This triggers model loading via singleton
        from services.inference import inference_service
        logger.info("✓ All models loaded successfully")
        logger.info("="*60)
        logger.info(f"API READY - Listening on {settings.HOST}:{settings.PORT}")
        logger.info("="*60)
    except Exception as e:
        logger.error("="*60)
        logger.error("STARTUP FAILED")
        logger.error(f"Error: {str(e)}")
        logger.error("="*60)
        import traceback
        logger.error(traceback.format_exc())
        raise

# Include routes
app.include_router(detection.router, tags=["Detection"])

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model": "ForensixNet-v2.1",
        "device": settings.DEVICE
    }

@app.get("/")
async def root():
    return {
        "service": "ForensixNet-V2.1 Image Detector",
        "version": "2.1.0",
        "endpoints": {
            "POST /detect": "Detect deepfakes in images",
            "GET /health": "Health check"
        }
    }