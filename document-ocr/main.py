import torch
from fastapi import FastAPI
from contextlib import asynccontextmanager
import uvicorn

from config.settings import MODEL_NAME, USE_FLASH_ATTENTION
from models.extractor import Qwen3VLTextExtractor
from api.routes import router, init_routes

extractor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global extractor
    print("🚀 Starting Document Extractor API")
    extractor = Qwen3VLTextExtractor(MODEL_NAME, USE_FLASH_ATTENTION)
    init_routes(extractor)
    print("✓ API Ready!")
    yield
    if extractor:
        extractor.clear_memory()
    print("👋 Shutting down...")


app = FastAPI(
    title="Document Field Extractor API",
    lifespan=lifespan
)

app.include_router(router)


@app.get("/health")
async def health_check():
    return {
        "model_loaded": extractor is not None,
        "gpu_available": torch.cuda.is_available()
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=7000,
        reload=False
    )