from pathlib import Path
import os

# Cache directories
CACHE_DIR = Path.cwd() / ".hf_cache"
CACHE_DIR.mkdir(exist_ok=True)

# Environment variables
os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE_DIR / "hub")
os.environ["TORCH_HOME"] = str(CACHE_DIR / "torch")

# File constraints
MAX_PDF_PAGES = 2
MAX_BATCH_FILES = 10
DEFAULT_DPI = 72

# Allowed file types
ALLOWED_IMAGE_TYPES = {
    "image/jpeg", "image/png", "image/webp", "image/bmp", "image/jpg"
}
ALLOWED_PDF_TYPE = "application/pdf"

# Model settings
MODEL_NAME = "Qwen/Qwen3-VL-4B-Instruct"
USE_FLASH_ATTENTION = False
MAX_NEW_TOKENS = 512