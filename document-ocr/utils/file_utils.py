import os
from PIL import Image


def is_valid_image(file_path: str) -> bool:
    """Validate if file is a valid image."""
    try:
        with Image.open(file_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def cleanup_files(paths: list[str]) -> None:
    """Clean up temporary files."""
    for path in paths:
        try:
            if os.path.exists(path):
                os.unlink(path)
        except Exception:
            pass