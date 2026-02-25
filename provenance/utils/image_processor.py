from PIL import Image
from typing import Tuple


class ImageProcessor:
    @staticmethod
    def get_image_dimensions(image_path: str) -> Tuple[int, int]:
        """Get image width and height"""
        with Image.open(image_path) as img:
            return img.size
    
    @staticmethod
    def get_image_format(image_path: str) -> str:
        """Get image format (JPEG, PNG, etc.)"""
        with Image.open(image_path) as img:
            return img.format
    
    @staticmethod
    def validate_image_integrity(image_path: str) -> bool:
        """Check if image file is valid and not corrupted"""
        try:
            with Image.open(image_path) as img:
                img.verify()
            return True
        except Exception:
            return False