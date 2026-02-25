from infrastructure.c2pa_client import C2PAClient
from core.exceptions import ManifestNotFoundException
from typing import Dict, Any


class ManifestService:
    def __init__(self, c2pa_client: C2PAClient):
        self.c2pa_client = c2pa_client
    
    def read_manifest(self, image_path: str) -> Dict[str, Any]:
        """Read and parse manifest from image - returns raw manifest data"""
        try:
            # Returns complete manifest data directly
            manifest_data = self.c2pa_client.read_manifest(image_path)
            return manifest_data
        
        except ManifestNotFoundException:
            raise
        except Exception as e:
            raise Exception(f"Error reading manifest: {str(e)}")