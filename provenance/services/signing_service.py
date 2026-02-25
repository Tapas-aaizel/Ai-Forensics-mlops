from infrastructure.c2pa_client import C2PAClient
from infrastructure.exif_extractor import ExifExtractor
from domain.models import SigningRequest
from typing import Dict, Any, Optional, Tuple
from datetime import datetime


class SigningService:
    def __init__(self, c2pa_client: C2PAClient, exif_extractor: ExifExtractor):
        self.c2pa_client = c2pa_client
        self.exif_extractor = exif_extractor
    
    def create_manifest(
        self,
        image_path: str,
        request: SigningRequest,
        existing_manifest: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, Any], bool]:
        """Create C2PA manifest JSON and return whether there's an existing manifest"""
        
        has_existing = existing_manifest is not None
        
        # Base manifest structure (WITHOUT ingredients in JSON)
        manifest = {
            "claim_generator": "C2PAService/1.0",
            "assertions": []
        }
        
        # Add creator assertion
        creator_assertion = {
            "label": "stds.schema-org.CreativeWork",
            "data": {
                "@context": "https://schema.org",
                "@type": "CreativeWork",
                "author": [
                    {
                        "@type": "Person",
                        "name": request.creator_name
                    }
                ]
            }
        }
        
        if request.title:
            creator_assertion["data"]["name"] = request.title
        
        manifest["assertions"].append(creator_assertion)
        
        # Add copyright assertion if provided
        if request.copyright_year or request.copyright_notice:
            copyright_data = {}
            if request.copyright_year:
                copyright_data["copyright_year"] = request.copyright_year
            if request.copyright_notice:
                copyright_data["copyright_notice"] = request.copyright_notice
            
            manifest["assertions"].append({
                "label": "stds.iptc.copyright",
                "data": copyright_data
            })
        
        # Add EXIF data if requested
        if request.include_exif:
            try:
                exif_data = self.exif_extractor.extract_exif(image_path)
                if exif_data:
                    manifest["assertions"].append({
                        "label": "stds.exif",
                        "data": exif_data
                    })
            except Exception:
                pass
        
        # Add action assertion
        action_assertion = {
            "label": "c2pa.actions",
            "data": {
                "actions": [
                    {
                        "action": request.action_type.value,
                        "when": datetime.utcnow().isoformat() + "Z"
                    }
                ]
            }
        }
        
        if request.action_description:
            action_assertion["data"]["actions"][0]["description"] = request.action_description
        
        manifest["assertions"].append(action_assertion)
        
        # Return manifest and flag indicating if there's an existing manifest
        # The ingredient will be added via builder.add_ingredient(), not in the manifest JSON
        return manifest, has_existing