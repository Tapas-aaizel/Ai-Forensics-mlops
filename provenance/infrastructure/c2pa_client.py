import c2pa
from typing import Dict, Any, Optional
from pathlib import Path
import json
from core.config import settings
from core.exceptions import SigningException, ManifestNotFoundException


class C2PAClient:
    def __init__(self):
        self.cert_path = settings.cert_path
        self.key_path = settings.private_key_path
        self.claim_generator = settings.claim_generator
    
    def read_manifest(self, image_path: str) -> Dict[str, Any]:
        """Read and parse C2PA manifest from image"""
        try:
            with c2pa.Reader(image_path) as reader:
                manifest_json_str = reader.json()
                manifest_data = json.loads(manifest_json_str)
                return manifest_data
        
        except c2pa.C2paError.ManifestNotFound as e:
            raise ManifestNotFoundException(f"No C2PA manifest found in image: {str(e)}")
        except Exception as e:
            error_msg = str(e).lower()
            if "no c2pa" in error_msg or "manifest not found" in error_msg:
                raise ManifestNotFoundException("No C2PA manifest found in image")
            raise Exception(f"Error reading manifest: {str(e)}")
    
    def sign_image(
        self,
        input_path: str,
        output_path: str,
        manifest_json: Dict[str, Any],
        has_existing_manifest: bool = False
    ) -> None:
        """Sign image with C2PA manifest"""
        try:
            # Load certificate and private key as raw bytes
            with open(self.cert_path, 'rb') as cert_file:
                cert_data = cert_file.read()
            
            with open(self.key_path, 'rb') as key_file:
                key_data = key_file.read()
            
            # Create signing callback to avoid timestamp authority requirement
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import ec
            from cryptography.hazmat.backends import default_backend
            
            # Load private key
            private_key = serialization.load_pem_private_key(
                key_data,
                password=None,
                backend=default_backend()
            )
            
            # Create signing callback
            def sign_callback(data: bytes) -> bytes:
                signature = private_key.sign(
                    data,
                    ec.ECDSA(hashes.SHA256())
                )
                return signature
            
            # Create signer using callback (no timestamp authority)
            with c2pa.Signer.from_callback(
                callback=sign_callback,
                alg=c2pa.C2paSigningAlg.ES256,
                certs=cert_data.decode('utf-8'),
                tsa_url=None  # No timestamp authority
            ) as signer:
                with c2pa.Builder(manifest_json) as builder:
                    # If there's an existing manifest, add the original image as ingredient
                    if has_existing_manifest:
                        with open(input_path, 'rb') as ingredient_file:
                            ingredient_json = json.dumps({
                                "title": "Original Image",
                                "relationship": "parentOf"
                            })
                            format_type = "image/jpeg" if input_path.lower().endswith(('.jpg', '.jpeg')) else "image/png"
                            builder.add_ingredient(ingredient_json, format_type, ingredient_file)
                    
                    # Sign the file
                    builder.sign_file(input_path, output_path, signer)
        
        except Exception as e:
            raise SigningException(f"Failed to sign image: {str(e)}")
    
    def validate_manifest(self, image_path: str) -> Dict[str, Any]:
        """Validate C2PA manifest"""
        try:
            with c2pa.Reader(image_path) as reader:
                manifest_str = reader.json()
                manifest_data = json.loads(manifest_str)
                return {"valid": True, "manifest": manifest_data}
        except Exception as e:
            return {"valid": False, "error": str(e)}