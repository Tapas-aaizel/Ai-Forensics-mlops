import logging
import json
import os
import uuid
import boto3
from typing import Optional

from models.fusion import fusion_model
from preprocessing.video_sampler import video_sampler
from core.heatmap_generator import generate_heatmap_video_bytes

logger = logging.getLogger(__name__)

# --- S3 CONFIGURATION ---
_AWS_REGION = os.getenv("AWS_REGION")
_S3_BUCKET = os.getenv("S3_BUCKET_NAME")
_s3 = None

if _S3_BUCKET and _AWS_REGION:
    _s3 = boto3.client("s3", region_name=_AWS_REGION)
else:
    logger.warning("S3 env vars not set. Heatmap video uploading will be disabled.")

def _upload_mp4_public(video_bytes: bytes, key_prefix: str = "video-heatmaps/") -> Optional[str]:
    if not _s3: return None
    key = f"{key_prefix}{uuid.uuid4().hex}.mp4"
    try:
        _s3.put_object(
            Bucket=_S3_BUCKET, Key=key, Body=video_bytes,
            ContentType="video/mp4", CacheControl="public, max-age=604800"
        )
        if _AWS_REGION and _AWS_REGION != "us-east-1":
            return f"https://{_S3_BUCKET}.s3.{_AWS_REGION}.amazonaws.com/{key}"
        return f"https://{_S3_BUCKET}.s3.amazonaws.com/{key}"
    except Exception as e:
        logger.error(f"S3 upload failed: {e}")
        return None

class VideoPredictor:
    def predict(self, video_bytes: bytes, filename: str):
        try:
            # 1. Sample Frames
            frames = video_sampler.sample_frames(video_bytes, filename, num_frames=32)
            
            if not frames:
                return {
                    "file_type_modality": "video", 
                    "model_name": "Fusion-R3D-ViViT", 
                    "label": "real", 
                    "score": 0.0
                }

            # 2. Preprocess
            input_tensor = fusion_model.preprocess(frames)

            # 3. Predict
            # result contains 'label', 'score', and optional 'source'
            result, attentions = fusion_model.predict(input_tensor)

            # 4. Construct DB Record
            db_record = {
                "file_type_modality": "video",
                "model_name": "Fusion-R3D-ViViT",
                "label": result["label"],
                "score": result["score"]
            }

            # 5. Handle "Fake" Case for Source and Heatmap
            if result["label"] == "fake":
                # Add source to response
                db_record["source"] = result.get("source")
                
                # Generate heatmap video
                if attentions:
                    logger.info(f"Deepfake ({result.get('source')}) detected. Generating heatmap...")
                    heatmap_bytes = generate_heatmap_video_bytes(
                        frames, fusion_model, attentions
                    )
                    
                    if heatmap_bytes:
                        url = _upload_mp4_public(heatmap_bytes)
                        if url:
                            db_record["heatmap_url"] = url
                            logger.info(f"Heatmap uploaded: {url}")

            logger.info(f"Final Result: {json.dumps(db_record)}")
            return db_record

        except Exception as e:
            logger.error(f"Error during video prediction: {e}", exc_info=True)
            raise

predictor = VideoPredictor()