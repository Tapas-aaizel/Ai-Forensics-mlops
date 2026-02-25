import logging
import json
import os
import tempfile
import uuid
import torch
from typing import Optional
import boto3
from botocore.exceptions import BotoCoreError, ClientError

# Use SonixNet
from models.sonixnet import sonixnet_model
from preprocessing.audio_preprocessor import audio_preprocessor
from core.explainer import DualStreamExplainer, generate_sonixnet_heatmap_bytes

logger = logging.getLogger(__name__)

# --- S3 CONFIGURATION ---
_AWS_REGION = os.getenv("AWS_REGION")
_S3_BUCKET = os.getenv("S3_BUCKET_NAME")
_s3 = None

if _S3_BUCKET and _AWS_REGION:
    try:
        _s3 = boto3.client("s3", region_name=_AWS_REGION)
        logger.info(f"S3 client initialized for bucket '{_S3_BUCKET}' in region '{_AWS_REGION}'.")
    except Exception as e:
        logger.error(f"Failed to initialize S3 client: {e}")
else:
    logger.warning("S3 env vars not set. Heatmap uploading will be disabled.")

def _public_s3_url(bucket: str, region: str, key: str) -> str:
    if region and region != "us-east-1":
        return f"https://{bucket}.s3.{region}.amazonaws.com/{key}"
    return f"https://{bucket}.s3.amazonaws.com/{key}"

def _upload_png_public(png_bytes: bytes, key_prefix: str = "sonixnet-viz/") -> Optional[str]:
    if not _s3:
        return None
    key = f"{key_prefix}{uuid.uuid4().hex}.png"
    try:
        _s3.put_object(
            Bucket=_S3_BUCKET, Key=key, Body=png_bytes,
            ContentType="image/png", CacheControl="public, max-age=604800"
        )
        return _public_s3_url(_S3_BUCKET, _AWS_REGION, key)
    except (BotoCoreError, ClientError) as e:
        logger.error(f"S3 upload failed: {e}", exc_info=True)
        return None

# --- MAPPINGS ---
LABELS_MAP = { 
    0: 'real', 
    1: 'voice_clone', 
    2: 'voice_conversion', 
    3: 'post_processing', 
    4: 'tts',
    5: 'replay' 
}

class AudioPredictor:
    def predict(self, audio_bytes: bytes, filename: str):
        tmp_path = None
        try:
            # 1. Preprocessing
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(filename)[1]) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name
            
            # Get Waveform and W2V inputs from preprocessor
            waveform, w2v_input = audio_preprocessor.process(tmp_path)
            
            # Generate Artifacts using the model's generator
            # We need to move tensors to the correct device
            device = sonixnet_model.device
            waveform = waveform.to(device)
            w2v_input = w2v_input.to(device)
            
            # Artifact generation happens inside predictor flow using model utility
            artifacts = sonixnet_model.artifact_gen.get_artifacts(waveform).unsqueeze(0).to(device)
            
            # 2. Prediction
            explainer = DualStreamExplainer(sonixnet_model.model)
            
            with torch.no_grad():
                logits = sonixnet_model.model(artifacts, w2v_input)
                probs = torch.softmax(logits, dim=1)
                conf, pred_idx = probs.max(1)
            
            pred_idx_val = pred_idx.item()
            predicted_raw_label = LABELS_MAP.get(pred_idx_val, "unknown")
            confidence = round(conf.item(), 4)

            # 3. Formulate Response Logic
            result_data = {
                "file_type_modality": "audio",
                "model_name": "SonixNet",
                "score": confidence
            }

            if predicted_raw_label == 'real':
                # IF REAL: Label is real, no source, no heatmap
                result_data["label"] = "real"
                # Cleanup explainer hooks
                explainer.cleanup()
                
            else:
                # IF FAKE: Label is fake, source is specific class, generate heatmap
                result_data["label"] = "fake"
                result_data["source"] = predicted_raw_label
                
                # Generate Heatmap
                try:
                    logger.info(f"Fake detected ({predicted_raw_label}). Generating SonixNet heatmap...")
                    phys_map, bio_map = explainer.generate_maps(artifacts, w2v_input, pred_idx_val)
                    heatmap_buf = generate_sonixnet_heatmap_bytes(waveform, phys_map, bio_map)
                    
                    url = _upload_png_public(heatmap_buf.getvalue())
                    if url:
                        result_data["heatmap_url"] = url
                except Exception as ex:
                    logger.error(f"XAI Generation Failed: {ex}", exc_info=True)
                finally:
                    explainer.cleanup()

            logger.info(f"Prediction result: {json.dumps(result_data)}")
            return result_data

        except Exception as e:
            logger.error(f"Error during SonixNet prediction: {e}", exc_info=True)
            raise
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

predictor = AudioPredictor()