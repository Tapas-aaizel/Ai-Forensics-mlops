import cv2
import numpy as np
import pywt
import torch
import os
import logging
from PIL import Image
from insightface.app import FaceAnalysis
from transformers import AutoProcessor, SiglipVisionModel
from core.config import settings

logger = logging.getLogger(__name__)

class PreprocessingService:
    def __init__(self):
        logger.info("Loading InsightFace face detector...")
        
        try:
            # Set InsightFace root to our custom path
            os.environ['INSIGHTFACE_ROOT'] = settings.INSIGHTFACE_MODEL_ROOT
            logger.info(f"  InsightFace root: {settings.INSIGHTFACE_MODEL_ROOT}")
            
            self.face_app = FaceAnalysis(
                name='buffalo_l',
                root=settings.INSIGHTFACE_MODEL_ROOT,
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            self.face_app.prepare(ctx_id=0, det_size=(640, 640))
            logger.info("✓ InsightFace loaded successfully")
        except Exception as e:
            logger.error(f"✗ Failed to load InsightFace: {str(e)}")
            raise
        
        logger.info("Loading SigLIP model...")
        try:
            self.siglip_model = SiglipVisionModel.from_pretrained(
                settings.SIGLIP_MODEL_NAME
            ).to(settings.DEVICE)
            self.siglip_processor = AutoProcessor.from_pretrained(
                settings.SIGLIP_MODEL_NAME,
                use_fast=True
            )
            self.siglip_model.eval()
            logger.info("✓ SigLIP loaded successfully")
        except Exception as e:
            logger.error(f"✗ Failed to load SigLIP: {str(e)}")
            raise
    
    def get_ela_map(self, img, quality=90):
        """Compute Error Level Analysis"""
        _, encoded = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        decoded = cv2.imdecode(encoded, 1)
        ela = cv2.absdiff(img, decoded)
        return (ela * 255.0 / (np.max(ela) + 1e-5)).astype(np.uint8)
    
    def _pad_image_for_detection(self, img, pad_factor=2):
        """Pad image to help detect close-up faces"""
        h, w = img.shape[:2]
        new_h, new_w = h * pad_factor, w * pad_factor
        
        # Create padded canvas with gray background (128 is neutral)
        padded = np.full((new_h, new_w, 3), 128, dtype=np.uint8)
        
        # Center the original image
        y_offset = (new_h - h) // 2
        x_offset = (new_w - w) // 2
        padded[y_offset:y_offset + h, x_offset:x_offset + w] = img
        
        return padded, x_offset, y_offset
    
    def _adjust_bbox_from_padded(self, bbox, x_offset, y_offset):
        """Convert bbox coordinates from padded image back to original"""
        x1, y1, x2, y2 = bbox
        return np.array([
            x1 - x_offset,
            y1 - y_offset,
            x2 - x_offset,
            y2 - y_offset
        ])
    
    def extract_faces(self, img):
        """Extract all faces with bounding boxes, with padding fallback for close-ups"""
        
        # First attempt: detect on original image
        faces = self.face_app.get(img)
        used_padding = False
        x_offset, y_offset = 0, 0
        
        # Fallback: if no faces detected, try with padding
        if not faces:
            logger.info("No faces detected on original image, trying with padding fallback...")
            padded_img, x_offset, y_offset = self._pad_image_for_detection(img, pad_factor=2)
            logger.info(f"  Original size: {img.shape[:2]}, Padded size: {padded_img.shape[:2]}")
            
            faces = self.face_app.get(padded_img)
            used_padding = True
            
            if faces:
                logger.info(f"  ✓ Padding fallback successful! Detected {len(faces)} face(s)")
            else:
                logger.warning("No faces detected even with padding fallback")
                return []
        
        logger.info(f"Detected {len(faces)} face(s)")
        face_data = []
        
        for face in faces:
            bbox = face.bbox.astype(int)
            
            # Adjust coordinates if padding was used
            if used_padding:
                bbox = self._adjust_bbox_from_padded(bbox, x_offset, y_offset)
                # Clip to original image bounds
                bbox[0] = max(0, bbox[0])
                bbox[1] = max(0, bbox[1])
                bbox[2] = min(img.shape[1], bbox[2])
                bbox[3] = min(img.shape[0], bbox[3])
            
            x1, y1, x2, y2 = bbox
            w, h = x2 - x1, y2 - y1
            
            # Skip invalid bboxes (can happen if face was mostly in padding area)
            if w <= 0 or h <= 0:
                logger.warning(f"  Skipping invalid bbox after adjustment: {bbox}")
                continue
            
            # Apply context expansion
            x1_exp = max(0, int(x1 - w * settings.CONTEXT_EXPANSION / 2))
            y1_exp = max(0, int(y1 - h * settings.CONTEXT_EXPANSION / 2))
            x2_exp = min(img.shape[1], int(x2 + w * settings.CONTEXT_EXPANSION / 2))
            y2_exp = min(img.shape[0], int(y2 + h * settings.CONTEXT_EXPANSION / 2))
            
            face_crop = img[y1_exp:y2_exp, x1_exp:x2_exp]
            face_crop_resized = cv2.resize(face_crop, (settings.IMG_SIZE, settings.IMG_SIZE))
            
            face_data.append({
                'crop': face_crop_resized,
                'original_bbox': bbox,
                'expanded_bbox': (x1_exp, y1_exp, x2_exp, y2_exp),
                'confidence': float(face.det_score)
            })
        
        return face_data
    
    def extract_siglip_features(self, face_crop):
        """Extract SigLIP embeddings"""
        with torch.no_grad():
            face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(face_rgb)
            inputs = self.siglip_processor(images=pil_img, return_tensors="pt").to(settings.DEVICE)
            outputs = self.siglip_model(**inputs)
            return outputs.pooler_output.cpu().numpy().squeeze()
    
    def preprocess_face(self, face_crop):
        """Full preprocessing pipeline for one face"""
        img_float = face_crop.astype(np.float32) / 255.0
        
        ela = self.get_ela_map(face_crop).astype(np.float32) / 255.0
        sig = self.extract_siglip_features(face_crop)
        
        gray = cv2.cvtColor(img_float, cv2.COLOR_BGR2GRAY)
        sobel = np.sqrt(cv2.Sobel(gray, cv2.CV_32F, 1, 0)**2 +
                       cv2.Sobel(gray, cv2.CV_32F, 0, 1)**2)
        zipper = np.abs(img_float[:,:,1] - (img_float[:,:,0] + img_float[:,:,2])/2)
        spatial_in = np.concatenate([img_float, sobel[..., None], zipper[..., None]], axis=-1)
        
        fft = np.log(np.abs(np.fft.fftshift(np.fft.fft2(gray))) + 1e-5).astype(np.float32)
        _, (lh, hl, hh) = pywt.dwt2(gray, 'haar')
        dwt = cv2.resize(np.stack([lh, hl, hh], axis=-1), (settings.IMG_SIZE, settings.IMG_SIZE))
        freq_in = np.concatenate([fft[..., None], dwt], axis=-1)
        
        noise_res = cv2.cvtColor(img_float - cv2.medianBlur(img_float, 3), cv2.COLOR_BGR2GRAY)
        noise_in = np.concatenate([ela, noise_res[..., None]], axis=-1)
        
        return {
            'spatial': torch.FloatTensor(spatial_in).permute(2, 0, 1).unsqueeze(0),
            'freq': torch.FloatTensor(freq_in).permute(2, 0, 1).unsqueeze(0),
            'noise': torch.FloatTensor(noise_in).permute(2, 0, 1).unsqueeze(0),
            'siglip': torch.FloatTensor(sig).unsqueeze(0)
        }

preprocessing_service = PreprocessingService()