import cv2
import numpy as np
import torch
import torch.nn.functional as F
import logging
from services.model_loader import model_loader
from services.preprocessing import preprocessing_service
from infrastructure.image_utils import image_utils
from infrastructure.s3_client import s3_client
from domain.constants import TRIAGE_LABELS, ATTRIBUTION_LABELS, LABEL_PRIORITY
from core.config import settings

logger = logging.getLogger(__name__)

SEGMENTATION_THRESHOLD = 0.5
SEGMENTATION_THRESHOLD_LOW = 0.15
MIN_MANIPULATION_AREA = 0.1


class InferenceService:
    def __init__(self):
        self.model = model_loader.load_model()
        self.thresholds = model_loader.get_thresholds()
        self.preprocessing = preprocessing_service

    def predict_single_face(self, face_data):
        inputs = self.preprocessing.preprocess_face(face_data['crop'])

        with torch.no_grad():
            t_logits, a_cosine, s_mask = self.model(
                inputs['spatial'].to(settings.DEVICE),
                inputs['freq'].to(settings.DEVICE),
                inputs['noise'].to(settings.DEVICE),
                inputs['siglip'].to(settings.DEVICE)
            )

            # Triage prediction
            t_probs = F.softmax(t_logits, dim=1).squeeze().cpu().numpy()
            t_pred = int(t_probs.argmax())
            t_label = TRIAGE_LABELS[t_pred]
            t_conf = float(t_probs[t_pred])

            # Attribution prediction with open-set rejection
            a_conf, a_pred_idx = torch.max(a_cosine, dim=1)
            a_pred_idx = a_pred_idx.item()
            a_conf = a_conf.item()

            # Distance-based unknown detection
            distance = 1 - a_conf
            threshold = self.thresholds[a_pred_idx].item()
            is_known = distance < threshold
            attr_label = ATTRIBUTION_LABELS[a_pred_idx] if is_known else "Unknown"

            # Segmentation mask
            s_mask_sigmoid = torch.sigmoid(s_mask).squeeze().cpu().numpy()

            # Adaptive thresholding for manipulation detection
            s_binary = (s_mask_sigmoid > SEGMENTATION_THRESHOLD).astype(np.uint8)
            manipulation_area = float(s_binary.sum() / s_binary.size)

            # If manipulation area too small and predicted as manipulation, try lower threshold
            if t_pred == 2 and manipulation_area < MIN_MANIPULATION_AREA:
                s_binary = (s_mask_sigmoid > SEGMENTATION_THRESHOLD_LOW).astype(np.uint8)
                manipulation_area = float(s_binary.sum() / s_binary.size)

        return {
            'label': t_label,
            'confidence': t_conf,
            'attribution': attr_label,
            'attribution_confidence': a_conf,
            'is_known_generator': is_known,
            'heatmap': s_mask_sigmoid,
            'binary_mask': s_binary,
            'manipulation_area': manipulation_area,
            'expanded_bbox': face_data['expanded_bbox'],
            'original_bbox': face_data['original_bbox']
        }

    def aggregate(self, predictions):
        # Determine winning label by priority
        final_label = 'Real'
        max_pri = 0
        for p in predictions:
            pri = LABEL_PRIORITY.get(p['label'], 0)
            if pri > max_pri:
                max_pri = pri
                final_label = p['label']

        # Calculate confidence for the winner
        winner_confs = [p['confidence'] for p in predictions if p['label'] == final_label]
        avg_conf = np.mean(winner_confs) if winner_confs else 0.0

        return final_label, float(avg_conf)

    def detect(self, image_bytes):
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid image")

        # Ensure memory is contiguous before InsightFace
        img = np.ascontiguousarray(img)

        # 1. Detect faces
        faces = self.preprocessing.extract_faces(img)
        if not faces:
            raise ValueError("No faces detected")

        # 2. Inference on each face
        preds = [self.predict_single_face(f) for f in faces]

        # 3. Aggregate results
        label, score = self.aggregate(preds)

        # 4. Build response
        heatmap_url = None
        source = None

        if label == 'Face-Manipulation':
            # Collect all manipulated faces for visualization
            manipulated_faces = [p for p in preds if p['label'] == 'Face-Manipulation']

            faces_data = []
            for p in manipulated_faces:
                x1, y1, x2, y2 = p['expanded_bbox']
                faces_data.append({
                    'bbox': (x1, y1, x2, y2),
                    'heatmap': p['heatmap'],
                    'binary_mask': p['binary_mask']
                })

            # Create two-panel visualization
            if len(faces_data) == 1:
                combined_viz = image_utils.create_two_panel_visualization(
                    img,
                    faces_data[0]['bbox'],
                    faces_data[0]['heatmap'],
                    faces_data[0]['binary_mask']
                )
            else:
                combined_viz = image_utils.create_multi_face_visualization(img, faces_data)

            # Upload to S3
            if s3_client.is_enabled:
                heatmap_url = s3_client.upload_image(combined_viz, prefix="manipulation_viz")

        elif label == 'AI-Generated':
            # Get attribution from highest confidence AI-Generated face
            ai_faces = [p for p in preds if p['label'] == 'AI-Generated']
            if ai_faces:
                best_ai = max(ai_faces, key=lambda x: x['confidence'])
                source = best_ai['attribution']

        # 5. Build clean response
        resp = {
            "file_type_modality": "image",
            "model_name": "ForensixNet-v2",
            "label": label,
            "score": round(score, 4)
        }
        if source:
            resp["source"] = source
        if heatmap_url:
            resp["heatmap_url"] = heatmap_url

        return resp


inference_service = InferenceService()