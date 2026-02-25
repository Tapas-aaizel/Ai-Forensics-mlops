import cv2
import numpy as np


class ImageUtils:
    @staticmethod
    def create_two_panel_visualization(original_img, bbox, heatmap, binary_mask):
        """
        Create heatmap visualization on full image.
        """
        x1, y1, x2, y2 = bbox
        face_h, face_w = y2 - y1, x2 - x1

        # Resize heatmap to face size
        heatmap_resized = cv2.resize(heatmap, (face_w, face_h))

        # Heatmap overlay on full image
        result = original_img.copy()
        face_region = result[y1:y2, x1:x2]

        # Apply JET colormap to heatmap
        heatmap_norm = (heatmap_resized * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

        # Blend heatmap with face region
        alpha_heatmap = 0.5
        blended_heatmap = cv2.addWeighted(
            face_region, 1 - alpha_heatmap,
            heatmap_colored, alpha_heatmap, 0
        )
        result[y1:y2, x1:x2] = blended_heatmap

        # Draw bounding box
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)

        return result

    @staticmethod
    def create_multi_face_visualization(original_img, faces_data):
        """
        Create heatmap visualization for multiple manipulated faces.
        """
        result = original_img.copy()

        for face_data in faces_data:
            bbox = face_data['bbox']
            heatmap = face_data['heatmap']

            x1, y1, x2, y2 = bbox
            face_h, face_w = y2 - y1, x2 - x1

            # Resize heatmap to face size
            heatmap_resized = cv2.resize(heatmap, (face_w, face_h))

            # Heatmap overlay
            face_region = result[y1:y2, x1:x2]
            heatmap_norm = (heatmap_resized * 255).astype(np.uint8)
            heatmap_colored = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
            blended = cv2.addWeighted(face_region, 0.5, heatmap_colored, 0.5, 0)
            result[y1:y2, x1:x2] = blended
            cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)

        return result


image_utils = ImageUtils()