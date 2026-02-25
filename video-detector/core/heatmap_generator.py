import torch
import numpy as np
import cv2
import logging
import tempfile
import os
from typing import Optional
import av

logger = logging.getLogger(__name__)

def _compute_attention_rollout(attentions: tuple):
    """
    Computes Attention Rollout for Vision Transformers.
    Aggregates attention matrices across layers to find the most influential patches.
    """
    # Use the device from the first attention layer
    device = attentions[0].device
    
    # Initialize identity matrix
    # Shape of attention[0]: (Batch, Heads, Patches+1, Patches+1)
    # usually Patches+1 because of CLS token
    num_tokens = attentions[0].shape[-1]
    result = torch.eye(num_tokens, device=device)
    
    with torch.no_grad():
        for attention in attentions:
            # Average over attention heads: (Batch, Heads, N, N) -> (Batch, N, N)
            attention_heads_fused = attention.mean(axis=1)
            
            # Add identity and re-normalize (Residual connection approximation)
            I = torch.eye(attention_heads_fused.shape[-1], device=device)
            a = (attention_heads_fused + I) / 2
            a = a / a.sum(dim=-1, keepdim=True)
            
            # Matrix multiplication to rollout to previous layers
            result = torch.matmul(a, result)
            
    # Return the attention of the CLS token (index 0) to all other tokens
    # Removing the CLS token itself from the visualization (1:)
    return result[0, 0, 1:]

def generate_heatmap_video_bytes(frames: list, model_wrapper, attentions: tuple) -> Optional[bytes]:
    if not frames or not attentions: 
        return None
    
    try:
        # Compute rollout
        attention_rollout = _compute_attention_rollout(attentions)
        
        num_frames = len(frames)
        total_patches = attention_rollout.numel()
        
        # In ViViT, tokens = time * height * width
        patches_per_frame = total_patches // num_frames
        
        # Calculate grid size (h * w) based on aspect ratio
        crop_size = model_wrapper.crop_size
        aspect_ratio = crop_size['height'] / crop_size['width']
        
        grid_h, grid_w = -1, -1
        min_ratio_diff = float('inf')
        
        # Factorize patches_per_frame to find best HxW fit
        for h in range(1, int(patches_per_frame**0.5) + 1):
            if patches_per_frame % h == 0:
                w = patches_per_frame // h
                # Check both (h,w) and (w,h)
                for h_cand, w_cand in [(h, w), (w, h)]:
                    ratio = h_cand / w_cand
                    if abs(ratio - aspect_ratio) < min_ratio_diff:
                        min_ratio_diff = abs(ratio - aspect_ratio)
                        grid_h, grid_w = h_cand, w_cand
        
        if grid_h == -1: 
            logger.error("Could not determine heatmap grid dimensions.")
            return None

        # Reshape flat attention scores to (Time, H, W)
        heatmap_per_frame = attention_rollout.reshape(num_frames, grid_h, grid_w)
        
        # --- Video Generation ---
        tmp_path = None
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp_path = tmp.name
        
        height, width, _ = np.array(frames[0]).shape
        
        with av.open(tmp_path, mode='w') as container:
            stream = container.add_stream('libx264', rate=10)
            stream.width = width
            stream.height = height
            stream.pix_fmt = 'yuv420p'

            for i, frame_np_rgb in enumerate(frames):
                if i >= len(heatmap_per_frame): break
                
                # Get mask for current frame
                mask = heatmap_per_frame[i].detach().cpu().numpy()
                
                # Resize mask to video resolution
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_CUBIC)
                
                # Normalize mask to 0-1
                mask_min, mask_max = mask.min(), mask.max()
                if mask_max > mask_min:
                    mask = (mask - mask_min) / (mask_max - mask_min)
                else:
                    mask = np.zeros_like(mask)
                
                # Apply JET colormap
                heatmap_bgr = cv2.applyColorMap((mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
                
                # Convert frame to BGR for OpenCV
                frame_bgr = cv2.cvtColor(frame_np_rgb, cv2.COLOR_RGB2BGR)
                
                # Blend (50/50)
                blended_frame_bgr = cv2.addWeighted(frame_bgr, 0.5, heatmap_bgr, 0.5, 0)
                blended_frame_rgb = cv2.cvtColor(blended_frame_bgr, cv2.COLOR_BGR2RGB)
                
                av_frame = av.VideoFrame.from_ndarray(blended_frame_rgb, format='rgb24')
                for packet in stream.encode(av_frame):
                    container.mux(packet)
            
            for packet in stream.encode():
                container.mux(packet)
        
        with open(tmp_path, "rb") as f: 
            return f.read()
            
    except Exception as e:
        logger.error(f"Failed during heatmap video generation: {e}", exc_info=True)
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path): 
            os.remove(tmp_path)