import torch
import torch.nn as nn
from transformers import AutoModel
from torchvision.models.video import r3d_18
from torchvision import transforms
from safetensors.torch import load_file
import logging
import os
import json

logger = logging.getLogger(__name__)

# Constants matching your training script
IMG_SIZE = 224
NUM_FRAMES = 32
CLASS_NAMES = ['real', 'ai_generated', 'face_swap', 'face_reenactment']

class DeepfakeDetectionModel(nn.Module):
    def __init__(self, num_classes=4, dropout=0.5):
        super().__init__()
        
        # 1. Temporal Stream: R3D-18
        # FORCE usage of R3D_18 to match your checkpoint
        self.temporal_stream = r3d_18(weights=None)
        self.temporal_stream.fc = nn.Identity()
        
        # 2. Spatial Stream: ViViT
        # 'eager' implementation is required to extract attentions for heatmaps
        self.vivit = AutoModel.from_pretrained(
            "google/vivit-b-16x2", 
            attn_implementation="eager"
        )

        # Dimensions fixed to match your training logic
        x3d_dim = 512 
        vivit_dim = 768
        fusion_dim = x3d_dim + vivit_dim # Result: 1280
        
        self.fusion = nn.Sequential(
            nn.BatchNorm1d(fusion_dim), nn.Linear(fusion_dim, 1024), nn.GELU(), nn.Dropout(dropout),
            nn.BatchNorm1d(1024), nn.Linear(1024, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x, output_attentions=False):
        # x shape: (Batch, T, C, H, W)
        
        # R3D Input: (Batch, C, T, H, W)
        x3d_in = x.permute(0, 2, 1, 3, 4)
        x3d_feat = self.temporal_stream(x3d_in)
        
        # ViViT Input: (Batch, T, C, H, W)
        vivit_outputs = self.vivit(pixel_values=x, output_attentions=output_attentions)
        vivit_feat = vivit_outputs.last_hidden_state[:, 0, :]
        
        # Fusion
        logits = self.fusion(torch.cat([x3d_feat, vivit_feat], dim=1))
        
        if output_attentions:
            return logits, vivit_outputs.attentions
        return logits

class FusionModelWrapper:
    def __init__(self, model_dir="model_checkpoints/fusion"):
        logger.info(f"Initializing Fusion Model (R3D+ViViT) from {model_dir}...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        weights_path = os.path.join(model_dir, "model.safetensors")
        config_path = os.path.join(model_dir, "config.json")
        
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Model weights not found at: {weights_path}")

        # Load dropout from config or default
        dropout = 0.5
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    cfg = json.load(f)
                    dropout = cfg.get("dropout", 0.5)
            except Exception:
                pass

        self.model = DeepfakeDetectionModel(num_classes=len(CLASS_NAMES), dropout=dropout)
        
        # Load Safetensors
        try:
            state_dict = load_file(weights_path)
            self.model.load_state_dict(state_dict)
        except Exception as e:
            logger.error(f"Failed to load safetensors: {e}")
            raise e

        self.model.to(self.device)
        self.model.eval()
        
        # Transforms matching your inference script
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.crop_size = {'height': IMG_SIZE, 'width': IMG_SIZE}
        logger.info(f"Fusion Model Ready on {self.device}")

    def preprocess(self, frames_list: list) -> torch.Tensor:
        transformed = [self.transform(f) for f in frames_list]
        return torch.stack(transformed).unsqueeze(0).to(self.device)

    def predict(self, input_tensor: torch.Tensor):
        with torch.no_grad():
            # Get logits and attentions
            logits, attentions = self.model(input_tensor, output_attentions=True)
            
            # Apply Softmax
            probs = torch.nn.functional.softmax(logits, dim=1).squeeze(0)
            
            # --- Logic Implementation ---
            # 0: real
            # 1: ai_generated, 2: face_swap, 3: face_reenactment
            
            real_prob = probs[0].item()
            fake_probs_sum = probs[1:].sum().item()
            
            # Determine Label
            # If the combined weight of fake classes > real class, it's fake.
            if fake_probs_sum > real_prob:
                final_label = "fake"
                final_score = fake_probs_sum
                
                # Determine Source (which of the 3 fake classes was highest?)
                # We slice [1:] corresponding to ['ai_generated', 'face_swap', 'face_reenactment']
                fake_sub_probs = probs[1:] 
                max_val, max_idx = torch.max(fake_sub_probs, dim=0)
                
                # Map index back to string. Add 1 because we sliced off 0.
                source_name = CLASS_NAMES[max_idx.item() + 1]
                
                return {
                    "label": "fake",
                    "score": final_score,
                    "source": source_name
                }, attentions
            else:
                final_label = "real"
                final_score = real_prob
                
                return {
                    "label": "real",
                    "score": final_score
                }, attentions

# Singleton Instance
fusion_model = FusionModelWrapper()