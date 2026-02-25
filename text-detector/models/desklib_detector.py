import torch
import logging
import os
from transformers import AutoTokenizer, AutoModel
 
from models.desklib_model import DesklibAIDetectionModel
logger = logging.getLogger(__name__)
 
# --- CONFIG ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_LOAD_PATH = os.path.join(BASE_DIR, "..", "model_checkpoints", "desklib_model")
 
 
class DeskLibDetector:
    def __init__(self):
        logger.info("Initializing DeskLib Text Detection Model...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
 
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_LOAD_PATH , local_files_only=True)
            self.model = DesklibAIDetectionModel.from_pretrained(MODEL_LOAD_PATH ,  local_files_only=True  )
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"DeskLib Model Ready on: {self.device}")
        except Exception as e:
            logger.error("Failed to load DeskLib model", exc_info=True)
            raise
 
    def predict(self, text_input: str):
 
        try:
            inputs = self.tokenizer(
                text_input,
                truncation=True,
                padding="max_length",
                max_length=768,
                return_tensors="pt"
            )
           
            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)
 
            with torch.no_grad():
                logits = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
           
 
            probability = torch.sigmoid(logits).item()
 
            if probability >= 0.5:
                return {
                    "label": "fake",
                    "source": "AI",
                    "score": probability
                }
            else:
                return {
                    "label": "real",
                    "score": 1 - probability
                }
 
        except Exception as e:
            logger.error("DeskLib inference failed", exc_info=True)
            raise
 
 
# Singleton
desklib_detector = DeskLibDetector()