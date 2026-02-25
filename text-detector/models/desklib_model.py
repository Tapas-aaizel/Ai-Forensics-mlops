import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, PreTrainedModel
 
 
class DesklibAIDetectionModel(PreTrainedModel):
    config_class = AutoConfig
 
    def __init__(self, config):
        super().__init__(config)
 
        # Base transformer (DeBERTa)
        self.model = AutoModel.from_config(config)
 
        # Classifier head (binary)
        self.classifier = nn.Linear(config.hidden_size, 1)
 
        self.init_weights()
 
    def forward(self, input_ids, attention_mask=None):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state  # (B, T, H)
 
        # Mean pooling (same as DeskLib)
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        pooled = torch.sum(last_hidden_state * mask, dim=1)
        pooled = pooled / torch.clamp(mask.sum(dim=1), min=1e-9)
 
        logits = self.classifier(pooled)  # (B, 1)
        return logits