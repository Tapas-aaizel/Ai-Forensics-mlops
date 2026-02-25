import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T
import timm
from transformers import Wav2Vec2Model
import logging
import os

logger = logging.getLogger(__name__)

# --- CONFIG ---
CONFIG = {
    'sample_rate': 16000,
    'img_size': 224,
    'num_classes': 6,
    'xlsr_model': "facebook/wav2vec2-xls-r-300m",
    'model_path': "/app/model_checkpoints/sonixnet/sonixnet.pth"
}

# --- MODEL COMPONENTS ---

class AudioArtifactGenerator:
    def __init__(self, sample_rate=16000, img_size=224):
        self.sr = sample_rate
        self.size = img_size
        self.spec_fn = T.Spectrogram(n_fft=1024, hop_length=256, power=2.0)
        self.mel_fn = T.MelSpectrogram(sample_rate=self.sr, n_fft=1024, n_mels=128, hop_length=256)

    def _resize(self, t):
        if t.dim() == 2:
            t = t.unsqueeze(0).unsqueeze(0)
        elif t.dim() == 3:
            t = t.unsqueeze(0)
        # Interpolate
        out = F.interpolate(t, size=(self.size, self.size), mode='bilinear', align_corners=False)
        return out.squeeze(0)

    def get_artifacts(self, waveform):
        if waveform.dim() == 1: waveform = waveform.unsqueeze(0)
        
        # CPU/GPU handling is done by caller, but transforms need to be on same device
        device = waveform.device
        self.spec_fn = self.spec_fn.to(device)
        self.mel_fn = self.mel_fn.to(device)

        spec = torch.log(self.spec_fn(waveform) + 1e-6).squeeze(0)
        mel = torch.log(self.mel_fn(waveform) + 1e-6).squeeze(0)
        map_diff = torch.abs(torch.diff(spec, dim=-1, prepend=spec[..., :1]))
        
        waveform_q = ((waveform * 127).round() / 127.0).clamp(-1, 1)
        spec_q = self.spec_fn(waveform_q)
        map_ela = torch.abs(torch.log(self.spec_fn(waveform) + 1e-6) - torch.log(spec_q + 1e-6)).squeeze(0)
        
        spec_4d = spec.unsqueeze(0).unsqueeze(0)
        mean = F.avg_pool2d(spec_4d, kernel_size=3, stride=1, padding=1)
        map_var = ((spec_4d - mean) ** 2).squeeze(0).squeeze(0)
        
        stack = [self._resize(x) for x in [spec, mel, map_diff, map_ela, map_var]]
        tensor_stack = torch.cat(stack, dim=0)
        
        # Normalize
        for i in range(tensor_stack.shape[0]):
            ch = tensor_stack[i]
            tensor_stack[i] = (ch - ch.mean()) / (ch.std() + 1e-6)
        
        return tensor_stack

class CrossAttentionBlock(nn.Module):
    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True, dropout=0.1)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(0.1)
    def forward(self, query, key, value):
        attn_output, _ = self.multihead_attn(query, key, value)
        return self.norm(query + self.dropout(attn_output))

class SonixNet(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.forensic_net = timm.create_model('convnextv2_tiny.fcmae_ft_in1k', pretrained=False, num_classes=0, in_chans=5)
        self.forensic_dim = 768 
        self.w2v = Wav2Vec2Model.from_pretrained(CONFIG['xlsr_model'])
        self.semantic_dim = 1024 
        self.common_dim = 512
        
        self.proj_forensic = nn.Sequential(nn.Linear(self.forensic_dim, self.common_dim), nn.LayerNorm(self.common_dim), nn.ReLU(), nn.Dropout(0.2))
        self.proj_semantic = nn.Sequential(nn.Linear(self.semantic_dim, self.common_dim), nn.LayerNorm(self.common_dim), nn.ReLU(), nn.Dropout(0.2))
        
        self.cross_attn_sem_to_for = CrossAttentionBlock(embed_dim=self.common_dim, num_heads=8)
        self.cross_attn_for_to_sem = CrossAttentionBlock(embed_dim=self.common_dim, num_heads=8)
        
        self.fusion = nn.Sequential(nn.Linear(self.common_dim * 4, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.4), nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.3))
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, artifacts, audio_values):
        f_feat = self.forensic_net(artifacts)
        f_emb = self.proj_forensic(f_feat)
        w2v_out = self.w2v(audio_values).last_hidden_state
        s_feat = torch.mean(w2v_out, dim=1)
        s_emb = self.proj_semantic(s_feat)
        
        f_emb_seq = f_emb.unsqueeze(1)
        s_emb_seq = s_emb.unsqueeze(1)
        
        attn_sem_to_for = self.cross_attn_sem_to_for(query=s_emb_seq, key=f_emb_seq, value=f_emb_seq).squeeze(1)
        attn_for_to_sem = self.cross_attn_for_to_sem(query=f_emb_seq, key=s_emb_seq, value=s_emb_seq).squeeze(1)
        
        combined = torch.cat([s_emb, f_emb, attn_sem_to_for, attn_for_to_sem], dim=1)
        fused = self.fusion(combined)
        return self.classifier(fused)

class SonixNetLoader:
    def __init__(self):
        logger.info("Initializing SonixNet Model...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SonixNet(num_classes=CONFIG['num_classes'])
        
        path = CONFIG['model_path']
        if not os.path.exists(path):
            logger.error(f"FATAL: SonixNet model not found at: {path}")
            # Fallback for dev if specific path missing, mostly for debugging
            raise FileNotFoundError(f"Model not found at {path}")

        try:
            state_dict = torch.load(path, map_location=self.device)
            self.model.load_state_dict(state_dict)
        except RuntimeError:
            logger.warning("Strict loading failed, trying non-strict...")
            state_dict = torch.load(path, map_location=self.device)
            self.model.load_state_dict(state_dict, strict=False)

        self.model.to(self.device)
        self.model.eval()
        
        self.artifact_gen = AudioArtifactGenerator(CONFIG['sample_rate'], CONFIG['img_size'])
        logger.info(f"SonixNet Model Ready on: {self.device}")

# Singleton
sonixnet_model = SonixNetLoader()