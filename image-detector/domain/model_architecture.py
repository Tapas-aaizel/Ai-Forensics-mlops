import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ForensicStem(nn.Module):
    def __init__(self, in_ch, out_ch=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU()
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, out_ch // 4, 1),
            nn.ReLU(),
            nn.Conv2d(out_ch // 4, out_ch, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.conv(x)
        return x * self.se(x)


class SpatialDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(768, 384, 2, stride=2),
            nn.BatchNorm2d(384),
            nn.GELU()
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(768, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(256, 192, 2, stride=2),
            nn.BatchNorm2d(192),
            nn.GELU()
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(384, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(128, 96, 2, stride=2),
            nn.BatchNorm2d(96),
            nn.GELU()
        )
        self.dec3 = nn.Sequential(
            nn.Conv2d(192, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU()
        )
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=4),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1)
        )

    def forward(self, features):
        f56, f28, f14, f7 = features
        x = self.up1(f7)
        x = self.dec1(torch.cat([x, f14], dim=1))
        x = self.up2(x)
        x = self.dec2(torch.cat([x, f28], dim=1))
        x = self.up3(x)
        x = self.dec3(torch.cat([x, f56], dim=1))
        return self.final_up(x)


class PrototypeAttributionHead(nn.Module):
    def __init__(self, in_features=512, embed_dim=128, num_classes=12):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.projector = nn.Sequential(
            nn.Linear(in_features, embed_dim),
            nn.LayerNorm(embed_dim)
        )
        self.prototypes = nn.Parameter(torch.randn(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.prototypes)
        
        # Register buffers to match checkpoint (these get loaded from state_dict)
        self.register_buffer('threshold_means', torch.zeros(num_classes))
        self.register_buffer('threshold_stds', torch.ones(num_classes))
        self.register_buffer('thresholds', torch.ones(num_classes) * 0.5)
        self.register_buffer('is_calibrated', torch.tensor(False))

    def forward(self, x):
        embeddings = self.projector(x)
        embeddings = F.normalize(embeddings, p=2, dim=1)
        prototypes_norm = F.normalize(self.prototypes, p=2, dim=1)
        cosine_sim = F.linear(embeddings, prototypes_norm)
        return cosine_sim

class ForensixNetV2(nn.Module):
    def __init__(self, num_attr_classes=12):
        super().__init__()
        self.stem_spatial = ForensicStem(5, 32)
        self.stem_freq = ForensicStem(4, 32)
        self.stem_noise = ForensicStem(4, 32)

        self.backbone = timm.create_model(
            'convnextv2_tiny', pretrained=False,
            in_chans=96, features_only=True,
            out_indices=[0, 1, 2, 3]
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.semantic_projector = nn.Linear(1152, 768)

        self.fusion_layer = nn.Sequential(
            nn.Linear(1536, 512),
            nn.GELU(),
            nn.LayerNorm(512)
        )

        self.triage_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 3)
        )

        self.attr_head = PrototypeAttributionHead(
            in_features=512,
            embed_dim=128,
            num_classes=num_attr_classes
        )

        self.seg_decoder = SpatialDecoder()

    def forward(self, spatial_in, freq_in, noise_in, sig_in):
        s1 = self.stem_spatial(spatial_in)
        s2 = self.stem_freq(freq_in)
        s3 = self.stem_noise(noise_in)

        stem_concat = torch.cat([s1, s2, s3], dim=1)
        spatial_features = self.backbone(stem_concat)

        feat_forensic = self.global_pool(spatial_features[-1]).flatten(1)
        feat_semantic = self.semantic_projector(sig_in)
        feat_fused = self.fusion_layer(torch.cat([feat_forensic, feat_semantic], dim=1))

        t_log = self.triage_head(feat_fused)
        a_cosine = self.attr_head(feat_fused)
        s_mask = self.seg_decoder(spatial_features)

        return t_log, a_cosine, s_mask