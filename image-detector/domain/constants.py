TRIAGE_LABELS = ['Real', 'AI-Generated', 'Face-Manipulation']

ATTRIBUTION_LABELS = [
    "DALL-E", "Firefly", "Flux", "Freepik", "GPT-4o", "Leonardo",
    "Midjourney", "Nano Banana", "Sana", "Stable Diffusion", "Starry", "StyleGAN"
]

# Priority for multi-face aggregation
LABEL_PRIORITY = {
    'Face-Manipulation': 3,
    'AI-Generated': 2,
    'Real': 1
}

# Calibrated thresholds for open-set attribution (distance = 1 - cosine_sim)
# Order matches ATTRIBUTION_LABELS
CALIBRATED_THRESHOLDS = [
    1.4579, 0.4696, 0.5264, 0.3529, 0.7231, 0.2803,
    0.7003, 0.4898, 0.4483, 0.6520, 0.3227, 0.1822
]

CALIBRATED_MEANS = [
    0.3651, 0.0895, 0.0950, 0.0901, 0.1649, 0.0753,
    0.1669, 0.1173, 0.1185, 0.1366, 0.0746, 0.0823
]

CALIBRATED_STDS = [
    0.4371, 0.1520, 0.1726, 0.1051, 0.2233, 0.0820,
    0.2133, 0.1490, 0.1320, 0.2062, 0.0992, 0.0400
]