import torch
import logging
from domain.model_architecture import ForensixNetV2
from domain.constants import CALIBRATED_THRESHOLDS, CALIBRATED_MEANS, CALIBRATED_STDS
from core.config import settings

logger = logging.getLogger(__name__)


class ModelLoader:
    _instance = None
    _model = None
    _thresholds = None
    _threshold_means = None
    _threshold_stds = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load_model(self):
        if self._model is None:
            logger.info(f"Loading ForensixNet-V2 from {settings.MODEL_CHECKPOINT_PATH}...")

            try:
                self._model = ForensixNetV2(num_attr_classes=12).to(settings.DEVICE)

                checkpoint = torch.load(
                    settings.MODEL_CHECKPOINT_PATH,
                    map_location=settings.DEVICE,
                    weights_only=False
                )

                if 'model_state_dict' in checkpoint:
                    self._model.load_state_dict(checkpoint['model_state_dict'])
                    logger.info(f"  Loaded checkpoint from epoch {checkpoint.get('epoch', 'N/A')}")
                else:
                    self._model.load_state_dict(checkpoint)

                # Thresholds are now loaded into the model's attr_head buffers
                if self._model.attr_head.is_calibrated.item():
                    self._thresholds = self._model.attr_head.thresholds
                    self._threshold_means = self._model.attr_head.threshold_means
                    self._threshold_stds = self._model.attr_head.threshold_stds
                    logger.info("  ✓ Thresholds loaded from checkpoint (in model buffers)")
                else:
                    # Fallback to hardcoded
                    self._thresholds = torch.tensor(CALIBRATED_THRESHOLDS).to(settings.DEVICE)
                    self._threshold_means = torch.tensor(CALIBRATED_MEANS).to(settings.DEVICE)
                    self._threshold_stds = torch.tensor(CALIBRATED_STDS).to(settings.DEVICE)
                    logger.info("  ✓ Using hardcoded calibrated thresholds")

                self._model.eval()
                logger.info("✓ ForensixNet-V2 loaded successfully")

            except Exception as e:
                logger.error(f"✗ Failed to load ForensixNet-V2: {str(e)}")
                raise

        return self._model
    
    def get_thresholds(self):
        if self._thresholds is None:
            self.load_model()
        return self._thresholds

    def get_threshold_stats(self):
        if self._thresholds is None:
            self.load_model()
        return self._threshold_means, self._threshold_stds


model_loader = ModelLoader()