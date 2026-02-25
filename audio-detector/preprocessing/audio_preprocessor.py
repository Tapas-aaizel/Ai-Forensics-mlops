import librosa
import logging
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2FeatureExtractor

logger = logging.getLogger(__name__)

class AudioPreprocessor:
    def __init__(self):
        # Using the same config as the model
        self.target_sr = 16000
        self.duration = 4.0
        self.xlsr_model = "facebook/wav2vec2-xls-r-300m"
        
        logger.info(f"Initializing Audio Preprocessor (Target SR: {self.target_sr})...")
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.xlsr_model)

    def process(self, audio_file_path: str):
        """
        Loads audio, pads/truncates, and prepares inputs for SonixNet.
        Returns: (waveform_tensor, w2v_inputs_tensor)
        """
        try:
            # 1. Load Audio
            waveform, _ = librosa.load(audio_file_path, sr=self.target_sr, mono=True)
            waveform_t = torch.from_numpy(waveform).float()

            # 2. Pad or Truncate to fixed duration
            target_len = int(self.target_sr * self.duration)
            if waveform_t.shape[0] < target_len:
                pad_size = target_len - waveform_t.shape[0]
                waveform_t = F.pad(waveform_t, (0, pad_size))
            else:
                # Center crop
                start = (waveform_t.shape[0] - target_len) // 2
                waveform_t = waveform_t[start : start + target_len]
            
            # Add batch dimension for processing [1, length]
            waveform_t = waveform_t.unsqueeze(0)

            # 3. Wav2Vec2 Features
            w2v_input = self.feature_extractor(
                waveform_t.squeeze().numpy(), 
                sampling_rate=self.target_sr, 
                return_tensors="pt", 
                padding=False
            ).input_values

            return waveform_t, w2v_input

        except Exception as e:
            logger.error(f"Error processing audio file {audio_file_path}: {e}", exc_info=True)
            raise

audio_preprocessor = AudioPreprocessor()