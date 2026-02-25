import torch
from TTS.api import TTS
import os

class CloningService:
    def __init__(self):
        # Verify CUDA is available 
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"--- Loading XTTS Model on {self.device} ---")
        
        # Load XTTS v2 model
        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.device)
        print("--- Voice Clone Model Loaded ---")

    # FIXED: Changed 'speaker_wav_path' to 'speaker_wav'
    def generate_audio(self, text: str, speaker_wav: str, output_path: str, language: str = "en"):
        """
        Generates audio using the reference wav file for cloning.
        """
        try:
            self.tts.tts_to_file(
                text=text,
                speaker_wav=speaker_wav, # Calls Coqui with the correct argument
                language=language,
                file_path=output_path
            )
            return output_path
        except Exception as e:
            print(f"Cloning Error: {e}")
            raise e

# Singleton instance
cloning_engine = CloningService()