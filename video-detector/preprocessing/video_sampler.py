import av
import numpy as np
import os
import tempfile
import logging

logger = logging.getLogger(__name__)

class VideoSampler:
    def sample_frames(self, video_bytes: bytes, filename: str, num_frames: int = 32) -> list:
        """
        Samples a fixed number of frames from video bytes using PyAV.
        
        Args:
            video_bytes: Raw bytes of the video file.
            filename: Original name of the file for extension handling.
            num_frames: The number of frames to sample for the model.
        
        Returns:
            A list of frames as numpy arrays (H, W, C) in RGB format.
        """
        tmp_path = None
        try:
            # Write bytes to a temporary file for PyAV to open
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(filename)[1]) as tmp:
                tmp.write(video_bytes)
                tmp_path = tmp.name

            container = av.open(tmp_path)
            total_frames = container.streams.video[0].frames
            if total_frames < 1:
                logger.warning(f"Video '{filename}' has no frames or is corrupted.")
                return []

            indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)
            
            frames = []
            container.seek(0)
            
            # Efficiently seek and decode only the frames we need
            frame_map = {idx: frame for idx, frame in enumerate(container.decode(video=0)) if idx in indices}
            for idx in indices:
                if idx in frame_map:
                    frames.append(frame_map[idx].to_ndarray(format='rgb24'))

            if not frames:
                raise IOError(f"Could not decode any frames from '{filename}'.")

            # If fewer frames were decoded than requested, duplicate the last frame
            if len(frames) < num_frames:
                diff = num_frames - len(frames)
                frames.extend([frames[-1]] * diff)

            logger.info(f"Successfully sampled {len(frames)} frames from video '{filename}'.")
            return frames

        except Exception as e:
            logger.error(f"Error processing video file {filename} with PyAV: {e}", exc_info=True)
            return [] # Return empty list on failure
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

# Singleton instance
video_sampler = VideoSampler()