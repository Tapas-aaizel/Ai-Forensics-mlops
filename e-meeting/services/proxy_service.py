import httpx
from fastapi import HTTPException
import logging

logger = logging.getLogger(__name__)

# Internal Docker network URLs
VIDEO_SERVICE_URL = "http://video-detector:4002/detect"
AUDIO_SERVICE_URL = "http://audio-detector:4003/detect"

class ProxyService:
    async def _send_request(self, url: str, file_bytes: bytes, filename: str, content_type: str, modality_name: str):
        """
        Generic helper to send a file to a downstream service.
        """
        # Downstream services expect the field name 'file'
        files = {"file": (filename, file_bytes, content_type)}
        
        try:
            # lengthy timeout for video processing
            async with httpx.AsyncClient(timeout=300.0) as client:
                response = await client.post(url, files=files)
                response.raise_for_status()
                return response.json()
                
        except httpx.HTTPStatusError as e:
            logger.error(f"{modality_name} service error: {e.response.text}")
            # Return a standardized error object instead of crashing the whole request
            return {
                "modality": modality_name,
                "error": f"Service returned {e.response.status_code}",
                "details": e.response.text
            }
        except Exception as e:
            logger.error(f"Connection error to {modality_name} service: {str(e)}")
            return {
                "modality": modality_name,
                "error": "Service unavailable",
                "details": str(e)
            }

    async def get_video_prediction(self, file_bytes: bytes, filename: str):
        return await self._send_request(
            VIDEO_SERVICE_URL, file_bytes, filename, "video/mp4", "video"
        )

    async def get_audio_prediction(self, file_bytes: bytes, filename: str):
        # Defaulting to generic audio type if unknown, usually handled by backend
        return await self._send_request(
            AUDIO_SERVICE_URL, file_bytes, filename, "audio/wav", "audio"
        )

proxy_service = ProxyService()