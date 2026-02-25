# In api-gateway/services/router_service.py

import httpx
from fastapi import UploadFile, HTTPException

# Mapping of modalities to their internal service URLs
MODALITY_URLS = {
    "image": "http://image-detector:4001/detect",
    "video": "http://video-detector:4002/detect",
    "audio": "http://audio-detector:4003/detect",
    "text": "http://text-detector:4004/detect",
}

class RouterService:
    async def forward_request_from_buffer(
        self,
        file_content: bytes,
        filename: str,
        modality: str,
        content_type: str,
    ):
        """
        Forwards a file from a memory buffer to the correct detector service.

        This function no longer sends model or weight information in the payload,
        as each detector service is now responsible for only one model.
        """
        target_url = MODALITY_URLS.get(modality)
        if not target_url:
            raise HTTPException(status_code=400, detail=f"Invalid modality specified: {modality}")

        # The file is the only data needed by the downstream service.
        files = {"file": (filename, file_content, content_type)}

        try:
            # Use a long timeout to accommodate large files and slow models.
            async with httpx.AsyncClient(timeout=720.0) as client:
                # No 'data' payload is sent anymore.
                response = await client.post(target_url, files=files)
                response.raise_for_status()  # Raise an exception for 4xx or 5xx status codes
                return response.json()
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Error communicating with the {modality} service: {exc}"
            )
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=e.response.status_code,
                detail=f"Error from {modality} service: {e.response.text}"
            )

    async def forward_request(
        self,
        file: UploadFile,
        modality: str,
    ):
        """
        Reads an uploaded file and uses the buffer method to forward it.
        """
        file_content = await file.read()
        return await self.forward_request_from_buffer(
            file_content=file_content,
            filename=file.filename,
            modality=modality,
            content_type=file.content_type,
        )

# Singleton instance of the service
router_service = RouterService()