from pydantic import BaseModel, ConfigDict
from typing import Optional

class DetectionResponse(BaseModel):
    file_type_modality: str = "image"
    model_name: str = "ForensixNet-v2.1"
    label: str
    score: float
    source: Optional[str] = None
    heatmap_url: Optional[str] = None
    
    model_config = ConfigDict(exclude_none=True)