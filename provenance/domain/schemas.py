from pydantic import BaseModel, Field
from typing import Optional, Dict, Any


class SigningRequestSchema(BaseModel):
    creator_name: str = Field(..., min_length=1, max_length=255)
    title: Optional[str] = Field(None, max_length=500)
    copyright_year: Optional[int] = Field(None, ge=1900, le=2100)
    copyright_notice: Optional[str] = Field(None, max_length=1000)
    include_exif: bool = Field(default=False)
    include_location: bool = Field(default=False)
    action_type: str = Field(default="c2pa.created")
    action_description: Optional[str] = Field(None, max_length=1000)


class SigningResponseSchema(BaseModel):
    provenance_url: str


class ErrorResponseSchema(BaseModel):
    error: str