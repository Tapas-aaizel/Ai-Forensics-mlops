from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class ActionType(str, Enum):
    CREATED = "c2pa.created"
    EDITED = "c2pa.edited"
    FILTERED = "c2pa.filtered"
    CROPPED = "c2pa.cropped"
    RESIZED = "c2pa.resized"
    COLOR_CORRECTED = "c2pa.color_corrected"


class ManifestInfo:
    """Domain model for manifest information"""
    def __init__(
        self,
        has_manifest: bool,
        active_manifest: Optional[Dict[str, Any]] = None,
        validation_status: Optional[List[Dict[str, Any]]] = None,
        signer: Optional[str] = None,
        timestamp: Optional[datetime] = None,
        actions: Optional[List[Dict[str, Any]]] = None,
        ingredients: Optional[List[Dict[str, Any]]] = None
    ):
        self.has_manifest = has_manifest
        self.active_manifest = active_manifest
        self.validation_status = validation_status
        self.signer = signer
        self.timestamp = timestamp
        self.actions = actions
        self.ingredients = ingredients


class SigningRequest:
    """Domain model for signing request"""
    def __init__(
        self,
        creator_name: str,
        title: Optional[str] = None,
        copyright_year: Optional[int] = None,
        copyright_notice: Optional[str] = None,
        include_exif: bool = False,
        include_location: bool = False,
        action_type: ActionType = ActionType.CREATED,
        action_description: Optional[str] = None
    ):
        self.creator_name = creator_name
        self.title = title
        self.copyright_year = copyright_year or datetime.now().year
        self.copyright_notice = copyright_notice
        self.include_exif = include_exif
        self.include_location = include_location
        self.action_type = action_type
        self.action_description = action_description