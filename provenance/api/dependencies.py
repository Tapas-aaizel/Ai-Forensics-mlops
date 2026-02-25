from typing import Annotated
from fastapi import Depends
from infrastructure.c2pa_client import C2PAClient
from infrastructure.exif_extractor import ExifExtractor
from infrastructure.s3_client import S3Client
from services.manifest_service import ManifestService
from services.signing_service import SigningService
from services.storage_service import StorageService


def get_c2pa_client() -> C2PAClient:
    return C2PAClient()


def get_exif_extractor() -> ExifExtractor:
    return ExifExtractor()


def get_s3_client() -> S3Client:
    return S3Client()


def get_manifest_service(
    c2pa_client: Annotated[C2PAClient, Depends(get_c2pa_client)]
) -> ManifestService:
    return ManifestService(c2pa_client)


def get_signing_service(
    c2pa_client: Annotated[C2PAClient, Depends(get_c2pa_client)],
    exif_extractor: Annotated[ExifExtractor, Depends(get_exif_extractor)]
) -> SigningService:
    return SigningService(c2pa_client, exif_extractor)


def get_storage_service(
    s3_client: Annotated[S3Client, Depends(get_s3_client)]
) -> StorageService:
    return StorageService(s3_client)