class C2PAException(Exception):
    """Base exception for C2PA operations"""
    pass


class InvalidFileFormatException(C2PAException):
    """Raised when file format is not supported"""
    pass


class ManifestNotFoundException(C2PAException):
    """Raised when no C2PA manifest is found"""
    pass


class SigningException(C2PAException):
    """Raised when signing operation fails"""
    pass


class ValidationException(C2PAException):
    """Raised when manifest validation fails"""
    pass


class StorageException(C2PAException):
    """Raised when S3 operations fail"""
    pass