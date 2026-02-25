import logging
import io
import json
import docx
from pypdf import PdfReader
from fastapi import HTTPException

logger = logging.getLogger(__name__)

class TextPreprocessor:
    def extract_text(self, file_bytes: bytes, filename: str) -> str:
        """
        Extracts text content from a file based on its extension.
        """
        filename_lower = filename.lower()
        file_stream = io.BytesIO(file_bytes)
        
        logger.info(f"Extracting text from file: {filename}")

        try:
            if filename_lower.endswith(".txt"):
                return file_stream.read().decode('utf-8')
            elif filename_lower.endswith(".docx"):
                document = docx.Document(file_stream)
                return "\n".join([paragraph.text for paragraph in document.paragraphs])
            elif filename_lower.endswith(".pdf"):
                reader = PdfReader(file_stream)
                return "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
            elif filename_lower.endswith(".json"):
                data = json.load(file_stream)
                text = data.get("text")
                if not isinstance(text, str):
                    raise HTTPException(status_code=400, detail="JSON file must contain a 'text' field with a string value.")
                return text
            else:
                # This case should ideally be caught by the API layer first
                raise HTTPException(status_code=400, detail=f"Unsupported file type for text extraction: {filename}")
        except json.JSONDecodeError:
            logger.error("Invalid JSON format encountered.")
            raise HTTPException(status_code=400, detail="Invalid JSON format.")
        except Exception as e:
            logger.error(f"Error processing file '{filename}': {e}", exc_info=True)
            if isinstance(e, HTTPException):
                raise e # Re-raise HTTPException to preserve status code and detail
            raise HTTPException(status_code=500, detail=f"An unexpected error occurred while processing the file: {e}")


# Singleton instance
text_preprocessor = TextPreprocessor()