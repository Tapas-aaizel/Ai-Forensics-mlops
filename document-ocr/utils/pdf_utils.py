import os
import uuid
import tempfile
import subprocess
from fastapi import HTTPException


def pdf_to_images(pdf_path: str, dpi: int = 72, max_pages: int = 2) -> list[str]:
    """Convert PDF to images using pdftoppm. Supports max pages only."""
    image_paths = []

    try:
        page_count_cmd = ["pdfinfo", pdf_path]
        output = subprocess.check_output(page_count_cmd).decode()

        pages = None
        for line in output.splitlines():
            if line.startswith("Pages:"):
                pages = int(line.split(":")[1].strip())
                break
        
        if pages is None:
            raise HTTPException(status_code=400, detail="Unable to read PDF pages")

        if pages > max_pages:
            raise HTTPException(
                status_code=400,
                detail=f"PDF with more than {max_pages} pages is not supported."
            )

        output_prefix = os.path.join(
            tempfile.gettempdir(),
            f"pdf_{uuid.uuid4().hex}"
        )

        cmd = [
            "pdftoppm",
            "-png",
            "-r", str(dpi),
            pdf_path,
            output_prefix
        ]

        subprocess.run(cmd, check=True)

        for i in range(1, pages + 1):
            img_path = f"{output_prefix}-{i}.png"
            if os.path.exists(img_path):
                image_paths.append(img_path)

        if not image_paths:
            raise HTTPException(status_code=400, detail="PDF conversion failed")

        return image_paths

    except HTTPException:
        raise
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=400, detail=f"pdftoppm failed: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process PDF: {str(e)}")