import asyncio
import os
import uuid
import mimetypes
from pathlib import Path
from urllib.parse import urlparse
import shutil

from fastapi import HTTPException
from PIL import Image
import io

# --- Constants ---
# Directory within the container for temporary downloads
TEMP_DOWNLOAD_DIR = Path("/tmp/media_downloads")
# Path to the consolidated cookies file, mounted via Docker volume
COOKIES_FILE_PATH = "/app/cookies/cookies.txt"

class DownloaderException(Exception):
    """Custom exception for download-related errors."""
    def __init__(self, message, is_fallback_trigger=False):
        super().__init__(message)
        self.is_fallback_trigger = is_fallback_trigger

async def _run_async_command(command: list[str]):
    """Executes a shell command asynchronously and returns its output."""
    proc = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE
    )
    stdout, stderr = await proc.communicate()
    
    if proc.returncode != 0:
        error_message = stderr.decode(errors='ignore').strip()
        fallback_triggers = ["No video formats found", "Unsupported URL", "403"]
        if any(trigger in error_message for trigger in fallback_triggers):
            raise DownloaderException(error_message, is_fallback_trigger=True)
        raise DownloaderException(f"Command failed with exit code {proc.returncode}: {error_message}")

    return stdout.decode(errors='ignore').strip()

async def _find_newest_file(directory: Path) -> Path | None:
    """Finds the most recently created FILE in a directory, ignoring subdirectories."""
    # Use rglob to search recursively, then filter with is_file() to ensure we only consider files.
    files = [p for p in directory.rglob("*") if p.is_file()]
    if not files:
        return None
    # Return the file with the latest modification time.
    return max(files, key=lambda p: p.stat().st_mtime)

async def _download_with_ytdlp(url: str, save_dir: Path) -> Path:
    """Downloads media using yt-dlp."""
    output_template = save_dir / f"{uuid.uuid4()}.%(ext)s"
    
    command = [
        "yt-dlp",
        "-f", "bestvideo+bestaudio/best",
        "--merge-output-format", "mp4",
        "-o", str(output_template),
        "--no-playlist",
        "--quiet",
        url
    ]
    if os.path.exists(COOKIES_FILE_PATH):
        command.extend(["--cookies", COOKIES_FILE_PATH])

    await _run_async_command(command)
    
    downloaded_file = await _find_newest_file(save_dir)
    if not downloaded_file:
        raise DownloaderException("yt-dlp ran successfully but no file was found.")
        
    return downloaded_file

async def _download_with_gallery_dl(url: str, save_dir: Path) -> Path:
    """Downloads media using gallery-dl."""
    command = ["gallery-dl", "--dest", str(save_dir), url]
    if os.path.exists(COOKIES_FILE_PATH):
        command.extend(["--cookies", COOKIES_FILE_PATH])

    await _run_async_command(command)

    downloaded_file = await _find_newest_file(save_dir)
    if not downloaded_file:
        raise DownloaderException("gallery-dl ran successfully but no file was found.")

    return downloaded_file

def _process_media_file(file_path: Path):
    """Reads a file into memory, standardizes it, and returns its content and metadata."""
    try:
        filename = file_path.name
        content_type, _ = mimetypes.guess_type(filename)
        modality = "video" if content_type and content_type.startswith("video") else "image"

        with open(file_path, "rb") as f:
            file_content = f.read()

        if modality == "image":
            try:
                img = Image.open(io.BytesIO(file_content))
                if img.mode in ('RGBA', 'P'):
                    img = img.convert('RGB')
                
                buffer = io.BytesIO()
                img.save(buffer, format="JPEG", quality=95)
                file_content = buffer.getvalue()
                
                filename = f"{file_path.stem}.jpg"
                content_type = "image/jpeg"
            except Exception:
                pass
        
        return {
            "content": file_content,
            "filename": filename,
            "modality": modality,
            "content_type": content_type or "application/octet-stream",
        }
    finally:
        pass

async def process_url_in_memory(url: str):
    """
    Downloads media from a URL by trying yt-dlp and falling back to gallery-dl,
    processes the result in memory, and cleans up temporary files.
    """
    session_id = str(uuid.uuid4())
    download_dir = TEMP_DOWNLOAD_DIR / session_id
    os.makedirs(download_dir, exist_ok=True)

    try:
        downloaded_file_path = None
        last_error = ""
        
        try:
            downloaded_file_path = await _download_with_ytdlp(url, download_dir)
        except DownloaderException as e:
            last_error = f"yt-dlp failed: {str(e)}"
            if not e.is_fallback_trigger:
                raise HTTPException(status_code=400, detail=last_error)

        if not downloaded_file_path:
            try:
                downloaded_file_path = await _download_with_gallery_dl(url, download_dir)
            except DownloaderException as e:
                last_error += f" | gallery-dl also failed: {str(e)}"
                raise HTTPException(status_code=400, detail=last_error)

        if downloaded_file_path:
            return _process_media_file(downloaded_file_path)
        else:
            raise HTTPException(status_code=404, detail="Could not download any media from the URL.")

    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")
    finally:
        if os.path.exists(download_dir):
            shutil.rmtree(download_dir)