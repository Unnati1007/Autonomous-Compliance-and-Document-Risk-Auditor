"""Stage 0 & Stage 1: File safety validation, fingerprinting, and page-aware text extraction."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union
from pydantic import BaseModel

from src.config import get_settings

logger = logging.getLogger(__name__)


class FileValidationResult(BaseModel):
    """Result of Stage 0 safety & integrity validation."""

    is_valid: bool
    file_hash_sha256: str
    file_size_bytes: int
    detected_mime_type: str
    error_message: Optional[str] = None


class PageContent(BaseModel):
    """Extracted text content for a single document page."""

    page_number: int
    text: str
    ocr_applied: bool = False


def compute_bytes_sha256(data: bytes) -> str:
    """Computes SHA-256 fingerprint of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def detect_magic_mime(header: bytes, suffix: str) -> str:
    """Detects true file type using magic bytes rather than trusting filename alone."""
    if header.startswith(b"%PDF"):
        return "application/pdf"
    if header.startswith(b"PK\x03\x04") and suffix.lower() == ".docx":
        return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    if suffix.lower() in {".txt", ".md"}:
        try:
            header.decode("utf-8")
            return "text/plain"
        except UnicodeDecodeError:
            return "application/octet-stream"
    return "application/octet-stream"


def validate_file_safety(
    file_path: Union[str, Path],
    max_size_mb: Optional[int] = None,
) -> FileValidationResult:
    """Validates file existence, size limit, magic bytes, and computes SHA-256 hash."""
    settings = get_settings()
    limit_mb = max_size_mb or settings.MAX_UPLOAD_SIZE_MB
    path = Path(file_path)

    if not path.is_file():
        return FileValidationResult(
            is_valid=False,
            file_hash_sha256="",
            file_size_bytes=0,
            detected_mime_type="",
            error_message=f"File does not exist: {path}",
        )

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        return FileValidationResult(
            is_valid=False,
            file_hash_sha256="",
            file_size_bytes=0,
            detected_mime_type="",
            error_message="Uploaded file is empty (0 bytes).",
        )

    if size_bytes > limit_mb * 1024 * 1024:
        return FileValidationResult(
            is_valid=False,
            file_hash_sha256="",
            file_size_bytes=size_bytes,
            detected_mime_type="",
            error_message=f"File size ({size_bytes} bytes) exceeds max limit of {limit_mb} MB.",
        )

    raw_bytes = path.read_bytes()
    sha256 = compute_bytes_sha256(raw_bytes)
    mime_type = detect_magic_mime(raw_bytes[:64], path.suffix)

    allowed_mimes = {
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "text/plain",
    }
    if mime_type not in allowed_mimes:
        return FileValidationResult(
            is_valid=False,
            file_hash_sha256=sha256,
            file_size_bytes=size_bytes,
            detected_mime_type=mime_type,
            error_message=f"Unsupported or spoofed file type detected: {mime_type}",
        )

    return FileValidationResult(
        is_valid=True,
        file_hash_sha256=sha256,
        file_size_bytes=size_bytes,
        detected_mime_type=mime_type,
    )


class DocumentTextExtractor:
    """Extracts page-indexed text from PDF, DOCX, and plain text contracts."""

    def extract(self, file_path: Union[str, Path]) -> Tuple[FileValidationResult, List[PageContent]]:
        """Validates safety and extracts text pages from a contract document."""
        path = Path(file_path)
        validation = validate_file_safety(path)
        if not validation.is_valid:
            raise ValueError(f"File failed safety validation: {validation.error_message}")

        if validation.detected_mime_type == "application/pdf":
            return validation, self._extract_pdf(path)
        if validation.detected_mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            return validation, self._extract_docx(path)
        return validation, self._extract_txt(path)

    def _extract_pdf(self, path: Path) -> List[PageContent]:
        import pdfplumber

        pages: List[PageContent] = []
        with pdfplumber.open(path) as pdf:
            for idx, page in enumerate(pdf.pages, start=1):
                raw_text = page.extract_text() or ""
                cleaned = raw_text.strip()
                if not cleaned:
                    logger.warning(
                        "Page %d of %s yielded empty text (may require OCR fallback).", idx, path.name
                    )
                pages.append(PageContent(page_number=idx, text=cleaned, ocr_applied=False))
        return pages

    def _extract_docx(self, path: Path) -> List[PageContent]:
        import docx

        doc = docx.Document(str(path))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        # Also extract table cell text where legal pricing/SLA tables often reside
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)
        combined = "\n\n".join(paragraphs)
        return [PageContent(page_number=1, text=combined, ocr_applied=False)]

    def _extract_txt(self, path: Path) -> List[PageContent]:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        return [PageContent(page_number=1, text=text, ocr_applied=False)]
