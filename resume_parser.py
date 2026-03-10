"""
resume_parser.py

Responsible for extracting plain text from uploaded resume files.

Supported formats:
- PDF (via PyPDF2)
"""

from __future__ import annotations

import os
from typing import Tuple

from PyPDF2 import PdfReader


SUPPORTED_EXTENSIONS = {".pdf"}


def _extract_text_from_pdf(file_path: str) -> str:
    """
    Extract text from a PDF using PyPDF2.

    Note:
    - Some PDFs are scanned images; PyPDF2 won't OCR those. This is a deliberate
      choice for a lightweight baseline system.
    """
    reader = PdfReader(file_path)
    parts = []
    for page in reader.pages:
        text = page.extract_text() or ""
        parts.append(text)
    return "\n".join(parts).strip()

def extract_text(file_path: str) -> Tuple[str, str]:
    """
    Extract resume text from the given file path.

    Returns:
        (text, detected_extension)
    """
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    if ext == ".pdf":
        return _extract_text_from_pdf(file_path), ext

    # Should be unreachable due to SUPPORTED_EXTENSIONS check above.
    raise ValueError(f"Unsupported file type: {ext}")

