"""
Document parsing using PyMuPDF + unstructured cleaners.

This module provides document conversion from PDF formats to clean plain text
using PyMuPDF for extraction and unstructured's cleaners for normalization.

Supported Formats:
    - PDF: Native support with header/footer clipping
    - TXT/MD: Passed through directly

Features:
    - Header/footer removal (configurable height)
    - Text cleaning via unstructured (whitespace, bullets, dashes)
    - Consistent output for reliable sentence splitting

Example:
    >>> parser = DocumentParser()
    >>> text = parser.parse(Path("contract.pdf"))
    >>> print(text)  # Clean plain text
"""

from __future__ import annotations

import logging
from pathlib import Path

import pymupdf
from unstructured.cleaners.core import clean

logger = logging.getLogger(__name__)


class DocumentParser:
    """
    PDF parser using PyMuPDF with text cleaning.

    Extracts text from PDFs while removing headers/footers and
    normalizing whitespace for consistent downstream processing.

    Attributes:
        header_height: Pixels to clip from top of each page
        footer_height: Pixels to clip from bottom of each page

    Example:
        >>> parser = DocumentParser(header_height=60, footer_height=60)
        >>> text = parser.parse(Path("contract.pdf"))
    """

    def __init__(
        self,
        header_height: int = 60,
        footer_height: int = 60,
    ) -> None:
        """
        Initialize document parser.

        Args:
            header_height: Pixels to skip at top of each page (default 60)
            footer_height: Pixels to skip at bottom of each page (default 60)
        """
        self.header_height = header_height
        self.footer_height = footer_height

    def parse(self, path: Path) -> str:
        """
        Convert PDF to clean plain text.

        Args:
            path: Path to document file

        Returns:
            Extracted and cleaned text

        Raises:
            FileNotFoundError: If document path doesn't exist
            ValueError: If file format is not supported
        """
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        suffix = path.suffix.lower()

        # Text files: read directly
        if suffix in [".txt", ".md"]:
            return path.read_text(encoding="utf-8")

        # PDF: extract with PyMuPDF
        if suffix == ".pdf":
            return self._parse_pdf(path)

        raise ValueError(f"Unsupported format: {suffix}")

    def _parse_pdf(self, path: Path) -> str:
        """
        Extract text from PDF with header/footer clipping.

        Args:
            path: Path to PDF file

        Returns:
            Cleaned text from all pages
        """
        doc = pymupdf.open(str(path))
        full_text = []

        try:
            for page in doc.pages():
                page_rect = page.rect

                # Clip header and footer
                clip_rect = pymupdf.Rect(
                    0,
                    self.header_height,
                    page_rect.width,
                    page_rect.height - self.footer_height,
                )

                # Extract text with sorting for proper reading order
                text = page.get_text("text", clip=clip_rect, sort=True)

                # Clean with unstructured
                cleaned = clean(
                    text,
                    bullets=True,
                    extra_whitespace=True,
                    dashes=True,
                    trailing_punctuation=True,
                )

                full_text.append(cleaned)

        finally:
            doc.close()

        return "\n".join(full_text)

    def unload(self) -> None:
        """No-op for API compatibility (PyMuPDF has no persistent state)."""
        pass
