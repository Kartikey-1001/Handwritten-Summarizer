import os
from pathlib import Path

from pdf2image import (
    convert_from_bytes,
    convert_from_path,
    pdfinfo_from_bytes,
    pdfinfo_from_path,
)


DEFAULT_DPI = 250
DEFAULT_MAX_PAGES = 40


def pdf_page_count_from_bytes(pdf_bytes: bytes) -> int:
    poppler_path = os.getenv("POPPLER_PATH") or None
    info = pdfinfo_from_bytes(pdf_bytes, poppler_path=poppler_path)
    return int(info.get("Pages", 0))


def pdf_page_preview(pdf_bytes: bytes, page_number: int):
    """Render one page for the UI preview without keeping a PDF on disk."""
    page_count = pdf_page_count_from_bytes(pdf_bytes)
    if page_number < 1 or page_number > page_count:
        raise ValueError(f"Choose a page from 1 to {page_count}.")
    poppler_path = os.getenv("POPPLER_PATH") or None
    preview = convert_from_bytes(
        pdf_bytes,
        dpi=120,
        first_page=page_number,
        last_page=page_number,
        fmt="png",
        poppler_path=poppler_path,
    )
    if not preview:
        raise ValueError(f"Could not render PDF page {page_number}.")
    return preview[0]


def pdf_to_images(pdf_path: Path, output_dir: Path) -> list[Path]:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    max_pages = int(os.getenv("MAX_PDF_PAGES", str(DEFAULT_MAX_PAGES)))
    dpi = int(os.getenv("PDF_DPI", str(DEFAULT_DPI)))
    poppler_path = os.getenv("POPPLER_PATH") or None
    info = pdfinfo_from_path(str(pdf_path), poppler_path=poppler_path)
    page_count = int(info.get("Pages", 0))
    if page_count < 1:
        raise ValueError("The PDF does not contain any pages.")
    if page_count > max_pages:
        raise ValueError(f"The PDF has {page_count} pages; the limit is {max_pages}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    images = convert_from_path(
        str(pdf_path), dpi=dpi, fmt="png", poppler_path=poppler_path
    )
    paths = []
    for page_number, image in enumerate(images, start=1):
        image_path = output_dir / f"{pdf_path.stem}_page_{page_number:04}.png"
        image.save(image_path, format="PNG")
        paths.append(image_path)
    return paths
