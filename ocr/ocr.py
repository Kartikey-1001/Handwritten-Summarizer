import os
from pathlib import Path

import cv2
import pytesseract


if os.getenv("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]

SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def preprocess_image(image_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image {image_path.name}.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        2,
    )


def clean_text(text: str) -> str:
    # Keep line and paragraph boundaries, and retain short labels/equations.
    lines = [line.strip() for line in text.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def extract_text(image_dir: Path) -> list[tuple[str, int, str]]:
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")

    images = sorted(
        (
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        ),
        key=lambda path: path.name.casefold(),
    )
    if not images:
        raise ValueError("No PNG or JPEG images were found for OCR.")

    results = []
    for page_number, image_path in enumerate(images, start=1):
        processed = preprocess_image(image_path)
        raw_text = pytesseract.image_to_string(processed, config="--oem 3 --psm 6")
        cleaned = clean_text(raw_text)
        if cleaned:
            results.append((image_path.name, page_number, cleaned))
    return results
