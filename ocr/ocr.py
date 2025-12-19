import cv2
import pytesseract
import numpy as np
from pathlib import Path

# Explicit Tesseract path (Windows safe)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def preprocess_image(image_path: Path):
    img = cv2.imread(str(image_path))

    if img is None:
        return None


    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)      # 1. Convert to grayscale


    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)      # 2. Increase contrast


    thresh = cv2.adaptiveThreshold(            # 3. Adaptive threshold
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        2,
    )

    return thresh


def clean_text(text: str) -> str:
    lines = text.splitlines()
    cleaned = []

    for line in lines:
        line = line.strip()
        if len(line) > 2:
            cleaned.append(line)

    text = " ".join(cleaned)
    text = " ".join(text.split())

    return text


def extract_text(image_dir: Path):
    if not image_dir.exists():
        raise FileNotFoundError(f"{image_dir} does not exist")

    images = list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg"))

    if not images:
        raise ValueError("No images found for OCR")

    texts = []

    for image_path in images:
        print(f"OCR processing: {image_path.name}")

        processed = preprocess_image(image_path)
        if processed is None:
            continue

        config = "--oem 3 --psm 6"
        raw_text = pytesseract.image_to_string(processed, config=config)
        cleaned = clean_text(raw_text)

        if cleaned:
            texts.append(cleaned)

    return texts
