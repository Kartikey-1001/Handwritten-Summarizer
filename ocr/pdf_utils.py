from pathlib import Path
from pdf2image import convert_from_path


def pdf_to_images(pdf_path: Path, output_dir: Path):


    output_dir.mkdir(parents=True, exist_ok=True)

    images = convert_from_path(
        pdf_path,
        dpi=300,
    )

    for i, image in enumerate(images):
        image_path = output_dir / f"{pdf_path.stem}_page_{i + 1}.png"
        image.save(image_path, format="PNG")
