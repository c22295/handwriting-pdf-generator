"""Assemble generated page images into a final PDF and downloadable ZIP archive."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import List

import img2pdf
from PIL import Image


def images_to_pdf(image_paths: List[str | Path], output_pdf_path: str | Path) -> Path:
    """Compile ordered page images into a single crisp PDF matching each page's exact ratio."""
    if not image_paths:
        raise ValueError("没有可汇总的页面图片")
    out_path = Path(output_pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert to high-quality JPEG bytes (fast, reasonable file size, exact RGB colors, no alpha issues)
    img_bytes_list: List[bytes] = []
    for p in image_paths:
        with Image.open(str(p)) as im:
            rgb = im.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=93, subsampling=0)
            img_bytes_list.append(buf.getvalue())

    try:
        pdf_bytes = img2pdf.convert(img_bytes_list)
        out_path.write_bytes(pdf_bytes)
    except Exception:
        # Fallback to Pillow multi-page PDF saver
        pil_images = [Image.open(str(p)).convert("RGB") for p in image_paths]
        try:
            pil_images[0].save(
                str(out_path),
                format="PDF",
                save_all=True,
                append_images=pil_images[1:],
                resolution=150.0,
            )
        finally:
            for im in pil_images:
                im.close()
    return out_path


def images_to_zip(image_paths: List[str | Path], output_zip_path: str | Path) -> Path:
    """Package all generated page images into a single ZIP file."""
    out_path = Path(output_zip_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(out_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in image_paths:
            fp = Path(p)
            if fp.exists():
                zf.write(str(fp), arcname=fp.name)
    return out_path
