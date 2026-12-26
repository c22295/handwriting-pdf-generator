"""Utility helpers for Unicode-safe image I/O, color conversions, and JSON safety."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Load an image as an HxWx3 uint8 RGB numpy array, honoring EXIF orientation.

    Uses Pillow instead of cv2.imread so Windows Unicode paths (e.g. d:\\手写字体) always work.
    """
    with Image.open(str(path)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        return np.array(img, dtype=np.uint8)


def save_image_rgb(path: str | Path, arr: np.ndarray, quality: int = 95) -> Path:
    """Save an HxWx3 uint8 RGB numpy array (or grayscale HxW) using Pillow.

    Unicode-safe on Windows.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr_u8)
    ext = out_path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        img.save(str(out_path), format="JPEG", quality=quality, subsampling=0)
    elif ext == ".webp":
        img.save(str(out_path), format="WEBP", quality=quality)
    else:
        img.save(str(out_path), format="PNG")
    return out_path


def rgb_to_bgr(arr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(arr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def rgb_to_lab(arr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)


def rgb_to_gray(arr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)


def rgb_to_hex(rgb: list[int] | tuple[int, int, int]) -> str:
    r, g, b = (int(np.clip(c, 0, 255)) for c in rgb[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_rgb(hex_color: str) -> list[int]:
    s = hex_color.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", s):
        return [32, 32, 36]
    return [int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)]


def to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays and Paths to plain JSON-serializable types."""
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return 0.0 if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_json(path: str | Path, data: Any) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(to_json_safe(data), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
