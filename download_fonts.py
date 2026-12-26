"""Best-effort downloader for open-source (SIL OFL) Chinese handwriting fonts."""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

FONTS_DIR = Path(__file__).resolve().parent / "fonts"

FONT_SOURCES = [
    (
        "ChenYuluoyan-2.0-Thin.ttf",
        "https://raw.githubusercontent.com/Chenyu-otf/chenyuluoyan_thin/main/ChenYuluoyan-2.0-Thin.ttf",
    ),
    (
        "JasonHandwriting1.ttf",
        "https://raw.githubusercontent.com/jasonhandwriting/JasonHandwriting/master/JasonHandwriting1.ttf",
    ),
    (
        "JasonHandwriting2.ttf",
        "https://raw.githubusercontent.com/jasonhandwriting/JasonHandwriting/master/JasonHandwriting2.ttf",
    ),
    (
        "JasonHandwriting3.ttf",
        "https://raw.githubusercontent.com/jasonhandwriting/JasonHandwriting/master/JasonHandwriting3.ttf",
    ),
    (
        "JasonHandwriting5.ttf",
        "https://raw.githubusercontent.com/jasonhandwriting/JasonHandwriting/master/JasonHandwriting5.ttf",
    ),
    (
        "LongCang-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/longcang/LongCang-Regular.ttf",
    ),
    (
        "ZhiMangXing-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/zhimangxing/ZhiMangXing-Regular.ttf",
    ),
    (
        "LiuJianMaoCao-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/liujianmaocao/LiuJianMaoCao-Regular.ttf",
    ),
    (
        "LXGWWenKai-Regular.ttf",
        "https://github.com/lxgw/LxgwWenKai/releases/latest/download/LXGWWenKai-Regular.ttf",
    ),
]


def is_valid_font(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 10_000:
        return False
    try:
        from fontTools.ttLib import TTFont

        font = TTFont(str(path), fontNumber=0, lazy=True)
        cmap = font.getBestCmap()
        font.close()
        return bool(cmap and len(cmap) > 100)
    except Exception:
        return False


def download_fonts() -> None:
    FONTS_DIR.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    for filename, url in FONT_SOURCES:
        dest = FONTS_DIR / filename
        if is_valid_font(dest):
            print(f"[SKIP] {filename} already exists and is valid.")
            ok_count += 1
            continue
        tmp = dest.with_suffix(".tmp")
        print(f"[GET ] {filename} <- {url}")
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0 (compatible; HandwritingPDF/1.0)"}
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
            tmp.write_bytes(data)
            if is_valid_font(tmp):
                if dest.exists():
                    dest.unlink()
                tmp.rename(dest)
                print(f"[ OK ] {filename} ({dest.stat().st_size / 1024 / 1024:.2f} MB)")
                ok_count += 1
            else:
                tmp.unlink(missing_ok=True)
                print(f"[FAIL] {filename}: downloaded file is not a valid TTF/OTF.")
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            print(f"[FAIL] {filename}: {exc}")
    print(f"Done. Valid bundled fonts available: {ok_count}/{len(FONT_SOURCES)}")


if __name__ == "__main__":
    download_fonts()
    sys.exit(0)
