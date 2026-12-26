"""Command-line interface for Universal Reference-Image Handwriting PDF Generator."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from core.handwriting_renderer import render_pages
from core.pdf_assembler import images_to_pdf, images_to_zip
from core.pdf_parser import parse_pdf
from core.style_analyzer import analyze_reference_image
from core.utils import write_json


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Imitate ANY handwriting reference image to render a PDF into handwritten images & output PDF."
    )
    parser.add_argument("--ref", required=True, help="Path to reference handwriting image (JPG/PNG)")
    parser.add_argument("--pdf", help="Path to input PDF file")
    parser.add_argument("--text", help="Path to UTF-8 text file (alternative to --pdf)")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--font-id", default=None, help="Optional font ID override")
    parser.add_argument("--no-background", action="store_true", help="Output pure paper without desk background")
    parser.add_argument("--stroke-scale", type=float, default=1.0, help="Stroke width multiplier (default 1.0)")
    parser.add_argument("--messiness", type=float, default=None, help="Handwriting jitter level 0.0-1.0")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    args = parser.parse_args()

    if not args.pdf and not args.text:
        print("Error: please specify either --pdf or --text", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Analyzing reference style: {args.ref}")
    profile = analyze_reference_image(args.ref, out_dir)
    print(
        f"      has_background={profile.has_background}, ruled={profile.has_ruled_lines}, "
        f"ink={profile.ink_color_hex}, stroke={profile.stroke_width_px}px, "
        f"font_size={profile.font_size_px}px, matched_font={profile.font_name}"
    )

    if args.pdf:
        print(f"[2/4] Parsing PDF: {args.pdf}")
        doc = parse_pdf(args.pdf)
        text = doc.text
        print(f"      source_pages={doc.source_pages}, chars={doc.char_count}, paras={doc.paragraph_count}")
    else:
        print(f"[2/4] Reading text file: {args.text}")
        text = Path(args.text).read_text(encoding="utf-8")

    overrides = {
        "keep_background": not args.no_background and profile.has_background,
        "stroke_scale": args.stroke_scale,
    }
    if args.font_id:
        overrides["font_id"] = args.font_id
    if args.messiness is not None:
        overrides["messiness"] = args.messiness

    print("[3/4] Rendering handwritten pages...")
    results = render_pages(
        text=text,
        style=profile,
        output_dir=out_dir,
        overrides=overrides,
        base_seed=args.seed,
        progress_cb=lambda cur, tot, msg: print(f"      {msg}"),
    )

    print("[4/4] Assembling final PDF and ZIP...")
    img_paths = [r.path for r in results]
    pdf_path = images_to_pdf(img_paths, out_dir / "handwriting_output.pdf")
    zip_path = images_to_zip(img_paths, out_dir / "handwriting_pages.zip")
    write_json(
        out_dir / "job_meta.json",
        {
            "pages": [r.to_dict() for r in results],
            "pdf_path": str(pdf_path),
            "zip_path": str(zip_path),
            "overrides": overrides,
        },
    )
    print(f"Done! Generated {len(results)} page(s).")
    print(f"  PDF: {pdf_path}")
    print(f"  ZIP: {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
