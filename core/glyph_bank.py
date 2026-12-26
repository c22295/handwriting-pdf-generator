"""Zero-OCR fixed-grid Personal Handwriting Sample Card & Personal Glyph Bank.

Generates a printable/tablet A4 sample card with 4 concentric-square fiducial markers
and 168 labeled writing boxes (0-9 x2, math/punctuation, a-z, A-Z, and 74 high-frequency
Chinese characters). Users fill the card by hand, upload a photo/screenshot, and the module
perspectively aligns it, extracts clean anti-aliased glyph alpha slices, normalizes
baseline/scale metrics, and persists a reusable PersonalGlyphBank.
"""
from __future__ import annotations

import io
import math
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import img2pdf
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .utils import load_image_rgb, read_json, save_image_rgb, write_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BANKS_ROOT = PROJECT_ROOT / "fonts" / "custom" / "glyph_banks"

# Canonical A4 layout at 200 DPI
CARD_W = 1654
CARD_H = 2339
GRID_COLS = 12
GRID_ROWS = 14
GRID_X0 = 122
GRID_Y0 = 220
GRID_X1 = 1532
GRID_Y1 = 2194
CELL_W = (GRID_X1 - GRID_X0) / float(GRID_COLS)  # ~117.5px
CELL_H = (GRID_Y1 - GRID_Y0) / float(GRID_ROWS)  # 141.0px
PROMPT_BAR_H = 32
WRITE_BOX_H = CELL_H - PROMPT_BAR_H
BASELINE_FRAC_IN_WRITE_BOX = 0.80  # relative to lower white writing box

# 4 concentric-square fiducial marker centers [TL, TR, BR, BL]
FIDUCIAL_CENTERS = np.array(
    [
        [100.0, 140.0],
        [1554.0, 140.0],
        [1554.0, 2240.0],
        [100.0, 2240.0],
    ],
    dtype=np.float32,
)
FIDUCIAL_OUTER = 64
FIDUCIAL_MIDDLE = 36
FIDUCIAL_INNER = 16

# Exactly 168 cells (12 x 14)
_DIGITS = list("0123456789") * 2  # 20 cells (2 variants per digit)
_SYMBOLS = list("+-=()/.,:;，。、：；（）→±×≤≥")  # 22 cells
_LOWER = list("abcdefghijklmnopqrstuvwxyz")  # 26 cells
_UPPER = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")  # 26 cells
_CJK_STR = (
    "的是在了一不有为与和这那"
    "可以由到对及或但若则因此"
    "所故而且也都就将把被用于"
    "从向给作进行清理传输连接"
    "网络数据分组地址端口协议"
    "需要提供保证确认重复时间"
    "均值"
)
# Deduplicate while preserving order and verify exact total
_CJK: List[str] = list(dict.fromkeys(_CJK_STR))
CARD_CHARS: List[str] = _DIGITS + _SYMBOLS + _LOWER + _UPPER + _CJK
assert len(_DIGITS) == 20
assert len(_SYMBOLS) == 22
assert len(_LOWER) == 26
assert len(_UPPER) == 26
assert len(_CJK) == 74, f"Expected 74 unique CJK chars, got {len(_CJK)}"
assert len(CARD_CHARS) == GRID_COLS * GRID_ROWS == 168

_DESCENDERS = set("gjpqy")
_PUNCT_SMALL = set(".,:;，。、：；")


def _cell_rect(row: int, col: int) -> Tuple[int, int, int, int]:
    """Return integer (x0, y0, x1, y1) of the cell outer frame."""
    x0 = int(round(GRID_X0 + col * CELL_W))
    x1 = int(round(GRID_X0 + (col + 1) * CELL_W))
    y0 = int(round(GRID_Y0 + row * CELL_H))
    y1 = int(round(GRID_Y0 + (row + 1) * CELL_H))
    return x0, y0, x1, y1


def _load_template_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        PROJECT_ROOT / "fonts" / "LXGWWenKai-Regular.ttf",
        PROJECT_ROOT / "fonts" / "JasonHandwriting1.ttf",
    ]
    for c in candidates:
        if c.exists():
            try:
                return ImageFont.truetype(str(c), size)
            except Exception:
                continue
    return ImageFont.load_default()


def _draw_fiducial(draw: ImageDraw.ImageDraw, cx: float, cy: float) -> None:
    for size, color in (
        (FIDUCIAL_OUTER, (15, 15, 18)),
        (FIDUCIAL_MIDDLE, (255, 255, 255)),
        (FIDUCIAL_INNER, (15, 15, 18)),
    ):
        half = size * 0.5
        draw.rectangle(
            [cx - half, cy - half, cx + half, cy + half],
            fill=color,
        )


def _draw_dashed_hline(draw: ImageDraw.ImageDraw, x0: int, x1: int, y: int, color: tuple[int, int, int]) -> None:
    x = x0
    while x < x1:
        draw.line([(x, y), (min(x1, x + 7), y)], fill=color, width=1)
        x += 13


def generate_sample_card_image() -> np.ndarray:
    """Generate the printable/tablet A4 sample card as RGB uint8 numpy array (2339x1654x3)."""
    img = Image.new("RGB", (CARD_W, CARD_H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    title_font = _load_template_font(34)
    sub_font = _load_template_font(21)
    label_font = _load_template_font(21)
    foot_font = _load_template_font(18)

    # Header instructions centered cleanly between top fiducials
    title = "个人手写风格样本卡（免 OCR 精准切字 · 168 格）"
    tb = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((CARD_W - (tb[2] - tb[0])) * 0.5, 86), title, font=title_font, fill=(24, 34, 52))

    sub = "请用深色笔在下方白格内自然书写对应字符（虚线为基准线，切勿遮挡四角方块定位点）"
    sb = draw.textbbox((0, 0), sub, font=sub_font)
    draw.text(((CARD_W - (sb[2] - sb[0])) * 0.5, 138), sub, font=sub_font, fill=(92, 106, 126))

    # Draw 4 concentric-square fiducial markers
    for cx, cy in FIDUCIAL_CENTERS:
        _draw_fiducial(draw, float(cx), float(cy))

    # Draw 12x14 grid
    border_col = (190, 210, 232)
    prompt_bg = (235, 240, 248)
    prompt_fg = (76, 92, 114)
    guide_col = (212, 224, 238)

    for idx, ch in enumerate(CARD_CHARS):
        r = idx // GRID_COLS
        c = idx % GRID_COLS
        x0, y0, x1, y1 = _cell_rect(r, c)
        bar_y1 = y0 + PROMPT_BAR_H
        # Prompt strip
        draw.rectangle([x0, y0, x1, bar_y1], fill=prompt_bg, outline=border_col, width=1)
        # Writing box
        draw.rectangle([x0, bar_y1, x1, y1], fill=(255, 255, 255), outline=border_col, width=1)
        # Faint dashed baseline guide
        y_base = int(round(bar_y1 + (y1 - bar_y1) * BASELINE_FRAC_IN_WRITE_BOX))
        _draw_dashed_hline(draw, x0 + 10, x1 - 10, y_base, guide_col)

        # Prompt label char centered in top strip
        cb = draw.textbbox((0, 0), ch, font=label_font)
        cw = cb[2] - cb[0]
        ch_h = cb[3] - cb[1]
        tx = x0 + (x1 - x0 - cw) * 0.5 - cb[0]
        ty = y0 + (PROMPT_BAR_H - ch_h) * 0.5 - cb[1]
        draw.text((tx, ty), ch, font=label_font, fill=prompt_fg)

    # Outer frame border
    draw.rectangle([GRID_X0, GRID_Y0, GRID_X1, GRID_Y1], outline=(156, 178, 204), width=2)

    footer = "提示：支持打印后拍照上传，也支持平板手写笔直接填完导出 PNG 上传；留空的格子会自动使用开源字库补齐。"
    fb = draw.textbbox((0, 0), footer, font=foot_font)
    draw.text(((CARD_W - (fb[2] - fb[0])) * 0.5, 2224), footer, font=foot_font, fill=(104, 116, 134))

    return np.array(img, dtype=np.uint8)


def generate_sample_card_png_bytes() -> bytes:
    arr = generate_sample_card_image()
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def generate_sample_card_pdf_bytes() -> bytes:
    png_bytes = generate_sample_card_png_bytes()
    return img2pdf.convert(png_bytes)


def _find_fiducial_candidates(gray: np.ndarray) -> List[Tuple[float, float, float]]:
    """Find concentric-square fiducial markers: list of (cx, cy, outer_area)."""
    h, w = gray.shape[:2]
    max_side = 1600.0
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        work = cv2.resize(gray, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    else:
        work = gray
    wh, ww = work.shape[:2]

    blur = cv2.GaussianBlur(work, (5, 5), 0)
    blk = max(21, (min(ww, wh) // 25) | 1)
    bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blk, 10)
    contours, hierarchy = cv2.findContours(bw, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) == 0:
        return []
    hier = hierarchy[0]
    min_outer_area = float(ww * wh) * 0.00025
    max_outer_area = float(ww * wh) * 0.03

    def _center_and_squareness(cnt: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
        area = abs(cv2.contourArea(cnt))
        if area < 10.0:
            return None
        x, y, cw, ch = cv2.boundingRect(cnt)
        if cw < 4 or ch < 4:
            return None
        aspect = cw / float(ch)
        if aspect < 0.62 or aspect > 1.62:
            return None
        m = cv2.moments(cnt)
        if abs(m["m00"]) < 1e-6:
            return None
        return m["m10"] / m["m00"], m["m01"] / m["m00"], area, float(max(cw, ch))

    candidates: List[Tuple[float, float, float]] = []
    for i, cnt in enumerate(contours):
        child = int(hier[i][2])
        if child < 0:
            continue
        outer = _center_and_squareness(cnt)
        if outer is None:
            continue
        ox, oy, o_area, o_dim = outer
        if o_area < min_outer_area or o_area > max_outer_area:
            continue
        # Search child contours (white middle ring) -> grandchild (inner black dot)
        c_idx = child
        matched = False
        while c_idx >= 0 and not matched:
            mid = _center_and_squareness(contours[c_idx])
            if mid is not None:
                mx, my, m_area, _ = mid
                m_ratio = m_area / max(o_area, 1.0)
                if 0.12 <= m_ratio <= 0.65 and math.hypot(mx - ox, my - oy) <= 0.22 * o_dim:
                    gc_idx = int(hier[c_idx][2])
                    while gc_idx >= 0:
                        inn = _center_and_squareness(contours[gc_idx])
                        if inn is not None:
                            ix, iy, i_area, _ = inn
                            i_ratio = i_area / max(m_area, 1.0)
                            if 0.06 <= i_ratio <= 0.60 and math.hypot(ix - ox, iy - oy) <= 0.22 * o_dim:
                                candidates.append((ox / scale, oy / scale, o_area / (scale * scale)))
                                matched = True
                                break
                        gc_idx = int(hier[gc_idx][0])
            c_idx = int(hier[c_idx][0])

    # Deduplicate overlapping detections (keep largest area)
    candidates.sort(key=lambda t: t[2], reverse=True)
    deduped: List[Tuple[float, float, float]] = []
    min_sep = min(w, h) * 0.03
    for cand in candidates:
        if all(math.hypot(cand[0] - d[0], cand[1] - d[1]) > min_sep for d in deduped):
            deduped.append(cand)
    return deduped


def _align_sample_card(rgb: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Align uploaded sample card to canonical (CARD_W, CARD_H) using 4 fiducials."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cands = _find_fiducial_candidates(gray)

    if len(cands) >= 4:
        mid_x, mid_y = w * 0.5, h * 0.5
        quadrants: Dict[str, List[Tuple[float, float, float]]] = {"tl": [], "tr": [], "br": [], "bl": []}
        for cx, cy, area in cands:
            if cx < mid_x and cy < mid_y:
                quadrants["tl"].append((cx, cy, area))
            elif cx >= mid_x and cy < mid_y:
                quadrants["tr"].append((cx, cy, area))
            elif cx >= mid_x and cy >= mid_y:
                quadrants["br"].append((cx, cy, area))
            else:
                quadrants["bl"].append((cx, cy, area))

        if all(len(v) > 0 for v in quadrants.values()):
            tl = min(quadrants["tl"], key=lambda p: p[0] + p[1])
            tr = max(quadrants["tr"], key=lambda p: p[0] - p[1])
            br = max(quadrants["br"], key=lambda p: p[0] + p[1])
            bl = min(quadrants["bl"], key=lambda p: p[0] - p[1])
            src_pts = np.array([[tl[0], tl[1]], [tr[0], tr[1]], [br[0], br[1]], [bl[0], bl[1]]], dtype=np.float32)
            if cv2.isContourConvex(src_pts.reshape(-1, 1, 2)) and abs(cv2.contourArea(src_pts)) > w * h * 0.15:
                H = cv2.getPerspectiveTransform(src_pts, FIDUCIAL_CENTERS)
                warped = cv2.warpPerspective(
                    rgb, H, (CARD_W, CARD_H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                )
                return warped, True

    # Fallback: resize flat template/screenshot directly to canonical size
    interp = cv2.INTER_AREA if max(w, h) > max(CARD_W, CARD_H) else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (CARD_W, CARD_H), interpolation=interp)
    return resized, False


def _extract_cell_glyph(
    cell_rgb: np.ndarray,
) -> Optional[Tuple[np.ndarray, int, int, int, int]]:
    """Extract clean ink alpha patch and ink bbox (bx0, by0, bx1, by1) relative to cell write box."""
    ch, cw = cell_rgb.shape[:2]
    if ch < 24 or cw < 24:
        return None
    gray = cv2.cvtColor(cell_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bg_L = float(np.percentile(gray, 85))
    if bg_L < 45.0:
        return None
    diff = np.clip(bg_L - gray, 0.0, 255.0)
    # Remove faint dashed baseline guide rows: only pixels noticeably darker than paper
    thr_hi = max(30.0, bg_L * 0.18)
    thr_lo = max(14.0, thr_hi * 0.45)

    core = (diff >= thr_hi).astype(np.uint8)
    if int(np.count_nonzero(core)) < 14:
        return None

    low = (diff >= thr_lo).astype(np.uint8)
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(low, connectivity=8)
    kept = np.zeros_like(low)
    for lbl in range(1, num_cc):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if area < 5:
            continue
        # Reject full-width horizontal or full-height vertical grid border fragments
        if bw >= cw * 0.85 and bh <= 5:
            continue
        if bh >= ch * 0.85 and bw <= 5:
            continue
        comp_mask = labels == lbl
        if int(np.count_nonzero(core[comp_mask])) >= 2:
            # Skip tiny isolated guide-dash segments right on the faint baseline row (low contrast)
            peak_c = float(diff[comp_mask].max())
            if area <= 18 and bw <= 10 and bh <= 3 and peak_c < bg_L * 0.25:
                continue
            kept[comp_mask] = 1

    total_ink = int(np.count_nonzero(kept))
    if total_ink < 18:
        return None

    ys, xs = np.nonzero(kept > 0)
    bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    pad = 3
    px0, py0 = max(0, bx0 - pad), max(0, by0 - pad)
    px1, py1 = min(cw, bx1 + pad), min(ch, by1 + pad)

    crop_diff = diff[py0:py1, px0:px1]
    crop_mask = kept[py0:py1, px0:px1].astype(np.float32)
    alpha = np.clip((crop_diff - thr_lo * 0.45) / max(bg_L * 0.55, 45.0), 0.0, 1.0)
    alpha = alpha * cv2.dilate(crop_mask, np.ones((3, 3), np.uint8))

    nz = alpha[alpha > 0.12]
    if len(nz) >= 10:
        p90 = float(np.percentile(nz, 90))
        if p90 > 0.15:
            alpha = np.clip(alpha * (0.94 / p90), 0.0, 1.0)
    return alpha.astype(np.float32), bx0, by0, bx1, by1


def _build_preview_grid(glyph_entries: List[Tuple[str, np.ndarray]], out_path: Path) -> None:
    """Render a neat contact sheet of up to 48 extracted personal glyphs."""
    sample = glyph_entries[:48]
    if not sample:
        save_image_rgb(out_path, np.full((120, 480, 3), 255, dtype=np.uint8))
        return
    cols = 12
    rows = max(1, math.ceil(len(sample) / cols))
    cw, ch = 68, 76
    canvas = Image.new("RGB", (cols * cw + 16, rows * ch + 16), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    lbl_font = _load_template_font(12)
    for i, (char, alpha) in enumerate(sample):
        r, c = divmod(i, cols)
        x0 = 8 + c * cw
        y0 = 8 + r * ch
        draw.rectangle([x0 + 2, y0 + 2, x0 + cw - 2, y0 + ch - 2], outline=(224, 231, 240), width=1)
        draw.text((x0 + 6, y0 + 3), char, font=lbl_font, fill=(100, 116, 139))
        ah, aw = alpha.shape[:2]
        if ah < 2 or aw < 2:
            continue
        sc = min((cw - 14) / float(aw), (ch - 26) / float(ah), 1.0)
        nw = max(2, int(round(aw * sc)))
        nh = max(2, int(round(ah * sc)))
        a_rs = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_AREA)
        g_u8 = np.clip((1.0 - a_rs * 0.92) * 255.0, 0, 255).astype(np.uint8)
        g_rgb = np.stack([g_u8, g_u8, g_u8], axis=2)
        px = x0 + (cw - nw) // 2
        py = y0 + 20 + (ch - 24 - nh) // 2
        canvas.paste(Image.fromarray(g_rgb), (px, py))
    save_image_rgb(out_path, np.array(canvas, dtype=np.uint8))


def extract_glyph_bank_from_card(
    image_path: str | Path,
    bank_id: Optional[str] = None,
    name: Optional[str] = None,
    banks_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Align a filled sample card, extract clean glyph alpha PNGs, and persist metadata."""
    root = Path(banks_root) if banks_root is not None else DEFAULT_BANKS_ROOT
    root.mkdir(parents=True, exist_ok=True)
    bid = bank_id or f"bank_{uuid.uuid4().hex[:8]}"
    bdir = root / bid
    gdir = bdir / "glyphs"
    gdir.mkdir(parents=True, exist_ok=True)

    rgb = load_image_rgb(image_path)
    aligned, used_fiducials = _align_sample_card(rgb)
    save_image_rgb(bdir / "aligned_card.png", aligned)

    raw_items: List[Dict[str, Any]] = []
    for idx, ch in enumerate(CARD_CHARS):
        r = idx // GRID_COLS
        c = idx % GRID_COLS
        x0, y0, x1, y1 = _cell_rect(r, c)
        wy0 = y0 + PROMPT_BAR_H + 6
        wy1 = y1 - 7
        wx0 = x0 + 9
        wx1 = x1 - 9
        cell_rgb = aligned[wy0:wy1, wx0:wx1]
        extracted = _extract_cell_glyph(cell_rgb)
        if extracted is None:
            continue
        alpha, bx0, by0, bx1, by1 = extracted
        y_base_rel = float((y1 - (y0 + PROMPT_BAR_H)) * BASELINE_FRAC_IN_WRITE_BOX - 6.0)
        raw_items.append(
            {
                "idx": idx,
                "char": ch,
                "alpha": alpha,
                "ink_w": float(bx1 - bx0),
                "ink_h": float(by1 - by0),
                "by0": float(by0),
                "y_base_rel": y_base_rel,
            }
        )

    if not raw_items:
        shutil.rmtree(bdir, ignore_errors=True)
        raise ValueError("未能从样本卡中识别到任何清晰字迹，请确认照片清晰、光线均匀且四角定位点未被遮挡")

    # Reference CJK height for consistent cross-character normalization
    cjk_heights = [it["ink_h"] for it in raw_items if ord(it["char"]) >= 0x2E80 and it["char"] not in _PUNCT_SMALL]
    ascii_heights = [it["ink_h"] for it in raw_items if it["char"].isalnum() and it["char"].isascii()]
    if len(cjk_heights) >= 3:
        ref_cjk_h = float(np.median(cjk_heights))
    elif ascii_heights:
        ref_cjk_h = float(np.median(ascii_heights)) * 1.15
    else:
        ref_cjk_h = 58.0
    ref_cjk_h = float(np.clip(ref_cjk_h, 24.0, 95.0))

    glyphs_map: Dict[str, List[Dict[str, Any]]] = {}
    preview_items: List[Tuple[str, np.ndarray]] = []
    for g_idx, it in enumerate(raw_items):
        ch = it["char"]
        alpha = it["alpha"]
        ink_w = max(4.0, it["ink_w"])
        ink_h = max(4.0, it["ink_h"])
        ah, aw = alpha.shape[:2]
        # Scale rel dims to the saved padded alpha PNG dimensions so scaling stays exact
        w_rel = float(np.clip(aw / ref_cjk_h, 0.18, 1.38))
        h_rel = float(np.clip(ah / ref_cjk_h, 0.18, 1.38))
        raw_base_frac = (it["y_base_rel"] - it["by0"]) / max(ink_h, 1.0)
        if ord(ch) >= 0x2E80 and ch not in _PUNCT_SMALL:
            base_frac = float(np.clip(raw_base_frac, 0.72, 0.98))
        elif ch in _PUNCT_SMALL:
            base_frac = float(np.clip(raw_base_frac, 0.15, 1.10))
        elif ch in _DESCENDERS:
            base_frac = float(np.clip(raw_base_frac, 0.55, 0.85))
        else:
            base_frac = float(np.clip(raw_base_frac, 0.65, 1.05))

        fname = f"glyph_{g_idx:03d}.png"
        a_u8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(a_u8, mode="L").save(str(gdir / fname))
        glyphs_map.setdefault(ch, []).append(
            {
                "file": fname,
                "w_rel": round(w_rel, 4),
                "h_rel": round(h_rel, 4),
                "baseline_y_frac": round(base_frac, 4),
            }
        )
        preview_items.append((ch, alpha))

    preview_path = bdir / "preview_grid.png"
    _build_preview_grid(preview_items, preview_path)

    display_name = (name or "").strip() or f"个人字形库 ({len(glyphs_map)} 字)"
    meta: Dict[str, Any] = {
        "bank_id": bid,
        "name": display_name,
        "char_count": len(glyphs_map),
        "variant_count": len(raw_items),
        "used_fiducials": bool(used_fiducials),
        "ref_cjk_h": round(ref_cjk_h, 2),
        "created_at": time.time(),
        "glyphs": glyphs_map,
    }
    write_json(bdir / "glyph_bank.json", meta)
    return {k: v for k, v in meta.items() if k != "glyphs"}


class PersonalGlyphBank:
    """In-memory runtime wrapper for a user's extracted personal glyph slices."""

    def __init__(self, bank_dir: Path, meta: Dict[str, Any]) -> None:
        self.bank_id: str = meta.get("bank_id", bank_dir.name)
        self.name: str = meta.get("name", self.bank_id)
        self.bank_dir = bank_dir
        self.glyphs_dir = bank_dir / "glyphs"
        self.char_count: int = int(meta.get("char_count", 0))
        self.variant_count: int = int(meta.get("variant_count", 0))
        self._entries: Dict[str, List[Dict[str, Any]]] = meta.get("glyphs", {})
        self._cache: Dict[str, np.ndarray] = {}

    def has_char(self, ch: str) -> bool:
        return bool(self._entries.get(ch))

    def _load_alpha(self, fname: str) -> Optional[np.ndarray]:
        if fname in self._cache:
            return self._cache[fname]
        fp = self.glyphs_dir / fname
        if not fp.exists():
            return None
        try:
            arr = np.array(Image.open(str(fp)).convert("L"), dtype=np.float32) / 255.0
            self._cache[fname] = arr
            return arr
        except Exception:
            return None

    def sample_glyph(
        self,
        ch: str,
        rng: np.random.Generator,
    ) -> Optional[Tuple[np.ndarray, float, float, float]]:
        variants = self._entries.get(ch)
        if not variants:
            return None
        idx = int(rng.integers(0, len(variants))) if len(variants) > 1 else 0
        v = variants[idx]
        alpha = self._load_alpha(v["file"])
        if alpha is None:
            return None
        return alpha, float(v["w_rel"]), float(v["h_rel"]), float(v["baseline_y_frac"])

    def char_advance(self, ch: str, font_size: float) -> float:
        variants = self._entries.get(ch)
        if not variants:
            return font_size * 0.6
        avg_w_rel = sum(float(v["w_rel"]) for v in variants) / float(len(variants))
        pad_factor = 1.04 if ord(ch) >= 0x2E80 else 1.12
        return max(font_size * 0.22, avg_w_rel * font_size * pad_factor)


def list_glyph_banks(banks_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    root = Path(banks_root) if banks_root is not None else DEFAULT_BANKS_ROOT
    if not root.exists():
        return []
    out: List[Dict[str, Any]] = []
    for d in sorted(root.iterdir()):
        mp = d / "glyph_bank.json"
        if not d.is_dir() or not mp.exists():
            continue
        try:
            meta = read_json(mp)
            out.append(
                {
                    "bank_id": meta.get("bank_id", d.name),
                    "name": meta.get("name", d.name),
                    "char_count": int(meta.get("char_count", 0)),
                    "variant_count": int(meta.get("variant_count", 0)),
                    "used_fiducials": bool(meta.get("used_fiducials", False)),
                    "created_at": meta.get("created_at", 0),
                    "preview_url": f"/api/glyph-banks/{meta.get('bank_id', d.name)}/preview.png",
                }
            )
        except Exception:
            continue
    out.sort(key=lambda x: x.get("created_at", 0), reverse=True)
    return out


def load_glyph_bank(bank_id: str, banks_root: Optional[Path] = None) -> Optional[PersonalGlyphBank]:
    if not bank_id or not bank_id.replace("-", "").replace("_", "").isalnum():
        return None
    root = Path(banks_root) if banks_root is not None else DEFAULT_BANKS_ROOT
    bdir = root / bank_id
    mp = bdir / "glyph_bank.json"
    if not mp.exists():
        return None
    try:
        meta = read_json(mp)
        return PersonalGlyphBank(bdir, meta)
    except Exception:
        return None


def delete_glyph_bank(bank_id: str, banks_root: Optional[Path] = None) -> bool:
    if not bank_id or not bank_id.replace("-", "").replace("_", "").isalnum():
        return False
    root = Path(banks_root) if banks_root is not None else DEFAULT_BANKS_ROOT
    bdir = root / bank_id
    if not bdir.exists():
        return False
    shutil.rmtree(bdir, ignore_errors=True)
    return True
