"""High-realism handwriting & formula renderer with supersampled organic glyph jitter,
stroke-width calibration, physical ink blending, and perspective compositing onto reference photo.
"""
from __future__ import annotations

import io
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from .font_manager import FontChain, get_font_manager
from .glyph_bank import PersonalGlyphBank, load_glyph_bank
from .math_renderer import has_fraction, render_handwritten_math
from .style_analyzer import StyleProfile
from .utils import hex_to_rgb, load_image_rgb, rgb_to_lab, save_image_rgb

# Punctuation that should not start a wrapped line (Chinese + ASCII)
_NO_LINE_START = set("，。！？；：、）】》」』”’.,!?;:)]}%‰°")
_NO_LINE_END = set("（【《「『“‘([{" )

# Tokenization regex for $$block$$, $inline$, ^{sup}, _{sub}, and normal runs
_TOKEN_RE = re.compile(
    r"(\$\$[\s\S]+?\$\$|\$[^$\n]+?\$|\^\{[^{}]+\}|_\{[^{}]+\}|[^\$\^_]+|[\$\^_])"
)


@dataclass
class Token:
    kind: str  # "char", "space", "sup", "sub", "math_inline", "math_block"
    text: str


@dataclass
class PageResult:
    page_num: int
    filename: str
    path: str
    text: str
    seed: int
    width: int
    height: int
    paper_index: int = 0
    paper_id: str = "primary"

    def to_dict(self) -> dict:
        return asdict(self)


def _tokenize_paragraph(paragraph: str) -> List[Token]:
    tokens: List[Token] = []
    for m in _TOKEN_RE.finditer(paragraph):
        s = m.group(0)
        if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
            expr = s[2:-2].strip()
            if expr:
                tokens.append(Token("math_block", expr))
        elif s.startswith("$") and s.endswith("$") and len(s) > 2:
            expr = s[1:-1].strip()
            if expr:
                tokens.append(Token("math_inline", expr))
        elif s.startswith("^{") and s.endswith("}"):
            tokens.append(Token("sup", s[2:-1]))
        elif s.startswith("_{") and s.endswith("}"):
            tokens.append(Token("sub", s[2:-1]))
        else:
            for ch in s:
                if ch == "\t":
                    tokens.extend([Token("space", " "), Token("space", " ")])
                elif ch == " ":
                    tokens.append(Token("space", " "))
                else:
                    tokens.append(Token("char", ch))
    return tokens


def _render_latex_alpha(expr: str, font_size_px: float, scale: int = 2) -> Optional[np.ndarray]:
    """Render a LaTeX math expression via matplotlib mathtext into a 2D float32 alpha mask (0..1)."""
    expr_clean = expr.strip()
    if not expr_clean:
        return None
    dpi = 150
    pt_size = max(8.0, (font_size_px * scale) * 72.0 / dpi * 1.05)
    try:
        fig = plt.figure(figsize=(0.1, 0.1), dpi=dpi)
        fig.patch.set_alpha(0.0)
        with plt.rc_context(
            {
                "mathtext.fontset": "stix",
                "mathtext.default": "it",
                "text.parse_math": True,
            }
        ):
            t = fig.text(0.0, 0.0, f"${expr_clean}$", fontsize=pt_size, color="black")
            fig.canvas.draw()
            buf = io.BytesIO()
            fig.savefig(
                buf,
                format="png",
                dpi=dpi,
                transparent=True,
                bbox_inches="tight",
                pad_inches=0.06,
            )
        plt.close(fig)
        buf.seek(0)
        with Image.open(buf) as im:
            rgba = np.array(im.convert("RGBA"), dtype=np.float32)
        alpha = rgba[:, :, 3] / 255.0
        # Crop tight vertically & horizontally with small padding
        ys, xs = np.nonzero(alpha > 0.04)
        if len(ys) == 0:
            return None
        y0, y1 = max(0, ys.min() - 4), min(alpha.shape[0], ys.max() + 5)
        x0, x1 = max(0, xs.min() - 4), min(alpha.shape[1], xs.max() + 5)
        return alpha[y0:y1, x0:x1]
    except Exception:
        try:
            plt.close("all")
        except Exception:
            pass
        return None


def _adjust_stroke_width(alpha_2x: np.ndarray, delta_px_2x: float) -> np.ndarray:
    """Adjust glyph stroke width smoothly at 2x resolution while keeping core ink solid & dark."""
    if abs(delta_px_2x) < 0.16:
        return np.clip(alpha_2x, 0.0, 1.0).astype(np.float32)
    delta = float(np.clip(delta_px_2x, -1.4, 0.90))
    rad = max(0.0, abs(delta) * 0.5)
    k_int = int(math.floor(rad))
    frac = rad - k_int
    out = alpha_2x.copy()
    op = cv2.dilate if delta > 0 else cv2.erode

    if k_int >= 1:
        ksize = 2 * k_int + 1
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        out = op(out, se)
    if frac > 0.05:
        se1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        morphed = op(out, se1)
        out = out * (1.0 - frac) + morphed * frac
    if delta < 0:
        # Keep hairlines connected, tighten soft halo edges, and renormalize core darkness
        out = np.maximum(out, alpha_2x * 0.25)
        gamma = 1.0 + min(0.28, abs(delta) * 0.16)
        out = np.power(np.clip(out, 0.0, 1.0), gamma)
        peak = float(out.max())
        if peak > 0.25:
            out = np.clip(out / min(1.0, peak * 1.05), 0.0, 1.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_organic_warp_and_slant(
    alpha: np.ndarray,
    slant_deg: float,
    rotate_deg: float,
    warp_amp: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply subtle elastic hand-jitter, global slant shear, and rotation to a glyph alpha mask."""
    h, w = alpha.shape
    pad = max(6, int(round(max(h, w) * 0.20)) + 4)
    padded = np.pad(alpha, ((pad, pad), (pad, pad)), mode="constant", constant_values=0.0)
    ph, pw = padded.shape

    # Combined affine transform (shear + rotation around center)
    cx, cy = pw * 0.5, ph * 0.5
    rot_m = cv2.getRotationMatrix2D((cx, cy), -rotate_deg, 1.0)
    shear_x = -math.tan(math.radians(np.clip(slant_deg, -18.0, 18.0)))
    shear_m = np.array([[1.0, shear_x, -shear_x * cy], [0.0, 1.0, 0.0]], dtype=np.float32)
    # Compose shear * rot
    rot_3 = np.vstack([rot_m, [0.0, 0.0, 1.0]])
    shear_3 = np.vstack([shear_m, [0.0, 0.0, 1.0]])
    comb = (shear_3 @ rot_3)[:2, :].astype(np.float32)

    warped = cv2.warpAffine(
        padded, comb, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )

    # Low-frequency smooth elastic deformation so repeated glyphs never look cloned
    if warp_amp > 0.05:
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        fx = rng.uniform(0.05, 0.11)
        fy = rng.uniform(0.05, 0.11)
        px1, px2 = rng.uniform(0, 2 * math.pi, size=2)
        py1, py2 = rng.uniform(0, 2 * math.pi, size=2)
        dx = (warp_amp * (0.65 * np.sin(yy * fx + px1) + 0.35 * np.cos(xx * fy + px2))).astype(np.float32)
        dy = (warp_amp * (0.65 * np.cos(xx * fx + py1) + 0.35 * np.sin(yy * fy + py2))).astype(np.float32)
        warped = cv2.remap(
            warped,
            (xx + dx).astype(np.float32),
            (yy + dy).astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

    return np.clip(warped, 0.0, 1.0)


def _apply_ink_pressure(alpha: np.ndarray, rng: np.random.Generator, strength: float = 0.18) -> np.ndarray:
    """Apply smooth 2D multiplicative pressure/flow variation across a glyph or formula."""
    h, w = alpha.shape
    gh, gw = max(2, min(6, h // 12 + 2)), max(2, min(6, w // 12 + 2))
    noise = rng.uniform(1.0 - strength, 1.0, size=(gh, gw)).astype(np.float32)
    pressure = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    pressure = np.clip(pressure, 0.72, 1.0)
    return alpha * pressure


def _measure_char_advance(
    ch: str,
    chain: FontChain,
    font_size: float,
    glyph_bank: Optional[PersonalGlyphBank] = None,
) -> float:
    if glyph_bank is not None and glyph_bank.has_char(ch):
        return glyph_bank.char_advance(ch, font_size)
    if ch == " ":
        return font_size * 0.34
    pil_font, _ = chain.resolve(ch, int(round(font_size)))
    try:
        adv = pil_font.getlength(ch)
    except Exception:
        bbox = pil_font.getbbox(ch)
        adv = (bbox[2] - bbox[0]) if bbox else font_size * 0.6
    # Ensure slightly cramped punctuation/ASCII still looks airy in handwriting
    if ord(ch) > 127:
        return max(float(adv) * 0.98, font_size * 0.42)
    return max(float(adv) * 1.04, font_size * 0.18)


def _is_cjk_char(ch: str) -> bool:
    return ord(ch) >= 0x2E80


def _merge_config(style: StyleProfile, overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    ov = overrides or {}
    font_size = float(ov.get("font_size_px") or style.font_size_px)
    line_spacing = float(ov.get("line_spacing_px") or style.line_spacing_px)
    # Guard if user changed font size without line spacing: scale nicely if not ruled
    if "font_size_px" in ov and "line_spacing_px" not in ov and not style.has_ruled_lines:
        ratio = style.line_spacing_px / max(style.font_size_px, 1.0)
        line_spacing = font_size * max(1.3, ratio)

    stroke_scale = float(ov.get("stroke_scale", 1.0))
    target_stroke_px = float(np.clip(style.stroke_width_px * stroke_scale, 0.9, 9.0))

    ink_hex = ov.get("ink_color_hex") or style.ink_color_hex
    ink_rgb = hex_to_rgb(ink_hex) if ov.get("ink_color_hex") else list(style.ink_color_rgb)

    messiness = float(np.clip(ov.get("messiness", style.messiness), 0.0, 1.0))
    slant_deg = float(np.clip(ov.get("slant_deg", style.slant_deg), -15.0, 15.0))
    ink_opacity = float(np.clip(ov.get("ink_opacity", style.ink_opacity), 0.45, 0.98))
    cursiveness = float(np.clip(getattr(style, "cursiveness", 0.6), 0.0, 1.0))
    char_aspect_x = float(np.clip(getattr(style, "char_aspect_x", 1.0), 0.85, 1.2))
    default_ls_ratio = float(np.clip(getattr(style, "letter_spacing_ratio", -0.10), -0.22, 0.15))
    default_letter_spacing = round(default_ls_ratio * font_size, 2)

    return {
        "font_id": ov.get("font_id") or style.font_id,
        "font_size_px": float(np.clip(font_size, 18.0, 96.0)),
        "line_spacing_px": float(np.clip(line_spacing, 24.0, 160.0)),
        "margin_left_px": float(ov.get("margin_left_px", style.margin_left_px)),
        "margin_right_px": float(ov.get("margin_right_px", style.margin_right_px)),
        "margin_top_px": float(ov.get("margin_top_px", style.margin_top_px)),
        "margin_bottom_px": float(ov.get("margin_bottom_px", style.margin_bottom_px)),
        "stroke_scale": stroke_scale,
        "target_stroke_px": target_stroke_px,
        "ink_color_rgb": ink_rgb,
        "ink_opacity": ink_opacity,
        "slant_deg": slant_deg,
        "messiness": messiness,
        "cursiveness": cursiveness,
        "char_aspect_x": char_aspect_x,
        "letter_spacing": float(ov.get("letter_spacing", default_letter_spacing)),
        "keep_background": bool(ov.get("keep_background", style.has_background)),
        "multi_page_variation": bool(ov.get("multi_page_variation", True)),
        "auto_fit_pages": bool(ov.get("auto_fit_pages", True)),
        "glyph_bank_id": ov.get("glyph_bank_id") or None,
        "snap_ruled_lines": bool(ov.get("snap_ruled_lines", style.has_ruled_lines)),
    }


def _compute_per_row_paper_bounds(
    clean_paper_rgb: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pixel-level true paper left/right boundaries per row plus clean paper mask.

    Handles torn edges, slight paper curl, and diagonal desk wedges intruding into corners.
    Returns (left_edges[H], right_edges[H], paper_mask[H, W]).
    """
    h, w = clean_paper_rgb.shape[:2]
    lab = rgb_to_lab(clean_paper_rgb).astype(np.float32)

    cy0, cy1 = int(h * 0.30), int(h * 0.70)
    cx0, cx1 = int(w * 0.30), int(w * 0.70)
    center = lab[cy0:cy1, cx0:cx1].reshape(-1, 3)
    l_cut = float(np.percentile(center[:, 0], 35))
    bright = center[center[:, 0] >= l_cut]
    if len(bright) < 50:
        bright = center
    ref_L, ref_a, ref_b = (float(v) for v in np.median(bright, axis=0))

    dL = lab[:, :, 0] - ref_L
    ch = np.hypot(lab[:, :, 1] - ref_a, lab[:, :, 2] - ref_b)
    desk_raw = (ch > 7.5) | (dL < -82.0) | ((dL < -48.0) & (ch > 4.8))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    desk_u8 = cv2.morphologyEx(desk_raw.astype(np.uint8) * 255, cv2.MORPH_OPEN, k)
    desk_u8 = cv2.morphologyEx(desk_u8, cv2.MORPH_CLOSE, k)
    # Keep ONLY desk components genuinely touching the left or right image borders
    num_lbl, labels = cv2.connectedComponents(desk_u8, connectivity=8)
    border_desk_mask = np.zeros((h, w), dtype=np.uint8)
    if num_lbl > 1:
        edge_labels = set(np.unique(labels[:, 0]).tolist()) | set(np.unique(labels[:, -1]).tolist())
        edge_labels.discard(0)
        if edge_labels:
            border_desk_mask = np.isin(labels, list(edge_labels)).astype(np.uint8) * 255
    paper_mask = (border_desk_mask == 0).astype(np.uint8) * 255

    n_bands = 32
    band_edges_y = np.linspace(0, h, n_bands + 1).astype(int)
    band_centers = np.zeros(n_bands, dtype=np.float32)
    band_left = np.zeros(n_bands, dtype=np.float32)
    band_right = np.full(n_bands, float(w - 1), dtype=np.float32)

    run_len = 12
    scan_l_max = max(run_len + 1, int(w * 0.22))
    scan_r_min = min(w - run_len - 1, int(w * 0.78))
    kernel_1d = np.ones(run_len, dtype=np.float32) / float(run_len)

    for b in range(n_bands):
        y0 = int(band_edges_y[b])
        y1 = max(y0 + 1, int(band_edges_y[b + 1]))
        band_centers[b] = 0.5 * (y0 + y1)
        col_ratio = (paper_mask[y0:y1, :] > 0).mean(axis=0).astype(np.float32)
        run_ratio = np.convolve(col_ratio, kernel_1d, mode="valid")

        # Left edge: first contiguous 12px window with >= 70% paper
        l_idx = 0
        for x in range(0, min(scan_l_max, len(run_ratio))):
            if run_ratio[x] >= 0.70:
                l_idx = x
                break
        else:
            l_idx = 0

        # Right edge: last contiguous 12px window with >= 70% paper
        r_idx = w - 1
        max_start = len(run_ratio) - 1
        for x in range(max_start, max(-1, scan_r_min - run_len), -1):
            if run_ratio[x] >= 0.70:
                r_idx = x + run_len - 1
                break

        if r_idx - l_idx < w * 0.55:
            l_idx, r_idx = 0, w - 1
        band_left[b] = float(l_idx)
        band_right[b] = float(r_idx)

    ys_all = np.arange(h, dtype=np.float32)
    left_edges = np.interp(ys_all, band_centers, band_left).astype(np.float32)
    right_edges = np.interp(ys_all, band_centers, band_right).astype(np.float32)
    min_span = float(w) * 0.55
    bad = (right_edges - left_edges) < min_span
    if np.any(bad):
        left_edges[bad] = 0.0
        right_edges[bad] = float(w - 1)
    return left_edges, right_edges, paper_mask


def _layout_into_pages(
    text: str,
    style: StyleProfile,
    cfg: Dict[str, Any],
    chain: FontChain,
    seed: int = 1337,
    paper_bounds: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    glyph_bank: Optional[PersonalGlyphBank] = None,
) -> List[List[Tuple[float, List[Tuple[Token, float]]]]]:
    """Wrap text into lines and paginate into pages.

    Each page is a list of lines; each line is (baseline_y, [(token, width_px), ...]).
    """
    paper_w, paper_h = style.paper_width, style.paper_height
    ml, mr = cfg["margin_left_px"], cfg["margin_right_px"]
    mt, mb = cfg["margin_top_px"], cfg["margin_bottom_px"]
    fs = cfg["font_size_px"]
    ls = cfg["line_spacing_px"]
    extra_space = cfg["letter_spacing"]
    mess = cfg["messiness"]
    vary = bool(cfg["multi_page_variation"])

    eff_ml, eff_mr = ml, mr
    if paper_bounds is not None:
        left_edges, right_edges, _ = paper_bounds
        y0_a = max(0, min(paper_h - 2, int(round(mt))))
        y1_a = max(y0_a + 1, min(paper_h, int(round(paper_h - mb))))
        pad_in_l = max(14.0, paper_w * 0.018)
        pad_in_r = max(18.0, paper_w * 0.022)
        eff_ml = max(ml, float(np.percentile(left_edges[y0_a:y1_a], 85)) + pad_in_l)
        eff_mr = max(mr, paper_w - float(np.percentile(right_edges[y0_a:y1_a], 15)) + pad_in_r)

    drift_guard = (14.0 if vary else 6.0) + 6.0 * mess + fs * 0.35
    usable_w = max(180.0, paper_w - eff_ml - eff_mr - drift_guard)

    # Build available vertical line baselines per page
    baselines: List[float] = []
    if cfg["snap_ruled_lines"] and style.has_ruled_lines and style.ruled_spacing_px >= 14.0:
        sp = style.ruled_spacing_px
        y = style.ruled_first_y
        while y < mt + fs * 0.6:
            y += sp
        while y <= paper_h - mb:
            baselines.append(y - sp * 0.14)  # sit neatly slightly above the ruled line
            y += sp
    if not baselines:
        y = mt + fs * 0.95
        while y <= paper_h - mb:
            baselines.append(y)
            y += ls
    if not baselines:
        baselines = [mt + fs * 0.95]

    max_lines = len(baselines)
    math_cache: Dict[str, Tuple[float, float]] = {}

    def token_width(tok: Token) -> float:
        if tok.kind == "space":
            return max(fs * 0.22, fs * 0.30 + extra_space * 0.35)
        if tok.kind == "char":
            base_adv = _measure_char_advance(tok.text, chain, fs, glyph_bank=glyph_bank) * max(
                1.0, 1.0 + (cfg["char_aspect_x"] - 1.0) * 0.75
            )
            if _is_cjk_char(tok.text):
                return max(fs * 0.62, base_adv + extra_space)
            # Keep ASCII letters/digits/acronyms brisk yet legible (never mashed together)
            ascii_delta = extra_space * 0.22 if extra_space < 0 else extra_space * 0.6
            return max(base_adv * 0.85, base_adv + ascii_delta)
        if tok.kind in {"sup", "sub"}:
            sub_fs = fs * 0.60
            return sum(_measure_char_advance(c, chain, sub_fs, glyph_bank=glyph_bank) for c in tok.text) + 1.5
        if tok.kind in {"math_inline", "math_block"}:
            key = f"{tok.kind}:{tok.text}"
            if key not in math_cache:
                hw_res = render_handwritten_math(
                    expr=tok.text,
                    chain=chain,
                    glyph_render_fn=lambda *a, **kw: _render_glyph_patch(*a, glyph_bank=glyph_bank, **kw),
                    font_size=fs,
                    target_stroke_px=cfg["target_stroke_px"],
                    slant_deg=cfg["slant_deg"],
                    messiness=cfg["messiness"],
                    char_aspect_x=cfg["char_aspect_x"],
                    rng=np.random.default_rng(77),
                    is_block=(tok.kind == "math_block"),
                )
                if hw_res is not None:
                    patch_m, _ = hw_res
                    math_cache[key] = (float(patch_m.shape[1]), float(patch_m.shape[0]))
                else:
                    scale_f = fs * (1.10 if tok.kind == "math_block" else 0.96)
                    alpha_2x = _render_latex_alpha(tok.text, scale_f, scale=2)
                    if alpha_2x is not None:
                        pad = max(6, int(round(max(alpha_2x.shape) * 0.20)) + 4)
                        w1 = (alpha_2x.shape[1] + pad * 1.4) / 2.0
                        h1 = (alpha_2x.shape[0] + pad * 1.4) / 2.0
                        math_cache[key] = (float(w1), float(h1))
                    else:
                        w_fb = sum(_measure_char_advance(c, chain, fs, glyph_bank=glyph_bank) for c in tok.text)
                        math_cache[key] = (w_fb, fs)
            return math_cache[key][0] + fs * 0.20
        return fs * 0.5

    # Wrap all paragraphs into logical lines, tracking explicit paragraph boundaries
    wrapped_lines: List[List[Tuple[Token, float]]] = []
    is_para_start: List[bool] = []
    paragraphs = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    for p_idx, para in enumerate(paragraphs):
        if not para.strip():
            # Preserve intentional blank lines (compact spacer on unruled paper)
            if wrapped_lines and len(wrapped_lines[-1]) > 0:
                wrapped_lines.append([])
                is_para_start.append(False)
            continue
        p_start_idx = len(wrapped_lines)
        tokens = _tokenize_paragraph(para.strip())
        cur_line: List[Tuple[Token, float]] = []
        cur_w = 0.0

        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok.kind == "math_block":
                if cur_line:
                    wrapped_lines.append(cur_line)
                    cur_line = []
                    cur_w = 0.0
                tw = token_width(tok)
                wrapped_lines.append([(tok, tw)])
                i += 1
                continue

            # Keep ASCII word runs together when wrapping
            if tok.kind == "char" and tok.text.isascii() and (tok.text.isalnum() or tok.text in "._-/'"):
                j = i
                word_items: List[Tuple[Token, float]] = []
                word_w = 0.0
                while (
                    j < len(tokens)
                    and tokens[j].kind == "char"
                    and tokens[j].text.isascii()
                    and (tokens[j].text.isalnum() or tokens[j].text in "._-/'")
                ):
                    tw = token_width(tokens[j])
                    word_items.append((tokens[j], tw))
                    word_w += tw
                    j += 1
                # Include trailing inline sup/sub attached to this word
                while j < len(tokens) and tokens[j].kind in {"sup", "sub"}:
                    tw = token_width(tokens[j])
                    word_items.append((tokens[j], tw))
                    word_w += tw
                    j += 1
                # Allow long ASCII runs (URLs, IPs, long code tokens) to break after natural delimiters
                if cur_line and cur_w + word_w > usable_w and word_w < usable_w * 0.25:
                    wrapped_lines.append(cur_line)
                    cur_line = []
                    cur_w = 0.0
                _break_delims = set("/,:;=-+).")
                if cur_w + word_w > usable_w and word_w >= usable_w * 0.25:
                    chunk: List[Tuple[Token, float]] = []
                    chunk_w = 0.0
                    for idx_it, item in enumerate(word_items):
                        chunk.append(item)
                        chunk_w += item[1]
                        is_delim = item[0].kind == "char" and item[0].text in _break_delims
                        is_last = idx_it == len(word_items) - 1
                        if cur_line and cur_w + chunk_w > usable_w:
                            wrapped_lines.append(cur_line)
                            cur_line = []
                            cur_w = 0.0
                        if is_delim or is_last:
                            for ch_it in chunk:
                                if cur_line and cur_w + ch_it[1] > usable_w:
                                    wrapped_lines.append(cur_line)
                                    cur_line = []
                                    cur_w = 0.0
                                cur_line.append(ch_it)
                                cur_w += ch_it[1]
                            chunk = []
                            chunk_w = 0.0
                else:
                    for item in word_items:
                        if cur_line and cur_w + item[1] > usable_w:
                            wrapped_lines.append(cur_line)
                            cur_line = []
                            cur_w = 0.0
                        cur_line.append(item)
                        cur_w += item[1]
                i = j
                continue

            tw = token_width(tok)
            if cur_line and cur_w + tw > usable_w:
                # Avoid orphaned leading punctuation (keep consecutive closing punctuation together, e.g. ）；)
                if tok.kind == "char" and tok.text in _NO_LINE_START:
                    while i < len(tokens) and tokens[i].kind == "char" and tokens[i].text in _NO_LINE_START:
                        t_p = tokens[i]
                        cur_line.append((t_p, token_width(t_p)))
                        i += 1
                    wrapped_lines.append(cur_line)
                    cur_line = []
                    cur_w = 0.0
                    continue
                # Avoid leaving opening bracket at line end
                moved: List[Tuple[Token, float]] = []
                if (
                    len(cur_line) >= 2
                    and cur_line[-1][0].kind == "char"
                    and cur_line[-1][0].text in _NO_LINE_END
                ):
                    moved.append(cur_line.pop())
                wrapped_lines.append(cur_line)
                cur_line = moved
                cur_w = sum(it[1] for it in cur_line)
                if tok.kind == "space":
                    i += 1
                    continue
            cur_line.append((tok, tw))
            cur_w += tw
            i += 1

        if cur_line:
            wrapped_lines.append(cur_line)
        for li in range(p_start_idx, len(wrapped_lines)):
            is_para_start.append(li == p_start_idx)

    # Trim leading/trailing blank lines
    while wrapped_lines and not wrapped_lines[0]:
        wrapped_lines.pop(0)
        is_para_start.pop(0)
    while wrapped_lines and not wrapped_lines[-1]:
        wrapped_lines.pop()
        is_para_start.pop()
    if not wrapped_lines:
        wrapped_lines = [[]]
        is_para_start = [True]

    # Paginate cleanly across pages
    pages: List[List[Tuple[float, List[Tuple[Token, float]]]]] = []
    idx = 0
    if cfg["snap_ruled_lines"] and style.has_ruled_lines:
        while idx < len(wrapped_lines):
            page_lines: List[Tuple[float, List[Tuple[Token, float]]]] = []
            line_slot = 0
            while line_slot < max_lines and idx < len(wrapped_lines):
                ln = wrapped_lines[idx]
                if line_slot == 0 and not ln and idx < len(wrapped_lines) - 1:
                    idx += 1
                    continue
                page_lines.append((baselines[line_slot], ln))
                idx += 1
                line_slot += 1
            pages.append(page_lines)
    else:
        # Compact hand-spaced vertical cursor on unruled paper with per-page line-spacing & margin variation
        layout_rng = np.random.default_rng(seed)
        mess_v = cfg["messiness"]
        vary = bool(cfg["multi_page_variation"])
        y_max = paper_h - mb
        while idx < len(wrapped_lines):
            page_lines = []
            if vary:
                page_ls_scale = float(layout_rng.uniform(0.92, 1.09))
                page_mt_off = float(layout_rng.uniform(-16.0, 22.0))
            else:
                page_ls_scale = 1.0
                page_mt_off = 0.0
            page_ls = ls * page_ls_scale
            cur_y = max(max(24.0, mt * 0.55 + fs * 0.85), mt + fs * 0.92 + page_mt_off)
            while idx < len(wrapped_lines):
                ln = wrapped_lines[idx]
                if not ln:
                    if not page_lines:
                        idx += 1
                        continue
                    cur_y += page_ls * 0.38
                    idx += 1
                    continue
                is_block = len(ln) == 1 and ln[0][0].kind == "math_block"
                line_has_frac = any(t.kind in {"math_inline", "math_block"} and has_fraction(t.text) for t, _ in ln)
                extra_top = (page_ls * 0.18) if (page_lines and is_para_start[idx]) else 0.0
                if is_block:
                    extra_top += page_ls * 0.26
                elif line_has_frac and page_lines:
                    extra_top += page_ls * 0.22
                next_y = cur_y + extra_top
                if page_lines and next_y > y_max:
                    break
                page_lines.append((next_y, ln))
                step_mult = 1.42 if is_block else (1.28 if line_has_frac else 1.0)
                step = page_ls * step_mult + float(layout_rng.normal(0.0, 0.08 * page_ls * mess_v))
                cur_y = next_y + max(page_ls * 0.84, step)
                idx += 1
            if page_lines:
                pages.append(page_lines)
    return pages


def _page_fill_ratio(
    page_lines: List[Tuple[float, List[Tuple[Token, float]]]],
    mt: float,
    mb: float,
    paper_h: int,
) -> float:
    if not page_lines:
        return 0.0
    span = max(1.0, float(paper_h) - mt - mb)
    return float(np.clip((page_lines[-1][0] - mt) / span, 0.0, 1.0))


def _smart_layout_into_pages(
    text: str,
    style: StyleProfile,
    cfg: Dict[str, Any],
    chain: FontChain,
    seed: int = 1337,
    paper_bounds: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    glyph_bank: Optional[PersonalGlyphBank] = None,
) -> Tuple[List[List[Tuple[float, List[Tuple[Token, float]]]]], Dict[str, Any]]:
    """Adaptive pagination that removes orphan tail pages and fills sparse single pages cleanly."""
    pages = _layout_into_pages(
        text, style, cfg, chain, seed=seed, paper_bounds=paper_bounds, glyph_bank=glyph_bank
    )
    if not cfg.get("auto_fit_pages", True) or not pages:
        return pages, cfg
    mt, mb = cfg["margin_top_px"], cfg["margin_bottom_px"]
    paper_h = style.paper_height
    is_ruled = bool(cfg["snap_ruled_lines"] and style.has_ruled_lines and style.ruled_spacing_px >= 14.0)

    # Case 1: Eliminate sparse orphan tail page (< 38% full) on multi-page output
    if len(pages) >= 2 and _page_fill_ratio(pages[-1], mt, mb, paper_h) < 0.38:
        if not is_ruled:
            for fs_mult, ls_mult in ((0.98, 0.94), (0.96, 0.90), (0.94, 0.87), (0.92, 0.84)):
                cand_cfg = dict(cfg)
                cand_fs = float(np.clip(cfg["font_size_px"] * fs_mult, 18.0, 96.0))
                cand_cfg["font_size_px"] = cand_fs
                cand_cfg["line_spacing_px"] = float(
                    np.clip(max(cand_fs * 1.18, cfg["line_spacing_px"] * ls_mult), 24.0, 160.0)
                )
                cand_cfg["letter_spacing"] = float(cfg["letter_spacing"] - (1.0 - fs_mult) * 8.0)
                cand_pages = _layout_into_pages(text, style, cand_cfg, chain, seed=seed, paper_bounds=paper_bounds)
                if cand_pages and len(cand_pages) < len(pages):
                    return cand_pages, cand_cfg
        else:
            for fs_mult, ls_delta in ((0.96, -0.8), (0.93, -1.5), (0.90, -2.0)):
                cand_cfg = dict(cfg)
                cand_cfg["font_size_px"] = float(np.clip(cfg["font_size_px"] * fs_mult, 18.0, 96.0))
                cand_cfg["letter_spacing"] = float(cfg["letter_spacing"] + ls_delta)
                cand_pages = _layout_into_pages(text, style, cand_cfg, chain, seed=seed, paper_bounds=paper_bounds)
                if cand_pages and len(cand_pages) < len(pages):
                    return cand_pages, cand_cfg
        return pages, cfg
    # Case 2: Gently expand sparse single page (< 68% full) to use the sheet comfortably
    fill0 = _page_fill_ratio(pages[0], mt, mb, paper_h)
    if len(pages) == 1 and fill0 < 0.68 and len(text.strip()) >= 60:
        best_pages, best_cfg, best_fill = pages, cfg, fill0
        if not is_ruled:
            for fs_mult, ls_mult, ls_delta in (
                (1.03, 1.05, 0.4),
                (1.06, 1.10, 0.8),
                (1.10, 1.16, 1.2),
                (1.14, 1.22, 1.6),
            ):
                cand_fs = float(min(56.0, max(18.0, cfg["font_size_px"] * fs_mult)))
                cand_ls = float(np.clip(min(cand_fs * 1.65, cfg["line_spacing_px"] * ls_mult), 24.0, 160.0))
                cand_cfg = dict(cfg)
                cand_cfg["font_size_px"] = cand_fs
                cand_cfg["line_spacing_px"] = cand_ls
                cand_cfg["letter_spacing"] = float(cfg["letter_spacing"] + ls_delta)
                cand_pages = _layout_into_pages(text, style, cand_cfg, chain, seed=seed, paper_bounds=paper_bounds)
                if len(cand_pages) != 1:
                    break
                cand_fill = _page_fill_ratio(cand_pages[0], mt, mb, paper_h)
                if cand_fill <= 0.92 and cand_fill > best_fill:
                    best_pages, best_cfg, best_fill = cand_pages, cand_cfg, cand_fill
                    if best_fill >= 0.82:
                        break
        else:
            max_ruled_fs = float(style.ruled_spacing_px * 0.78)
            for fs_mult, ls_delta in ((1.04, 0.6), (1.08, 1.2), (1.12, 1.8)):
                cand_fs = float(min(max_ruled_fs, cfg["font_size_px"] * fs_mult))
                if cand_fs <= cfg["font_size_px"] + 0.1:
                    break
                cand_cfg = dict(cfg)
                cand_cfg["font_size_px"] = cand_fs
                cand_cfg["letter_spacing"] = float(cfg["letter_spacing"] + ls_delta)
                cand_pages = _layout_into_pages(text, style, cand_cfg, chain, seed=seed, paper_bounds=paper_bounds)
                if len(cand_pages) != 1:
                    break
                cand_fill = _page_fill_ratio(cand_pages[0], mt, mb, paper_h)
                if cand_fill <= 0.92 and cand_fill > best_fill:
                    best_pages, best_cfg, best_fill = cand_pages, cand_cfg, cand_fill
                    if best_fill >= 0.82:
                        break
        return best_pages, best_cfg

    return pages, cfg


def _build_sheet_cfg(
    primary_style: StyleProfile,
    primary_cfg: Dict[str, Any],
    sheet_style: StyleProfile,
) -> Dict[str, Any]:
    """Adapt global handwriting style config to a secondary pool sheet's geometry."""
    sheet_cfg = dict(primary_cfg)
    w_ratio = float(sheet_style.paper_width) / max(float(primary_style.paper_width), 1.0)
    sheet_fs = float(np.clip(primary_cfg["font_size_px"] * w_ratio, 18.0, 96.0))
    sheet_cfg["font_size_px"] = sheet_fs
    sheet_cfg["target_stroke_px"] = float(np.clip(primary_cfg["target_stroke_px"] * w_ratio, 0.9, 9.0))
    sheet_cfg["letter_spacing"] = float(primary_cfg["letter_spacing"] * w_ratio)
    sheet_cfg["margin_left_px"] = float(sheet_style.margin_left_px)
    sheet_cfg["margin_right_px"] = float(sheet_style.margin_right_px)
    sheet_cfg["margin_top_px"] = float(sheet_style.margin_top_px)
    sheet_cfg["margin_bottom_px"] = float(sheet_style.margin_bottom_px)

    if sheet_style is primary_style:
        sheet_cfg["snap_ruled_lines"] = bool(primary_cfg["snap_ruled_lines"] and sheet_style.has_ruled_lines)
        sheet_cfg["line_spacing_px"] = float(primary_cfg["line_spacing_px"])
    elif sheet_style.has_ruled_lines and sheet_style.ruled_spacing_px >= 14.0:
        sheet_cfg["line_spacing_px"] = float(sheet_style.ruled_spacing_px)
        sheet_cfg["snap_ruled_lines"] = True
    else:
        sheet_cfg["line_spacing_px"] = float(
            np.clip(primary_cfg["line_spacing_px"] * w_ratio, 24.0, 160.0)
        )
        sheet_cfg["snap_ruled_lines"] = False

    sheet_cfg["keep_background"] = bool(primary_cfg["keep_background"] and sheet_style.has_background)
    return sheet_cfg


class _PoolRotator:
    """Shuffle-bag rotator: first pass uses 0..N-1 in order; never repeats adjacent sheets."""

    def __init__(self, num_sheets: int, seed: int) -> None:
        self.n = max(1, int(num_sheets))
        self.rng = np.random.default_rng(seed)
        self.queue: List[int] = list(range(self.n))
        self.prev: int = -1

    def next_index(self) -> int:
        if self.n == 1:
            return 0
        if not self.queue:
            nxt = list(range(self.n))
            self.rng.shuffle(nxt)
            if nxt[0] == self.prev and len(nxt) > 1:
                nxt[0], nxt[1] = nxt[1], nxt[0]
            self.queue = nxt
        idx = self.queue.pop(0)
        self.prev = idx
        return idx


def _take_one_wrapped_line(
    tokens: List[Token],
    start_idx: int,
    usable_w: float,
    token_width_fn: Callable[[Token], float],
) -> Tuple[List[Tuple[Token, float]], int]:
    """Consume tokens starting at start_idx to produce exactly one wrapped line."""
    cur_line: List[Tuple[Token, float]] = []
    cur_w = 0.0
    i = start_idx
    n = len(tokens)
    _break_delims = set("/,:;=-+).")

    while i < n:
        tok = tokens[i]
        if tok.kind == "math_block":
            if cur_line:
                return cur_line, i
            return [(tok, token_width_fn(tok))], i + 1

        # Keep ASCII word runs together unless long (allow breaking after natural delimiters)
        if tok.kind == "char" and tok.text.isascii() and (tok.text.isalnum() or tok.text in "._-/'"):
            j = i
            word_items: List[Tuple[Token, float]] = []
            word_w = 0.0
            while (
                j < n
                and tokens[j].kind == "char"
                and tokens[j].text.isascii()
                and (tokens[j].text.isalnum() or tokens[j].text in "._-/'")
            ):
                tw = token_width_fn(tokens[j])
                word_items.append((tokens[j], tw))
                word_w += tw
                j += 1
            while j < n and tokens[j].kind in {"sup", "sub"}:
                tw = token_width_fn(tokens[j])
                word_items.append((tokens[j], tw))
                word_w += tw
                j += 1

            if cur_line and cur_w + word_w > usable_w and word_w < usable_w * 0.25:
                return cur_line, i
            if cur_w + word_w > usable_w and word_w >= usable_w * 0.25:
                chunk_end = i
                k = i
                while k < j:
                    tok_k = tokens[k]
                    is_delim = tok_k.kind == "char" and tok_k.text in _break_delims
                    if is_delim or k == j - 1:
                        chunk_items = word_items[chunk_end - i : k + 1 - i]
                        chunk_w = sum(it[1] for it in chunk_items)
                        if cur_line and cur_w + chunk_w > usable_w:
                            return cur_line, chunk_end
                        for off, it in enumerate(chunk_items):
                            if cur_line and cur_w + it[1] > usable_w:
                                return cur_line, chunk_end + off
                            cur_line.append(it)
                            cur_w += it[1]
                        chunk_end = k + 1
                    k += 1
                i = j
                continue
            for off, it in enumerate(word_items):
                if cur_line and cur_w + it[1] > usable_w:
                    return cur_line, i + off
                cur_line.append(it)
                cur_w += it[1]
            i = j
            continue

        tw = token_width_fn(tok)
        if cur_line and cur_w + tw > usable_w:
            if tok.kind == "char" and tok.text in _NO_LINE_START:
                while i < n and tokens[i].kind == "char" and tokens[i].text in _NO_LINE_START:
                    t_p = tokens[i]
                    cur_line.append((t_p, token_width_fn(t_p)))
                    i += 1
                return cur_line, i
            if (
                len(cur_line) >= 2
                and cur_line[-1][0].kind == "char"
                and cur_line[-1][0].text in _NO_LINE_END
            ):
                cur_line.pop()
                return cur_line, i - 1
            if tok.kind == "space":
                return cur_line, i + 1
            return cur_line, i

        cur_line.append((tok, tw))
        cur_w += tw
        i += 1

    return cur_line, i


def _paginate_across_pool_once(
    text: str,
    pool_styles: List[StyleProfile],
    pool_bounds: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    primary_cfg: Dict[str, Any],
    chain: FontChain,
    seed: int,
    glyph_bank: Optional[PersonalGlyphBank] = None,
) -> List[Tuple[int, Dict[str, Any], List[Tuple[float, List[Tuple[Token, float]]]]]]:
    """Sequentially paginate text across rotating pool sheets without losing/duplicating tokens."""
    primary_style = pool_styles[0]
    raw_paras = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    paras: List[Tuple[bool, List[Token]]] = []
    for p in raw_paras:
        if not p.strip():
            if paras and not paras[-1][0]:
                paras.append((True, []))
        else:
            paras.append((False, _tokenize_paragraph(p.strip())))
    while paras and paras[0][0]:
        paras.pop(0)
    while paras and paras[-1][0]:
        paras.pop()
    if not paras:
        return [(0, _build_sheet_cfg(primary_style, primary_cfg, primary_style), [(primary_cfg["margin_top_px"] + primary_cfg["font_size_px"], [])])]

    rotator = _PoolRotator(len(pool_styles), seed)
    layout_rng = np.random.default_rng(seed + 31)
    math_caches: List[Dict[str, Tuple[float, float]]] = [{} for _ in pool_styles]
    result_pages: List[Tuple[int, Dict[str, Any], List[Tuple[float, List[Tuple[Token, float]]]]]] = []

    p_idx = 0
    t_idx = 0
    guard_iters = 0
    max_iters = 500

    while p_idx < len(paras) and guard_iters < max_iters:
        guard_iters += 1
        s_idx = rotator.next_index()
        s_style = pool_styles[s_idx]
        s_bounds = pool_bounds[s_idx]
        s_cfg = _build_sheet_cfg(primary_style, primary_cfg, s_style)
        paper_w, paper_h = s_style.paper_width, s_style.paper_height
        ml, mr = s_cfg["margin_left_px"], s_cfg["margin_right_px"]
        mt, mb = s_cfg["margin_top_px"], s_cfg["margin_bottom_px"]
        fs = s_cfg["font_size_px"]
        ls = s_cfg["line_spacing_px"]
        extra_space = s_cfg["letter_spacing"]
        mess = s_cfg["messiness"]
        vary = bool(s_cfg["multi_page_variation"])

        l_edges, r_edges, _ = s_bounds
        y0_a = max(0, min(paper_h - 2, int(round(mt))))
        y1_a = max(y0_a + 1, min(paper_h, int(round(paper_h - mb))))
        pad_in_l = max(14.0, paper_w * 0.018)
        pad_in_r = max(18.0, paper_w * 0.022)
        eff_ml = max(ml, float(np.percentile(l_edges[y0_a:y1_a], 85)) + pad_in_l)
        eff_mr = max(mr, paper_w - float(np.percentile(r_edges[y0_a:y1_a], 15)) + pad_in_r)
        drift_guard = (14.0 if vary else 6.0) + 6.0 * mess + fs * 0.35
        usable_w = max(180.0, paper_w - eff_ml - eff_mr - drift_guard)

        math_cache = math_caches[s_idx]

        def token_width_fn(tok: Token) -> float:
            if tok.kind == "space":
                return max(fs * 0.22, fs * 0.30 + extra_space * 0.35)
            if tok.kind == "char":
                base_adv = _measure_char_advance(tok.text, chain, fs, glyph_bank=glyph_bank) * max(
                    1.0, 1.0 + (s_cfg["char_aspect_x"] - 1.0) * 0.75
                )
                if _is_cjk_char(tok.text):
                    return max(fs * 0.62, base_adv + extra_space)
                ascii_delta = extra_space * 0.22 if extra_space < 0 else extra_space * 0.6
                return max(base_adv * 0.85, base_adv + ascii_delta)
            if tok.kind in {"sup", "sub"}:
                sub_fs = fs * 0.60
                return sum(_measure_char_advance(c, chain, sub_fs, glyph_bank=glyph_bank) for c in tok.text) + 1.5
            if tok.kind in {"math_inline", "math_block"}:
                key = f"{tok.kind}:{tok.text}:{round(fs, 1)}"
                if key not in math_cache:
                    hw_res = render_handwritten_math(
                        expr=tok.text,
                        chain=chain,
                        glyph_render_fn=lambda *a, **kw: _render_glyph_patch(*a, glyph_bank=glyph_bank, **kw),
                        font_size=fs,
                        target_stroke_px=s_cfg["target_stroke_px"],
                        slant_deg=s_cfg["slant_deg"],
                        messiness=s_cfg["messiness"],
                        char_aspect_x=s_cfg["char_aspect_x"],
                        rng=np.random.default_rng(77),
                        is_block=(tok.kind == "math_block"),
                    )
                    if hw_res is not None:
                        patch_m, _ = hw_res
                        math_cache[key] = (float(patch_m.shape[1]), float(patch_m.shape[0]))
                    else:
                        scale_f = fs * (1.10 if tok.kind == "math_block" else 0.96)
                        alpha_2x = _render_latex_alpha(tok.text, scale_f, scale=2)
                        if alpha_2x is not None:
                            pad = max(6, int(round(max(alpha_2x.shape) * 0.20)) + 4)
                            math_cache[key] = ((alpha_2x.shape[1] + pad * 1.4) / 2.0, (alpha_2x.shape[0] + pad * 1.4) / 2.0)
                        else:
                            math_cache[key] = (sum(_measure_char_advance(c, chain, fs, glyph_bank=glyph_bank) for c in tok.text), fs)
                return math_cache[key][0] + fs * 0.20
            return fs * 0.5

        is_ruled = bool(s_cfg["snap_ruled_lines"] and s_style.has_ruled_lines and s_style.ruled_spacing_px >= 14.0)
        baselines: List[float] = []
        if is_ruled:
            sp = s_style.ruled_spacing_px
            y = s_style.ruled_first_y
            while y < mt + fs * 0.6:
                y += sp
            while y <= paper_h - mb:
                baselines.append(y - sp * 0.14)
                y += sp
            if not baselines:
                baselines = [mt + fs * 0.95]

        page_lines: List[Tuple[float, List[Tuple[Token, float]]]] = []
        line_slot = 0
        if vary:
            page_ls_scale = float(layout_rng.uniform(0.92, 1.09))
            page_mt_off = float(layout_rng.uniform(-16.0, 22.0))
        else:
            page_ls_scale = 1.0
            page_mt_off = 0.0
        page_ls = ls * page_ls_scale
        cur_y = max(max(24.0, mt * 0.55 + fs * 0.85), mt + fs * 0.92 + page_mt_off)
        y_max = paper_h - mb

        while p_idx < len(paras):
            is_blank, p_tokens = paras[p_idx]
            if is_blank:
                p_idx += 1
                t_idx = 0
                if not page_lines:
                    continue
                if is_ruled:
                    line_slot += 1
                    if line_slot >= len(baselines):
                        break
                else:
                    cur_y += page_ls * 0.38
                    if cur_y > y_max:
                        break
                continue

            is_para_head = t_idx == 0
            line_items, next_t = _take_one_wrapped_line(p_tokens, t_idx, usable_w, token_width_fn)
            if not line_items:
                p_idx += 1
                t_idx = 0
                continue

            if is_ruled:
                if line_slot >= len(baselines):
                    break
                page_lines.append((baselines[line_slot], line_items))
                line_slot += 1
            else:
                is_block = len(line_items) == 1 and line_items[0][0].kind == "math_block"
                line_has_frac = any(t.kind in {"math_inline", "math_block"} and has_fraction(t.text) for t, _ in line_items)
                extra_top = (page_ls * 0.18) if (page_lines and is_para_head) else 0.0
                if is_block:
                    extra_top += page_ls * 0.26
                elif line_has_frac and page_lines:
                    extra_top += page_ls * 0.22
                next_y = cur_y + extra_top
                if page_lines and next_y > y_max:
                    break
                page_lines.append((next_y, line_items))
                step_mult = 1.42 if is_block else (1.28 if line_has_frac else 1.0)
                step = page_ls * step_mult + float(layout_rng.normal(0.0, 0.08 * page_ls * mess))
                cur_y = next_y + max(page_ls * 0.84, step)

            t_idx = next_t
            if t_idx >= len(p_tokens):
                p_idx += 1
                t_idx = 0

        if page_lines:
            result_pages.append((s_idx, s_cfg, page_lines))

    return result_pages


def _paginate_across_pool(
    text: str,
    pool_styles: List[StyleProfile],
    pool_bounds: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    primary_cfg: Dict[str, Any],
    chain: FontChain,
    seed: int = 1337,
    glyph_bank: Optional[PersonalGlyphBank] = None,
) -> List[Tuple[int, Dict[str, Any], List[Tuple[float, List[Tuple[Token, float]]]]]]:
    """Multi-sheet adaptive pagination with orphan tail-page elimination."""
    pages = _paginate_across_pool_once(
        text, pool_styles, pool_bounds, primary_cfg, chain, seed, glyph_bank=glyph_bank
    )
    if not primary_cfg.get("auto_fit_pages", True) or len(pages) < 2:
        return pages

    last_idx, last_cfg, last_lines = pages[-1]
    last_fill = _page_fill_ratio(
        last_lines,
        last_cfg["margin_top_px"],
        last_cfg["margin_bottom_px"],
        pool_styles[last_idx].paper_height,
    )
    if last_fill >= 0.38:
        return pages

    for fs_mult, ls_mult in ((0.98, 0.94), (0.96, 0.90), (0.94, 0.87), (0.92, 0.84)):
        cand_cfg = dict(primary_cfg)
        cand_fs = float(np.clip(primary_cfg["font_size_px"] * fs_mult, 18.0, 96.0))
        cand_cfg["font_size_px"] = cand_fs
        cand_cfg["line_spacing_px"] = float(
            np.clip(max(cand_fs * 1.18, primary_cfg["line_spacing_px"] * ls_mult), 24.0, 160.0)
        )
        cand_cfg["letter_spacing"] = float(primary_cfg["letter_spacing"] - (1.0 - fs_mult) * 8.0)
        cand_pages = _paginate_across_pool_once(
            text, pool_styles, pool_bounds, cand_cfg, chain, seed, glyph_bank=glyph_bank
        )
        if cand_pages and len(cand_pages) < len(pages):
            return cand_pages
    return pages


def _line_tokens_to_text(line_items: List[Tuple[Token, float]]) -> str:
    parts: List[str] = []
    for tok, _ in line_items:
        if tok.kind in {"char", "space"}:
            parts.append(tok.text)
        elif tok.kind == "sup":
            parts.append(f"^{{{tok.text}}}")
        elif tok.kind == "sub":
            parts.append(f"_{{{tok.text}}}")
        elif tok.kind == "math_inline":
            parts.append(f"${tok.text}$")
        elif tok.kind == "math_block":
            parts.append(f"$${tok.text}$$")
    return "".join(parts)


def _stamp_alpha(canvas: np.ndarray, patch: np.ndarray, x: int, y: int) -> None:
    ch, cw = canvas.shape
    ph, pw = patch.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(cw, x + pw), min(ch, y + ph)
    if x1 <= x0 or y1 <= y0:
        return
    px0, py0 = x0 - x, y0 - y
    px1, py1 = px0 + (x1 - x0), py0 + (y1 - y0)
    dst = canvas[y0:y1, x0:x1]
    src = patch[py0:py1, px0:px1]
    # Natural ink overlap (porter-duff over)
    canvas[y0:y1, x0:x1] = 1.0 - (1.0 - dst) * (1.0 - src)


def _render_glyph_patch(
    ch: str,
    chain: FontChain,
    font_size: float,
    target_stroke_px: float,
    slant_deg: float,
    rotate_deg: float,
    warp_amp: float,
    rng: np.random.Generator,
    char_aspect_x: float = 1.0,
    force_hand_style: bool = False,
    glyph_bank: Optional[PersonalGlyphBank] = None,
) -> Tuple[Optional[np.ndarray], int, int]:
    """Render one character at 2x supersampling with organic jitter, aspect stretch, stroke match & slant.

    Uses the user's real extracted glyph slice when present in `glyph_bank`.
    Returns (alpha_patch_1x, offset_x_from_pen, offset_y_from_baseline).
    """
    scale = 2
    if glyph_bank is not None and glyph_bank.has_char(ch):
        sampled = glyph_bank.sample_glyph(ch, rng)
        if sampled is not None:
            src_alpha, w_rel, h_rel, base_frac = sampled
            th_2x = max(8, int(round(h_rel * font_size * scale)))
            tw_2x = max(6, int(round(w_rel * font_size * scale * char_aspect_x)))
            resized = cv2.resize(src_alpha, (tw_2x, th_2x), interpolation=cv2.INTER_CUBIC)
            pad = max(6, int(round(max(tw_2x, th_2x) * 0.14)))
            padded = np.pad(resized, ((pad, pad), (pad, pad)), mode="constant", constant_values=0.0)
            jitter_slant = float(rng.normal(0.0, 1.2))
            warped = _apply_organic_warp_and_slant(
                padded,
                jitter_slant,
                rotate_deg * 0.45,
                warp_amp * 0.40,
                rng,
            )
            warped = _apply_ink_pressure(warped, rng, strength=0.14)
            h1, w1 = max(2, warped.shape[0] // scale), max(2, warped.shape[1] // scale)
            alpha_1x = cv2.resize(warped, (w1, h1), interpolation=cv2.INTER_AREA)
            off_x = -int(round(pad / float(scale)))
            off_y = -int(round(base_frac * (th_2x / float(scale)) + pad / float(scale)))
            return np.clip(alpha_1x, 0.0, 1.0), off_x, off_y

    size_2x = max(14, int(round(font_size * scale)))
    pil_font, font_info = chain.resolve(ch, size_2x)
    try:
        bbox = pil_font.getbbox(ch, anchor="ls")
    except Exception:
        # Some decorative TTF glyphs trigger FreeType errors in Pillow; fall back to first healthy font
        bbox = None
        for fb in chain.fallbacks:
            try:
                fb_font = chain.get_pil_font(fb, size_2x)
                bbox = fb_font.getbbox(ch, anchor="ls")
                if bbox:
                    pil_font, font_info = fb_font, fb
                    break
            except Exception:
                continue
    if not bbox:
        return None, 0, 0
    bx0, by0, bx1, by1 = bbox
    gw, gh = max(4, bx1 - bx0), max(4, by1 - by0)
    margin = int(round(size_2x * 0.25)) + 6
    cw, ch_h = gw + margin * 2, gh + margin * 2
    pen_x = margin - bx0
    baseline_y = margin - by0

    img = Image.new("L", (cw, ch_h), 0)
    draw = ImageDraw.Draw(img)
    draw.text((pen_x, baseline_y), ch, font=pil_font, fill=255, anchor="ls")
    alpha = np.array(img, dtype=np.float32) / 255.0
    if float(alpha.max()) < 0.05:
        return None, 0, 0

    # Harmonize fallback printed symbol/math fonts so they blend naturally into cursive handwriting
    is_printed_fallback = (
        font_info.path != chain.primary.path and "handwriting" not in font_info.style_tags
    )
    eff_warp_amp = warp_amp * (1.75 if is_printed_fallback else 1.0)
    eff_slant_deg = slant_deg + (6.0 if (is_printed_fallback and (force_hand_style or "fast" in chain.primary.style_tags or "cursive" in chain.primary.style_tags)) else 0.0)

    # Calibrate stroke thickness gently at 2x scale (never over-bloat thin pen strokes)
    native_stroke_2x = font_info.stroke_ratio * size_2x
    target_stroke_2x = target_stroke_px * scale
    alpha = _adjust_stroke_width(alpha, target_stroke_2x - native_stroke_2x)

    # Organic width/height aspect variation so repeated characters never look stamped
    sx = float(char_aspect_x * rng.uniform(0.90, 1.10))
    sy = float(rng.uniform(0.92, 1.08))
    if abs(sx - 1.0) > 0.02 or abs(sy - 1.0) > 0.02:
        new_w = max(4, int(round(alpha.shape[1] * sx)))
        new_h = max(4, int(round(alpha.shape[0] * sy)))
        alpha = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        bx0_eff = bx0 * sx
        margin_x_eff = margin * sx
        by0_eff = by0 * sy
        margin_y_eff = margin * sy
    else:
        bx0_eff, margin_x_eff, by0_eff, margin_y_eff = bx0, margin, by0, margin

    # Apply slant, rotation, and subtle elastic distortion
    pad = max(6, int(round(max(alpha.shape) * 0.20)) + 4)
    alpha = _apply_organic_warp_and_slant(alpha, eff_slant_deg, rotate_deg, eff_warp_amp * scale, rng)

    # Brisk ink pressure variation
    alpha = _apply_ink_pressure(alpha, rng, strength=0.22)

    # Downsample 2x -> 1x with AREA interpolation for crisp anti-aliased ink edges
    h1, w1 = max(2, alpha.shape[0] // scale), max(2, alpha.shape[1] // scale)
    alpha_1x = cv2.resize(alpha, (w1, h1), interpolation=cv2.INTER_AREA)

    # Compute offset relative to pen_x and baseline_y (accounting for aspect stretch & warp padding)
    off_x = int(round((bx0_eff - margin_x_eff - pad) / scale))
    off_y = int(round((by0_eff - margin_y_eff - pad) / scale))
    return alpha_1x, off_x, off_y


def _render_page_ink_canvas(
    page_lines: List[Tuple[float, List[Tuple[Token, float]]]],
    style: StyleProfile,
    cfg: Dict[str, Any],
    chain: FontChain,
    rng: np.random.Generator,
    page_index: int = 0,
    paper_bounds: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    glyph_bank: Optional[PersonalGlyphBank] = None,
) -> np.ndarray:
    """Render all lines of a page onto a float32 ink alpha mask (H, W) in [0, 1]."""
    paper_w, paper_h = style.paper_width, style.paper_height
    ink_canvas = np.zeros((paper_h, paper_w), dtype=np.float32)

    ml = cfg["margin_left_px"]
    fs_base = cfg["font_size_px"]
    target_stroke = cfg["target_stroke_px"]
    mess = cfg["messiness"]
    curs = cfg["cursiveness"]
    char_aspect_x = cfg["char_aspect_x"]
    # Add natural forward-leaning fast-note momentum when reference is cursive yet slant measured near 0
    slant_base = cfg["slant_deg"]
    if abs(slant_base) < 1.5 and curs >= 0.50:
        slant_base += 3.5 * curs

    # Independent per-page handwriting state (tilt, slant, font size, stroke weight, left margin)
    page_base_slope = 0.0
    if cfg["multi_page_variation"]:
        slant_base += float(rng.uniform(-3.5, 3.5))
        if not cfg["snap_ruled_lines"]:
            page_slope_deg = float(rng.uniform(-0.85, 0.85))
            page_base_slope = math.tan(math.radians(page_slope_deg))
        page_left_drift = float(rng.uniform(-18.0, 22.0))
        if ml + page_left_drift < 18.0:
            page_left_drift = 18.0 - ml
        fs_base *= float(rng.uniform(0.95, 1.05))
        target_stroke = float(target_stroke * rng.uniform(0.92, 1.04))
    else:
        page_left_drift = float(rng.normal(0.0, 4.5 * mess))

    usable_w = max(200.0, paper_w - ml - cfg["margin_right_px"])
    fs_scale = fs_base / max(cfg["font_size_px"], 1.0)
    pad_in_l = max(14.0, paper_w * 0.018)
    pad_in_r = max(18.0, paper_w * 0.022)

    def _row_safe_bounds(by: float) -> Tuple[float, float]:
        if paper_bounds is None:
            return ml, float(paper_w) - cfg["margin_right_px"]
        l_edges, r_edges, _ = paper_bounds
        y0_b = max(0, min(paper_h - 1, int(round(by - fs_base))))
        y1_b = max(y0_b + 1, min(paper_h, int(round(by + fs_base * 0.4))))
        safe_l = float(np.max(l_edges[y0_b:y1_b])) + pad_in_l
        safe_r = float(np.min(r_edges[y0_b:y1_b])) - pad_in_r
        r_left = max(ml, safe_l)
        r_right = min(float(paper_w) - cfg["margin_right_px"], safe_r)
        if r_right - r_left < 140.0:
            return ml, float(paper_w) - cfg["margin_right_px"]
        return r_left, r_right

    size_jitter = 0.04 + 0.08 * mess
    rot_jitter = 1.2 + 3.2 * mess
    y_jitter = 0.8 + 2.4 * mess
    x_jitter = 0.6 + 2.4 * mess
    warp_amp = 0.24 + 0.55 * mess
    wave_amp = (1.6 + 3.8 * mess) if not cfg["snap_ruled_lines"] else (0.4 + 1.0 * mess)

    for baseline_y, line_items in page_lines:
        if not line_items:
            continue
        row_left, row_right = _row_safe_bounds(baseline_y)
        row_usable_w = max(120.0, row_right - row_left)
        x_right_limit = max(row_left + 100.0, row_right - fs_base * 0.45)

        # Handle centered block formula natively with the active handwriting FontChain
        is_block = len(line_items) == 1 and line_items[0][0].kind == "math_block"
        if is_block:
            tok, tw = line_items[0]
            hw_res = render_handwritten_math(
                expr=tok.text,
                chain=chain,
                glyph_render_fn=lambda *a, **kw: _render_glyph_patch(*a, glyph_bank=glyph_bank, **kw),
                font_size=fs_base,
                target_stroke_px=target_stroke,
                slant_deg=slant_base,
                messiness=mess,
                char_aspect_x=char_aspect_x,
                rng=rng,
                is_block=True,
            )
            if hw_res is not None:
                patch, m_by = hw_res
                if patch.shape[1] > row_usable_w:
                    ratio = row_usable_w / float(patch.shape[1])
                    nw = max(2, int(round(patch.shape[1] * ratio)))
                    nh = max(2, int(round(patch.shape[0] * ratio)))
                    patch = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA)
                    m_by = int(round(m_by * ratio))
                px = int(round(row_left + (row_usable_w - patch.shape[1]) * 0.5 + rng.normal(0, 8.0 * mess)))
                py = int(round(baseline_y - m_by))
                _stamp_alpha(ink_canvas, patch, px, py)
            else:
                alpha_2x = _render_latex_alpha(tok.text, fs_base * 1.12, scale=2)
                if alpha_2x is not None:
                    alpha_2x = _adjust_stroke_width(alpha_2x, (target_stroke - fs_base * 0.068) * 1.3)
                    alpha_2x = _apply_organic_warp_and_slant(
                        alpha_2x,
                        slant_base + 5.0,
                        float(rng.normal(0.0, 1.4 * mess)),
                        warp_amp * 1.5,
                        rng,
                    )
                    alpha_2x = _apply_ink_pressure(alpha_2x, rng, strength=0.20)
                    h1 = max(2, alpha_2x.shape[0] // 2)
                    w1 = max(2, alpha_2x.shape[1] // 2)
                    if w1 > row_usable_w:
                        ratio = row_usable_w / w1
                        w1, h1 = max(2, int(w1 * ratio)), max(2, int(h1 * ratio))
                    patch = cv2.resize(alpha_2x, (w1, h1), interpolation=cv2.INTER_AREA)
                    px = int(round(row_left + (row_usable_w - w1) * 0.5 + rng.normal(0, 8.0 * mess)))
                    py = int(round(baseline_y - h1 * 0.68))
                    _stamp_alpha(ink_canvas, patch, px, py)
            continue

        # Stronger natural baseline wave, whole-line tilt & irregular left margin
        w_freq1 = rng.uniform(0.004, 0.010)
        w_freq2 = rng.uniform(0.013, 0.026)
        ph1, ph2 = rng.uniform(0, 2 * math.pi, size=2)
        line_slope = (page_base_slope + float(rng.normal(0.0, 0.0045 * mess))) if not cfg["snap_ruled_lines"] else 0.0
        line_indent = rng.normal(0.0, 11.0 * mess)

        # AR(1) correlated hand-wrist random walk along the line
        y_walk = 0.0
        size_walk = 0.0
        slant_walk = 0.0

        nom_line_w = sum(tw for _, tw in line_items) * fs_scale
        min_start_x = max(8.0, row_left - (10.0 if paper_bounds is None else 0.0))
        start_x = max(min_start_x, row_left + page_left_drift + line_indent)
        if start_x + nom_line_w > x_right_limit:
            start_x = max(min_start_x, x_right_limit - nom_line_w)
        avail_w = max(100.0, x_right_limit - start_x)
        line_adv_scale = max(0.72, avail_w / nom_line_w) if nom_line_w > avail_w else 1.0
        cur_x = start_x
        for tok, tw in line_items:
            y_walk = float(np.clip(0.72 * y_walk + rng.normal(0.0, 1.4 * mess), -6.5 * mess, 6.5 * mess))
            size_walk = float(np.clip(0.65 * size_walk + rng.normal(0.0, 0.035 * mess), -0.12, 0.12))
            slant_walk = float(np.clip(0.68 * slant_walk + rng.normal(0.0, 2.2 * mess), -9.0, 9.0))

            rel_x = cur_x - ml
            wave_y = wave_amp * (
                0.65 * math.sin(rel_x * w_freq1 + ph1) + 0.35 * math.sin(rel_x * w_freq2 + ph2)
            )
            cur_base_y = baseline_y + wave_y + rel_x * line_slope + y_walk

            if tok.kind == "space":
                cur_x += tw * fs_scale * line_adv_scale + rng.normal(0.0, 2.2 * mess)
                continue

            if tok.kind == "char":
                fs_cur = fs_base * (1.0 + size_walk) * float(rng.uniform(1.0 - size_jitter * 0.65, 1.0 + size_jitter * 0.65))
                rot = float(rng.normal(0.0, rot_jitter))
                slant = slant_base + slant_walk + float(rng.normal(0.0, 1.5 * mess))
                patch, ox, oy = _render_glyph_patch(
                    tok.text,
                    chain,
                    fs_cur,
                    target_stroke,
                    slant,
                    rot,
                    warp_amp,
                    rng,
                    char_aspect_x=char_aspect_x,
                    glyph_bank=glyph_bank,
                )
                if patch is not None:
                    px = int(round(min(cur_x + rng.normal(0.0, x_jitter * 0.5), x_right_limit - fs_base * 0.25) + ox))
                    py = int(round(cur_base_y + oy + rng.normal(0.0, y_jitter * 0.65)))
                    _stamp_alpha(ink_canvas, patch, px, py)
                step_x = tw * fs_scale * line_adv_scale + rng.normal(0.0, x_jitter * 0.55)
                cur_x = min(x_right_limit - fs_base * 0.15, cur_x + max(tw * fs_scale * 0.45, step_x))
                continue

            if tok.kind in {"sup", "sub"}:
                sub_fs = fs_base * 0.60
                sub_y_off = -fs_base * 0.36 if tok.kind == "sup" else fs_base * 0.16
                sub_x = cur_x
                for ch in tok.text:
                    rot = float(rng.normal(0.0, rot_jitter * 0.8))
                    patch, ox, oy = _render_glyph_patch(
                        ch,
                        chain,
                        sub_fs * float(rng.uniform(0.94, 1.06)),
                        max(1.0, target_stroke * 0.78),
                        slant_base + slant_walk * 0.5 + float(rng.normal(0.0, 1.2)),
                        rot,
                        warp_amp * 0.7,
                        rng,
                        char_aspect_x=char_aspect_x,
                        glyph_bank=glyph_bank,
                    )
                    if patch is not None:
                        _stamp_alpha(
                            ink_canvas,
                            patch,
                            int(round(sub_x + ox)),
                            int(round(cur_base_y + sub_y_off + oy + rng.normal(0.0, y_jitter * 0.45))),
                        )
                    sub_x += _measure_char_advance(ch, chain, sub_fs, glyph_bank=glyph_bank)
                cur_x = sub_x + 1.5
                continue

            if tok.kind == "math_inline":
                hw_res = render_handwritten_math(
                    expr=tok.text,
                    chain=chain,
                    glyph_render_fn=lambda *a, **kw: _render_glyph_patch(*a, glyph_bank=glyph_bank, **kw),
                    font_size=fs_base,
                    target_stroke_px=target_stroke,
                    slant_deg=slant_base + slant_walk * 0.4,
                    messiness=mess,
                    char_aspect_x=char_aspect_x,
                    rng=rng,
                    is_block=False,
                )
                if hw_res is not None:
                    patch, m_by = hw_res
                    rem_w = x_right_limit - cur_x
                    if patch.shape[1] > max(40.0, rem_w) and cur_x < x_right_limit - 30.0:
                        m_ratio = max(0.55, rem_w / float(patch.shape[1]))
                        patch = cv2.resize(
                            patch,
                            (max(2, int(round(patch.shape[1] * m_ratio))), max(2, int(round(patch.shape[0] * m_ratio)))),
                            interpolation=cv2.INTER_AREA,
                        )
                        m_by = int(round(m_by * m_ratio))
                    _stamp_alpha(
                        ink_canvas,
                        patch,
                        int(round(cur_x + fs_base * 0.08)),
                        int(round(cur_base_y - m_by)),
                    )
                    cur_x += patch.shape[1] + fs_base * 0.20
                else:
                    alpha_2x = _render_latex_alpha(tok.text, fs_base * 0.96, scale=2)
                    if alpha_2x is not None:
                        alpha_2x = _adjust_stroke_width(alpha_2x, (target_stroke - fs_base * 0.065) * 1.2)
                        alpha_2x = _apply_organic_warp_and_slant(
                            alpha_2x,
                            slant_base + 5.0,
                            float(rng.normal(0.0, 1.2 * mess)),
                            warp_amp * 1.5,
                            rng,
                        )
                        alpha_2x = _apply_ink_pressure(alpha_2x, rng, strength=0.20)
                        ys_m, xs_m = np.nonzero(alpha_2x > 0.04)
                        if len(ys_m) > 0:
                            alpha_2x = alpha_2x[
                                max(0, ys_m.min() - 2) : min(alpha_2x.shape[0], ys_m.max() + 3),
                                max(0, xs_m.min() - 2) : min(alpha_2x.shape[1], xs_m.max() + 3),
                            ]
                        h1, w1 = max(2, alpha_2x.shape[0] // 2), max(2, alpha_2x.shape[1] // 2)
                        patch = cv2.resize(alpha_2x, (w1, h1), interpolation=cv2.INTER_AREA)
                        rem_w = x_right_limit - cur_x
                        if patch.shape[1] > max(40.0, rem_w) and cur_x < x_right_limit - 30.0:
                            m_ratio = max(0.55, rem_w / float(patch.shape[1]))
                            patch = cv2.resize(
                                patch,
                                (max(2, int(round(patch.shape[1] * m_ratio))), max(2, int(round(patch.shape[0] * m_ratio)))),
                                interpolation=cv2.INTER_AREA,
                            )
                            w1, h1 = patch.shape[1], patch.shape[0]
                        _stamp_alpha(
                            ink_canvas,
                            patch,
                            int(round(cur_x + fs_base * 0.06)),
                            int(round(cur_base_y - h1 * 0.62)),
                        )
                        cur_x += w1 + fs_base * 0.20
                    else:
                        cur_x += tw

    # Per-row outer desk safety clip: never punch holes in shadowed paper or chop glyphs inside safe margins
    if paper_bounds is not None:
        l_edges, r_edges, _ = paper_bounds
        xs_grid = np.arange(paper_w, dtype=np.float32)[None, :]
        out_desk = (xs_grid < (l_edges[:, None] + 4.0)) | (xs_grid > (r_edges[:, None] - 4.0))
        ink_canvas[out_desk] = 0.0
    else:
        clip_left = max(0, int(round(ml - min(22.0, ml * 0.45))))
        clip_right = min(paper_w, int(round(paper_w - max(4.0, cfg["margin_right_px"] * 0.45))))
        clip_top = max(0, int(round(cfg["margin_top_px"] - min(28.0, cfg["margin_top_px"] * 0.55))))
        clip_bottom = min(paper_h, int(round(paper_h - max(4.0, cfg["margin_bottom_px"] * 0.35))))
        if clip_right > clip_left + 100 and clip_bottom > clip_top + 100:
            ink_canvas[:, :clip_left] = 0.0
            ink_canvas[:, clip_right:] = 0.0
            ink_canvas[:clip_top, :] = 0.0
            ink_canvas[clip_bottom:, :] = 0.0

    return np.clip(ink_canvas, 0.0, 1.0)


def _composite_ink_on_paper(
    clean_paper_rgb: np.ndarray,
    ink_alpha: np.ndarray,
    style: StyleProfile,
    cfg: Dict[str, Any],
    rng: np.random.Generator,
    page_index: int,
) -> np.ndarray:
    """Physically blend ink alpha onto clean paper honoring local illumination & camera softness."""
    paper = clean_paper_rgb.astype(np.float32)

    # Subtle per-page exposure/warmth micro-variation so multi-page outputs feel freshly photographed
    if page_index > 0 and cfg["multi_page_variation"]:
        b_drift = float(rng.uniform(0.975, 1.025))
        warmth = float(rng.uniform(-3.0, 3.0))
        paper[:, :, 0] = np.clip(paper[:, :, 0] * b_drift + warmth, 0, 255)
        paper[:, :, 1] = np.clip(paper[:, :, 1] * b_drift, 0, 255)
        paper[:, :, 2] = np.clip(paper[:, :, 2] * b_drift - warmth, 0, 255)

    # Match reference photo camera softness (capped so fine strokes remain crisp)
    sigma = float(np.clip(style.ink_blur_sigma, 0.12, 0.55))
    alpha = cv2.GaussianBlur(ink_alpha, (0, 0), sigmaX=sigma)

    # Modulate ink slightly by paper micro-grain so ink sits naturally inside paper fibers
    gray = 0.299 * paper[:, :, 0] + 0.587 * paper[:, :, 1] + 0.114 * paper[:, :, 2]
    local_smooth = cv2.GaussianBlur(gray, (0, 0), sigmaX=2.2)
    grain_rel = np.clip((gray - local_smooth) / 40.0, -0.15, 0.15)
    alpha = np.clip(alpha * (1.0 - 0.35 * grain_rel), 0.0, 1.0) * cfg["ink_opacity"]

    # Local illumination shading on ink color (shadows darken ink realistically!)
    illum_map = cv2.GaussianBlur(gray, (0, 0), sigmaX=25.0)
    med_illum = max(float(np.median(illum_map)), 1.0)
    illum_ratio = np.clip(illum_map / med_illum, 0.58, 1.12)[:, :, None]

    base_ink = np.array(cfg["ink_color_rgb"], dtype=np.float32).reshape(1, 1, 3)
    shaded_ink = np.clip(base_ink * illum_ratio, 0, 255)

    # Subtractive blend mixed with multiply for crisp dark realistic pen pigment
    a3 = alpha[:, :, None]
    out_over = paper * (1.0 - a3) + shaded_ink * a3
    out_mul = paper * (1.0 - a3 * (1.0 - shaded_ink / 255.0))
    out = 0.60 * out_over + 0.40 * out_mul
    return np.clip(out, 0, 255).astype(np.uint8)


def _warp_onto_background(
    finished_paper_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    style: StyleProfile,
    rng: np.random.Generator,
    page_index: int,
    multi_page_variation: bool,
) -> np.ndarray:
    """Warp the upright finished paper back onto the full reference photo background."""
    if not style.H_paper_to_img or not style.paper_quad:
        return finished_paper_rgb

    h_ref, w_ref = ref_rgb.shape[:2]
    H = np.array(style.H_paper_to_img, dtype=np.float32)
    warped = cv2.warpPerspective(
        finished_paper_rgb, H, (w_ref, h_ref), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )

    quad = np.array(style.paper_quad, dtype=np.int32)
    mask = np.zeros((h_ref, w_ref), dtype=np.uint8)
    cv2.fillConvexPoly(mask, quad, 255)
    # Soft feather on paper edge so transition to desk shadow is completely seamless
    feather = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (5, 5), 0)[:, :, None]

    out = warped.astype(np.float32) * feather + ref_rgb.astype(np.float32) * (1.0 - feather)
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    # Noticeable yet natural framing drift for subsequent pages so they look freshly photographed
    if page_index > 0 and multi_page_variation:
        ang = float(rng.uniform(-1.0, 1.0))
        sc = float(1.0 + abs(ang) * 0.022 + rng.uniform(0.005, 0.014))
        cx, cy = w_ref * 0.5, h_ref * 0.5
        M = cv2.getRotationMatrix2D((cx, cy), ang, sc)
        M[0, 2] += float(rng.uniform(-w_ref * 0.004, w_ref * 0.004))
        M[1, 2] += float(rng.uniform(-h_ref * 0.004, h_ref * 0.004))
        out_u8 = cv2.warpAffine(
            out_u8, M, (w_ref, h_ref), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
    return out_u8


def render_pages(
    text: str,
    style: StyleProfile,
    output_dir: str | Path,
    overrides: Optional[Dict[str, Any]] = None,
    base_seed: int = 2026,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    extra_styles: Optional[List[StyleProfile]] = None,
    paper_ids: Optional[List[str]] = None,
) -> List[PageResult]:
    """Paginate and render full text into realistic handwritten images matching StyleProfile(s)."""
    out_dir = Path(output_dir)
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    # Clean old page PNGs before rendering new batch
    for old in pages_dir.glob("page_*.png"):
        old.unlink(missing_ok=True)

    cfg = _merge_config(style, overrides)
    fm = get_font_manager()
    chain = fm.build_chain(cfg["font_id"])
    glyph_bank = load_glyph_bank(cfg["glyph_bank_id"]) if cfg.get("glyph_bank_id") else None

    extras = list(extra_styles or [])
    if not extras:
        clean_paper_rgb = load_image_rgb(style.clean_paper_path)
        paper_bounds = _compute_per_row_paper_bounds(clean_paper_rgb)
        ref_rgb = load_image_rgb(style.ref_image_path) if (cfg["keep_background"] and style.has_background) else None

        pages, effective_cfg = _smart_layout_into_pages(
            text, style, cfg, chain, seed=base_seed, paper_bounds=paper_bounds, glyph_bank=glyph_bank
        )
        total = len(pages)
        results: List[PageResult] = []
        primary_pid = paper_ids[0] if paper_ids else "primary"

        for idx, page_lines in enumerate(pages):
            page_num = idx + 1
            seed = base_seed + page_num * 97
            rng = np.random.default_rng(seed)

            if progress_cb:
                progress_cb(page_num, total, f"正在渲染第 {page_num} / {total} 页...")

            ink_alpha = _render_page_ink_canvas(
                page_lines,
                style,
                effective_cfg,
                chain,
                rng,
                page_index=idx,
                paper_bounds=paper_bounds,
                glyph_bank=glyph_bank,
            )
            paper_done = _composite_ink_on_paper(clean_paper_rgb, ink_alpha, style, effective_cfg, rng, idx)

            if ref_rgb is not None:
                final_img = _warp_onto_background(
                    paper_done, ref_rgb, style, rng, idx, effective_cfg["multi_page_variation"]
                )
            else:
                final_img = paper_done

            filename = f"page_{page_num:03d}.png"
            fpath = pages_dir / filename
            save_image_rgb(fpath, final_img)

            page_text = "\n".join(_line_tokens_to_text(ln) for _, ln in page_lines)
            results.append(
                PageResult(
                    page_num=page_num,
                    filename=filename,
                    path=str(fpath),
                    text=page_text,
                    seed=seed,
                    width=final_img.shape[1],
                    height=final_img.shape[0],
                    paper_index=0,
                    paper_id=primary_pid,
                )
            )
        return results

    # Multi-reference paper pool mode
    pool_styles = [style, *extras]
    pool_ids = (
        list(paper_ids)
        if (paper_ids and len(paper_ids) == len(pool_styles))
        else (["primary"] + [f"paper_{i}" for i in range(1, len(pool_styles))])
    )
    clean_papers = [load_image_rgb(s.clean_paper_path) for s in pool_styles]
    pool_bounds = [_compute_per_row_paper_bounds(cp) for cp in clean_papers]
    ref_rgbs = [
        (load_image_rgb(s.ref_image_path) if (cfg["keep_background"] and s.has_background) else None)
        for s in pool_styles
    ]

    pool_pages = _paginate_across_pool(
        text, pool_styles, pool_bounds, cfg, chain, seed=base_seed, glyph_bank=glyph_bank
    )
    total = len(pool_pages)
    results = []
    for idx, (s_idx, s_cfg, page_lines) in enumerate(pool_pages):
        page_num = idx + 1
        seed = base_seed + page_num * 97
        rng = np.random.default_rng(seed)
        s_style = pool_styles[s_idx]
        s_clean = clean_papers[s_idx]
        s_bounds = pool_bounds[s_idx]
        s_ref = ref_rgbs[s_idx]

        if progress_cb:
            progress_cb(page_num, total, f"正在渲染第 {page_num} / {total} 页（底纸 {s_idx + 1}）...")

        ink_alpha = _render_page_ink_canvas(
            page_lines, s_style, s_cfg, chain, rng, page_index=idx, paper_bounds=s_bounds, glyph_bank=glyph_bank
        )
        paper_done = _composite_ink_on_paper(s_clean, ink_alpha, s_style, s_cfg, rng, idx)
        if s_ref is not None and s_cfg["keep_background"]:
            final_img = _warp_onto_background(
                paper_done, s_ref, s_style, rng, idx, s_cfg["multi_page_variation"]
            )
        else:
            final_img = paper_done

        filename = f"page_{page_num:03d}.png"
        fpath = pages_dir / filename
        save_image_rgb(fpath, final_img)

        page_text = "\n".join(_line_tokens_to_text(ln) for _, ln in page_lines)
        results.append(
            PageResult(
                page_num=page_num,
                filename=filename,
                path=str(fpath),
                text=page_text,
                seed=seed,
                width=final_img.shape[1],
                height=final_img.shape[0],
                paper_index=s_idx,
                paper_id=pool_ids[s_idx],
            )
        )
    return results


def render_single_page(
    page_text: str,
    page_num: int,
    style: StyleProfile,
    output_path: str | Path,
    overrides: Optional[Dict[str, Any]] = None,
    seed: int = 12345,
    paper_index: int = 0,
    paper_id: str = "primary",
) -> PageResult:
    """Re-render one specific page (preserving filename/page_num) with a fresh seed or edited text."""
    cfg = _merge_config(style, overrides)
    fm = get_font_manager()
    chain = fm.build_chain(cfg["font_id"])
    glyph_bank = load_glyph_bank(cfg["glyph_bank_id"]) if cfg.get("glyph_bank_id") else None

    clean_paper_rgb = load_image_rgb(style.clean_paper_path)
    paper_bounds = _compute_per_row_paper_bounds(clean_paper_rgb)
    ref_rgb = load_image_rgb(style.ref_image_path) if (cfg["keep_background"] and style.has_background) else None

    pages = _layout_into_pages(
        page_text, style, cfg, chain, seed=seed, paper_bounds=paper_bounds, glyph_bank=glyph_bank
    )
    page_lines = pages[0] if pages else []
    rng = np.random.default_rng(seed)
    idx = max(0, page_num - 1)

    ink_alpha = _render_page_ink_canvas(
        page_lines, style, cfg, chain, rng, page_index=idx, paper_bounds=paper_bounds, glyph_bank=glyph_bank
    )
    paper_done = _composite_ink_on_paper(clean_paper_rgb, ink_alpha, style, cfg, rng, idx)
    if ref_rgb is not None:
        final_img = _warp_onto_background(
            paper_done, ref_rgb, style, rng, idx, cfg["multi_page_variation"]
        )
    else:
        final_img = paper_done

    out_p = Path(output_path)
    save_image_rgb(out_p, final_img)
    return PageResult(
        page_num=page_num,
        filename=out_p.name,
        path=str(out_p),
        text=page_text,
        seed=seed,
        width=final_img.shape[1],
        height=final_img.shape[0],
        paper_index=paper_index,
        paper_id=paper_id,
    )
