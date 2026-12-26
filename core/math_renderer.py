"""Native handwritten LaTeX math renderer using the active handwriting FontChain.

Parses common LaTeX expressions into a lightweight AST and renders every character,
superscript, subscript, fraction bar, and radical with the same handwriting font,
stroke thickness, forward slant, AR(1) hand-wrist jitter, and ink pressure as prose.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from .font_manager import FontChain

# Common LaTeX commands mapped directly to Unicode characters
_LATEX_SYMBOLS = {
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    "pm": "±",
    "mp": "∓",
    "times": "×",
    "cdot": "·",
    "div": "÷",
    "le": "≤",
    "leq": "≤",
    "ge": "≥",
    "geq": "≥",
    "ne": "≠",
    "neq": "≠",
    "approx": "≈",
    "equiv": "≡",
    "sim": "∼",
    "propto": "∝",
    "to": "→",
    "rightarrow": "→",
    "leftarrow": "←",
    "leftrightarrow": "↔",
    "Rightarrow": "⇒",
    "Leftarrow": "⇐",
    "Leftrightarrow": "⇔",
    "infty": "∞",
    "partial": "∂",
    "nabla": "∇",
    "sum": "∑",
    "int": "∫",
    "prod": "∏",
    "in": "∈",
    "notin": "∉",
    "subset": "⊂",
    "subseteq": "⊆",
    "cup": "∪",
    "cap": "∩",
    "forall": "∀",
    "exists": "∃",
    "cdots": "⋯",
    "dots": "…",
    "ldots": "…",
    "degree": "°",
    "circ": "°",
    "angle": "∠",
    "perp": "⊥",
    "parallel": "∥",
}

_FUNC_NAMES = {
    "sin", "cos", "tan", "cot", "sec", "csc",
    "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh",
    "log", "ln", "lg", "exp", "lim", "max", "min", "sup", "inf", "arg", "det",
}

_LIMIT_OPERATORS = {"∑", "∏", "lim"}

_TEXT_WRAPPERS = {"text", "mathrm", "mathbf", "mathit", "mathsf", "operatorname"}
_IGNORED_CMDS = {"left", "right", "displaystyle", "textstyle", "scriptstyle", ",", ";", ":", "!"}
_SPACE_CMDS = {"quad": "  ", "qquad": "   ", " ": " "}


@dataclass
class MathNode:
    kind: str  # "seq", "text", "script", "frac", "sqrt"


@dataclass
class SeqNode(MathNode):
    kind: str = "seq"
    items: List[MathNode] = field(default_factory=list)


@dataclass
class TextNode(MathNode):
    kind: str = "text"
    text: str = ""
    is_op: bool = False


@dataclass
class ScriptNode(MathNode):
    kind: str = "script"
    base: MathNode = field(default_factory=lambda: TextNode(text=""))
    sub: Optional[MathNode] = None
    sup: Optional[MathNode] = None


@dataclass
class FracNode(MathNode):
    kind: str = "frac"
    num: MathNode = field(default_factory=lambda: TextNode(text=""))
    den: MathNode = field(default_factory=lambda: TextNode(text=""))


@dataclass
class SqrtNode(MathNode):
    kind: str = "sqrt"
    inner: MathNode = field(default_factory=lambda: TextNode(text=""))


class _Parser:
    def __init__(self, src: str) -> None:
        self.src = src
        self.n = len(src)
        self.pos = 0
        self.unsupported = False

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.src[self.pos].isspace():
            self.pos += 1

    def _read_cmd(self) -> str:
        # Assumes self.src[self.pos] == '\\'
        self.pos += 1
        if self.pos >= self.n:
            return ""
        if not self.src[self.pos].isalpha():
            ch = self.src[self.pos]
            self.pos += 1
            return ch
        start = self.pos
        while self.pos < self.n and self.src[self.pos].isalpha():
            self.pos += 1
        return self.src[start : self.pos]

    def _read_group_raw(self) -> str:
        self._skip_ws()
        if self.pos >= self.n:
            return ""
        if self.src[self.pos] == "{":
            self.pos += 1
            depth = 1
            start = self.pos
            while self.pos < self.n and depth > 0:
                if self.src[self.pos] == "{":
                    depth += 1
                elif self.src[self.pos] == "}":
                    depth -= 1
                self.pos += 1
            return self.src[start : self.pos - (1 if depth == 0 else 0)]
        ch = self.src[self.pos]
        self.pos += 1
        return ch

    def _read_arg(self, depth: int) -> MathNode:
        self._skip_ws()
        if depth > 8 or self.pos >= self.n:
            return TextNode(text="")
        if self.src[self.pos] == "{":
            self.pos += 1
            node = self.parse_seq(stop_at_brace=True, depth=depth + 1)
            return node
        return self._parse_atom(depth + 1)

    def _parse_atom(self, depth: int) -> MathNode:
        if depth > 8 or self.pos >= self.n:
            return TextNode(text="")
        ch = self.src[self.pos]
        if ch == "{":
            self.pos += 1
            return self.parse_seq(stop_at_brace=True, depth=depth + 1)
        if ch == "\\":
            cmd = self._read_cmd()
            if cmd == "begin":
                self.unsupported = True
                return TextNode(text="")
            if cmd in _IGNORED_CMDS:
                return TextNode(text="")
            if cmd in _SPACE_CMDS:
                return TextNode(text=_SPACE_CMDS[cmd])
            if cmd in {"{", "}"}:
                return TextNode(text=cmd)
            if cmd == "frac" or cmd == "dfrac" or cmd == "tfrac":
                num = self._read_arg(depth + 1)
                den = self._read_arg(depth + 1)
                return FracNode(num=num, den=den)
            if cmd == "sqrt":
                self._skip_ws()
                # Skip optional index [n] gracefully if present
                if self.pos < self.n and self.src[self.pos] == "[":
                    end_b = self.src.find("]", self.pos)
                    if end_b != -1:
                        self.pos = end_b + 1
                inner = self._read_arg(depth + 1)
                return SqrtNode(inner=inner)
            if cmd in _TEXT_WRAPPERS:
                raw = self._read_group_raw()
                return TextNode(text=raw)
            if cmd in _LATEX_SYMBOLS:
                sym = _LATEX_SYMBOLS[cmd]
                is_op = sym in {"∑", "∏", "∫"}
                return TextNode(text=sym, is_op=is_op)
            if cmd in _FUNC_NAMES:
                return TextNode(text=cmd, is_op=(cmd == "lim"))
            # Unknown complex command -> fall back to matplotlib
            self.unsupported = True
            return TextNode(text="")
        if ch == "-":
            self.pos += 1
            return TextNode(text="−")
        self.pos += 1
        return TextNode(text=ch)

    def parse_seq(self, stop_at_brace: bool = False, depth: int = 0) -> MathNode:
        items: List[MathNode] = []
        while self.pos < self.n:
            self._skip_ws()
            if self.pos >= self.n:
                break
            ch = self.src[self.pos]
            if stop_at_brace and ch == "}":
                self.pos += 1
                break
            if ch in {"_", "^"}:
                base: MathNode = items.pop() if items else TextNode(text="")
                sub_node: Optional[MathNode] = None
                sup_node: Optional[MathNode] = None
                while self.pos < self.n:
                    self._skip_ws()
                    if self.pos >= self.n or self.src[self.pos] not in {"_", "^"}:
                        break
                    kind = self.src[self.pos]
                    self.pos += 1
                    arg = self._read_arg(depth + 1)
                    if kind == "_":
                        sub_node = arg
                    else:
                        sup_node = arg
                items.append(ScriptNode(base=base, sub=sub_node, sup=sup_node))
                continue
            atom = self._parse_atom(depth)
            if isinstance(atom, TextNode) and atom.text == "":
                if self.unsupported:
                    break
                continue
            items.append(atom)
        if len(items) == 1:
            return items[0]
        return SeqNode(items=items)


def parse_latex(expr: str) -> Optional[MathNode]:
    """Parse a LaTeX math string into a lightweight MathNode AST, or None if unsupported."""
    cleaned = expr.strip()
    if not cleaned:
        return None
    parser = _Parser(cleaned)
    ast = parser.parse_seq()
    if parser.unsupported:
        return None
    return ast


def _blit_alpha(canvas: np.ndarray, patch: np.ndarray, x: int, y: int) -> None:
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
    canvas[y0:y1, x0:x1] = 1.0 - (1.0 - dst) * (1.0 - src)


def _draw_organic_segment(
    canvas: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    thickness_px: float,
    rng: np.random.Generator,
    bend_amp: float = 1.0,
) -> None:
    """Draw a slightly wavy, pressure-modulated handwritten stroke onto an alpha canvas."""
    dist = max(2.0, math.hypot(x1 - x0, y1 - y0))
    steps = max(8, int(round(dist * 1.4)))
    dx, dy = (x1 - x0) / dist, (y1 - y0) / dist
    nx, ny = -dy, dx
    bend = float(rng.normal(0.0, bend_amp))
    freq = float(rng.uniform(0.6, 1.5)) * math.pi
    phase = float(rng.uniform(0, math.pi))
    h, w = canvas.shape
    base_r = max(0.65, thickness_px * 0.5)
    for i in range(steps + 1):
        t = i / float(steps)
        # Taper slightly at very start/end of pen stroke
        end_taper = min(1.0, 0.55 + 2.2 * min(t, 1.0 - t))
        wave = bend * math.sin(t * math.pi) + 0.35 * bend_amp * math.sin(t * freq + phase)
        px = x0 + (x1 - x0) * t + nx * wave
        py = y0 + (y1 - y0) * t + ny * wave
        ix, iy = int(round(px)), int(round(py))
        if 0 <= ix < w and 0 <= iy < h:
            r = max(1, int(round(base_r * end_taper * float(rng.uniform(0.88, 1.08)))))
            ink_val = float(np.clip(0.88 + rng.normal(0.0, 0.08), 0.72, 1.0))
            cv2.circle(canvas, (ix, iy), r, ink_val, -1, lineType=cv2.LINE_AA)


def _node_contains_frac(node: MathNode) -> bool:
    if isinstance(node, FracNode):
        return True
    if isinstance(node, SeqNode):
        return any(_node_contains_frac(it) for it in node.items)
    if isinstance(node, ScriptNode):
        return (
            _node_contains_frac(node.base)
            or (node.sub is not None and _node_contains_frac(node.sub))
            or (node.sup is not None and _node_contains_frac(node.sup))
        )
    if isinstance(node, SqrtNode):
        return _node_contains_frac(node.inner)
    return False


def has_fraction(expr: str) -> bool:
    return "\\frac" in expr or "\\dfrac" in expr or "\\tfrac" in expr


def _measure_char_math_adv(ch: str, chain: FontChain, font_size: float) -> float:
    if ch == " ":
        return font_size * 0.28
    if ch in "=<>≈≠≤≥→←⇒±":
        return font_size * 0.68
    if ch in "+−×÷":
        return font_size * 0.56
    try:
        pil_font, _ = chain.resolve(ch, int(round(max(10.0, font_size))))
        adv = float(pil_font.getlength(ch))
    except Exception:
        try:
            pil_font, _ = chain.resolve(ch, int(round(max(10.0, font_size))))
            bbox = pil_font.getbbox(ch)
            adv = float(bbox[2] - bbox[0]) if bbox else font_size * 0.52
        except Exception:
            adv = font_size * 0.52
    return max(adv * 1.04, font_size * 0.24)


def _crop_alpha_with_baseline(alpha: np.ndarray, baseline_y: int) -> Tuple[np.ndarray, int]:
    ys, xs = np.nonzero(alpha > 0.03)
    if len(ys) == 0:
        return np.zeros((4, 4), dtype=np.float32), 2
    y0 = max(0, int(ys.min()) - 2)
    y1 = min(alpha.shape[0], int(ys.max()) + 3)
    x0 = max(0, int(xs.min()) - 2)
    x1 = min(alpha.shape[1], int(xs.max()) + 3)
    return alpha[y0:y1, x0:x1], baseline_y - y0


def render_handwritten_math(
    expr: str,
    chain: FontChain,
    glyph_render_fn: Callable[..., Tuple[Optional[np.ndarray], int, int]],
    font_size: float,
    target_stroke_px: float,
    slant_deg: float,
    messiness: float,
    char_aspect_x: float,
    rng: np.random.Generator,
    is_block: bool = False,
) -> Optional[Tuple[np.ndarray, int]]:
    """Render a LaTeX expression natively using the active handwriting FontChain.

    Returns (alpha_1x, baseline_y_in_patch) so inline formulas align seamlessly on the text line.
    Returns None if the expression uses unsupported LaTeX features.
    """
    ast = parse_latex(expr)
    if ast is None:
        return None

    base_fs = font_size * (1.06 if is_block else 0.96)
    rot_j = 1.4 + 3.2 * messiness
    warp_amp = 0.35 + 0.72 * messiness
    y_j = 0.6 + 1.5 * messiness

    def render_node(node: MathNode, fs: float, depth: int = 0) -> Tuple[np.ndarray, int]:
        """Return (alpha_patch, baseline_y_from_top)."""
        stroke_cur = max(1.0, target_stroke_px * max(0.70, fs / max(base_fs, 1.0)))

        if isinstance(node, TextNode):
            text = node.text
            if not text:
                return np.zeros((4, 4), dtype=np.float32), 2
            # Allocate generous scratch canvas
            est_w = int(round(sum(_measure_char_math_adv(c, chain, fs) for c in text) + fs * 2.2))
            est_h = int(round(fs * 2.6))
            canvas = np.zeros((max(16, est_h), max(16, est_w)), dtype=np.float32)
            base_y = int(round(est_h * 0.62))
            cur_x = fs * 0.45
            y_walk = 0.0
            slant_walk = 0.0
            for ch in text:
                y_walk = float(np.clip(0.70 * y_walk + rng.normal(0.0, 0.85 * messiness), -3.5 * messiness, 3.5 * messiness))
                slant_walk = float(np.clip(0.68 * slant_walk + rng.normal(0.0, 1.6 * messiness), -6.5, 6.5))
                if ch == " ":
                    cur_x += fs * 0.28
                    continue
                # Slight extra spacing around binary/relation operators
                pad_l = fs * 0.14 if ch in "=≈≠≤≥→←⇒" else (fs * 0.08 if ch in "+−×÷±" else 0.0)
                pad_r = fs * 0.14 if ch in "=≈≠≤≥→←⇒" else (fs * 0.08 if ch in "+−×÷±" else 0.0)
                cur_x += pad_l
                fs_c = fs * float(rng.uniform(0.95, 1.05))
                # Gentle italic slant boost for single ASCII math variables
                var_slant = 4.0 if (ch.isascii() and ch.isalpha() and not node.is_op) else 0.0
                patch, ox, oy = glyph_render_fn(
                    ch,
                    chain,
                    fs_c,
                    stroke_cur,
                    slant_deg + var_slant + slant_walk,
                    float(rng.normal(0.0, rot_j * 0.75)),
                    warp_amp,
                    rng,
                    char_aspect_x=char_aspect_x,
                    force_hand_style=True,
                )
                if patch is not None:
                    px = int(round(cur_x + ox + rng.normal(0.0, 0.8 * messiness)))
                    py = int(round(base_y + oy + y_walk + rng.normal(0.0, y_j * 0.5)))
                    _blit_alpha(canvas, patch, px, py)
                cur_x += _measure_char_math_adv(ch, chain, fs) + pad_r + float(rng.normal(0.0, 0.65 * messiness))
            return _crop_alpha_with_baseline(canvas, base_y)

        if isinstance(node, SeqNode):
            parts = [render_node(it, fs, depth + 1) for it in node.items]
            if not parts:
                return np.zeros((4, 4), dtype=np.float32), 2
            max_above = max(by for _, by in parts)
            max_below = max(a.shape[0] - by for a, by in parts)
            total_w = sum(a.shape[1] for a, _ in parts) + max(0, len(parts) - 1) * int(round(fs * 0.09)) + 16
            total_h = max_above + max_below + 14
            canvas = np.zeros((max(12, total_h), max(12, total_w)), dtype=np.float32)
            base_y = max_above + 7
            cur_x = 6
            y_walk = 0.0
            for idx_p, (patch, p_by) in enumerate(parts):
                y_walk = float(np.clip(0.65 * y_walk + rng.normal(0.0, 0.7 * messiness), -2.5 * messiness, 2.5 * messiness))
                py = int(round(base_y - p_by + y_walk))
                _blit_alpha(canvas, patch, int(round(cur_x)), py)
                gap = fs * 0.08 + float(rng.normal(0.0, 0.8 * messiness))
                cur_x += patch.shape[1] + max(1.0, gap)
            return _crop_alpha_with_baseline(canvas, base_y)

        if isinstance(node, ScriptNode):
            base_a, base_by = render_node(node.base, fs, depth + 1)
            sub_fs = fs * 0.62
            is_limit = isinstance(node.base, TextNode) and node.base.text in _LIMIT_OPERATORS
            sub_r = render_node(node.sub, sub_fs, depth + 1) if node.sub is not None else None
            sup_r = render_node(node.sup, sub_fs, depth + 1) if node.sup is not None else None

            if is_limit:
                # Stack limits below and above operator (e.g. lim_{m→∞}, ∑_{i=0}^{N-1})
                w_all = max([base_a.shape[1]] + ([sub_r[0].shape[1]] if sub_r else []) + ([sup_r[0].shape[1]] if sup_r else [])) + 14
                h_sup = (sup_r[0].shape[0] + 3) if sup_r else 0
                h_sub = (sub_r[0].shape[0] + 3) if sub_r else 0
                total_h = h_sup + base_a.shape[0] + h_sub + 10
                canvas = np.zeros((total_h, w_all), dtype=np.float32)
                cx = w_all * 0.5
                y_cur = 5
                if sup_r is not None:
                    sa, _ = sup_r
                    _blit_alpha(canvas, sa, int(round(cx - sa.shape[1] * 0.5 + rng.normal(0, 1.2))), y_cur)
                    y_cur += sa.shape[0] + 3
                _blit_alpha(canvas, base_a, int(round(cx - base_a.shape[1] * 0.5)), y_cur)
                base_y = y_cur + base_by
                y_cur += base_a.shape[0] + 3
                if sub_r is not None:
                    sa, _ = sub_r
                    _blit_alpha(canvas, sa, int(round(cx - sa.shape[1] * 0.5 + rng.normal(0, 1.2))), y_cur)
                return _crop_alpha_with_baseline(canvas, base_y)

            # Inline subscript / superscript (e.g. m_x^2, R_x, 10^{-5})
            scr_w = max(
                sub_r[0].shape[1] if sub_r else 0,
                sup_r[0].shape[1] if sup_r else 0,
            )
            sup_lift = int(round(fs * 0.44))
            sub_drop = int(round(fs * 0.22))
            above = max(base_by, (sup_r[0].shape[0] + sup_lift - int(round(sub_fs * 0.28))) if sup_r else 0)
            below = max(base_a.shape[0] - base_by, (sub_r[0].shape[0] + sub_drop - int(round(sub_fs * 0.55))) if sub_r else 0)
            total_w = base_a.shape[1] + scr_w + 12
            total_h = above + below + 14
            canvas = np.zeros((max(12, total_h), max(12, total_w)), dtype=np.float32)
            base_y = above + 7
            _blit_alpha(canvas, base_a, 4, base_y - base_by)
            sx = 4 + base_a.shape[1] + 1
            if sup_r is not None:
                sa, s_by = sup_r
                sy = base_y - sup_lift - s_by + int(round(sub_fs * 0.35))
                _blit_alpha(canvas, sa, sx + int(round(rng.normal(0, 0.8))), int(round(sy)))
            if sub_r is not None:
                sa, s_by = sub_r
                sy = base_y + sub_drop - s_by + int(round(sub_fs * 0.15))
                _blit_alpha(canvas, sa, sx + int(round(rng.normal(0, 0.8))), int(round(sy)))
            return _crop_alpha_with_baseline(canvas, base_y)

        if isinstance(node, FracNode):
            frac_fs = fs * (0.82 if depth == 0 else 0.74)
            num_a, _ = render_node(node.num, frac_fs, depth + 1)
            den_a, _ = render_node(node.den, frac_fs, depth + 1)
            bar_pad_x = max(5, int(round(fs * 0.16)))
            bar_w = max(num_a.shape[1], den_a.shape[1]) + bar_pad_x * 2
            gap_v = max(4, int(round(fs * 0.12)))
            bar_thick = max(1.3, target_stroke_px * 0.82)
            total_w = bar_w + 14
            total_h = num_a.shape[0] + den_a.shape[0] + gap_v * 2 + 18
            canvas = np.zeros((total_h, total_w), dtype=np.float32)
            bar_y = num_a.shape[0] + gap_v + 6
            cx = total_w * 0.5
            # Slight casual horizontal jitter on numerator & denominator centering
            _blit_alpha(canvas, num_a, int(round(cx - num_a.shape[1] * 0.5 + rng.normal(0, 1.8 * messiness))), 6)
            _blit_alpha(canvas, den_a, int(round(cx - den_a.shape[1] * 0.5 + rng.normal(0, 1.8 * messiness))), bar_y + gap_v)
            # Hand-drawn organic fraction bar with tiny slope & bend
            slope = float(rng.normal(0.0, 0.025 * max(0.5, messiness)))
            x0 = 7.0 + float(rng.normal(0, 1.2))
            x1 = float(total_w - 7.0) + float(rng.normal(0, 1.2))
            _draw_organic_segment(
                canvas,
                x0,
                bar_y - slope * bar_w * 0.5,
                x1,
                bar_y + slope * bar_w * 0.5,
                bar_thick,
                rng,
                bend_amp=0.85 * max(0.4, messiness),
            )
            # Align fraction bar with the math axis (~0.33 * fs above text baseline)
            base_y = bar_y + int(round(fs * 0.32))
            return _crop_alpha_with_baseline(canvas, base_y)

        if isinstance(node, SqrtNode):
            in_a, in_by = render_node(node.inner, fs * 0.94, depth + 1)
            hook_w = max(14, int(round(fs * 0.52)))
            pad_top = max(7, int(round(fs * 0.22)))
            total_w = hook_w + in_a.shape[1] + 12
            total_h = in_a.shape[0] + pad_top + 10
            canvas = np.zeros((total_h, total_w), dtype=np.float32)
            _blit_alpha(canvas, in_a, hook_w + 3, pad_top)
            stroke_t = max(1.3, target_stroke_px * 0.85)
            y_top = pad_top - 3.0
            y_bot = float(pad_top + in_a.shape[0] - 3)
            y_mid = float(pad_top + in_a.shape[0] * 0.55)
            # Handwritten check-hook + uneven roof bar
            _draw_organic_segment(canvas, 3.0, y_mid, hook_w * 0.38, y_bot, stroke_t, rng, bend_amp=0.6)
            _draw_organic_segment(canvas, hook_w * 0.38, y_bot, hook_w + 1.0, y_top, stroke_t, rng, bend_amp=0.7)
            _draw_organic_segment(canvas, hook_w + 1.0, y_top, total_w - 4.0, y_top + float(rng.normal(0, 1.4)), stroke_t, rng, bend_amp=0.8)
            return _crop_alpha_with_baseline(canvas, pad_top + in_by)

        return np.zeros((4, 4), dtype=np.float32), 2

    alpha, base_y = render_node(ast, base_fs, 0)
    if alpha.size == 0 or float(alpha.max()) < 0.05:
        return None
    return alpha, int(base_y)
