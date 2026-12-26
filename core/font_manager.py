"""Font discovery, cmap coverage inspection, auto-matching, and fallback chain."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = PROJECT_ROOT / "fonts"
CUSTOM_FONTS_DIR = FONTS_DIR / "custom"

# High-frequency Simplified Chinese characters for coverage estimation
COMMON_SIMPLIFIED_SAMPLE = (
    "的一是不了人我在有他这为之大来以个中上们到说国和地也子时道出而要于就下得可你年生"
    "自会那后能对着事其里所去行过家十用发天如然作方成者多日都三小军二无同么经法当起"
    "与好看学进种将还分此心前面又定见只主没公从使情明理因应通问体变现动电实开机外"
    "高意长水最正话很先工力门表特制度关点第全化两量手问该位给向相美重教解设联结"
    "传输协议控制网络应用层端连接状态延迟数据发送时序确认超时重传号识别重复"
    "简答题公式结果计算因为所以因此可以能够如果那么则当于或者虽然但是通过进行"
    "无有是并及等其对从在至之间内外部过程机制方法特点原因影响作用分析比较说明"
    "这那哪谁什么怎么为何怎样多少几各种类项条个次件份张页段行字句词文"
)

# Metadata hints for known fonts (friendly Chinese name, style tags)
KNOWN_FONT_META: Dict[str, Tuple[str, List[str]]] = {
    "chenyuluoyan-2.0-thin.ttf": ("辰宇落雁体 (细笔手写)", ["thin", "casual", "handwriting"]),
    "jasonhandwriting1.ttf": ("清松手写体 1 (日常硬笔)", ["thin", "casual", "handwriting", "neat"]),
    "jasonhandwriting2.ttf": ("清松手写体 2 (自然连笔)", ["medium", "casual", "handwriting"]),
    "jasonhandwriting3.ttf": ("清松手写体 3 (快写圆润)", ["medium", "casual", "handwriting"]),
    "jasonhandwriting5.ttf": ("清松手写体 5 (快写行书)", ["thin", "cursive", "fast", "handwriting"]),
    "longcang-regular.ttf": ("龙藏体 (随性快写)", ["thin", "cursive", "fast", "handwriting"]),
    "zhimangxing-regular.ttf": ("志莽行书 (流畅行草)", ["medium", "cursive", "fast", "handwriting"]),
    "liujianmaocao-regular.ttf": ("刘建毛草 (潦草草书)", ["medium", "cursive", "fast", "handwriting"]),
    "lxgwwenkai-regular.ttf": ("霞鹜文楷 (清秀楷体)", ["thin", "neat", "handwriting"]),
    "yyb.ttf": ("手写体 YYB (本地)", ["medium", "neat"]),
    "stxingka.ttf": ("华文行楷 (连笔)", ["thick", "cursive", "calligraphy"]),
    "stkaiti.ttf": ("华文楷体 (规整)", ["medium", "neat", "calligraphy"]),
    "simkai.ttf": ("楷体 (标准手写)", ["medium", "neat"]),
    "fzytk.ttf": ("方正姚体 (清瘦)", ["thin", "neat"]),
    "fzstk.ttf": ("方正舒体 (柔和连笔)", ["medium", "cursive", "handwriting"]),
    "simfang.ttf": ("仿宋 (工整)", ["thin", "neat"]),
}

# Candidate Windows system font filenames to scan (case-insensitive)
SYSTEM_HANDWRITING_CANDIDATES = [
    "yyb.ttf",
    "STXINGKA.TTF",
    "STKAITI.TTF",
    "simkai.ttf",
    "FZSTK.TTF",
    "FZYTK.TTF",
    "simfang.ttf",
]

MATH_FALLBACK_CANDIDATES = [
    "cambria.ttc",
    "seguisym.ttf",
    "msyh.ttc",
    "simhei.ttf",
    "simsun.ttc",
    "arial.ttf",
    "times.ttf",
]


@dataclass
class FontInfo:
    id: str
    name: str
    path: str
    style_tags: List[str] = field(default_factory=list)
    stroke_ratio: float = 0.08
    simplified_coverage: float = 0.0
    ascii_coverage: float = 0.0
    is_custom: bool = False
    is_bundled: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _measure_font_stroke_ratio(font_path: str, test_size: int = 96) -> float:
    """Measure median stroke width divided by font size using distance transform."""
    try:
        pil_font = ImageFont.truetype(font_path, test_size)
        sample_chars = ["中", "国", "大", "日", "A", "H", "R"]
        ratios: List[float] = []
        for ch in sample_chars:
            canvas = Image.new("L", (test_size * 2, test_size * 2), 0)
            draw = ImageDraw.Draw(canvas)
            draw.text((test_size // 4, test_size // 4), ch, font=pil_font, fill=255)
            arr = np.array(canvas)
            if np.count_nonzero(arr > 128) < 40:
                continue
            mask = (arr > 128).astype(np.uint8)
            dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            dil = cv2.dilate(dist, np.ones((3, 3), np.uint8))
            ridge = dist[(dist >= dil) & (dist >= 0.8)]
            if len(ridge) > 0:
                ratios.append(float(2.0 * np.median(ridge) / test_size))
        if ratios:
            return float(np.clip(np.median(ratios), 0.025, 0.22))
    except Exception:
        pass
    return 0.08


def _inspect_cmap(font_path: str) -> Tuple[Set[int], float, float]:
    """Return (codepoint_set, simplified_coverage, ascii_coverage)."""
    try:
        font = TTFont(font_path, fontNumber=0, lazy=True)
        cmap = font.getBestCmap() or {}
        font.close()
        cps = set(cmap.keys())
    except Exception:
        return set(), 0.0, 0.0
    simp_chars = set(COMMON_SIMPLIFIED_SAMPLE)
    simp_cov = sum(1 for c in simp_chars if ord(c) in cps) / max(len(simp_chars), 1)
    ascii_chars = [chr(i) for i in range(33, 127)]
    ascii_cov = sum(1 for c in ascii_chars if ord(c) in cps) / len(ascii_chars)
    return cps, float(simp_cov), float(ascii_cov)


def _font_id_from_path(path: Path) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", path.stem).strip("_").lower()
    h = hashlib.md5(str(path).encode("utf-8", errors="ignore")).hexdigest()[:6]
    return f"{stem}_{h}" if stem else f"font_{h}"


class FontChain:
    """Ordered primary + fallback fonts guaranteeing zero missing tofu glyphs."""

    def __init__(
        self,
        primary: FontInfo,
        fallbacks: List[FontInfo],
        cmap_cache: Dict[str, Set[int]],
    ) -> None:
        self.primary = primary
        self.fallbacks = [f for f in fallbacks if f.path != primary.path]
        self._ordered = [primary] + self.fallbacks
        self._cmap_cache = cmap_cache
        self._pil_cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}

    def get_pil_font(self, info: FontInfo, size: int) -> ImageFont.FreeTypeFont:
        size = max(8, int(round(size)))
        key = (info.path, size)
        if key not in self._pil_cache:
            self._pil_cache[key] = ImageFont.truetype(info.path, size)
        return self._pil_cache[key]

    def resolve(self, ch: str, size: int) -> Tuple[ImageFont.FreeTypeFont, FontInfo]:
        cp = ord(ch)
        for info in self._ordered:
            cps = self._cmap_cache.get(info.path)
            if cps is not None and cp in cps:
                return self.get_pil_font(info, size), info
        # Fall back to primary even if missing (should be extremely rare)
        return self.get_pil_font(self.primary, size), self.primary

    def has_char(self, ch: str) -> bool:
        cp = ord(ch)
        return any(cp in self._cmap_cache.get(info.path, ()) for info in self._ordered)


class FontManager:
    """Manages bundled, Windows system, and user-uploaded handwriting fonts."""

    def __init__(self, fonts_dir: Path | None = None) -> None:
        self.fonts_dir = Path(fonts_dir) if fonts_dir else FONTS_DIR
        self.custom_dir = self.fonts_dir / "custom"
        self.fonts_dir.mkdir(parents=True, exist_ok=True)
        self.custom_dir.mkdir(parents=True, exist_ok=True)
        self._fonts: List[FontInfo] = []
        self._fallbacks: List[FontInfo] = []
        self._cmap_cache: Dict[str, Set[int]] = {}
        self.refresh()

    def _register_font(
        self, path: Path, is_custom: bool = False, is_bundled: bool = False
    ) -> Optional[FontInfo]:
        if not path.exists() or path.suffix.lower() not in {".ttf", ".otf", ".ttc"}:
            return None
        resolved = str(path.resolve())
        if resolved in self._cmap_cache:
            for existing in self._fonts + self._fallbacks:
                if existing.path == resolved:
                    return existing
        cps, simp_cov, ascii_cov = _inspect_cmap(resolved)
        if not cps:
            return None
        self._cmap_cache[resolved] = cps
        low_name = path.name.lower()
        if low_name in KNOWN_FONT_META:
            name, tags = KNOWN_FONT_META[low_name]
            tags = list(tags)
        else:
            name = path.stem + (" (自定义)" if is_custom else "")
            tags = ["custom"] if is_custom else ["system"]
        stroke_ratio = _measure_font_stroke_ratio(resolved)
        info = FontInfo(
            id=_font_id_from_path(path),
            name=name,
            path=resolved,
            style_tags=tags,
            stroke_ratio=round(stroke_ratio, 4),
            simplified_coverage=round(simp_cov, 3),
            ascii_coverage=round(ascii_cov, 3),
            is_custom=is_custom,
            is_bundled=is_bundled,
        )
        return info

    def refresh(self) -> None:
        self._fonts = []
        self._fallbacks = []
        self._cmap_cache = {}
        seen_paths: Set[str] = set()

        def add_main(info: Optional[FontInfo]) -> None:
            if info and info.path not in seen_paths and (
                info.simplified_coverage >= 0.45 or info.is_custom or info.is_bundled
            ):
                seen_paths.add(info.path)
                self._fonts.append(info)

        # 1. Custom user-uploaded fonts (highest priority)
        for p in sorted(self.custom_dir.glob("*")):
            add_main(self._register_font(p, is_custom=True))

        # 2. Bundled open-source handwriting fonts
        for p in sorted(self.fonts_dir.glob("*")):
            if p.is_file() and p.suffix.lower() in {".ttf", ".otf", ".ttc"}:
                add_main(self._register_font(p, is_bundled=True))

        # 3. Windows user & system handwriting-like fonts
        win_dirs = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts",
            Path(r"C:\Windows\Fonts"),
        ]
        for cand in SYSTEM_HANDWRITING_CANDIDATES:
            for d in win_dirs:
                if not d.exists():
                    continue
                target = d / cand
                if target.exists():
                    add_main(self._register_font(target))
                    break

        # 4. Build fallback font pool (good CJK + math/symbol coverage)
        fb_seen: Set[str] = set()
        # Prefer high-coverage handwriting fonts first in fallbacks
        for f in sorted(self._fonts, key=lambda x: -x.simplified_coverage):
            if f.simplified_coverage >= 0.85 and f.path not in fb_seen:
                fb_seen.add(f.path)
                self._fallbacks.append(f)
        for cand in MATH_FALLBACK_CANDIDATES:
            for d in win_dirs:
                if not d.exists():
                    continue
                target = d / cand
                if target.exists():
                    info = self._register_font(target)
                    if info and info.path not in fb_seen:
                        fb_seen.add(info.path)
                        self._fallbacks.append(info)
                    break

        # Ultimate guard: if _fonts is somehow empty, promote first fallback
        if not self._fonts and self._fallbacks:
            self._fonts.append(self._fallbacks[0])

    def list_fonts(self) -> List[FontInfo]:
        return list(self._fonts)

    def get_font(self, font_id: Optional[str]) -> FontInfo:
        if font_id:
            for f in self._fonts:
                if f.id == font_id or f.name == font_id or Path(f.path).name.lower() == font_id.lower():
                    return f
        return self._fonts[0]

    def add_custom_font(self, src_path: Path, display_filename: str | None = None) -> FontInfo:
        name = display_filename or src_path.name
        safe_name = re.sub(r'[<>:"/\\|?*]+', "_", name)
        if Path(safe_name).suffix.lower() not in {".ttf", ".otf", ".ttc"}:
            raise ValueError("仅支持 .ttf / .otf / .ttc 字体文件")
        dest = self.custom_dir / safe_name
        shutil.copyfile(str(src_path), str(dest))
        # Validate font
        cps, _, _ = _inspect_cmap(str(dest))
        if not cps:
            dest.unlink(missing_ok=True)
            raise ValueError("无法解析该字体文件，请确认文件完整有效")
        self.refresh()
        target = str(dest.resolve())
        for f in self._fonts:
            if f.path == target:
                return f
        raise ValueError("字体注册失败")

    def auto_match_font(
        self,
        stroke_ratio: float,
        slant_deg: float = 0.0,
        messiness: float = 0.5,
        cursiveness: float = 0.5,
    ) -> FontInfo:
        """Select the best-matching handwriting font given reference metrics."""
        if not self._fonts:
            raise RuntimeError("未找到可用的手写字体")

        def score(f: FontInfo) -> float:
            # Prefer high Simplified Chinese coverage so pages render cleanly and coherently
            cov_bonus = 2.0 if f.simplified_coverage >= 0.9 else (
                1.0 if f.simplified_coverage >= 0.7 else -1.5
            )
            # Prefer true handwriting fonts over stiff serif/kai fonts
            tags = set(f.style_tags)
            hw_bonus = 0.0
            if "handwriting" in tags:
                hw_bonus += 1.2
            if f.is_bundled and "handwriting" in tags:
                hw_bonus += 0.75
            if "custom" in tags:
                hw_bonus += 0.3
            if "casual" in tags and messiness >= 0.35:
                hw_bonus += 0.5
            # Strongly favor brisk cursive/fast fonts for fast note-taking / scrawled references
            if ("fast" in tags or "cursive" in tags) and (cursiveness >= 0.45 or messiness >= 0.50):
                hw_bonus += 1.6 if f.is_bundled and f.simplified_coverage >= 0.90 else 0.7
            if "neat" in tags and cursiveness >= 0.50:
                hw_bonus -= 0.6
            elif "neat" in tags and messiness < 0.35:
                hw_bonus += 0.5
            # Match stroke ratio closely
            stroke_penalty = abs(f.stroke_ratio - stroke_ratio) * 14.0
            # Penalize very stiff non-handwriting fallback names slightly
            stiff_penalty = 0.8 if Path(f.path).name.lower() in {"simfang.ttf", "simkai.ttf"} else 0.0
            return cov_bonus + hw_bonus - stroke_penalty - stiff_penalty

        ranked = sorted(self._fonts, key=score, reverse=True)
        return ranked[0]

    def build_chain(self, font_id: Optional[str] = None) -> FontChain:
        primary = self.get_font(font_id)
        # Order fallbacks: prefer stroke-width-similar CJK handwriting/kai fonts first, then math symbols
        others = [
            f
            for f in self._fallbacks
            if f.path != primary.path
        ]
        # Separate CJK vs symbol/math fallbacks
        cjk_fb = sorted(
            [f for f in others if f.simplified_coverage >= 0.85],
            key=lambda f: (
                0 if "handwriting" in f.style_tags else 1,
                abs(f.stroke_ratio - primary.stroke_ratio),
            ),
        )
        sym_fb = [f for f in others if f.simplified_coverage < 0.85]
        return FontChain(primary=primary, fallbacks=cjk_fb + sym_fb, cmap_cache=self._cmap_cache)


_DEFAULT_MANAGER: Optional[FontManager] = None


def get_font_manager() -> FontManager:
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        _DEFAULT_MANAGER = FontManager()
    return _DEFAULT_MANAGER
