"""PDF content extractor with smart paragraph unwrapping and inline super/subscript support."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Tuple

import fitz  # PyMuPDF

# Characters considered CJK (no space needed when joining wrapped lines)
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]")

# Patterns that strongly indicate the start of a new paragraph / question item
_NEW_PARA_RE = re.compile(
    r"^\s*(?:"
    r"R\d+[\.、:\s]|"
    r"Q\d+[\.、:\s]|"
    r"第[一二三四五六七八九十百千万\d]+[章节题部分点]|"
    r"[一二三四五六七八九十]+、|"
    r"\d+[\.、\)]|"
    r"\d+-\d+[\s\.、]|"
    r"[\(（]\d+[\)）]|"
    r"[a-zA-Z][\.、\)]|"
    r"[①②③④⑤⑥⑦⑧⑨⑩]|"
    r"解\s*[:：]|答\s*[:：]|解析\s*[:：]|证明\s*[:：]|题目\s*[:：]|问题\s*[:：]|注\s*[:：]|"
    r"[•·▪\-—\*]\s+"
    r")"
)

_SENTENCE_END_CHARS = set("。！？；：.!?;:")


@dataclass
class ParsedDocument:
    text: str
    source_pages: int
    char_count: int
    paragraph_count: int
    pages_preview: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _join_wrapped_lines(prev_line: str, next_line: str) -> str:
    prev = prev_line.rstrip()
    nxt = next_line.lstrip()
    if not prev:
        return nxt
    if not nxt:
        return prev
    if prev.endswith("-") and len(prev) >= 2 and prev[-2].isascii() and prev[-2].isalpha() and nxt[0].isascii():
        return prev[:-1] + nxt
    if _CJK_RE.search(prev[-1]) or _CJK_RE.search(nxt[0]):
        return prev + nxt
    return prev + " " + nxt


def _extract_line_text_with_scripts(line: dict) -> Tuple[str, float, float, float]:
    """Return (text_with_script_markup, baseline_y, line_top, line_bottom)."""
    spans = [s for s in line.get("spans", []) if s.get("text", "")]
    if not spans:
        bbox = line.get("bbox", [0, 0, 0, 0])
        return "", float(bbox[3]), float(bbox[1]), float(bbox[3])

    # Estimate dominant font size and baseline using weighted length
    weighted_sizes = []
    weighted_origins = []
    for s in spans:
        txt = s["text"].strip()
        if not txt:
            continue
        w = max(1, len(txt))
        weighted_sizes.extend([float(s.get("size", 12.0))] * w)
        origin_y = float(s.get("origin", [0, s["bbox"][3]])[1])
        weighted_origins.extend([origin_y] * w)

    if weighted_sizes:
        weighted_sizes.sort()
        weighted_origins.sort()
        base_size = weighted_sizes[len(weighted_sizes) // 2]
        base_y = weighted_origins[len(weighted_origins) // 2]
    else:
        base_size = float(spans[0].get("size", 12.0))
        base_y = float(line["bbox"][3])

    parts: List[str] = []
    for s in spans:
        txt = s["text"]
        if not txt:
            continue
        size = float(s.get("size", base_size))
        origin_y = float(s.get("origin", [0, base_y])[1])
        flags = int(s.get("flags", 0))
        stripped = txt.strip()
        is_super_flag = bool(flags & 1)  # PyMuPDF superscript flag
        is_small = size < 0.82 * base_size
        dy = origin_y - base_y
        if stripped and (is_super_flag or (is_small and dy < -0.18 * base_size)):
            lead_sp = txt[: len(txt) - len(txt.lstrip())]
            trail_sp = txt[len(txt.rstrip()) :]
            parts.append(f"{lead_sp}^{{{stripped}}}{trail_sp}")
        elif stripped and is_small and dy > 0.14 * base_size:
            lead_sp = txt[: len(txt) - len(txt.lstrip())]
            trail_sp = txt[len(txt.rstrip()) :]
            parts.append(f"{lead_sp}_{{{stripped}}}{trail_sp}")
        else:
            parts.append(txt)

    text = "".join(parts).strip()
    # Normalize weird PDF bullet/ligature characters
    text = (
        text.replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("\u00a0", " ")
        .replace("\u200b", "")
    )
    bbox = line.get("bbox", [0, base_y - base_size, 0, base_y])
    return text, base_y, float(bbox[1]), float(bbox[3])


def parse_pdf(pdf_path: str | Path) -> ParsedDocument:
    """Extract clean, paragraph-aware text (with lightweight ^{}/_{} markup) from a PDF."""
    path = Path(pdf_path)
    doc = fitz.open(str(path))
    all_paragraphs: List[str] = []
    pages_preview: List[str] = []

    try:
        page_count = len(doc)
        for page in doc:
            page_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_PRESERVE_LIGATURES)
            raw_lines = []
            for block in page_dict.get("blocks", []):
                if block.get("type", 0) != 0:
                    continue
                b_bbox = block.get("bbox", [0, 0, 0, 0])
                for line in block.get("lines", []):
                    txt, base_y, top_y, bot_y = _extract_line_text_with_scripts(line)
                    if not txt:
                        continue
                    x0 = float(line.get("bbox", b_bbox)[0])
                    x1 = float(line.get("bbox", b_bbox)[2])
                    raw_lines.append(
                        {
                            "text": txt,
                            "x0": x0,
                            "x1": x1,
                            "top": top_y,
                            "bot": bot_y,
                            "h": max(1.0, bot_y - top_y),
                            "base_y": base_y,
                        }
                    )

            if not raw_lines:
                pages_preview.append("")
                continue

            # Sort lines top-to-bottom, left-to-right (grouping very close baselines)
            heights = sorted(ln["h"] for ln in raw_lines)
            med_h = heights[len(heights) // 2]
            raw_lines.sort(key=lambda ln: (round(ln["base_y"] / max(med_h * 0.45, 2.0)), ln["x0"]))

            # Compute typical left margin and right edge for soft-wrap detection
            x0s = sorted(ln["x0"] for ln in raw_lines)
            min_x0 = x0s[max(0, int(len(x0s) * 0.1))]
            x1s = sorted(ln["x1"] for ln in raw_lines)
            max_x1 = x1s[min(len(x1s) - 1, int(len(x1s) * 0.9))]
            page_content_w = max(100.0, max_x1 - min_x0)

            page_paras: List[str] = []
            prev = None
            for ln in raw_lines:
                txt = ln["text"]
                if prev is None:
                    page_paras.append(txt)
                    prev = ln
                    continue

                gap = ln["top"] - prev["bot"]
                new_para = False
                if gap > 0.72 * med_h:
                    new_para = True
                elif _NEW_PARA_RE.match(txt):
                    new_para = True
                elif ln["x0"] - min_x0 > 1.3 * med_h and (prev["text"] and prev["text"][-1] in _SENTENCE_END_CHARS):
                    new_para = True
                elif prev["x1"] - min_x0 < 0.72 * page_content_w and prev["text"] and prev["text"][-1] in _SENTENCE_END_CHARS:
                    new_para = True

                if new_para:
                    if gap > 2.2 * med_h and page_paras and page_paras[-1] != "":
                        page_paras.append("")
                    page_paras.append(txt)
                else:
                    page_paras[-1] = _join_wrapped_lines(page_paras[-1], txt)
                prev = ln

            all_paragraphs.extend(page_paras)
            pages_preview.append("\n".join(page_paras))
    finally:
        doc.close()

    full_text = "\n".join(p.strip() for p in all_paragraphs if p.strip())
    # If text extraction got nothing (likely scanned PDF), provide a helpful placeholder message
    return ParsedDocument(
        text=full_text,
        source_pages=page_count,
        char_count=len(full_text),
        paragraph_count=len([p for p in all_paragraphs if p.strip()]),
        pages_preview=pages_preview,
    )
