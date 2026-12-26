"""Comprehensive unit and end-to-end tests for the handwriting style transfer PDF generator."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import cv2
import fitz
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.font_manager import get_font_manager
from core.handwriting_renderer import render_pages, render_single_page
from core.pdf_assembler import images_to_pdf, images_to_zip
from core.pdf_parser import parse_pdf
from core.style_analyzer import analyze_reference_image
from core.utils import load_image_rgb, save_image_rgb

_ENV_REF_IMAGE = os.environ.get("TEST_REF_IMAGE", "").strip()
USER_REF_IMAGE = Path(_ENV_REF_IMAGE) if _ENV_REF_IMAGE else Path("__missing_test_ref_image__")


def _create_synthetic_blue_ruled_ref(path: Path) -> Path:
    """Create a synthetic lined notebook sheet with blue handwriting."""
    w, h = 900, 1200
    paper = np.full((h, w, 3), (242, 239, 230), dtype=np.uint8)
    # Subtle grain
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 2.2, (h, w, 1))
    paper = np.clip(paper.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    # Light gray-blue horizontal ruled lines every 60px
    for y in range(120, h - 80, 60):
        cv2.line(paper, (30, y), (w - 30, y), (195, 208, 222), 2)
    img = Image.fromarray(paper)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(r"C:\Windows\Fonts\simkai.ttf", 36)
    sample_lines = [
        "R3 为什么应用开发者选择 UDP 而不是 TCP？",
        "①无连接建立延迟；②无连接状态；",
        "③首部开销小；④应用层可精确控制发送时机。",
        "R5 运行在 UDP 上的应用能否实现可靠数据传输？",
        "可以，在应用层自行实现可靠传输机制。",
        "R9 rdt 协议为何引入序号？识别重复分组。",
        "R10 rdt 为何引入定时器？超时重传确认。",
    ]
    blue_ink = (25, 62, 178)
    for i, line in enumerate(sample_lines):
        draw.text((70, 120 + i * 60 - 40), line, font=font, fill=blue_ink)
    img.save(str(path))
    return path


def _create_sample_pdf(path: Path) -> Path:
    """Create a multi-paragraph Chinese short-answer + formula PDF."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    font_path = r"C:\Windows\Fonts\msyh.ttc"
    page.insert_font(fontname="msyh", fontfile=font_path)
    lines = [
        "R3 为什么应用开发者会选择运行在 UDP 之上的应用而不是 TCP？",
        "① 无连接建立延迟；② 无连接状态，服务器可维护更多活跃客户；",
        "③ 分组首部开销小（UDP 仅 8 字节，TCP 至少 20 字节）；",
        "④ 应用层能够更精细地控制要发送的数据和发送时间。",
        "",
        "R5 运行在 UDP 上的应用程序能否实现可靠数据传输？如果能，如何实现？",
        "可以。应用程序可以在应用层自行实现可靠传输机制，包括引入序号、确认应答（ACK）、",
        "定时器超时重传以及滑动窗口流量控制等机制，从而在不可靠的 UDP 上获得可靠传输。",
        "",
        "8-2 已知自相关函数为 $R_x(m) = 64 + \\frac{6}{1 + 6m^2}$，求均值和方差。",
        "解：当 m → ∞ 时，有 $m_x^2 = 64$，因此 $m_x = \\pm 8$。",
        "方差计算如下：",
        "$$\\sigma_x^2 = E[x^2(n)] - m_x^2 = 70 - 64 = 6$$",
        "",
        "R8 主机 C（端口 80）同时处理主机 A 和主机 B 的持久 HTTP 连接，是否使用同一套接字？",
        "不是同一套接字。TCP 套接字由四元组（源IP，源端口，目的IP，目的端口）唯一标识。",
        "主机 A 和 B 对应不同的源 IP，因此主机 C 会分别为它们分配不同的连接套接字。",
        "",
        "R9 rdt 协议为何引入序号？使接收方能够识别出重复分组，防止重复交付。",
        "R10 rdt 为何引入定时器？用于检测分组或 ACK 丢失，若在规定时间内未收到确认，则触发超时重传。",
    ]
    y = 60
    for ln in lines:
        if not ln:
            y += 14
            continue
        page.insert_text((48, y), ln, fontname="msyh", fontsize=11.5, color=(0, 0, 0))
        y += 22
    doc.save(str(path))
    doc.close()
    return path


def test_font_manager_discovers_fonts():
    fm = get_font_manager()
    fonts = fm.list_fonts()
    assert len(fonts) >= 2
    chain = fm.build_chain(fonts[0].id)
    for ch in ["中", "国", "传", "①", "σ", "±", "R", "8"]:
        assert chain.has_char(ch), f"Missing glyph fallback for {ch}"


@pytest.mark.skipif(
    not USER_REF_IMAGE.exists(),
    reason="Set TEST_REF_IMAGE env var to run real-photo integration tests",
)
def test_style_analyzer_real_user_photo(tmp_path: Path):
    profile = analyze_reference_image(USER_REF_IMAGE, tmp_path / "real_ref")
    assert Path(profile.clean_paper_path).exists()
    assert Path(profile.overlay_preview_path).exists()
    assert profile.has_background is True, "Foreground sheet on wooden desk should detect background"
    assert 1.2 <= profile.stroke_width_px <= 6.5
    # Dark neutral ink
    r, g, b = profile.ink_color_rgb
    assert max(r, g, b) < 130
    assert profile.margin_left_px >= 20
    assert profile.paper_width >= 500 and profile.paper_height >= 500


def test_style_analyzer_synthetic_blue_ruled(tmp_path: Path):
    ref_path = _create_synthetic_blue_ruled_ref(tmp_path / "blue_ruled.png")
    profile = analyze_reference_image(ref_path, tmp_path / "blue_out")
    assert profile.has_ruled_lines is True, "Periodic horizontal ruled lines must be detected"
    assert 52.0 <= profile.ruled_spacing_px <= 68.0
    r, g, b = profile.ink_color_rgb
    assert b > r + 40, f"Expected blue ink color, got RGB={profile.ink_color_rgb}"
    # Verify ruled lines are preserved on clean blank paper (row at y=300 has bluish/darker line vs y=330)
    clean = load_image_rgb(profile.clean_paper_path)
    line_row = float(clean[300, 100:800].mean())
    blank_row = float(clean[330, 100:800].mean())
    assert line_row < blank_row - 5.0, "Ruled lines should remain preserved on clean_paper.png"


def test_pdf_parser_and_full_render_pipeline(tmp_path: Path):
    pdf_path = _create_sample_pdf(tmp_path / "sample.pdf")
    parsed = parse_pdf(pdf_path)
    assert parsed.source_pages == 1
    assert "R3" in parsed.text
    assert "①" in parsed.text
    assert "R_x(m)" in parsed.text

    ref_path = _create_synthetic_blue_ruled_ref(tmp_path / "ref.png")
    profile = analyze_reference_image(ref_path, tmp_path / "job")

    pages = render_pages(parsed.text, profile, tmp_path / "job", base_seed=42)
    assert len(pages) >= 1
    for p in pages:
        assert Path(p.path).exists()

    # Single page regeneration
    regen = render_single_page(
        pages[0].text,
        1,
        profile,
        tmp_path / "job" / "pages" / pages[0].filename,
        seed=999,
    )
    assert regen.seed == 999
    assert Path(regen.path).exists()

    # PDF + ZIP assembly
    out_pdf = images_to_pdf([p.path for p in pages], tmp_path / "job" / "out.pdf")
    out_zip = images_to_zip([p.path for p in pages], tmp_path / "job" / "out.zip")
    assert out_pdf.exists() and out_pdf.stat().st_size > 10_000
    assert out_zip.exists() and out_zip.stat().st_size > 10_000
    check_doc = fitz.open(str(out_pdf))
    assert len(check_doc) == len(pages)
    check_doc.close()


def test_fastapi_endpoints(tmp_path: Path):
    from app import app

    client = TestClient(app)
    r_index = client.get("/")
    assert r_index.status_code == 200

    r_fonts = client.get("/api/fonts")
    assert r_fonts.status_code == 200
    assert len(r_fonts.json()["fonts"]) >= 1

    ref_path = _create_synthetic_blue_ruled_ref(tmp_path / "api_ref.png")
    with ref_path.open("rb") as f:
        r_style = client.post("/api/analyze-style", files={"file": ("ref.png", f, "image/png")})
    assert r_style.status_code == 200
    data = r_style.json()
    job_id = data["job_id"]
    assert data["style"]["has_ruled_lines"] is True

    pdf_path = _create_sample_pdf(tmp_path / "api_sample.pdf")
    with pdf_path.open("rb") as f:
        r_pdf = client.post("/api/parse-pdf", files={"file": ("sample.pdf", f, "application/pdf")})
    assert r_pdf.status_code == 200
    assert "R3" in r_pdf.json()["text"]

    # Clean up API job folder created in outputs/
    import shutil

    job_dir = PROJECT_ROOT / "outputs" / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)


def test_native_handwritten_math_renderer():
    from core.handwriting_renderer import _render_glyph_patch
    from core.math_renderer import render_handwritten_math

    fm = get_font_manager()
    chain = fm.build_chain(fm.list_fonts()[0].id)
    rng = np.random.default_rng(123)
    exprs = [
        r"R_x(m) = 64 + \frac{6}{1 + 6m^2}",
        r"\sigma_x^2 = E[x^2(n)] - m_x^2 = 70 - 64 = 6",
        r"\lim_{m \to \infty}",
        r"\sqrt{x^2 + 1}",
    ]
    for expr in exprs:
        res = render_handwritten_math(
            expr=expr,
            chain=chain,
            glyph_render_fn=_render_glyph_patch,
            font_size=34.0,
            target_stroke_px=2.1,
            slant_deg=3.0,
            messiness=0.7,
            char_aspect_x=1.0,
            rng=rng,
            is_block=False,
        )
        assert res is not None, f"Native math renderer failed on: {expr}"
        alpha, base_y = res
        assert alpha.ndim == 2 and alpha.shape[0] >= 12 and alpha.shape[1] >= 12
        assert 0 < base_y < alpha.shape[0]
        assert float(alpha.max()) > 0.3


@pytest.mark.skipif(
    not USER_REF_IMAGE.exists(),
    reason="Set TEST_REF_IMAGE env var to run real-photo integration tests",
)
def test_multipage_variation_and_fine_strokes(tmp_path: Path):
    from core.handwriting_renderer import _layout_into_pages, _merge_config

    profile = analyze_reference_image(USER_REF_IMAGE, tmp_path / "mp_ref")
    assert 1.05 <= profile.stroke_width_px <= 2.6, f"Expected finer stroke width, got {profile.stroke_width_px}"

    fm = get_font_manager()
    chain = fm.build_chain(profile.font_id)
    cfg = _merge_config(profile, {"multi_page_variation": True})
    long_para = "这是一段用于验证多页自然行距与倾角变化的测试文字，模拟平时快写简答题笔记的排版密度。"
    text = "\n".join([f"{i}. {long_para}" for i in range(1, 26)])
    pages = _layout_into_pages(text, profile, cfg, chain, seed=2026)
    assert len(pages) >= 2, f"Expected >= 2 pages, got {len(pages)}"

    p1_diffs = np.diff([y for y, _ in pages[0]])
    p2_diffs = np.diff([y for y, _ in pages[1]])
    assert abs(float(np.mean(p1_diffs)) - float(np.mean(p2_diffs))) > 0.5, (
        f"Expected per-page line spacing variation, got p1={np.mean(p1_diffs):.2f}, p2={np.mean(p2_diffs):.2f}"
    )


def _create_synthetic_dotted_notebook(path: Path) -> Path:
    """Create a synthetic dotted-line notebook sheet with printed top header and thin ink."""
    w, h = 900, 1200
    paper = np.full((h, w, 3), (235, 229, 214), dtype=np.uint8)
    rng = np.random.default_rng(19)
    paper = np.clip(paper.astype(np.float32) + rng.normal(0, 1.8, (h, w, 1)), 0, 255).astype(np.uint8)
    # Dotted horizontal lines (· · ·) every 54px
    for y in range(170, h - 70, 54):
        for x in range(40, w - 40, 12):
            cv2.circle(paper, (x, y), 1, (165, 160, 148), -1)
    img = Image.fromarray(paper)
    draw = ImageDraw.Draw(img)
    hdr_font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 28)
    draw.text((55, 65), "复习打卡 □□□□□□", font=hdr_font, fill=(110, 106, 98))
    hw_font = ImageFont.truetype(r"C:\Windows\Fonts\simkai.ttf", 32)
    lines = [
        "R2 主动发起通信的客户进程，等待服务的服务器进程。",
        "R3 网络体系结构规定网络分层及协议组织。",
        "R4 目的主机 IP 地址和目的进程端口号。",
        "R7 UDP 无需建立连接，无丢包时约需 1 RTT。",
        "R8 可靠传输：TCP 和 UDP 均不保证吞吐量。",
        "P1 (a) F (b) T (c) F (d) F",
    ]
    for i, ln in enumerate(lines):
        draw.text((65, 170 + i * 54 - 36), ln, font=hw_font, fill=(45, 42, 40))
    img.save(str(path))
    return path


def test_dotted_notebook_detection_and_header_preservation(tmp_path: Path):
    ref_path = _create_synthetic_dotted_notebook(tmp_path / "dotted.png")
    orig = load_image_rgb(ref_path)
    profile = analyze_reference_image(
        ref_path,
        tmp_path / "dotted_out",
        manual_paper_quad=[[0, 0], [899, 0], [899, 1199], [0, 1199]],
        manual_writing_box=[0.06, 0.11, 0.94, 0.95],
        preserve_outside_writing_box=True,
        ruled_mode="auto",
    )
    assert profile.has_ruled_lines is True, "Dotted horizontal lines should be detected"
    assert profile.ruled_style == "dotted"
    assert 46.0 <= profile.ruled_spacing_px <= 62.0

    # Header above y=0.11 (y < 132px) must remain preserved untouched
    clean = load_image_rgb(profile.clean_paper_path)
    hdr_orig = orig[50:115, 50:320].astype(np.float32)
    hdr_clean = clean[50:115, 50:320].astype(np.float32)
    assert float(np.mean(np.abs(hdr_orig - hdr_clean))) < 1.5, "Header outside blue box should stay intact"


def test_reanalyze_endpoint(tmp_path: Path):
    import shutil
    from app import app

    client = TestClient(app)
    ref_path = _create_synthetic_dotted_notebook(tmp_path / "api_dotted.png")
    with ref_path.open("rb") as f:
        r_style = client.post("/api/analyze-style", files={"file": ("dotted.png", f, "image/png")})
    assert r_style.status_code == 200
    job_id = r_style.json()["job_id"]
    try:
        r_re = client.post(
            f"/api/jobs/{job_id}/reanalyze",
            json={
                "paper_quad": [[0, 0], [899, 0], [899, 1199], [0, 1199]],
                "writing_box_norm": [0.06, 0.12, 0.94, 0.94],
                "preserve_outside_writing_box": True,
                "ruled_mode": "force",
                "reset": False,
            },
        )
        assert r_re.status_code == 200
        st = r_re.json()["style"]
        assert st["has_ruled_lines"] is True
        assert st["ruled_mode"] == "force"

        r_rst = client.post(f"/api/jobs/{job_id}/reanalyze", json={"reset": True})
        assert r_rst.status_code == 200
        assert r_rst.json()["style"]["ruled_mode"] == "auto"
    finally:
        job_dir = PROJECT_ROOT / "outputs" / job_id
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)


def test_shadowed_closeup_notebook_no_trapezoid_skew(tmp_path: Path):
    """Full-page notebook with heavy bottom-right shadow must not create a skewed trapezoid."""
    from core.style_analyzer import _quad_opposite_skew_deg, detect_paper_quad

    ref_path = _create_synthetic_dotted_notebook(tmp_path / "shadowed_nb.png")
    rgb = load_image_rgb(ref_path).astype(np.float32)
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Strong diagonal darkening in bottom-right corner mimicking hand/phone shadow
    diag = (xx / w) * 0.65 + (yy / h) * 0.85
    shadow_strength = np.clip((diag - 0.92) / 0.55, 0.0, 1.0)
    rgb *= (1.0 - 0.52 * shadow_strength)[:, :, None]
    rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)

    has_bg, quad = detect_paper_quad(rgb_u8)
    if has_bg and quad is not None:
        h_skew, v_skew = _quad_opposite_skew_deg(quad)
        assert max(h_skew, v_skew) <= 6.0, f"Detected skewed trapezoid: h_skew={h_skew:.2f}, v_skew={v_skew:.2f}"


def test_reanalyze_full_frame_override_disables_perspective(tmp_path: Path):
    import shutil
    from app import app

    client = TestClient(app)
    ref_path = _create_synthetic_dotted_notebook(tmp_path / "api_fullframe.png")
    with ref_path.open("rb") as f:
        r_style = client.post("/api/analyze-style", files={"file": ("dotted.png", f, "image/png")})
    assert r_style.status_code == 200
    job_id = r_style.json()["job_id"]
    try:
        r_re = client.post(
            f"/api/jobs/{job_id}/reanalyze",
            json={
                "paper_quad": [[0, 0], [899, 0], [899, 1199], [0, 1199]],
                "writing_box_norm": [0.06, 0.12, 0.94, 0.94],
                "has_background_override": False,
                "preserve_outside_writing_box": True,
                "ruled_mode": "auto",
                "reset": False,
            },
        )
        assert r_re.status_code == 200
        st = r_re.json()["style"]
        assert st["has_background"] is False
        assert st["H_paper_to_img"] is None
    finally:
        job_dir = PROJECT_ROOT / "outputs" / job_id
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)


def test_no_right_margin_overflow_onto_desk(tmp_path: Path):
    """Dense mixed Chinese/ASCII/punctuation text must stay strictly inside right paper margin."""
    from core.font_manager import get_font_manager
    from core.handwriting_renderer import _layout_into_pages, _merge_config, _render_page_ink_canvas

    ref_path = _create_synthetic_blue_ruled_ref(tmp_path / "margin_ref.png")
    profile = analyze_reference_image(ref_path, tmp_path / "margin_job")
    profile.margin_right_px = 60.0
    cfg = _merge_config(
        profile,
        {"margin_right_px": 60.0, "multi_page_variation": True, "messiness": 0.85},
    )
    fm = get_font_manager()
    chain = fm.build_chain(cfg["font_id"])
    dense_text = (
        "7 = 133.133.133.132 (c) MAC 地址分配表：可用简化记号，例如：\n"
        "00-00-00-00-00-0A、R1(左):...01、R1(右):...02、R2(左):...03、R2(右):...04、7:...07。\n"
        "（d）ARP 表已更新时 A→7：1. A 生成源 IP=A、目的 IP=7 的 IP 数据报，查转发表知下一跳为 R1(左)；\n"
        "2. R1 查表知下一跳为 R2(左)，重新封装源 MAC=R1(右)、目的 MAC=R2(左) 的帧发给 R2；\n"
        "3. R2 查表知 7 在直连子网 3，封装源 MAC=R2(右)、目的 MAC=7 的帧发给 7；\n"
        "4. 因为 Subnet2 和 Subnet3 合并为同一个 IP 子网（可统一使用 122.122.122.0/24 编址）。\n"
    ) * 3
    pages = _layout_into_pages(dense_text, profile, cfg, chain, seed=2027)
    assert len(pages) >= 1
    for idx, page_lines in enumerate(pages):
        rng = np.random.default_rng(2027 + idx * 97)
        ink = _render_page_ink_canvas(page_lines, profile, cfg, chain, rng, page_index=idx)
        right_strip = ink[:, profile.paper_width - 25 :]
        assert int(np.count_nonzero(right_strip > 0.05)) == 0, (
            f"Page {idx + 1} overflowed into rightmost 25px margin"
        )


def test_thin_desk_border_keeps_has_background(tmp_path: Path):
    """A white sheet framed by a thin (~10%) warm-gray desk border must still detect background cleanly."""
    from core.style_analyzer import detect_paper_quad

    w, h = 900, 1200
    # Warm gray-brown wooden desk background
    img = np.full((h, w, 3), (128, 114, 108), dtype=np.uint8)
    # Subtle grain on desk
    rng = np.random.default_rng(11)
    desk_grain = rng.normal(0, 3.0, (h, w, 1))
    img = np.clip(img.astype(np.float32) + desk_grain, 0, 255).astype(np.uint8)
    # White sheet with thin desk margin on top (36px), right (34px), left (18px), bottom (22px)
    img[36 : h - 22, 18 : w - 34] = (224, 222, 219)

    has_bg, quad = detect_paper_quad(img)
    assert has_bg is True and quad is not None, "Expected thin desk border to be detected as background"
    # Right edge of detected quad must not spill past true paper edge (w - 34 = 866)
    assert quad[1, 0] <= w - 26 and quad[2, 0] <= w - 26, f"Quad right edge spilled onto desk: {quad}"


def test_auto_fit_eliminates_orphan_tail_page(tmp_path: Path):
    """Adaptive pagination should pull a tiny 2-4 line orphan tail back onto the previous page."""
    from core.font_manager import get_font_manager
    from core.handwriting_renderer import _layout_into_pages, _merge_config, _smart_layout_into_pages

    ref_path = _create_synthetic_blue_ruled_ref(tmp_path / "orphan_ref.png")
    profile = analyze_reference_image(ref_path, tmp_path / "orphan_job")
    profile.has_ruled_lines = False
    fm = get_font_manager()
    chain = fm.build_chain(profile.font_id)
    base_cfg = _merge_config(
        profile,
        {
            "snap_ruled_lines": False,
            "auto_fit_pages": False,
            "font_size_px": 36.0,
            "line_spacing_px": 56.0,
            "multi_page_variation": False,
        },
    )
    line = "这是一段用于测试智能收尾与消除零头页的中文示例句子。"
    # Find the smallest line count that barely spills onto page 2 (1-4 orphan lines)
    orphan_text = None
    for n in range(4, 40):
        cand = "\n".join([f"{i}. {line}" for i in range(1, n + 1)])
        pg = _layout_into_pages(cand, profile, base_cfg, chain, seed=101)
        if len(pg) == 2 and 1 <= len(pg[1]) <= 4:
            orphan_text = cand
            break
    assert orphan_text is not None, "Failed to construct a 1.x-page orphan tail test case"

    fit_cfg = dict(base_cfg)
    fit_cfg["auto_fit_pages"] = True
    fit_pages, _ = _smart_layout_into_pages(orphan_text, profile, fit_cfg, chain, seed=101)
    assert len(fit_pages) == 1, f"Expected orphan tail eliminated to 1 page, got {len(fit_pages)}"


def test_auto_fit_fills_sparse_single_page(tmp_path: Path):
    """Adaptive pagination should expand a sparse single page to achieve higher vertical fill."""
    from core.font_manager import get_font_manager
    from core.handwriting_renderer import _merge_config, _page_fill_ratio, _smart_layout_into_pages

    ref_path = _create_synthetic_blue_ruled_ref(tmp_path / "sparse_ref.png")
    profile = analyze_reference_image(ref_path, tmp_path / "sparse_job")
    profile.has_ruled_lines = False
    fm = get_font_manager()
    chain = fm.build_chain(profile.font_id)
    sparse_text = (
        "1. 计算机网络分层体系结构将复杂通信任务拆分为物理层、数据链路层、网络层、传输层与应用层。\n"
        "2. TCP 提供面向连接的可靠字节流服务，包含三次握手、流量控制与拥塞控制机制。\n"
        "3. UDP 无需建立连接，首部开销小，适用于实时音视频传输及域名解析等低时延场景。\n"
        "4. ARP 协议负责在同一局域网内将已知的 IP 地址动态解析为对应的物理 MAC 地址。"
    )
    cfg_off = _merge_config(
        profile,
        {
            "snap_ruled_lines": False,
            "auto_fit_pages": False,
            "font_size_px": 30.0,
            "line_spacing_px": 42.0,
            "multi_page_variation": False,
        },
    )
    pages_off, _ = _smart_layout_into_pages(sparse_text, profile, cfg_off, chain, seed=77)
    fill_off = _page_fill_ratio(pages_off[0], cfg_off["margin_top_px"], cfg_off["margin_bottom_px"], profile.paper_height)

    cfg_on = dict(cfg_off)
    cfg_on["auto_fit_pages"] = True
    pages_on, _ = _smart_layout_into_pages(sparse_text, profile, cfg_on, chain, seed=77)
    fill_on = _page_fill_ratio(pages_on[0], cfg_on["margin_top_px"], cfg_on["margin_bottom_px"], profile.paper_height)

    assert len(pages_on) == 1
    assert fill_on > fill_off + 0.03, f"Expected higher fill with auto-fit, got off={fill_off:.3f}, on={fill_on:.3f}"


def test_per_row_paper_bounds_respects_diagonal_desk_wedge(tmp_path: Path):
    """Per-row paper edge guard must keep ink strictly out of a diagonal wooden desk wedge."""
    from core.font_manager import get_font_manager
    from core.handwriting_renderer import (
        _compute_per_row_paper_bounds,
        _layout_into_pages,
        _merge_config,
        _render_page_ink_canvas,
    )

    ref_path = _create_synthetic_blue_ruled_ref(tmp_path / "wedge_ref.png")
    profile = analyze_reference_image(ref_path, tmp_path / "wedge_job")
    profile.has_ruled_lines = False
    clean = load_image_rgb(profile.clean_paper_path).copy()
    h, w = clean.shape[:2]
    # Paint a warm wooden desk triangle intruding into the top-right corner
    wedge = np.array([[w - 160, 0], [w - 1, 0], [w - 1, h - 1], [w - 15, h - 1]], dtype=np.int32)
    wedge_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(wedge_mask, wedge, 255)
    clean[wedge_mask > 0] = (128, 102, 86)

    paper_bounds = _compute_per_row_paper_bounds(clean)
    cfg = _merge_config(
        profile,
        {
            "snap_ruled_lines": False,
            "margin_right_px": 25.0,
            "multi_page_variation": False,
            "messiness": 0.65,
        },
    )
    fm = get_font_manager()
    chain = fm.build_chain(cfg["font_id"])
    dense = "\n".join(
        [
            f"{i}. 00-00-00-00-00-0A、R1(左):111.111.111.110、R2(右):122.122.122.0/24、UDP 无需握手直接转发。"
            for i in range(1, 14)
        ]
    )
    pages = _layout_into_pages(dense, profile, cfg, chain, seed=33, paper_bounds=paper_bounds)
    rng = np.random.default_rng(33)
    ink = _render_page_ink_canvas(pages[0], profile, cfg, chain, rng, page_index=0, paper_bounds=paper_bounds)
    assert int(np.count_nonzero((ink > 0.05) & (wedge_mask > 0))) == 0, "Ink leaked into diagonal desk wedge"


def _create_tinted_sheet(path: Path, bg_rgb: tuple[int, int, int], ruled: bool = False) -> Path:
    w, h = 900, 1200
    paper = np.full((h, w, 3), bg_rgb, dtype=np.uint8)
    if ruled:
        for y in range(120, h - 80, 60):
            cv2.line(paper, (30, y), (w - 30, y), (190, 200, 210), 2)
    img = Image.fromarray(paper)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(r"C:\Windows\Fonts\simkai.ttf", 34)
    for i in range(4):
        draw.text((70, 120 + i * 60 - 38), f"示例文字行 {i + 1}：测试多底纸轮换效果。", font=font, fill=(32, 34, 42))
    img.save(str(path))
    return path


def test_multi_paper_pool_rotation_and_distinct_backgrounds(tmp_path: Path):
    ref1 = _create_tinted_sheet(tmp_path / "warm.png", (245, 232, 208), ruled=True)
    ref2 = _create_tinted_sheet(tmp_path / "cool.png", (218, 232, 248), ruled=False)
    st1 = analyze_reference_image(ref1, tmp_path / "job" / "p1")
    st2 = analyze_reference_image(ref2, tmp_path / "job" / "p2")

    para = "计算机网络通过分层协议组织通信，包括物理层、数据链路层、网络层、传输层和应用层。"
    text = "\n".join([f"{i}. {para}" for i in range(1, 22)])
    pages = render_pages(
        text,
        st1,
        tmp_path / "job",
        overrides={"auto_fit_pages": False, "font_size_px": 36.0, "line_spacing_px": 56.0},
        base_seed=2026,
        extra_styles=[st2],
        paper_ids=["primary", "paper_cool"],
    )
    assert len(pages) >= 2, f"Expected >= 2 pages, got {len(pages)}"
    assert pages[0].paper_index == 0 and pages[0].paper_id == "primary"
    assert pages[1].paper_index == 1 and pages[1].paper_id == "paper_cool"

    img0 = load_image_rgb(pages[0].path).astype(np.float32)
    img1 = load_image_rgb(pages[1].path).astype(np.float32)
    # Warm sheet has R > B; cool sheet has B > R
    diff0 = float(img0[:, :, 0].mean() - img0[:, :, 2].mean())
    diff1 = float(img1[:, :, 0].mean() - img1[:, :, 2].mean())
    assert diff0 > 15.0 and diff1 < -15.0, f"Expected distinct paper hues, got diff0={diff0:.1f}, diff1={diff1:.1f}"


def test_multi_paper_pool_no_consecutive_repeats(tmp_path: Path):
    ref1 = _create_tinted_sheet(tmp_path / "s1.png", (244, 240, 232), ruled=False)
    ref2 = _create_tinted_sheet(tmp_path / "s2.png", (232, 244, 236), ruled=False)
    ref3 = _create_tinted_sheet(tmp_path / "s3.png", (232, 236, 248), ruled=False)
    s1 = analyze_reference_image(ref1, tmp_path / "mjob" / "s1")
    s2 = analyze_reference_image(ref2, tmp_path / "mjob" / "s2")
    s3 = analyze_reference_image(ref3, tmp_path / "mjob" / "s3")

    para = "这是一段用于测试三张以上底纸轮换且相邻两页绝不重复的长文本段落。"
    text = "\n".join([f"{i}. {para}" for i in range(1, 58)])
    pages = render_pages(
        text,
        s1,
        tmp_path / "mjob",
        overrides={"auto_fit_pages": False, "font_size_px": 36.0, "line_spacing_px": 56.0},
        base_seed=404,
        extra_styles=[s2, s3],
    )
    assert len(pages) >= 5, f"Expected >= 5 pages, got {len(pages)}"
    used = {p.paper_index for p in pages}
    assert used == {0, 1, 2}, f"Expected all 3 pool sheets used, got {used}"
    for i in range(1, len(pages)):
        assert pages[i].paper_index != pages[i - 1].paper_index, (
            f"Consecutive repeat at page {i} and {i + 1}: sheet {pages[i].paper_index}"
        )


def test_multi_paper_pool_api_endpoints(tmp_path: Path):
    import shutil
    from app import app

    client = TestClient(app)
    r1 = _create_tinted_sheet(tmp_path / "api_p1.png", (245, 238, 225), ruled=True)
    r2 = _create_tinted_sheet(tmp_path / "api_p2.png", (228, 238, 248), ruled=False)

    with r1.open("rb") as f:
        resp1 = client.post("/api/analyze-style", files={"file": ("p1.png", f, "image/png")})
    assert resp1.status_code == 200
    d1 = resp1.json()
    job_id = d1["job_id"]
    assert len(d1["pool"]) == 1 and d1["pool"][0]["paper_id"] == "primary"

    try:
        with r2.open("rb") as f:
            resp_add = client.post(
                f"/api/jobs/{job_id}/papers",
                files=[("files", ("p2.png", f, "image/png"))],
            )
        assert resp_add.status_code == 200
        d_add = resp_add.json()
        assert len(d_add["pool"]) == 2
        extra_id = d_add["added"][0]

        resp_asset = client.get(f"/api/jobs/{job_id}/papers/{extra_id}/assets/clean_paper.png")
        assert resp_asset.status_code == 200 and resp_asset.headers["content-type"] == "image/png"

        resp_re = client.post(
            f"/api/jobs/{job_id}/reanalyze",
            json={
                "paper_id": extra_id,
                "paper_quad": [[0, 0], [899, 0], [899, 1199], [0, 1199]],
                "writing_box_norm": [0.06, 0.08, 0.94, 0.94],
                "has_background_override": False,
                "preserve_outside_writing_box": True,
                "ruled_mode": "none",
                "reset": False,
            },
        )
        assert resp_re.status_code == 200
        assert resp_re.json()["paper_id"] == extra_id
        assert resp_re.json()["style"]["has_ruled_lines"] is False

        # Cannot delete primary sheet
        resp_del_primary = client.delete(f"/api/jobs/{job_id}/papers/primary")
        assert resp_del_primary.status_code == 400

        # Delete extra sheet cleanly
        resp_del = client.delete(f"/api/jobs/{job_id}/papers/{extra_id}")
        assert resp_del.status_code == 200
        assert len(resp_del.json()["pool"]) == 1
    finally:
        job_dir = PROJECT_ROOT / "outputs" / job_id
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)


def _create_synthetic_filled_card(path: Path, tilt: bool = True) -> tuple[Path, int]:
    """Generate a sample card filled with 36 characters, optionally perspective-tilted & shaded."""
    from core.glyph_bank import (
        BASELINE_FRAC_IN_WRITE_BOX,
        CARD_CHARS,
        CARD_H,
        CARD_W,
        GRID_COLS,
        PROMPT_BAR_H,
        _cell_rect,
        generate_sample_card_image,
    )

    arr = generate_sample_card_image()
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(r"C:\Windows\Fonts\simkai.ttf", 64)
    # Fill 36 cells spanning digits, punctuation, letters, and Chinese chars
    target_indices = list(range(0, 12)) + list(range(20, 26)) + list(range(42, 48)) + list(range(94, 106))
    for idx in target_indices:
        ch = CARD_CHARS[idx]
        r, c = divmod(idx, GRID_COLS)
        x0, y0, x1, y1 = _cell_rect(r, c)
        wy0 = y0 + PROMPT_BAR_H
        y_base = int(round(wy0 + (y1 - wy0) * BASELINE_FRAC_IN_WRITE_BOX))
        draw.text((x0 + 28, y_base - 62), ch, font=font, fill=(28, 28, 36))

    filled = np.array(img, dtype=np.uint8)
    if tilt:
        # Place on slightly larger dark desk & apply gentle perspective skew + lighting gradient
        pad = 90
        canvas = np.full((CARD_H + pad * 2, CARD_W + pad * 2, 3), (120, 110, 100), dtype=np.uint8)
        canvas[pad : pad + CARD_H, pad : pad + CARD_W] = filled
        ch_h, cw_w = canvas.shape[:2]
        src = np.array([[pad, pad], [pad + CARD_W, pad], [pad + CARD_W, pad + CARD_H], [pad, pad + CARD_H]], dtype=np.float32)
        dst = np.array([[120, 95], [cw_w - 150, 125], [cw_w - 95, ch_h - 110], [105, ch_h - 135]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        filled = cv2.warpPerspective(canvas, H, (cw_w, ch_h), flags=cv2.INTER_CUBIC, borderValue=(120, 110, 100))
        yy, xx = np.mgrid[0:ch_h, 0:cw_w].astype(np.float32)
        shade = 1.0 - 0.18 * (xx / cw_w * 0.5 + yy / ch_h * 0.5)
        filled = np.clip(filled.astype(np.float32) * shade[:, :, None], 0, 255).astype(np.uint8)

    save_image_rgb(path, filled)
    return path, len({CARD_CHARS[i] for i in target_indices})


def test_glyph_card_generation_and_roundtrip_extraction(tmp_path: Path):
    from core.glyph_bank import extract_glyph_bank_from_card

    card_path, expected_unique = _create_synthetic_filled_card(tmp_path / "filled_tilted.png", tilt=True)
    banks_root = tmp_path / "banks"
    meta = extract_glyph_bank_from_card(card_path, bank_id="test_card", name="测试样本卡", banks_root=banks_root)
    assert meta["used_fiducials"] is True, "4 concentric fiducials should be detected on tilted/shaded card"
    assert meta["char_count"] >= expected_unique - 4, f"Expected >= {expected_unique - 4} chars, got {meta['char_count']}"
    assert meta["char_count"] <= expected_unique + 2, f"Blank cells produced false positives: {meta['char_count']}"
    assert (banks_root / "test_card" / "preview_grid.png").exists()


def test_glyph_bank_rendering_integration(tmp_path: Path):
    from core.glyph_bank import DEFAULT_BANKS_ROOT, delete_glyph_bank, extract_glyph_bank_from_card

    card_path, _ = _create_synthetic_filled_card(tmp_path / "render_card.png", tilt=False)
    bid = "pytest_tmp_render_bank"
    try:
        extract_glyph_bank_from_card(card_path, bank_id=bid, name="集成测试", banks_root=DEFAULT_BANKS_ROOT)
        ref_path = _create_synthetic_blue_ruled_ref(tmp_path / "gb_ref.png")
        profile = analyze_reference_image(ref_path, tmp_path / "gb_job")
        sample = "0123456789 abcdef 的是在了一不有为与和 R2 $R_x(m)=\\frac{6}{1+6m^2}$ 计算机网络"
        p_no = render_pages(sample, profile, tmp_path / "out_no", overrides={"glyph_bank_id": None}, base_seed=77)
        p_yes = render_pages(sample, profile, tmp_path / "out_yes", overrides={"glyph_bank_id": bid}, base_seed=77)
        img_no = load_image_rgb(p_no[0].path).astype(np.float32)
        img_yes = load_image_rgb(p_yes[0].path).astype(np.float32)
        assert float(np.mean(np.abs(img_no - img_yes))) > 0.4, "Glyph bank should visibly alter rendered text"
    finally:
        delete_glyph_bank(bid, banks_root=DEFAULT_BANKS_ROOT)


def test_glyph_bank_api_endpoints(tmp_path: Path):
    from app import app
    from core.glyph_bank import delete_glyph_bank

    client = TestClient(app)
    r_pdf = client.get("/api/glyph-card/template.pdf")
    assert r_pdf.status_code == 200 and r_pdf.content.startswith(b"%PDF")
    r_png = client.get("/api/glyph-card/template.png")
    assert r_png.status_code == 200 and r_png.headers["content-type"] == "image/png"

    card_path, _ = _create_synthetic_filled_card(tmp_path / "api_card.png", tilt=True)
    bank_id = None
    try:
        with card_path.open("rb") as f:
            r_up = client.post(
                "/api/glyph-banks/upload",
                files={"file": ("api_card.png", f, "image/png")},
                data={"name": "API测试字形库"},
            )
        assert r_up.status_code == 200
        meta = r_up.json()["bank"]
        bank_id = meta["bank_id"]
        assert meta["used_fiducials"] is True and meta["char_count"] >= 25

        r_list = client.get("/api/glyph-banks")
        assert r_list.status_code == 200
        assert any(b["bank_id"] == bank_id for b in r_list.json()["banks"])

        r_prev = client.get(f"/api/glyph-banks/{bank_id}/preview.png")
        assert r_prev.status_code == 200 and r_prev.headers["content-type"] == "image/png"

        r_del = client.delete(f"/api/glyph-banks/{bank_id}")
        assert r_del.status_code == 200
        assert all(b["bank_id"] != bank_id for b in r_del.json()["banks"])
        bank_id = None
    finally:
        if bank_id:
            delete_glyph_bank(bank_id)


