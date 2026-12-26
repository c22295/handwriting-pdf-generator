"""FastAPI Web Application for Universal Reference-Image Handwriting PDF Generator."""
from __future__ import annotations

import random
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.font_manager import get_font_manager
from core.glyph_bank import (
    DEFAULT_BANKS_ROOT,
    delete_glyph_bank,
    extract_glyph_bank_from_card,
    generate_sample_card_pdf_bytes,
    generate_sample_card_png_bytes,
    list_glyph_banks,
)
from core.handwriting_renderer import _build_sheet_cfg, _merge_config, render_pages, render_single_page
from core.pdf_assembler import images_to_pdf, images_to_zip
from core.pdf_parser import parse_pdf
from core.style_analyzer import StyleProfile, analyze_reference_image
from core.utils import read_json, write_json

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
STATIC_DIR = PROJECT_ROOT / "static"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="通用手写风格模仿 PDF 生成器", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def _no_cache_ui_middleware(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        if "etag" in response.headers:
            del response.headers["etag"]
        if "last-modified" in response.headers:
            del response.headers["last-modified"]
    return response

# In-memory job status tracking (also mirrored to disk in job_meta.json)
_JOBS_LOCK = threading.Lock()
_JOB_STATUS: Dict[str, Dict[str, Any]] = {}


def _job_dir(job_id: str) -> Path:
    if not job_id or not job_id.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="无效的任务 ID")
    return OUTPUTS_DIR / job_id


def _load_style(job_id: str) -> StyleProfile:
    p = _job_dir(job_id) / "style_profile.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="未找到该参考图的风格分析数据，请重新上传参考图")
    return StyleProfile.from_dict(read_json(p))


def _safe_paper_id(paper_id: str) -> str:
    if not paper_id or not paper_id.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="无效的底纸 ID")
    return paper_id


def _pool_manifest_path(job_id: str) -> Path:
    return _job_dir(job_id) / "paper_pool.json"


def _read_pool_manifest(job_id: str) -> List[Dict[str, Any]]:
    mp = _pool_manifest_path(job_id)
    if not mp.exists():
        return []
    try:
        data = read_json(mp)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_pool_manifest(job_id: str, items: List[Dict[str, Any]]) -> None:
    write_json(_pool_manifest_path(job_id), items)


def _paper_dir(job_id: str, paper_id: str) -> Path:
    safe_pid = _safe_paper_id(paper_id)
    if safe_pid == "primary":
        return _job_dir(job_id)
    return _job_dir(job_id) / "pool" / f"paper_{safe_pid}"


def _load_paper_pool(job_id: str) -> Tuple[StyleProfile, List[Tuple[str, StyleProfile]]]:
    primary = _load_style(job_id)
    extras: List[Tuple[str, StyleProfile]] = []
    for item in _read_pool_manifest(job_id):
        pid = item.get("paper_id", "")
        if not pid or pid == "primary":
            continue
        sp = _paper_dir(job_id, pid) / "style_profile.json"
        if sp.exists():
            extras.append((pid, StyleProfile.from_dict(read_json(sp))))
    return primary, extras


def _build_pool_response(job_id: str) -> List[Dict[str, Any]]:
    ts = int(time.time() * 1000)
    primary = _load_style(job_id)
    out: List[Dict[str, Any]] = [
        {
            "paper_id": "primary",
            "label": "主风格",
            "filename": "reference.png",
            "is_primary": True,
            "style": primary.to_dict(),
            "ref_preview_url": f"/api/jobs/{job_id}/assets/reference.png?v={ts}",
            "overlay_preview_url": f"/api/jobs/{job_id}/assets/debug_overlay.png?v={ts}",
            "clean_paper_url": f"/api/jobs/{job_id}/assets/clean_paper.png?v={ts}",
        }
    ]
    manifest = _read_pool_manifest(job_id)
    idx_num = 2
    for item in manifest:
        pid = item.get("paper_id", "")
        if not pid or pid == "primary":
            continue
        sp = _paper_dir(job_id, pid) / "style_profile.json"
        if not sp.exists():
            continue
        st = StyleProfile.from_dict(read_json(sp))
        out.append(
            {
                "paper_id": pid,
                "label": f"底纸 {idx_num}",
                "filename": item.get("filename", f"paper_{idx_num}.png"),
                "is_primary": False,
                "style": st.to_dict(),
                "ref_preview_url": f"/api/jobs/{job_id}/papers/{pid}/assets/reference.png?v={ts}",
                "overlay_preview_url": f"/api/jobs/{job_id}/papers/{pid}/assets/debug_overlay.png?v={ts}",
                "clean_paper_url": f"/api/jobs/{job_id}/papers/{pid}/assets/clean_paper.png?v={ts}",
            }
        )
        idx_num += 1
    return out


def _update_status(job_id: str, **kwargs: Any) -> None:
    with _JOBS_LOCK:
        cur = _JOB_STATUS.setdefault(job_id, {})
        cur.update(kwargs)
        cur["updated_at"] = time.time()


class GenerateRequest(BaseModel):
    job_id: str
    text: str
    overrides: Optional[Dict[str, Any]] = None


class RegeneratePageRequest(BaseModel):
    text: Optional[str] = None
    overrides: Optional[Dict[str, Any]] = None


class ReanalyzeRequest(BaseModel):
    paper_id: Optional[str] = None
    paper_quad: Optional[List[List[float]]] = None
    writing_box_norm: Optional[List[float]] = None
    has_background_override: Optional[bool] = None
    preserve_outside_writing_box: bool = True
    ruled_mode: str = "auto"
    reset: bool = False


@app.get("/")
def index() -> HTMLResponse:
    return HTMLResponse(content=(STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/glyph-card/template.pdf")
def api_glyph_card_pdf() -> Response:
    pdf_bytes = generate_sample_card_pdf_bytes()
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="handwriting_sample_card.pdf"'},
    )


@app.get("/api/glyph-card/template.png")
def api_glyph_card_png() -> Response:
    png_bytes = generate_sample_card_png_bytes()
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Content-Disposition": 'attachment; filename="handwriting_sample_card.png"'},
    )


@app.get("/api/glyph-banks")
def api_list_glyph_banks() -> Dict[str, Any]:
    return {"banks": list_glyph_banks()}


@app.post("/api/glyph-banks/upload")
async def api_upload_glyph_card(
    file: UploadFile = File(...),
    name: Optional[str] = Form(None),
) -> Dict[str, Any]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        raise HTTPException(status_code=400, detail="请上传常见图片格式（JPG / PNG / WEBP / BMP）")
    tmp_path = OUTPUTS_DIR / f"_tmp_card_{uuid.uuid4().hex}{suffix}"
    try:
        with tmp_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        meta = extract_glyph_bank_from_card(tmp_path, name=name)
        meta["preview_url"] = f"/api/glyph-banks/{meta['bank_id']}/preview.png"
        return {"bank": meta, "banks": list_glyph_banks()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"样本卡识别失败: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/api/glyph-banks/{bank_id}/preview.png")
def api_glyph_bank_preview(bank_id: str) -> FileResponse:
    if not bank_id or not bank_id.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="无效的字形库 ID")
    preview_path = DEFAULT_BANKS_ROOT / bank_id / "preview_grid.png"
    if not preview_path.exists():
        raise HTTPException(status_code=404, detail="预览图不存在")
    return FileResponse(str(preview_path), media_type="image/png")


@app.delete("/api/glyph-banks/{bank_id}")
def api_delete_glyph_bank(bank_id: str) -> Dict[str, Any]:
    if not bank_id or not bank_id.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="无效的字形库 ID")
    if not delete_glyph_bank(bank_id):
        raise HTTPException(status_code=404, detail="未找到该个人字形库")
    return {"banks": list_glyph_banks()}


@app.get("/api/fonts")
def list_fonts() -> Dict[str, Any]:
    fm = get_font_manager()
    return {"fonts": [f.to_dict() for f in fm.list_fonts()]}


@app.post("/api/fonts/upload")
async def upload_font(file: UploadFile = File(...)) -> Dict[str, Any]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".ttf", ".otf", ".ttc"}:
        raise HTTPException(status_code=400, detail="仅支持上传 .ttf / .otf / .ttc 字体文件")
    tmp_path = OUTPUTS_DIR / f"_tmp_font_{uuid.uuid4().hex}{suffix}"
    try:
        with tmp_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        fm = get_font_manager()
        info = fm.add_custom_font(tmp_path, display_filename=file.filename)
        return {"font": info.to_dict(), "fonts": [x.to_dict() for x in fm.list_fonts()]}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/analyze-style")
async def api_analyze_style(file: UploadFile = File(...)) -> Dict[str, Any]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        raise HTTPException(status_code=400, detail="请上传常见图片格式（JPG / PNG / WEBP / BMP）")
    job_id = uuid.uuid4().hex[:12]
    jdir = _job_dir(job_id)
    jdir.mkdir(parents=True, exist_ok=True)
    raw_path = jdir / f"upload{suffix}"
    with raw_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        profile = analyze_reference_image(raw_path, jdir)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"参考图分析失败: {exc}") from exc

    ts = int(time.time() * 1000)
    return {
        "job_id": job_id,
        "paper_id": "primary",
        "style": profile.to_dict(),
        "ref_preview_url": f"/api/jobs/{job_id}/assets/reference.png?v={ts}",
        "overlay_preview_url": f"/api/jobs/{job_id}/assets/debug_overlay.png?v={ts}",
        "clean_paper_url": f"/api/jobs/{job_id}/assets/clean_paper.png?v={ts}",
        "pool": _build_pool_response(job_id),
    }


@app.post("/api/jobs/{job_id}/papers")
async def api_add_pool_papers(job_id: str, files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    _load_style(job_id)  # Ensure job exists
    manifest = _read_pool_manifest(job_id)
    max_total = 8
    remaining = max_total - (1 + len(manifest))
    if remaining <= 0:
        raise HTTPException(status_code=400, detail=f"底纸轮换池最多支持 {max_total} 张参考图")

    allowed = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    added_ids: List[str] = []
    for f_up in files[:remaining]:
        suffix = Path(f_up.filename or "").suffix.lower()
        if suffix not in allowed:
            raise HTTPException(status_code=400, detail=f"不支持的图片格式: {f_up.filename}")
        pid = uuid.uuid4().hex[:8]
        pdir = _paper_dir(job_id, pid)
        pdir.mkdir(parents=True, exist_ok=True)
        raw_path = pdir / f"upload{suffix}"
        with raw_path.open("wb") as fp:
            shutil.copyfileobj(f_up.file, fp)
        try:
            analyze_reference_image(raw_path, pdir)
        except Exception as exc:
            shutil.rmtree(pdir, ignore_errors=True)
            raise HTTPException(status_code=500, detail=f"参考图 {f_up.filename} 分析失败: {exc}") from exc
        manifest.append({"paper_id": pid, "filename": f_up.filename or f"paper_{pid}{suffix}"})
        added_ids.append(pid)

    _write_pool_manifest(job_id, manifest)
    return {"job_id": job_id, "added": added_ids, "pool": _build_pool_response(job_id)}


@app.delete("/api/jobs/{job_id}/papers/{paper_id}")
def api_delete_pool_paper(job_id: str, paper_id: str) -> Dict[str, Any]:
    safe_pid = _safe_paper_id(paper_id)
    if safe_pid == "primary":
        raise HTTPException(status_code=400, detail="主风格参考图不可删除，如需更换请重新上传")
    manifest = _read_pool_manifest(job_id)
    new_manifest = [it for it in manifest if it.get("paper_id") != safe_pid]
    if len(new_manifest) == len(manifest):
        raise HTTPException(status_code=404, detail="未找到该底纸")
    pdir = _paper_dir(job_id, safe_pid)
    if pdir.exists():
        shutil.rmtree(pdir, ignore_errors=True)
    _write_pool_manifest(job_id, new_manifest)
    return {"job_id": job_id, "pool": _build_pool_response(job_id)}


@app.get("/api/jobs/{job_id}/papers/{paper_id}/assets/{filename}")
def get_pool_paper_asset(job_id: str, paper_id: str, filename: str) -> FileResponse:
    if filename not in {"reference.png", "debug_overlay.png", "clean_paper.png"}:
        raise HTTPException(status_code=404, detail="资源不存在")
    path = _paper_dir(job_id, paper_id) / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(str(path), media_type="image/png")


@app.post("/api/jobs/{job_id}/reanalyze")
def api_reanalyze_style(job_id: str, req: ReanalyzeRequest) -> Dict[str, Any]:
    safe_pid = _safe_paper_id(req.paper_id) if req.paper_id else "primary"
    target_dir = _paper_dir(job_id, safe_pid)
    ref_path = target_dir / "reference.png"
    if not ref_path.exists():
        raise HTTPException(status_code=404, detail="未找到原参考图，请重新上传参考图")
    try:
        profile = analyze_reference_image(
            ref_path,
            target_dir,
            manual_paper_quad=None if req.reset else req.paper_quad,
            manual_writing_box=None if req.reset else req.writing_box_norm,
            has_background_override=None if req.reset else req.has_background_override,
            preserve_outside_writing_box=req.preserve_outside_writing_box,
            ruled_mode=req.ruled_mode,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"重新分析失败: {exc}") from exc

    ts = int(time.time() * 1000)
    prefix = f"/api/jobs/{job_id}/assets" if safe_pid == "primary" else f"/api/jobs/{job_id}/papers/{safe_pid}/assets"
    return {
        "job_id": job_id,
        "paper_id": safe_pid,
        "style": profile.to_dict(),
        "ref_preview_url": f"{prefix}/reference.png?v={ts}",
        "overlay_preview_url": f"{prefix}/debug_overlay.png?v={ts}",
        "clean_paper_url": f"{prefix}/clean_paper.png?v={ts}",
        "pool": _build_pool_response(job_id),
    }


@app.post("/api/parse-pdf")
async def api_parse_pdf(file: UploadFile = File(...)) -> Dict[str, Any]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix != ".pdf":
        raise HTTPException(status_code=400, detail="请上传 PDF 文件")
    tmp_path = OUTPUTS_DIR / f"_tmp_pdf_{uuid.uuid4().hex}.pdf"
    try:
        with tmp_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        doc = parse_pdf(tmp_path)
        result = doc.to_dict()
        result["filename"] = file.filename
        if not doc.text.strip():
            result["warning"] = "该 PDF 未提取到可选中文本（可能是纯图片/扫描件），你可以在下方手动粘贴或输入要写的内容。"
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF 解析失败: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)


def _run_generation_worker(job_id: str, text: str, overrides: Dict[str, Any]) -> None:
    jdir = _job_dir(job_id)
    try:
        style, extra_items = _load_paper_pool(job_id)
        extra_styles = [st for _, st in extra_items]
        paper_ids = ["primary"] + [pid for pid, _ in extra_items]
        _update_status(job_id, state="running", current=0, total=0, message="正在排版分页...")

        def on_progress(cur: int, tot: int, msg: str) -> None:
            _update_status(job_id, state="running", current=cur, total=tot, message=msg)

        base_seed = random.randint(1000, 999999)
        results = render_pages(
            text=text,
            style=style,
            output_dir=jdir,
            overrides=overrides,
            base_seed=base_seed,
            progress_cb=on_progress,
            extra_styles=extra_styles if extra_styles else None,
            paper_ids=paper_ids if extra_styles else None,
        )

        _update_status(
            job_id,
            state="running",
            current=len(results),
            total=len(results),
            message="正在汇总生成最终 PDF 与图片压缩包...",
        )
        img_paths = [r.path for r in results]
        pdf_path = jdir / "handwriting_output.pdf"
        zip_path = jdir / "handwriting_pages.zip"
        images_to_pdf(img_paths, pdf_path)
        images_to_zip(img_paths, zip_path)

        ts = int(time.time() * 1000)
        pages_meta = [
            {
                **r.to_dict(),
                "url": f"/api/jobs/{job_id}/pages/{r.filename}?v={ts}",
            }
            for r in results
        ]
        job_meta = {
            "job_id": job_id,
            "full_text": text,
            "overrides": overrides,
            "pages": pages_meta,
            "pdf_url": f"/api/jobs/{job_id}/download/pdf?v={ts}",
            "zip_url": f"/api/jobs/{job_id}/download/zip?v={ts}",
            "updated_at": time.time(),
        }
        write_json(jdir / "job_meta.json", job_meta)
        _update_status(
            job_id,
            state="done",
            current=len(results),
            total=len(results),
            message=f"生成完成，共 {len(results)} 页",
            result=job_meta,
            error=None,
        )
    except Exception as exc:
        _update_status(
            job_id,
            state="error",
            message=f"生成失败: {exc}",
            error=str(exc),
        )


@app.post("/api/generate")
def api_generate(req: GenerateRequest) -> Dict[str, Any]:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="待转换文本不能为空")
    _load_style(req.job_id)
    overrides = req.overrides or {}
    _update_status(req.job_id, state="running", current=0, total=0, message="任务已启动...", error=None)
    t = threading.Thread(
        target=_run_generation_worker,
        args=(req.job_id, req.text, overrides),
        daemon=True,
    )
    t.start()
    return {"job_id": req.job_id, "state": "running"}


@app.get("/api/jobs/{job_id}/status")
def api_job_status(job_id: str) -> Dict[str, Any]:
    with _JOBS_LOCK:
        st = _JOB_STATUS.get(job_id)
        if st:
            return dict(st)
    meta_path = _job_dir(job_id) / "job_meta.json"
    if meta_path.exists():
        meta = read_json(meta_path)
        return {
            "state": "done",
            "current": len(meta.get("pages", [])),
            "total": len(meta.get("pages", [])),
            "message": "已完成",
            "result": meta,
        }
    return {"state": "idle", "current": 0, "total": 0, "message": ""}


@app.post("/api/jobs/{job_id}/regenerate/{page_num}")
def api_regenerate_page(
    job_id: str, page_num: int, req: RegeneratePageRequest
) -> Dict[str, Any]:
    jdir = _job_dir(job_id)
    meta_path = jdir / "job_meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="请先生成一次完整文档")
    meta = read_json(meta_path)
    pages: List[Dict[str, Any]] = meta.get("pages", [])
    target = next((p for p in pages if int(p["page_num"]) == page_num), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"未找到第 {page_num} 页")

    primary_style, extra_items = _load_paper_pool(job_id)
    overrides = req.overrides if req.overrides is not None else meta.get("overrides", {})
    page_text = req.text if req.text is not None else target["text"]
    new_seed = random.randint(1000, 9999999)
    out_img_path = jdir / "pages" / target["filename"]

    sheet_style = primary_style
    sheet_idx = 0
    sheet_pid = target.get("paper_id") or "primary"
    if sheet_pid != "primary":
        for i_e, (pid, st_e) in enumerate(extra_items, 1):
            if pid == sheet_pid:
                sheet_style = st_e
                sheet_idx = i_e
                break
        else:
            sheet_pid = "primary"

    if sheet_style is not primary_style:
        p_cfg = _merge_config(primary_style, overrides)
        s_cfg = _build_sheet_cfg(primary_style, p_cfg, sheet_style)
        sheet_overrides = dict(overrides)
        sheet_overrides.update(
            {
                "font_id": s_cfg["font_id"],
                "font_size_px": s_cfg["font_size_px"],
                "line_spacing_px": s_cfg["line_spacing_px"],
                "letter_spacing": s_cfg["letter_spacing"],
                "margin_left_px": s_cfg["margin_left_px"],
                "margin_right_px": s_cfg["margin_right_px"],
                "margin_top_px": s_cfg["margin_top_px"],
                "margin_bottom_px": s_cfg["margin_bottom_px"],
                "stroke_scale": s_cfg["target_stroke_px"] / max(sheet_style.stroke_width_px, 0.1),
                "keep_background": s_cfg["keep_background"],
                "snap_ruled_lines": s_cfg["snap_ruled_lines"],
            }
        )
    else:
        sheet_overrides = overrides

    res = render_single_page(
        page_text=page_text,
        page_num=page_num,
        style=sheet_style,
        output_path=out_img_path,
        overrides=sheet_overrides,
        seed=new_seed,
        paper_index=sheet_idx,
        paper_id=sheet_pid,
    )

    ts = int(time.time() * 1000)
    target["text"] = res.text
    target["seed"] = res.seed
    target["width"] = res.width
    target["height"] = res.height
    target["paper_index"] = res.paper_index
    target["paper_id"] = res.paper_id
    target["url"] = f"/api/jobs/{job_id}/pages/{res.filename}?v={ts}"

    # Rebuild final PDF & ZIP with updated page
    all_img_paths = [str(jdir / "pages" / p["filename"]) for p in pages]
    images_to_pdf(all_img_paths, jdir / "handwriting_output.pdf")
    images_to_zip(all_img_paths, jdir / "handwriting_pages.zip")

    meta["pdf_url"] = f"/api/jobs/{job_id}/download/pdf?v={ts}"
    meta["zip_url"] = f"/api/jobs/{job_id}/download/zip?v={ts}"
    meta["updated_at"] = time.time()
    write_json(meta_path, meta)
    _update_status(job_id, state="done", result=meta)
    return {"page": target, "pdf_url": meta["pdf_url"], "zip_url": meta["zip_url"]}


@app.get("/api/jobs/{job_id}/assets/{filename}")
def get_job_asset(job_id: str, filename: str) -> FileResponse:
    if filename not in {"reference.png", "debug_overlay.png", "clean_paper.png"}:
        raise HTTPException(status_code=404, detail="资源不存在")
    path = _job_dir(job_id) / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(str(path), media_type="image/png")


@app.get("/api/jobs/{job_id}/pages/{filename}")
def get_job_page(job_id: str, filename: str) -> FileResponse:
    safe_name = Path(filename).name
    if not safe_name.startswith("page_") or not safe_name.endswith(".png"):
        raise HTTPException(status_code=404, detail="图片不存在")
    path = _job_dir(job_id) / "pages" / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="页面图片不存在")
    return FileResponse(str(path), media_type="image/png")


@app.get("/api/jobs/{job_id}/download/pdf")
def download_pdf(job_id: str) -> FileResponse:
    path = _job_dir(job_id) / "handwriting_output.pdf"
    if not path.exists():
        raise HTTPException(status_code=404, detail="汇总 PDF 尚未生成")
    return FileResponse(
        str(path),
        media_type="application/pdf",
        filename="handwriting_output.pdf",
    )


@app.get("/api/jobs/{job_id}/download/zip")
def download_zip(job_id: str) -> FileResponse:
    path = _job_dir(job_id) / "handwriting_pages.zip"
    if not path.exists():
        raise HTTPException(status_code=404, detail="图片压缩包尚未生成")
    return FileResponse(
        str(path),
        media_type="application/zip",
        filename="handwriting_pages.zip",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
