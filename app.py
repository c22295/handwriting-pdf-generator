"""FastAPI Web Application for Universal Reference-Image Handwriting PDF Generator."""
from __future__ import annotations

import random
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.font_manager import get_font_manager
from core.handwriting_renderer import render_pages, render_single_page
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
    paper_quad: Optional[List[List[float]]] = None
    writing_box_norm: Optional[List[float]] = None
    has_background_override: Optional[bool] = None
    preserve_outside_writing_box: bool = True
    ruled_mode: str = "auto"
    reset: bool = False


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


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
        "style": profile.to_dict(),
        "ref_preview_url": f"/api/jobs/{job_id}/assets/reference.png?v={ts}",
        "overlay_preview_url": f"/api/jobs/{job_id}/assets/debug_overlay.png?v={ts}",
        "clean_paper_url": f"/api/jobs/{job_id}/assets/clean_paper.png?v={ts}",
    }


@app.post("/api/jobs/{job_id}/reanalyze")
def api_reanalyze_style(job_id: str, req: ReanalyzeRequest) -> Dict[str, Any]:
    jdir = _job_dir(job_id)
    ref_path = jdir / "reference.png"
    if not ref_path.exists():
        raise HTTPException(status_code=404, detail="未找到原参考图，请重新上传参考图")
    try:
        profile = analyze_reference_image(
            ref_path,
            jdir,
            manual_paper_quad=None if req.reset else req.paper_quad,
            manual_writing_box=None if req.reset else req.writing_box_norm,
            has_background_override=None if req.reset else req.has_background_override,
            preserve_outside_writing_box=req.preserve_outside_writing_box,
            ruled_mode=req.ruled_mode,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"重新分析失败: {exc}") from exc

    ts = int(time.time() * 1000)
    return {
        "job_id": job_id,
        "style": profile.to_dict(),
        "ref_preview_url": f"/api/jobs/{job_id}/assets/reference.png?v={ts}",
        "overlay_preview_url": f"/api/jobs/{job_id}/assets/debug_overlay.png?v={ts}",
        "clean_paper_url": f"/api/jobs/{job_id}/assets/clean_paper.png?v={ts}",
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
        style = _load_style(job_id)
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

    style = _load_style(job_id)
    overrides = req.overrides if req.overrides is not None else meta.get("overrides", {})
    page_text = req.text if req.text is not None else target["text"]
    new_seed = random.randint(1000, 9999999)
    out_img_path = jdir / "pages" / target["filename"]

    res = render_single_page(
        page_text=page_text,
        page_num=page_num,
        style=style,
        output_path=out_img_path,
        overrides=overrides,
        seed=new_seed,
    )

    ts = int(time.time() * 1000)
    target["text"] = res.text
    target["seed"] = res.seed
    target["width"] = res.width
    target["height"] = res.height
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
