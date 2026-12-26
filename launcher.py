"""Portable launcher: picks an open localhost port, configures local matplotlib cache,
starts the FastAPI server, and opens the default browser once ready.
"""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _configure_portable_env() -> None:
    mpl_dir = PROJECT_ROOT / "portable_python" / ".mplconfig"
    if not (PROJECT_ROOT / "portable_python").exists():
        mpl_dir = PROJECT_ROOT / "outputs" / ".mplconfig"
    try:
        mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    except Exception:
        pass
    os.environ.setdefault("PYTHONUTF8", "1")


def _find_free_port(start: int = 8000, end: int = 8020) -> int:
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start


def _open_browser_when_ready(port: int, timeout_s: float = 25.0) -> None:
    url = f"http://127.0.0.1:{port}/?t={int(time.time())}"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.25)


def main() -> int:
    _configure_portable_env()
    port = int(os.environ.get("HANDWRITING_PORT", "0")) or _find_free_port(8000, 8020)
    url = f"http://127.0.0.1:{port}"

    print("=" * 56)
    print("  通用手写风格模仿 PDF 生成器 (免安装便携版)")
    print("=" * 56)
    print(f"  服务已启动：{url}")
    print("  正在自动打开浏览器……（若未弹出请手动复制上方地址）")
    print("  请保持此窗口打开，关闭此窗口即可停止服务。")
    print("=" * 56)

    if not os.environ.get("NO_BROWSER"):
        threading.Thread(target=_open_browser_when_ready, args=(port,), daemon=True).start()

    import traceback
    import uvicorn

    try:
        uvicorn.run("app:app", host="127.0.0.1", port=port, reload=False, log_level="warning")
    except Exception:
        print("\n[错误] 启动服务失败，详细信息如下：")
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
