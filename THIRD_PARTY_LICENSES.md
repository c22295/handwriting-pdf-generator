# Third-Party Licenses & Attributions

本项目自身代码采用 [MIT License](LICENSE) 开源。以下列出项目所引用的第三方字体与核心依赖库的协议说明。

## 1. 开源手写中文字体（SIL Open Font License 1.1）

字体文件未直接提交到 Git 仓库中，运行 `python download_fonts.py` 可从以下官方上游地址自动下载。各字体均遵循 **SIL Open Font License 1.1 (OFL-1.1)** 协议（允许免费使用与分发，具体条款请以对应上游仓库为准）：

| 文件名 | 上游来源 | 协议 |
| --- | --- | --- |
| `ChenYuluoyan-2.0-Thin.ttf` | https://github.com/Chenyu-otf/chenyuluoyan_thin | SIL OFL 1.1 |
| `JasonHandwriting1.ttf` | https://github.com/jasonhandwriting/JasonHandwriting | SIL OFL 1.1 |
| `JasonHandwriting2.ttf` | https://github.com/jasonhandwriting/JasonHandwriting | SIL OFL 1.1 |
| `JasonHandwriting3.ttf` | https://github.com/jasonhandwriting/JasonHandwriting | SIL OFL 1.1 |
| `JasonHandwriting5.ttf` | https://github.com/jasonhandwriting/JasonHandwriting | SIL OFL 1.1 |
| `LongCang-Regular.ttf` | https://github.com/google/fonts/tree/main/ofl/longcang | SIL OFL 1.1 |
| `ZhiMangXing-Regular.ttf` | https://github.com/google/fonts/tree/main/ofl/zhimangxing | SIL OFL 1.1 |
| `LiuJianMaoCao-Regular.ttf` | https://github.com/google/fonts/tree/main/ofl/liujianmaocao | SIL OFL 1.1 |
| `LXGWWenKai-Regular.ttf` | https://github.com/lxgw/LxgwWenKai | SIL OFL 1.1 |

## 2. 核心 Python 依赖库

依赖清单见 [requirements.txt](requirements.txt)：

| 库名 | 主要用途 | 协议 |
| --- | --- | --- |
| `fastapi` | Web API 服务框架 | MIT |
| `uvicorn` | ASGI 服务器 | BSD-3-Clause |
| `python-multipart` | 文件上传解析 | Apache-2.0 |
| `pillow` | Unicode 安全图像读写与字形绘制 | HPND / MIT-CMU |
| `opencv-python` | 透视矫正、分割与图像修复 | Apache-2.0 |
| `numpy` | 数值计算与图像数组处理 | BSD-3-Clause |
| `scipy` | 周期横线峰值检测与信号处理 | BSD-3-Clause |
| `pymupdf` | PDF 文本与段落提取 | **AGPL-3.0**（或商业双授权） |
| `img2pdf` | 无损汇总多页图片生成 PDF | LGPL-3.0 |
| `fonttools` | 字体字形覆盖率检测 | MIT |
| `matplotlib` | 备用 LaTeX 公式渲染回退 | Matplotlib License (PSF-based) |
| `httpx` | 测试客户端 HTTP 依赖 | BSD-3-Clause |
| `pytest` | 自动化测试框架 | MIT |

> **提示**：由于 `pymupdf` 采用 **AGPL-3.0** / 商业双授权，如您将本项目用于闭源商业分发，请务必自行核查并遵守 `PyMuPDF` 的授权要求。
