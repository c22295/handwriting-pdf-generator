# 通用手写风格模仿 PDF 生成器

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Web%20UI%20%2B%20CLI-009688?logo=fastapi&logoColor=white)
![Offline](https://img.shields.io/badge/Offline-100%25%20Local%20%26%20Free-2563EB)
![License](https://img.shields.io/badge/License-MIT-green)

一个 **100% 本地离线、免费、零 API 依赖** 的手写风格模仿与 PDF 排版工具。上传**任意一张**手写参考照片和待转换的 PDF，程序自动分析纸张边界、横线/点阵线、纸面纹理光影、墨水颜色、笔画粗细与倾斜度，将文字与数学公式渲染成逼真的手写图片，并汇总导出为单个 PDF（及单页 PNG 压缩包）。

> **为什么不用大模型生图？** 纯本地算法渲染不会产生错别字、漏字或公式幻觉，所有文本 100% 忠实于输入内容，且无需联网或付费 API。

---

## 核心特性

- **任意参考图风格自动迁移**：支持白纸、米黄纸、横线本、点阵本、实拍木桌/阴影场景，自动提取墨色、浓度、笔画粗细（脊线距离估计）、字号、行距、倾斜度与相机柔化程度。
- **纸面清洁与横线/点阵还原**：自动识别实线与点阵横线（`· · ·`），擦除原字迹后补回纸张颗粒与横线纹理，并支持仅保留顶部印刷页眉（蓝框上方）。
- **交互式绿/蓝双框编辑器**：
  - 高分屏 HiDPI 画布，四周留白 + 编号 `1–4` 绿点置顶，贴边角点不再裁切。
  - **绿色四点框**控制纸张/背景边界，**蓝色矩形框**控制识别与书写区。
  - 自动防阴影切角梯形畸变；对边夹角 `> 5.0°` 时实时警告，并提供 **「📐 拉直绿框」** 与 **「🖼️ 铺满整图（无透视）」** 一键按钮。
  - 拖动框选后若忘记点「应用框选」，点击「开始生成」时也会自动先重新分析。
- **多参考图底纸轮换池（最多 8 张）**：支持一次性多选或分批追加 2–8 张不同角度/光照/纸张的照片，每张纸可独立拖动绿/蓝双框；多页生成时通过洗牌轮换自动切换底纸且相邻两页绝不重复，同时按纸宽自动等比缩放字号与笔画粗细，确保跨页笔迹完全一致。
- **智能铺满纸面与逐行纸边防溢出**：自动消除大块留白与零头尾页（可开关），长串 URL/IP 支持在分隔符处自然折行；逐行检测并避开左右边缘连通的桌面区域，杜绝溢到桌面或半个字被生硬切断。
- **个人真实字形库（固定格子样本卡，免 OCR）**：内置可下载的 A4 打印版（PDF）/ 平板书写版（PNG）168 格样本卡（包含 `0–9` 双变体、常用符号、`a–z`、`A–Z` 与 74 个高频汉字）；拍照上传后通过四角定位点自动透视矫正并精准切字，渲染正文与公式时优先贴本人真实笔迹，留空或未覆盖的字无缝用开源字库补齐。
- **原生手写体 LaTeX 公式**：支持行内 `$...$`、独立 `$$...$$` 及上下标 `^{}` / `_{}`，直接调用当前手写字库绘制分数、根号、求和、极限与希腊字母，与上下文笔迹保持一致。
- **多页自然排版与逐页编辑**：AR(1) 手腕随机游走、逐页行距/页边距/倾角/光照微变化；支持预览每页结果并单独修改文字或更换随机种子重生成。
- **多种导出与使用方式**：提供浏览器 Web UI 与命令行 `cli.py`，一键导出汇总 PDF 与全部单页 PNG ZIP。

---

## 快速开始

### 方式一：Windows 免安装便携版（推荐普通用户）

1. 前往本仓库 [Releases](https://github.com/c22295/handwriting-pdf-generator/releases) 页面下载 `handwriting-pdf-generator-win64-portable-v1.1.0.zip`（约 258 MB，已内置 Python 3.12 运行环境与 9 款开源手写字体）。
2. 解压到任意盘符/中文目录（支持直接放入 U 盘运行）。
3. 双击 `start.bat`，等待 2–5 秒会自动打开浏览器界面（默认 `http://127.0.0.1:8000`，端口被占用时自动顺延）。
4. 使用完毕直接关闭黑色命令行窗口即可停止服务。

### 方式二：从源码运行（推荐开发者）

```bash
# 1. 安装 Python 依赖（建议 Python 3.10+ 虚拟环境）
pip install -r requirements.txt

# 2. 下载内置的 9 款开源中文字体（SIL OFL 1.1）
python download_fonts.py

# 3. 启动 Web 界面（自动打开浏览器）
python launcher.py
```

#### 命令行批处理（CLI）

```bash
# 单参考图
python cli.py --ref <参考图路径> --pdf <输入.pdf> --out <输出目录>

# 多参考图底纸轮换池
python cli.py --ref <主参考图.jpg> <底纸2.jpg> <底纸3.jpg> --pdf <输入.pdf> --out <输出目录>
```

---

## 目录结构

```text
.
├── app.py                   # FastAPI 后端服务与 REST API
├── cli.py                   # 命令行批处理入口
├── launcher.py              # 自动选端口并启动浏览器（便携版入口）
├── start.bat                # Windows 一键启动脚本（纯 ASCII + CRLF）
├── download_fonts.py        # 开源中文字体下载脚本（SIL OFL 1.1）
├── requirements.txt         # Python 依赖清单
├── core/
│   ├── style_analyzer.py    # 纸张四边形检测、横线/点阵识别、墨迹提取与风格度量
│   ├── glyph_bank.py        # 固定格子样本卡生成、四角定位矫正与个人字形库提取
│   ├── handwriting_renderer.py  # 分页排版、右边界保护、字形抖动与物理墨水合成
│   ├── math_renderer.py     # 原生手写体 LaTeX 公式 AST 渲染器
│   ├── font_manager.py      # 字体发现、字形覆盖率检查与无豆腐块回退链
│   ├── pdf_parser.py        # PyMuPDF 文本段落与上下标提取
│   ├── pdf_assembler.py     # 多页图片无损汇总 PDF / ZIP
│   └── utils.py             # Unicode 安全图像读写与色彩空间工具
├── static/
│   ├── index.html           # 三步式 Web 前端页面
│   ├── style.css            # 界面样式
│   └── app.js               # HiDPI 双框编辑交互与轮询逻辑
├── fonts/                   # 开源字体存放目录（由 download_fonts.py 填充）
├── tests/
│   └── test_pipeline.py     # 单元测试与端到端回归测试
├── LICENSE                  # MIT 开源协议
├── THIRD_PARTY_LICENSES.md  # 第三方字体与依赖库协议说明
└── 使用说明.txt              # 面向便携版用户的简明中文说明
```

---

## 运行测试

```bash
# 运行全部自动化测试（默认跳过需要私有实拍图的 2 项集成测试）
pytest tests/test_pipeline.py -v

# 如需同时运行实拍参考图集成测试，可通过环境变量指定本地图片
# PowerShell:
$env:TEST_REF_IMAGE = "path/to/your_reference.jpg"
pytest tests/test_pipeline.py -v
```

---

## 平台兼容性说明

- **Windows 10 / 11（64 位）**：已完整测试（含中文路径、HiDPI 双框画布与便携版启动）。
- **Linux / macOS**：核心渲染逻辑基于跨平台库（Pillow / OpenCV / NumPy / PyMuPDF），但 `tests/test_pipeline.py` 的合成样本测试目前引用了 `C:\Windows\Fonts\` 下的系统字体；在非 Windows 系统运行测试前需调整测试样本字体路径。

---

## 开源协议与第三方说明

- 本项目代码基于 [MIT License](LICENSE) 开源。
- 9 款推荐手写中文字体均遵循 **SIL Open Font License 1.1**，依赖库中 `PyMuPDF` 采用 **AGPL-3.0**（或商业双授权）。详见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。

## 免责声明

本项目仅供**图像处理技术学习、个人电子笔记排版与手写风格迁移研究**使用。请勿将生成内容用于学术不端、考试作弊、伪造签字/证明文件或任何违反法律法规与校规校纪的用途。
