# Music Style Analyzer

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)
![React 19](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Vite-61DAFB?logo=react&logoColor=black)
![Tauri 2](https://img.shields.io/badge/Desktop-Tauri%202-FFC131?logo=tauri&logoColor=black)
![Local-First](https://img.shields.io/badge/Mode-Local--First%20%2F%20Offline-4CAF50)

**纯本地、零订阅、可离线运行的音乐风格识别、声学指标分析与双语提示词反推工作台。**

拖入任意本地音频（MP3 / WAV / FLAC / M4A / OGG），在数秒至数十秒内输出**确定性声学指标、曲式段落时间轴、多维度中英双语风格标签**，以及可直接粘贴进 `ACE-Music-Studio` / Suno / Udio 的**风格提示词与 JSON 报告（Schema `v1.0.0`）**。

---

## 核心特性

- **四层可插拔分析引擎**：结合确定性 DSP（LUFS / LRA / 真峰值 / 7 频段能量 / 立体声宽度 / HPSS）、节拍与曲式（`Beat This!` + `all-in-one-infer`）、监督与零样本双打标（`Discogs-EffNet ONNX` + `MuQ-MuLan-large`），以及可选的深度分轨（`BS-RoFormer`）与音频大模型切片描述（`Qwen2.5-Omni`）。
- **硬件自适应与串行显存隔离**：启动时自动探测 CUDA VRAM / Apple Silicon MPS / CPU，每个重模型阶段完成后主动卸载并清理显存（`unload_after_stage`），避免 10GB 显存在长曲目上 OOM。
- **显式错误契约与 SHA-256 缓存**：按音频文件 SHA-256 指纹与分析档位缓存报告，重复分析秒级返回；任意模块失败时将对应字段置空并写入 `engine_errors`，绝不静默伪造默认值或阻断主流程。
- **面向 AI 音乐创作的提示词导出**：自动融合声学与语义证据，生成 `ace_music_prompt`（英文标签串、中文标签串、中英编曲描述、互斥负向建议词）及完整 JSON 报告，支持一键复制。
- **现代桌面端与 Web UI**：基于 `React 19 + Vite + WaveSurfer.js`，提供波形与曲式段落时间轴（点击跳转试听）、BPM `÷2 / ×2` 快捷修正、纯白极简 / 黑金红暗色双主题切换，并支持 `Tauri 2` 桌面壳自动托管后端进程。
- **国内双镜像与隔离数据目录**：支持 `ModelScope` / `HuggingFace` 自动回退、断点续传与离线跳过；所有模型、缓存和报告默认落盘至 `./data`（可通过 `MSA_DATA_DIR` 重定位），不污染系统目录。

---

## 系统架构

```mermaid
flowchart TB
    UI["Web UI / Tauri 2 桌面端 (React 19 + WaveSurfer.js)"] <-->|REST / NDJSON 流式进度| API["FastAPI 服务层 (src/msa/api/app.py)"]
    API --> PIPE["StageRunner 流水线调度器 (core/pipeline.py)"]
    CFG["配置中心 (config/runtime.yaml + profiles/)"] --> PIPE
    HW["硬件探测器 (core/hardware_probe.py)"] --> PIPE
    MIRROR["双镜像下载器 (ModelScope / HuggingFace)"] --> PIPE

    subgraph Pipeline["四层可插拔分析流水线"]
        direction TB
        L0["AudioIO 解码与 SHA-256 指纹 (保留原始立体声副本)"]
        L1["Layer 1: DSP 响度动态 / 调性 / Beat This! / All-In-One 曲式"]
        L2["Layer 2: Discogs-EffNet ONNX + MuQ-MuLan 中英双语零样本"]
        L3["Layer 3 (可选): BS-RoFormer 人声/伴奏分轨"]
        L4["Layer 4 (可选): Qwen2.5-Omni 关键段落切片描述"]
        L0 --> L1 --> L2 --> L3 --> L4
    end

    PIPE --> Pipeline
    Pipeline --> FUSE["证据融合器 (core/fusion.py)"]
    FUSE --> EXP["导出器 (ace_music_prompt + JSON Schema v1.0.0)"]
    EXP --> STORE["隔离数据目录 (data/models, data/stems, data/reports)"]
```

---

## 分析档位（Profiles）

预设档位位于 [`config/profiles/`](config/profiles/)，可在上传分析时按需切换：

| Profile | 启用阶段 | 适用场景 |
| :--- | :--- | :--- |
| `fast_mvp` | `dsp_metrics`、`key_tonality`、`rhythm_beat`、`tagger_discogs_onnx` | 极速出结果，仅需响度/调性/BPM 与基础流派/人声检测 |
| `balanced`（默认） | `fast_mvp` + `structure_allin1` + `tagger_muq_mulan` | 日常推荐，完整段落时间轴 + 7 维度中英双语风格标签 |
| `Qwen2.5-Omni-3B` | `balanced` + `separator_roformer`（BS-RoFormer）+ `captioner_llm`（Qwen2.5-Omni-3B） | 深度分析，人声/伴奏分轨 + 关键段落自然语言编曲描述 |
| `Qwen2.5-Omni-7B` | `balanced` + `separator_roformer` + `captioner_llm`（Qwen2.5-Omni-7B 4-bit NF4） | 高精度描述，需更高显存或本机 4-bit 量化权重 |

> 提示：`Qwen2.5-Omni-3B` 与 `Qwen2.5-Omni-7B` 档位依赖本地权重路径，使用前请在 [`config/runtime.yaml`](config/runtime.yaml) 或对应 profile YAML 中按本机环境修改 `models.*` 路径。

---

## 快速开始

### 环境要求

- **Python**：`3.11`（`pyproject.toml` 约束 `>=3.11,<3.12`）
- **FFmpeg**：已安装并加入系统 `PATH`
- **Node.js**：`18+`（用于前端开发或构建）
- **Rust 工具链**：仅在构建/运行 `Tauri 2` 桌面端时需要

### 1. 网络与镜像配置（可选）

在国内网络环境下，可复制 [`config.env.example`](config.env.example) 为 `config.env`，或直接运行自动探测脚本：

```powershell
# Windows PowerShell 自动探测代理/镜像
.\scripts\detect-network.ps1
```

### 2. 安装 Python 依赖

建议使用独立虚拟环境 `.venv`（Tauri 桌面壳默认拉起 `.venv\Scripts\python.exe`）：

```bash
python -m venv .venv
# Windows PowerShell 激活
.venv\Scripts\Activate.ps1
# macOS / Linux 激活
source .venv/bin/activate
```

按平台安装所需依赖组：

```bash
# Windows (NVIDIA CUDA)
pip install -e ".[core,onnx-win,mir-deep,semantic]"
# 可选：深度分轨与 LLM 量化依赖
pip install -e ".[stems,llm-win]"

# macOS (Apple Silicon)
pip install -e ".[core,onnx-mac,mir-deep,semantic]"
# 可选：深度分轨与 MLX 依赖
pip install -e ".[stems,llm-mac]"
```

### 3. 启动方式

**方式 A：后端 API + Web 前端（开发模式）**

```bash
# 终端 1：启动 FastAPI 后端（默认监听 127.0.0.1:8765）
uvicorn msa.api.app:app --host 127.0.0.1 --port 8765

# 终端 2：启动 Vite 前端（默认 http://localhost:5173）
cd web
npm install
npm run dev
```

**方式 B：Tauri 2 桌面端**

```bash
cd web && npm install && cd ..
cd src-tauri
cargo tauri dev
```

> 桌面端启动时会自动在后台拉起 `.venv\Scripts\python.exe -m uvicorn msa.api.app:app --host 127.0.0.1 --port 18765`（托管于 Windows JobObject），关闭窗口时自动回收子进程。

---

## 配置与自定义词库

- **全局运行配置**：[`config/runtime.yaml`](config/runtime.yaml) — 控制镜像优先级（`mirror.order`）、超时与重试、滑窗参数、显存卸载策略（`unload_after_stage`）以及模型名称/本地路径。
- **环境变量覆盖**：[`config.env.example`](config.env.example) — 支持通过 `MSA_DATA_DIR` 重定向数据目录、`MSA_CONFIG_PATH` 指定配置文件、`MSA_MODEL_SOURCE` 固定下载源（`auto` / `modelscope` / `huggingface`），以及 `HTTP_PROXY` / `HTTPS_PROXY` / `HF_ENDPOINT`。
- **双语零样本词库**：[`taxonomies/bilingual_styles.yaml`](taxonomies/bilingual_styles.yaml) — 内置 **180 组**中英双语风格词，覆盖 `genre`、`subgenre`、`mood`、`instrument`、`vocal`、`production`、`era` 7 个维度；编辑词库后会自动按内容哈希重建 `.npy` 文本向量缓存，无需重新训练模型。
- **提示词映射规则**：[`taxonomies/ace_music_mapping.yaml`](taxonomies/ace_music_mapping.yaml) — 控制高置信细分标签覆盖规则与互斥负向建议词（`negative_hints`）。

---

## API 接口一览

默认仅监听本地回环地址（`127.0.0.1`），所有接口前缀为 `/api/v1`：

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /api/v1/health` | 健康检查，返回 `{"status": "ok"}` |
| `GET /api/v1/system/hardware` | 返回硬件探测画像（CUDA / MPS / RAM / CPU）与各模块可用状态 |
| `POST /api/v1/analyze` | 上传音频（multipart，`file` / `profile` / `force_refresh`），同步返回完整 JSON 报告 |
| `POST /api/v1/analyze/stream` | 上传音频并以 NDJSON 流式推送阶段进度、下载状态与最终报告（额外支持 `qwen_only` 仅重跑 LLM 切片描述） |
| `GET /api/v1/reports/{sha256}` | 根据音频 SHA-256 获取已缓存的分析报告 |
| `PATCH /api/v1/reports/{sha256}/bpm-override` | 提交人工 BPM 倍率修正（`multiplier` 范围 `0.25..4.0`）并重新合成提示词 |

---

## 目录结构

```text
Music-Style-Analyzer/
├── config/
│   ├── runtime.yaml                 # 全局运行参数与模型配置
│   └── profiles/                    # fast_mvp / balanced / Qwen2.5-Omni-3B / Qwen2.5-Omni-7B
├── scripts/
│   └── detect-network.ps1           # 网络与国内双镜像探测脚本
├── src/msa/
│   ├── api/                         # FastAPI 路由与 Pydantic v2 Schema
│   ├── core/                        # 配置、硬件探测、AudioIO、流水线调度、证据融合
│   ├── analyzers/                   # DSP、调性、节拍、曲式、ONNX、MuQ-MuLan、分轨、LLM
│   ├── exporters/                   # ACE-Music 提示词合成与 JSON 报告读写
│   └── models/                      # ModelScope / HuggingFace 双镜像下载管理
├── src-tauri/                       # Tauri 2 桌面壳与 Python 子进程托管
├── taxonomies/                      # 中英双语风格词库与提示词映射规则
├── tests/                           # 单元测试与 Schema 契约测试
├── web/                             # React 19 + Vite + TypeScript + WaveSurfer.js 前端
├── config.env.example               # 环境变量配置模板
├── pyproject.toml                   # Python 分组依赖定义
├── PRD.md                           # 产品需求文档
├── ARCHITECTURE.md                  # 架构设计与 Schema 文档
├── DETAILED_PLAN.md                 # 详细实施方案
└── PROGRESS.md                      # 开发进度记录
```

---

## 测试与构建验证

```bash
# 运行后端单元测试
pytest -v tests

# 类型检查并构建前端
npm --prefix web run build

# 检查 Tauri 2 桌面壳编译
cd src-tauri && cargo check
```

更多设计与开发细节请参阅：[`PRD.md`](PRD.md)、[`ARCHITECTURE.md`](ARCHITECTURE.md)、[`DETAILED_PLAN.md`](DETAILED_PLAN.md)、[`PROGRESS.md`](PROGRESS.md)。

---

## 许可与模型权重合规提示

- 本项目依赖的核心代码组件（FastAPI、`librosa`、`Beat This!`、`Qwen2.5-Omni` 等）以 MIT / ISC / Apache 2.0 友好协议为主。
- 部分预训练模型权重带有**非商用许可条款**，例如 `Discogs-EffNet / MAEST`（`CC BY-NC-SA 4.0`）、`MuQ-MuLan`（`CC BY-NC 4.0`）以及 `all-in-one` 权重（`CC BY-NC-SA 4.0`）。在任何闭源或商业分发前，请务必核查对应权重的原始许可证并取得授权。
