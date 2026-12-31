# 发布与平台差异矩阵（Windows + macOS）

本文档登记 Music Style Analyzer 的受支持桌面平台、运行时差异、构建资产契约与签名/验证现状。Linux 当前不在目标发布范围内（N/A）。

## 1. 平台差异总表

| 维度 | Windows (`win32`) | macOS (`darwin`) |
| --- | --- | --- |
| 配置目录 / `user_settings.json` | `%LOCALAPPDATA%\MusicStyleAnalyzer\config\` | `~/Library/Application Support/MusicStyleAnalyzer/config/` |
| 默认数据目录（安装态） | `%LOCALAPPDATA%\MusicStyleAnalyzer\data\` | `~/Library/Application Support/MusicStyleAnalyzer/data/` |
| 运行时虚拟环境目录 | `%LOCALAPPDATA%\MusicStyleAnalyzer\runtime\venv\` | `~/Library/Application Support/MusicStyleAnalyzer/runtime/venv/` |
| 日志目录 | `%LOCALAPPDATA%\MusicStyleAnalyzer\logs\` | `~/Library/Logs/MusicStyleAnalyzer/` |
| GPU 推理后端 | NVIDIA CUDA（`cu124`）或 CPU 回退 | Apple Silicon MPS（arm64）或 CPU（x86_64） |
| ONNX 依赖 | `onnxruntime-gpu`（`onnx-win` extra） | `onnxruntime`（`onnx-mac` extra） |
| 可选 LLM 扩展（`full` 档位） | `llm-win`（仅 NVIDIA GPU） | `llm-mac`（`mlx`，仅 arm64） |
| FFmpeg 解析顺序 | 配置项 → `MSA_FFMPEG_PATH` → 随包 `bin/ffmpeg.exe` → `PATH` | 配置项 → `MSA_FFMPEG_PATH` → 随包 `bin/ffmpeg` → `PATH` |
| 子进程回收 | Windows Job Object（`KILL_ON_JOB_CLOSE`） | Unix 进程组（`setpgid` + `SIGTERM`） |
| 桌面安装包形态 | NSIS（`currentUser`，免 UAC，卸载保留用户数据） | `.app` / `.dmg`（`minimumSystemVersion: 13.0`） |

> 开发仓库模式说明：若检测到仓库根目录存在 `src/msa/api/app.py` 与 `.venv`，应用自动使用 `<repo>/.venv` 与 `<repo>/data`；安装态使用系统数据目录与 `runtime/venv`。

## 2. 轻量安装包与首次启动自举

Tauri 安装包仅随包携带轻量只读资源（`config/`、`taxonomies/`、`src/msa/`、`pyproject.toml`、`scripts/bootstrap_runtime.py`），不包含数 GB 的 PyTorch 或 AI 模型权重。

首次启动时若检测到 `<runtime_dir>/runtime-ready.json` 或虚拟环境缺失：
1. 前端展示「首次运行环境初始化」面板。
2. 用户选择安装档位（`core` 基础分析 / `full` 完整 AI）与镜像源（默认国内清华镜像）。
3. Tauri 调用 `scripts/bootstrap_runtime.py` 创建 Python 3.11 虚拟环境（优先使用 `uv`，回退到系统 `python`/`pip`），按平台与 GPU 安装依赖并验证核心模块导入。
4. 完成后原子写入 `runtime-ready.json` 并自动拉起本地 FastAPI 后端。

初始化日志位于：`<logs_dir>/tauri-bootstrap.log`；后端日志位于：`<logs_dir>/backend.log` 与 `<logs_dir>/tauri-backend.log`。

## 3. 版本号唯一事实源与构建命令

当前版本：`0.1.0`。以下文件必须保持一致（已由 `tests/test_bootstrap_and_release.py` 自动校验）：
- `pyproject.toml` (`project.version`)
- `web/package.json` (`version`)
- `src-tauri/Cargo.toml` (`package.version`)
- `src-tauri/tauri.conf.json` (`version`)
- `src/msa/api/app.py` (`FastAPI(..., version=...)`)

### 本地构建命令

```powershell
# 前端类型检查与生产构建
npm --prefix web run build

# Tauri 桌面端构建（Windows 产出 NSIS 安装包，macOS 产出 .app / .dmg）
cargo tauri build
```

> 预期资产命名以 Tauri 2 默认输出为准：`src-tauri/target/release/bundle/nsis/Music-Style-Analyzer_<version>_x64-setup.exe`（Windows）与 `src-tauri/target/release/bundle/dmg/Music-Style-Analyzer_<version>_<arch>.dmg`（macOS）。

## 4. 签名、公证与已知限制

- **签名与公证状态**：当前本地构建产物为**未签名、未公证**状态。Windows SmartScreen 或 macOS Gatekeeper 会在首次打开时显示系统标准安全提示；本仓库不包含证书或私钥，也不提供绕过系统安全校验的指引。
- **macOS 验证缺口**：当前开发机为 Windows，macOS 端编译、MPS 推理、Finder 启动及 `.dmg` 安装流程**尚未在真实 macOS 硬件上执行验证**，不得视为已通过。
- **单端降级**：首次初始化目前依赖用户本机已安装 Python 3.11 或 `uv`；未安装时界面会提示安装指引并记录日志路径。
- **FFmpeg 分发**：当前版本未随包内置 `ffmpeg` 二进制，依赖用户系统 `PATH` 或在「运行设置」中手动指定路径。
