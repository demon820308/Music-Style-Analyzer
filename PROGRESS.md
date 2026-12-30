# Music Style Analyzer — 开发进度交接

**当前阶段**：Phase 4（`React + Vite + WaveSurfer.js` 前端 + `src-tauri` Tauri 2 桌面壳）已完成并通过构建与编译检查  
**更新日期**：2026-12-28

## 已完成（Phase 1）
- 复制 `PRD.md`、`ARCHITECTURE.md`、`DETAILED_PLAN.md` 到项目根目录并初始化 Git、`.gitignore`
- 参考 `F:\ACE-Music\scripts\detect-network.ps1` 与 `config.env.example` 创建本项目双镜像配置（`config.env.example`、`scripts/detect-network.ps1`）
- 搭建最小骨架：`pyproject.toml`、`config/runtime.yaml`、`config/profiles/fast_mvp.yaml`、`src/msa/core/config.py`、`src/msa/core/hardware_probe.py`、`src/msa/api/schemas.py`（Schema v1.0.0）、`src/msa/api/app.py`（`GET /api/v1/system/hardware`）
- 修复 `hardware_probe.py` 对 `all-in-one-infer==3.1.0` 顶层包名 `allin1_infer` 的探测

## 已完成（Phase 2）
- 新增依赖：`python-multipart>=0.0.9`、`pytest`
- `src/msa/core/audio_io.py`、`src/msa/analyzers/base.py`、`dsp_metrics.py`、`key_tonality.py`、`rhythm_beat.py`、`tagger_discogs_onnx.py`
- `src/msa/core/fusion.py`、`src/msa/exporters/ace_music_prompt.py`、`src/msa/exporters/json_export.py`、`src/msa/core/pipeline.py`
- `src/msa/api/app.py`：`POST /api/v1/analyze`、`GET /api/v1/reports/{sha256}`、`PATCH /api/v1/reports/{sha256}/bpm-override`
- 5 个基础测试文件（7 条用例）

## 已完成（Phase 3）
- 安装 `[semantic]` 组：`muq==0.1.0`、`transformers==4.51.3`（`huggingface-hub` 降至 `0.36.2`，`torch==2.6.0+cu124` 与 `numpy==1.26.4` 保持完好）
- 实现 `src/msa/models/mirror_manager.py`：双镜像下载（`modelscope` / `huggingface` 顺序、重试、超时、SHA-256 校验、原子 `.part` 替换、离线跳过）及 `configure_torch_home()`（将 `TORCH_HOME` 统一隔离至 `data/models/torch`）
- 下载并实测真实 ONNX 权重（`data/models/discogs/`）：
  - `discogs-effnet-bsdynamic-1.onnx`（18.0 MB）+ `discogs_400_labels.json`（400 类）
  - `voice_instrumental-discogs-effnet-1.onnx`（514 KB，类别 `['instrumental', 'voice']`）
- **关键修复**：实测发现 `discogs-effnet-bsdynamic-1.onnx` 输入形状为 `['batch_size', 128, 96]`（128 时间帧 × 96 mel），已将 `discogs_patch_frames` 从 `96` 修正为 `128`（同步更新 `config/runtime.yaml`、`config.py`、`tagger_discogs_onnx.py`、`test_discogs_preprocess.py`）
- 编写词库与规则表：
  - `taxonomies/bilingual_styles.yaml`：**180 组**中英双语风格词，覆盖 7 维度（`genre`/`subgenre`/`mood`/`instrument`/`vocal`/`production`/`era`）
  - `taxonomies/ace_music_mapping.yaml`：高置信国风/Mandopop/City Pop/Anison 覆盖西方泛 `Pop` 规则、互斥 `negative_hints` 规则与中文兜底映射
- 实现 Phase 3 分析器与融合升级：
  - `src/msa/analyzers/structure_allin1.py`：接入 `allin1_infer.analyze`，输出带 RMS dB 与 `top_style_hint` 对齐的段落时间轴
  - `src/msa/analyzers/tagger_muq_mulan.py`：锁定 `torch.float32`、按词库哈希缓存 `.npy` 文本向量、滑窗抽样上限与 `np.isfinite` 校验
  - `config/profiles/balanced.yaml`、`fusion.py`（新增 `fuse_structure`、升级 `fuse_tags`）、`pipeline.py`（接入两新分析器与 `configure_torch_home`）、`ace_music_prompt.py`（加载 YAML 规则并按规范顺序拼接）
- 新增 `tests/test_phase3_semantic.py`（4 条用例）

## 验证结果
- `DiscogsOnnxTagger` 真实 ONNX + CUDA 冒烟测试（5s C 大三和弦立体声）：`CUDAExecutionProvider`、`warnings: []`、`is_instrumental_prob: 0.9828`、`top_3: Electronic---Ambient (0.3744) / Experimental (0.2789) / Dungeon Synth (0.1442)`、`2.111s`
- `pytest -v tests`：**11 passed, 2 warnings**（`5.54s`）

## 未实测 / 注意事项
- `OpenMuQ/MuQ-MuLan-large` 与 `all-in-one-infer` 的 `harmonix-all` 大权重尚未预下载，首次以 `balanced` profile 运行真实歌曲时将通过 `mirror_manager` / `allin1_infer` 自动拉取（并缓存文本向量至 `data/models/muq_mulan/`）
- 尚未在真实中文流行 / 国风 / 纯音乐曲目上跑端到端 `balanced` 命中率评测

## 已完成（Phase 4）
- 后端 [src/msa/api/app.py](src/msa/api/app.py)：新增 `CORSMiddleware`（放行 Vite dev server 与 Tauri WebView origin）
- 前端 `web/`（React 19 + Vite 6 + TypeScript + WaveSurfer.js 7）：
  - `src/types.ts`、`src/api.ts`（自动识别 Tauri `invoke('get_api_base')` 或 Vite `/api` 代理）
  - `src/components/WaveformView.tsx`（WaveSurfer 波形 + `regions` 段落轴与点击跳转）
  - `src/App.tsx` + `src/styles.css`（纯白 / 黑金红双主题、拖拽上传 + Profile 切换、双栏指标/双语标签、BPM `÷2/×2` 修正、ACE-Music 提示词一键复制、`engine_errors` 显式告警条）
- 桌面壳 `src-tauri/`（对齐 `F:\ACE-Music\src-tauri` Tauri 2 + `windows-sys` JobObject/`CREATE_NO_WINDOW` 进程托管模式，省略暂不需要的 `installer`/`updater`/`tray`）：
  - `src/process.rs`、`src/lib.rs`（自动拉起 `.venv\Scripts\python.exe -m uvicorn msa.api.app:app --host 127.0.0.1 --port 18765`，关窗自动回收子进程，暴露 `get_api_base` / `get_backend_status`）
  - `Cargo.toml`、`tauri.conf.json`、`capabilities/default.json`、`build.rs`、`src/main.rs`、`icons/*`、局部 `.cargo/config.toml`（USTC sparse 镜像）

## 验证结果（Phase 4）
- `pytest -q tests`：**11 passed, 2 warnings**（`6.26s`）
- `npm --prefix web run build`：`tsc --noEmit && vite build` 通过（`882ms`）
- `cargo check`（在 `src-tauri/` 下）：**0 errors, 0 warnings**（`1m 25s`）

## 下一步
- 可直接启动桌面端联调真实歌曲，或进入 Phase 5（`BS-RoFormer` 音轨分离 & `Qwen2-Audio-7B` 4-bit 切片描述）
