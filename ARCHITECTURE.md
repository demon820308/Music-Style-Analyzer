# 本地音乐风格识别软件（Music Style Analyzer）架构文档

**版本**：v1.0  
**更新日期**：2026-12-28  
**架构原则**：模块化解耦、配置驱动（零硬编码）、硬件自适应调度、串行显存隔离、显式错误契约

---

## 1. 系统总体架构

系统采用**单机本地前后端分离 + 四层可插拔分析引擎**架构，默认仅监听 `127.0.0.1`，不依赖外部云端服务。

```mermaid
flowchart TB
    UI["Web UI (React + Vite + WaveSurfer.js)"] <-->|REST / WebSocket| API["FastAPI 服务层 (api/app.py)"]
    API --> PIPE["StageRunner 流水线调度器 (core/pipeline.py)"]
    CFG["配置中心 (config/runtime.yaml + profiles/)"] --> PIPE
    HW["硬件探测器 (core/hardware_probe.py)"] --> PIPE
    MIRROR["双镜像下载器 (HF / ModelScope)"] --> PIPE

    subgraph Pipeline["四层可插拔分析层"]
        direction TB
        L0["AudioIO 解码与 SHA-256 缓存 (保留原始立体声副本)"]
        L1["Layer 1: 确定性 DSP / 响度 / Beat This! / All-In-One 曲式 / 调性"]
        L2["Layer 2: Discogs-EffNet ONNX + MuQ-MuLan 中英双语零样本"]
        L3["Layer 3 (可选): BS-RoFormer 分轨与各轨能量分析"]
        L4["Layer 4 (可选): Qwen2-Audio 4-bit 关键段落切片描述"]
        L0 --> L1 --> L2 --> L3 --> L4
    end

    PIPE --> Pipeline
    Pipeline --> FUSE["Evidence Fusion 证据融合器 (core/fusion.py)"]
    FUSE --> EXP["导出器 (ACE-Music-Studio 提示词 + JSON Schema v1.0)"]
    EXP --> STORE["隔离数据目录 (data/models, data/cache, data/reports)"]
```

## 2. 核心设计决策与技术依据

1. **为什么使用 4 层混合架构而非单一模型？**
   - 监督分类器（`Discogs-EffNet` / `MAEST`）在 MTT、MTG-Jamendo 和 Discogs 400/519 细分流派上最稳、体积最小（[arXiv:2309.16418](https://arxiv.org/abs/2309.16418)），但缺乏中文/国风/自定义标签覆盖。
   - 双语对比编码器（`MuQ-MuLan-large`，[arXiv:2501.01108](https://arxiv.org/abs/2501.01108)）原生支持中英文文本-音频相似度计算，零样本 MTT 指标（ROC `79.3` / PR `29.3`）显著领先 LAION-CLAP（`73.9 / 25.0`）。
   - Audio-LLM 在缺乏声学锚定时容易产生通用套话幻觉（`MuseDiag`，[arXiv:2609.20195v1](https://arxiv.org/html/2609.20195v1)），因此必须放在 Layer 4 作为**受结构化标签锚定的描述增强器**（Describe-then-Reason 思路，参见 `TAC` [arXiv:2602.15766v2](https://arxiv.org/html/2602.15766v2)）。
2. **为什么用 `ONNX` 替代 `essentia-tensorflow`？**
   - `essentia-tensorflow` 缺少原生 Windows wheel，且 TensorFlow Windows 原生 GPU 支持已停滞；改用 `discogs-effnet-bsdynamic-1.onnx` + `onnxruntime`（或 Hugging Face 版 `MAEST`）可在 Windows / macOS / Linux 零编译运行。
3. **为什么用 `Beat This!` + `openmirlab/all-in-one-infer` 替代 `madmom` / 原版 `allin1`？**
   - `madmom` 在 Python 3.11+ 和 Apple Silicon 上存在严重 Cython 编译失败及 `np.float` 废弃报错。
   - `Beat This!`（[CPJKU/beat_this](https://github.com/CPJKU/beat_this)）约 78MB、MIT 许可、纯 PyTorch 2.x 即可运行；`openmirlab/all-in-one-infer` 消除了原版 `natten` 编译难题。
4. **为什么保留原始采样率副本？**
   - 若将整首音频直接降采样至 22.05kHz 单声道，11kHz 以上高频能量（`brilliance_6000_20000hz`）、立体声宽度与 4× 过采样真峰值全部失真。系统只在各分析器内部按需重采样。

## 3. 目录结构与模块职责

```text
music-style-analyzer/
├── PRD.md                           # 产品需求文档
├── ARCHITECTURE.md                  # 本架构文档
├── DETAILED_PLAN.md                 # 详细实施方案
├── DESIGN.md                        # 前端极简对称视觉规范与组件约定
├── PROGRESS.md                      # 多会话开发状态交接文件
├── pyproject.toml                   # 分组依赖锁定 (core/onnx-win/onnx-mac/mir-deep/semantic/stems/llm)
├── config/
│   ├── runtime.yaml                 # 全局运行参数（显存策略、窗口长度、超时、镜像优先级）
│   └── profiles/
│       ├── fast_mvp.yaml            # 极速档：Layer 1 + Discogs-EffNet ONNX
│       ├── balanced.yaml            # 均衡档（默认）：+ MuQ-MuLan + All-In-One 曲式
│       └── deep_full.yaml           # 深度档：+ BS-RoFormer 分轨 + Qwen2-Audio 切片
├── taxonomies/
│   ├── discogs_400_labels.json      # 模型配套标签表（严禁与权重版本错配）
│   ├── bilingual_styles.yaml        # 7 维度中英双语风格词库
│   └── ace_music_mapping.yaml       # 标签 -> ACE-Music-Studio 风格提示词与负向词映射
├── src/msa/
│   ├── api/
│   │   ├── app.py                   # FastAPI 路由：/upload, /jobs/{id}, /ws/{id}, /export/{sha256}
│   │   └── schemas.py               # Pydantic v2 模型定义与 JSON Schema 生成
│   ├── core/
│   │   ├── config.py                # YAML 配置加载 + 环境变量覆盖
│   │   ├── hardware_probe.py        # 探测 CUDA VRAM / MPS 统一内存 / CPU 核数
│   │   ├── audio_io.py              # ffmpeg 解码、SHA-256、多采样率只读视图
│   │   ├── pipeline.py              # StageRunner（串行执行、显存回收、超时与错误隔离）
│   │   └── fusion.py                # 全曲滑窗聚合、段落加权、BPM 半/倍速候选融合
│   ├── models/
│   │   └── mirror_manager.py        # HuggingFace / ModelScope 自动切换、断点续传、SHA 校验
│   ├── analyzers/
│   │   ├── base.py                  # AnalyzerProtocol 统一接口
│   │   ├── dsp_metrics.py           # LUFS/LRA/dBTP/7频段/立体声宽度/HPSS
│   │   ├── rhythm_beat.py           # Beat This! 节拍/小节/BPM 稳定性
│   │   ├── structure_allin1.py      # all-in-one-infer 曲式切分
│   │   ├── key_tonality.py          # CQT 色度调性估计 + Camelot 映射
│   │   ├── tagger_discogs_onnx.py   # Discogs-EffNet ONNX（严格 log10 预处理）
│   │   ├── tagger_muq_mulan.py      # MuQ-MuLan-large 双语零样本打分（FP32）
│   │   ├── separator_roformer.py    # 可选：BS-RoFormer 切片分轨
│   │   └── captioner_llm.py         # 可选：Qwen2-Audio 4-bit 关键段描述
│   └── exporters/
│       ├── ace_music_prompt.py      # 生成中英风格标签串、描述与负向提示
│       └── json_export.py           # 报告持久化与时间线导出
├── web/                             # React + Vite + WaveSurfer.js 前端
├── tests/                           # 单元测试与端到端回归测试
└── data/                            # 隔离数据目录（由 MSA_DATA_DIR 控制）
    ├── models/
    ├── cache/
    └── reports/
```

## 4. 统一插件接口（`AnalyzerProtocol`）

所有分析器遵守同一抽象契约，便于独立测试、热插拔与跨平台降级：

- **输入**：`AudioBundle`（原始采样率立体声波形 + 采样率 + SHA-256 + 惰性缓存的重采样视图）以及 `AnalysisContext`（前面阶段已产出的中间结果，如段落时间轴 `segments`）。
- **输出**：`AnalyzerResult(payload: dict | None, warnings: list[str], elapsed_sec: float, model_version: str | None)`。
- **生命周期**：`load(device, model_dir)` → `run(bundle, context)` → `unload()`。
- **异常隔离**：任何单个 `Analyzer` 抛出异常均由 `StageRunner` 捕获，记录为 `{ "stage": name, "error_type": cls, "message": msg }` 追加到 `engine_errors`，绝不中断后续阶段。

## 5. 硬件自适应调度与显存状态机

`hardware_probe.py` 启动时返回设备画像 `{ platform, cuda_available, vram_total_gb, vram_free_gb, mps_available, ram_total_gb, cpu_count }`，结合 `config/runtime.yaml` 生成执行计划：

| 分析模块 | Windows RTX 3080 (10/12GB) | Mac Mini M2 (统一内存) | 纯 CPU 模式 |
| :--- | :--- | :--- | :--- |
| `dsp_metrics` / `key_tonality` | CPU | CPU | CPU |
| `rhythm_beat` (`Beat This!`) | CUDA（~0.5–1GB） | MPS / CPU | CPU |
| `structure_allin1` | CUDA（~2–3GB） | MPS / CPU | CPU |
| `tagger_discogs_onnx` | `CUDAExecutionProvider`（失败自动回退 CPU） | `CPUExecutionProvider` | CPU |
| `tagger_muq_mulan`（FP32） | CUDA（~3–4GB，跑完即卸载） | MPS（若 NaN 自动回退 CPU FP32） | CPU |
| `separator_roformer`（仅 `deep_full`） | CUDA 分块推理（~4–6GB） | 默认关闭（可手动开 CPU/MPS） | 跳过 |
| `captioner_llm`（仅 `deep_full`） | `Qwen2-Audio-7B` 4-bit BnB（~4.2GB+KV，30s 切片） | `mlx-audio` 4-bit（16GB+ 推荐） | 跳过（走模板融合） |

**显存释放流程**：每个 GPU 阶段结束后强制执行 `analyzer.unload()` → `gc.collect()` → `torch.cuda.empty_cache()`（或 `torch.mps.empty_cache()`），保证 10GB 显存设备在处理 4–10 分钟音频时峰值显存始终受控。

## 6. 双镜像模型管理与数据目录隔离

- **数据目录解析顺序**：环境变量 `MSA_DATA_DIR` > `config/runtime.yaml` 的 `paths.data_dir` > 项目根目录 `./data`。所有权重、临时解码缓存、历史 JSON 报告全部写入该目录，绝不污染系统用户目录或 `C:` 盘默认缓存。
- **双镜像切换（`mirror_manager.py`）**：
  - 读取 `mirror.order`（例如 `["modelscope", "huggingface"]`）。
  - 优先尝试首选源下载并校验 SHA-256；若超时或 HTTP 失败，自动切换备选源并支持断点续传。
  - 若本地权重已存在且校验通过，完全离线跳过网络请求。

## 7. API 契约

| 方法与路径 | 说明 |
| :--- | :--- |
| `POST /api/v1/analyze` | 上传音频（multipart）+ 可选 `profile`（`fast_mvp` / `balanced` / `deep_full`）与 `force_refresh`，返回 `job_id` 与 `sha256` |
| `GET /api/v1/jobs/{job_id}` | 查询任务状态（`queued / running / completed / failed`）、当前执行阶段与进度百分比 |
| `WS /api/v1/ws/{job_id}` | 实时推送阶段进度、耗时与非致命告警 |
| `GET /api/v1/reports/{sha256}` | 获取完整 JSON 报告 |
| `PATCH /api/v1/reports/{sha256}/bpm-override` | 写入人工 `÷2 / ×2` BPM 修正系数并重新生成 `ace_music_prompt` |
| `GET /api/v1/history` | 分页获取本地历史分析记录 |
| `GET /api/v1/taxonomies/bilingual` / `PUT` | 读取或热更新 `bilingual_styles.yaml` 自定义词库 |
| `GET /api/v1/system/hardware` | 返回当前探测到的硬件画像与各模块可用状态 |

## 8. 统一 JSON 输出 Schema（v1.0，兼容 `ACE-Music-Studio`）

```json
{
  "schema_version": "1.0.0",
  "track": {
    "sha256": "string (64 hex)",
    "filename": "string",
    "duration_sec": 265.4,
    "sample_rate_hz": 48000,
    "channels": 2,
    "codec": "flac"
  },
  "rhythm_and_key": {
    "bpm": 92.0,
    "bpm_candidates": [
      { "value": 92.0, "confidence": 0.84, "label": "primary" },
      { "value": 184.0, "confidence": 0.12, "label": "double_time" },
      { "value": 46.0, "confidence": 0.04, "label": "half_time" }
    ],
    "tempo_stability": 0.96,
    "time_signature": "4/4",
    "key": "F# minor",
    "camelot": "11A",
    "key_confidence": 0.78,
    "user_override_bpm_multiplier": 1.0
  },
  "loudness_and_dynamics": {
    "integrated_lufs": -9.8,
    "loudness_range_lu": 6.4,
    "true_peak_dbtp": -0.3,
    "dynamic_complexity": 0.42,
    "stereo_width": 0.68,
    "harmonic_percussive_ratio": 2.35,
    "band_energy_ratio": {
      "sub_20_60hz": 0.11,
      "bass_60_250hz": 0.24,
      "low_mid_250_500hz": 0.18,
      "mid_500_2000hz": 0.26,
      "upper_mid_2000_4000hz": 0.11,
      "presence_4000_6000hz": 0.06,
      "brilliance_6000_20000hz": 0.04
    }
  },
  "structure": {
    "source_model": "all-in-one-infer",
    "segments": [
      {
        "label": "intro",
        "start_sec": 0.0,
        "end_sec": 18.2,
        "rms_db": -16.4,
        "top_style_hint": "Ambient Piano"
      }
    ]
  },
  "tags": {
    "is_instrumental_prob": 0.04,
    "discogs_top_k": [
      { "tag": "Pop---Ballad", "score": 0.62 }
    ],
    "muq_mulan_bilingual": {
      "genre": [{ "zh": "华语抒情流行", "en": "Mandopop ballad", "score": 0.87 }],
      "subgenre": [],
      "mood": [{ "zh": "温柔伤感", "en": "tender melancholic", "score": 0.81 }],
      "instrument": [{ "zh": "原声钢琴", "en": "acoustic piano", "score": 0.84 }],
      "vocal": [{ "zh": "温柔女声气声", "en": "soft breathy female vocal", "score": 0.88 }],
      "production": [{ "zh": "宽广混响", "en": "wide cinematic reverb", "score": 0.74 }],
      "era": [{ "zh": "2020s 现代流行", "en": "2020s modern pop", "score": 0.77 }]
    }
  },
  "stems": null,
  "llm_caption": null,
  "ace_music_prompt": {
    "style_tags_en": "string",
    "style_tags_zh": "string",
    "caption_en": "string",
    "caption_zh": "string",
    "negative_hints": ["string"],
    "confidence": 0.82,
    "generated_by": "fusion_template_v1"
  },
  "engine_errors": [],
  "runtime_meta": {
    "profile": "balanced",
    "device": "cuda:0",
    "elapsed_sec": 6.4,
    "model_versions": {}
  }
}
```

## 9. 许可合规边界

- **代码层**：MIT / ISC / Apache 2.0 友好依赖（FastAPI、`librosa`、`Beat This!`、`Qwen2-Audio`、`Qwen2.5-Omni-7B`）。
- **权重层非商用提示**：`MAEST / Discogs-EffNet`（CC BY-NC-SA 4.0）、`MuQ-MuLan`（CC BY-NC 4.0）、`all-in-one` 权重（CC BY-NC-SA 4.0）、`Music Flamingo`（NVIDIA OneWay Noncommercial）均为**非商用许可**。若未来闭源商业分发，须替换或向版权方单独授权。
