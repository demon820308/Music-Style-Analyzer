# 本地音乐风格识别软件详细实施方案

**版本**：v1.0  
**更新日期**：2026-12-28  
**适用环境**：Windows 11（i7-7700K + RTX 3080 10/12GB） / macOS（Mac Mini M2）

---

## 1. 跨平台依赖锁定与安装指南

### 1.1 环境红线（严格执行）
1. **Python 锁定 `3.11.x`**：避开 Python 3.13 音频依赖 wheel 缺失，兼容 PyTorch 2.x 与 `all-in-one-infer`。
2. **NumPy 锁定 `numpy>=1.26.4,<2.0`**：防止 Whisper / Demucs / PANNs 生态在 NumPy 2.x 下报 ABI 错误。
3. **系统依赖**：安装 `ffmpeg` 与 `ffprobe` 并加入 `PATH`。
4. **黑名单包**：严禁安装 `essentia-tensorflow`（Windows 无原生 wheel）和 `madmom`（现代 Python / arm64 编译失败）。

### 1.2 `pyproject.toml` 分组清单

| 分组 | 依赖范围 | 用途 |
| :--- | :--- | :--- |
| `core` | `numpy>=1.26.4,<2.0`, `scipy>=1.11,<1.15`, `librosa>=0.10.2,<0.11`, `soundfile>=0.12.1`, `soxr>=0.3.7`, `pyloudnorm>=0.1.1`, `fastapi>=0.115,<0.120`, `uvicorn[standard]>=0.30`, `pydantic>=2.7,<3.0`, `pyyaml>=6.0.1`, `httpx>=0.27`, `huggingface-hub>=0.24`, `modelscope>=1.18` | 基础 DSP、API、Schema、双镜像下载 |
| `onnx-win` | `onnxruntime-gpu>=1.18,<1.21` | Windows RTX 3080 ONNX CUDA 推理 |
| `onnx-mac` | `onnxruntime>=1.18,<1.21` | Mac Mini M2 CPU ONNX 推理 |
| `mir-deep` | `beat-this`, `all-in-one-infer` (`openmirlab/all-in-one-infer`) | 节拍/BPM 与曲式段落识别 |
| `semantic` | `muq` (`tencent-ailab/muq`), `transformers>=4.44,<4.52`, `torchaudio` | `MuQ-MuLan-large` 中英双语零样本打分 |
| `stems` | `python-audio-separator[gpu]>=0.20`（Win） / `[cpu]`（Mac） | 可选 `BS-RoFormer` 分轨 |
| `llm-win` | `bitsandbytes>=0.43`, `accelerate>=0.34`, `qwen-omni-utils`（可选，仅升级 `Qwen2.5-Omni-7B` 时需要；`Qwen2-Audio-7B-Instruct` 仅需 `transformers` 自带 `AutoProcessor`） | RTX 3080 4-bit Audio-LLM |
| `llm-mac` | `mlx>=0.19`, `mlx-audio` | Mac Mini M2（16GB+）4-bit MLX Audio-LLM |

### 1.3 安装命令

**Windows 11（RTX 3080）**：
```powershell
uv venv --python 3.11
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
uv pip install -e ".[core,onnx-win,mir-deep,semantic]"
# 可选深度模块
uv pip install -e ".[llm-win]"
```

**Mac Mini M2（macOS arm64）**：
```bash
uv venv --python 3.11
uv pip install torch torchaudio
uv pip install -e ".[core,onnx-mac,mir-deep,semantic]"
# 16GB 统一内存以上可选
uv pip install -e ".[llm-mac]"
```

---

## 2. 核心模块算法与防踩坑实现规范

### 2.1 `dsp_metrics.py`（确定性声学指标）
- 使用原始采样率与原始声道数组计算：
  - **响度（BS.1770-4）**：`pyloudnorm.Meter(sr).integrated_loudness(stereo)`。
  - **真峰值（4× 过采样 dBTP）**：`scipy.signal.resample_poly(stereo, 4, 1, axis=0)` 取最大绝对值转 dB。
  - **立体声宽度**：Mid/Side 能量比（`(E_side / (E_mid + E_side + eps))` 归一到 `[0, 1]`）。
  - **7 频段能量占比**：基于 STFT 功率谱按 `20-60 / 60-250 / 250-500 / 500-2000 / 2000-4000 / 4000-6000 / 6000-20000 Hz` 汇总归一化。
  - **HPSS 比值**：`librosa.effects.hpss` 对单声道副本计算和声与打击乐 RMS 能量比。

### 2.2 `tagger_discogs_onnx.py`（严格 `log10` 预处理）
- **关键坑位**（[MTG/essentia #1471](https://github.com/MTG/essentia/issues/1471)）：若误用自然对数 `np.log` 或手动预先分帧再调 `librosa.feature.melspectrogram`，输出概率分布将彻底错误。
- **Windows CUDA/cuDNN DLL 坑位**：在 `cu124` 版 PyTorch + `onnxruntime-gpu 1.18–1.20` 环境下，Windows 可能因找不到 cuDNN 9 DLL 导致 `CUDAExecutionProvider` 悄悄回退至 CPU。初始化 `InferenceSession` 前应先调用 `onnxruntime.preload_dlls()` 或显式将 `torch/lib` 加入 DLL 搜索路径（`os.add_dll_directory`），并校验实际启用的 provider。
- **标准实现流程**：
  1. 重采样至 `16000 Hz` 单声道。
  2. 直接计算 Mel 频谱并执行 `log10` 压缩：
     ```python
     l_mels = librosa.feature.melspectrogram(
         y=audio_16k, sr=16000, n_fft=512, hop_length=256, n_mels=96
     )
     l_mels = np.log10(10000.0 * l_mels + 1.0).T  # shape: [T, 96]
     ```
  3. 按 **非重叠 96 帧 patch（约 1.5s/块）** 切分，对每块做输入推理（丢弃不足 96 帧的静音尾部）。
  4. **人声/纯音乐分类头**：`discogs-effnet-bsdynamic-1.onnx` 仅输出 400 类流派与 1280 维 embedding，不直接输出 `is_instrumental_prob`。须额外加载配套的 `voice_instrumental-discogs-effnet-1.onnx` 分类头（接收 1280 维 embedding）计算每块人声/纯音乐概率。
  5. **全曲聚合**：保存每块 `logits/probs` 时间线（供段落局部风格使用），同时对全曲有效块做**能量加权均值池化**（避免前奏静音拉偏），输出 Top-K 标签与 `is_instrumental_prob`。
  6. **标签映射**：永远同时加载与 ONNX 文件配套的 `discogs_400_labels.json`，启动时校验模型输出维度与标签表长度一致，否则直接报错。

### 2.3 `tagger_muq_mulan.py`（中英双语零样本风格打分）
- 重采样至 `24000 Hz` 单声道，推理**强制使用 FP32**（官方仓库提示低精度可能触发 `NaN`）。
- 启动时预编码 `taxonomies/bilingual_styles.yaml` 内全部文本标签并缓存为 `.npy` 向量（修改词库时自动失效重算）。
- 全曲滑窗（10s 窗口、5s 步长）按 `muq_batch_size` 分批编码音频向量（推荐 CUDA `4–8`、CPU `1–2`），避免在 10GB 显存上一次性送入全部窗口引发 OOM；对超长曲目（如 >6 分钟）按 `muq_max_windows` 均匀抽样或优先保留高能量/副歌窗口控制耗时。
- 与各维度文本向量计算余弦相似度 → 在 `chorus` 等高能量窗口给予更高权重聚合，输出 7 个维度（`genre / subgenre / mood / instrument / vocal / production / era`）的 Top-K。

### 2.4 `rhythm_beat.py` 与 `structure_allin1.py`
- **`Beat This!`**：提取 `beats` 与 `downbeats` 时间戳，计算相邻拍间隔中位数得到主 BPM，同时生成 `0.5×` 与 `2×` 候选及置信度（根据流行常见 60–160 BPM 区间给出先验权重），并将 `tempo_stability` 定义为 `1 - CV(inter_beat_intervals)`。
- **`all-in-one-infer`**：输出曲式段落（`intro / verse / chorus / bridge / outro`），与 `tagger_discogs_onnx` / `dsp_metrics` 时间线对齐，回填每段的 `rms_db` 与 `top_style_hint`。

### 2.5 `fusion.py` 与 `ace_music_prompt.py`（零幻觉融合策略）
- **标签去重与冲突消解**：当 `is_instrumental_prob > 0.75` 时自动屏蔽人声描述词；当 `muq_mulan` 高置信命中 `国风/Mandopop/City Pop/Anison` 时，优先覆盖西方粗粒度 `Pop` 标签。
- **确定性模板生成（默认路径，无大模型幻觉）**：
  - `style_tags_en` / `style_tags_zh`：按 `[主风格, 副风格, 人声特征, 核心乐器(≤3), 情绪(≤2), 制作质感, "{bpm} BPM", "{key}"]` 顺序拼接。
  - `negative_hints`：查 `taxonomies/ace_music_mapping.yaml` 的互斥规则表生成（如温柔抒情曲自动建议排除 `heavy distortion`, `aggressive screaming`）。
- **Audio-LLM 增强路径（可选 `deep_full`）**：
  - 只截取最多 3 段关键切片（`verse` 15s + `chorus` 30s + `bridge/outro` 15s）。
  - System Prompt 强制注入 Layer 1–2 的确定性 JSON（BPM、调性、高分流派、人声概率），要求模型**仅补充可听见的编曲演变、唱腔质感与情绪张力，不得推翻已确定的 BPM/人声状态**。

---

## 3. 分阶段开发计划与交付物

| 阶段 | 工期估算 | 任务拆解 | 完成标志 |
| :--- | :--- | :--- | :--- |
| **Phase 1：骨架与配置** | 0.5 天 | 搭建 `pyproject.toml`、`config/runtime.yaml`、`hardware_probe.py`、`mirror_manager.py`、`schemas.py`、`PROGRESS.md` | Windows/Mac 均可跑通 `GET /api/v1/system/hardware` |
| **Phase 2：MVP 分析核心** | 1–1.5 天 | 实现 `audio_io.py`、`dsp_metrics.py`、`key_tonality.py`、`rhythm_beat.py`、`tagger_discogs_onnx.py`、`ace_music_prompt.py` | CLI/API 上传歌曲 3–8 秒返回完整 JSON v1.0 |
| **Phase 3：双语语义与曲式** | 1.5–2 天 | 撰写 `bilingual_styles.yaml`（≥150 组中英风格词）、接入 `MuQ-MuLan` 与 `all-in-one-infer`、完善 `fusion.py` 段落加权 | 中文流行/国风/纯音乐测试集命中率达标 |
| **Phase 4：极简对称 Web UI** | 1.5–2 天 | 搭建 React + Vite + WaveSurfer.js 前端：拖拽上传、段落波形轴、双栏指标/标签面板、BPM `÷2/×2` 修正、提示词一键复制 | 纯白/黑金红双主题完成，无冗余 AI 装饰 |
| **Phase 5：深度模块（可选）** | 2–3 天 | 接入 `BS-RoFormer` 分轨开关与 `Qwen2-Audio-7B` 4-bit 切片描述（Windows BnB / Mac MLX） | 10GB 显存连续跑 5 首长曲零 OOM |

---

## 4. `config/runtime.yaml` 参考配置

```yaml
paths:
  data_dir: "./data"                 # 可被环境变量 MSA_DATA_DIR 覆盖

mirror:
  order: ["modelscope", "huggingface"]
  timeout_sec: 30
  max_retries: 3

runtime:
  default_profile: "balanced"
  host: "127.0.0.1"
  port: 8765
  max_upload_mb: 200
  unload_after_stage: true           # 每阶段结束立即释放显存

windowing:
  discogs_patch_frames: 96           # ~1.5s @ 16kHz / hop 256
  muq_window_sec: 10.0
  muq_hop_sec: 5.0
  muq_batch_size: 4                  # CUDA 推荐 4-8，CPU 推荐 1-2
  muq_max_windows: 60                # 超长曲目（>6 分钟）抽样上限，控制显存与耗时
  llm_max_slices: 3
  llm_slice_max_sec: 30.0

models:
  discogs_effnet_onnx: "discogs-effnet-bsdynamic-1.onnx"
  voice_instrumental_onnx: "voice_instrumental-discogs-effnet-1.onnx"
  muq_mulan: "OpenMuQ/MuQ-MuLan-large"
  beat_this: "final0"
  qwen2_audio_cuda: "Qwen/Qwen2-Audio-7B-Instruct"
  qwen2_audio_mlx: "mlx-community/Qwen2-Audio-7B-Instruct-4bit"
```

---

## 5. 测试策略与风险应对

### 5.1 必写自动化测试
1. `tests/test_discogs_preprocess.py`：用固定 2 秒测试音频验证 `log10` 预处理输出维度、数值范围与无 `NaN/Inf`，并与预存的 Essentia/MTG 参考实现 `.npy` 特征/logits 做数值回归（误差须满足 `rtol=1e-3, atol=1e-3`，与 `PRD.md` §7 验收标准一致）。
2. `tests/test_dsp_metrics.py`：用已知响度（-14 LUFS）与 1kHz 单音立体声测试 LUFS、dBTP 与立体声宽度边界。
3. `tests/test_bpm_override.py`：验证人工 `÷2 / ×2` 修正后 `ace_music_prompt` 中的 BPM 文本同步更新。
4. `tests/test_error_isolation.py`：模拟某个 `Analyzer` 抛出 `RuntimeError`，验证响应 HTTP 200、对应字段为 `null`、`engine_errors` 准确记录。
5. `tests/test_schema_contract.py`：校验导出的 JSON 通过 Pydantic `schema_version: 1.0.0` 严格校验。

### 5.2 风险与兜底方案

| 风险 | 影响 | 兜底/解决策略 |
| :--- | :--- | :--- |
| Windows 下 `python-audio-separator` 覆盖 `onnxruntime-gpu` | 推理退回 CPU 变慢 | 独立安装验证 `onnxruntime.get_available_providers()` 含 `CUDAExecutionProvider` |
| Windows 下 `cu124` + `onnxruntime-gpu` 缺少 cuDNN 9 DLL | `CUDAExecutionProvider` 悄悄回退 CPU | 加载前调用 `onnxruntime.preload_dlls()` 或将 `torch/lib` 加入 DLL 搜索路径并记录实际 provider |
| `MuQ-MuLan` 半精度出现 `NaN` | 零样本分数全空 | 锁定 `torch.float32` 推理，并在输出层加 `isfinite` 检查 |
| 10GB 显存跑 `Qwen2-Audio` + 长音频 OOM | 任务中断 | 强制 30s 切片、严格在上一阶段 `unload()` 后再加载、`low_cpu_mem_usage=True` |
| `mtg_jamendo_moodtheme` 情绪偏 `dark` | 情绪误判 | 不把该模型作唯一情绪来源，改由 `MuQ-MuLan` 双语情绪词库主导 |
| 慢歌 BPM 被判成倍速 | 节拍与提示词错误 | 提供 `bpm_candidates`（0.5× / 1× / 2×）和前端一键 `÷2 / ×2` 修正 |
