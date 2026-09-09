# 多模态 CASB：帧级稀疏视频生成的碳感知调度（设计 + 真实算子）

> 这是 CASB 的多模态拓展：把碳感知调度从"LLM 精度切换"迁移到"视频生成的关键帧稀疏"。
> **不同点**：LLM 用 DSA/H2O 稀疏 attention（那在 Qwen2 上 PPL 崩，质量差）；**视频生成用"帧级稀疏"（QUBO 选关键帧 + 光流插值），质量可控、绕开 attention 崩**。

## 核心思想：帧级稀疏，不是 attention 级稀疏

一段视频生成，**不是每一帧都需要 diffusion 全算**：
- **运动大的帧**（光流运动幅度高）→ 必须真实生成（关键帧）
- **静止/缓动的帧** → 相邻帧差异小，可用**光流 warp 插值**（零生成成本）

**QUBO 选关键帧**（`QUBO.select_keyframes` / `IsingTopologyOptimizer`）：
- `motion_scores[i]` = 第 i 帧运动幅度（光流算的）
- 选 `budget` 个关键帧（运动最大的），其余帧光流补
- 能量 = -总运动覆盖 + 相邻帧冗余惩罚（鼓励分散，避免关键帧扎堆）

## 碳感知调度（CASB 风格）
- **低碳**（`C(t) < th_low`）→ 少生成（budget 小，只出运动关键帧）→ 省电
- **高碳**（`C(t) > th_high`）→ 多生成（budget 大，接近全帧）→ 保质量
- 中间带 → 按 drift budget 动态调 `budget`

## 真实可用算子（这 3 个是真实现，非占位）
| 算子 | 文件 | 状态 |
|---|---|---|
| `select_keyframes` / `IsingTopologyOptimizer` | `QUBO.py` | ✅ 真实（贪心/SA 求解）|
| `optical_flow_mask`（LK 光流） | `low_compute_video_gen.py` | ⚠️ cv2 缺失时随机兜底