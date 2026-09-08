# carbon-aware-serving (CASB)

碳感知 LLM 推理调度：在保证人类体验（TTFT < 500ms）不崩的前提下，
利用电网碳强度波动动态切换 KV Cache 精度（Full <-> Bridge），最大化绿色算力利用率。

## 目录（CASB-first）
- `casb/`           **核心**：策略 / bridging / 电网信号 / 能耗计量 / guardrail
- `physics/hmmp/`   HMMP 宇宙学 N 体模拟：作为 **质量守恒校验工具**，证明 bridge 近似不掉点
- `attic/`          不进主线的材料：长上下文、量子线、分布式、GEAR、旧文档
- `scripts/`        训练 / 回放 / 数据采集入口
- `tests/`          回归测试（含与 physics/ 的一致性校验）

## 灵魂
> 不是在无脑追求极致的绿，而是在保证人类体验不崩的前提下，最大化绿色算力的利用率。

## 快速验证
    pytest tests/ -q
