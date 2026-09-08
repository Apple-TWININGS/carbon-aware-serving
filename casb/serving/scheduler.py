"""CarbonAwareScheduler：把 policy + guardrail + bridging 串起来。

注：vLLM 0.4.3 的侵入式修改（~340 行 py + 120 行 cuda）以 patch.diff 形式挂回，
此处只暴露不依赖 vLLM 的纯逻辑 step()，便于无 GPU 环境单测。
"""
from typing import Optional
from ..policy import CarbonAwarePolicy, PolicyConfig, Decision
from ..guardrail import Guardrail, Request


class CarbonAwareScheduler:
    def __init__(self, cfg: Optional[PolicyConfig] = None,
                 ttft_limit_ms: float = 500.0):
        self.policy = CarbonAwarePolicy(cfg)
        self.guardrail = Guardrail(self.policy, ttft_limit_ms)

    def step(self, req: Request, carbon_intensity: float) -> Decision:
        """每步调度：先 guardrail，再碳策略。"""
        return self.guardrail.decide(req, carbon_intensity)

    def state(self) -> dict:
        return self.policy.state()
