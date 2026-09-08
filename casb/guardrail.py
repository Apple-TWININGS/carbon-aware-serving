"""服务质量 guardrail：人类体验是底线。

- 交互请求（首 token TTFT < 500ms）：强制 FULL，绕过碳策略
- 流式 / 批处理（容忍 > 200ms）：可进策略走 Bridge
- speculative draft 等低延迟路径：同样强制 FULL
"""
from dataclasses import dataclass
from typing import Optional
from .policy import CarbonAwarePolicy, Decision


TTFT_LIMIT_MS = 500.0
STREAMING_TOLERANCE_MS = 200.0


@dataclass
class Request:
    """一次推理请求。"""
    kind: str           # "interactive" | "streaming" | "batch" | "speculative"
    expected_ttft_ms: Optional[float] = None


class Guardrail:
    """在策略外再包一层：交互请求一律 FULL。"""

    def __init__(self, policy: CarbonAwarePolicy, ttft_limit_ms: float = TTFT_LIMIT_MS):
        self.policy = policy
        self.ttft_limit_ms = ttft_limit_ms

    def decide(self, req: Request, carbon_intensity: float) -> Decision:
        # 交互 / speculative：硬绕过
        if req.kind in ("interactive", "speculative"):
            return self.policy.force_full()
        if req.expected_ttft_ms is not None and req.expected_ttft_ms < self.ttft_limit_ms:
            return self.policy.force_full()
        return self.policy.update(carbon_intensity)
