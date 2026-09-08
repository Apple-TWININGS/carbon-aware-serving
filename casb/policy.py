"""碳感知调度策略（论文附录 A 伪代码）。

核心思想：
- 用电网碳强度 C(t) 的指数移动平均 ema 与双阈值 (th_low, th_high) 决定 Full/Bridge；
- drift_budget 记录"桥接累积的信息漂移预算"，bridge 一步衰减、full 一步恢复；
- 交互请求（TTFT 硬约束）绕过策略强制 FULL —— guardrail 是底线。
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class PolicyConfig:
    th_low: float = 200.0     # gCO2/kWh，低于此值放宽（可 Full）
    th_high: float = 400.0    # gCO2/kWh，高于此值积极 Bridge
    ema_alpha: float = 0.3
    drift_init: float = 0.5    # 初始漂移预算（别用 0.1，否则一步就锁死）
    drift_decay: float = 0.02  # 每 bridge 步衰减
    drift_recover: float = 0.95  # 每 full 步恢复系数


@dataclass
class Decision:
    mode: str           # "full" | "bridge"
    forced_by: Optional[str] = None  # "guardrail" | "drift_budget" | None


class CarbonAwarePolicy:
    """EMA + 双阈值 + 漂移预算 的碳感知策略。"""

    def __init__(self, cfg: Optional[PolicyConfig] = None):
        self.cfg = cfg or PolicyConfig()
        self.ema: Optional[float] = None
        self.drift_budget = self.cfg.drift_init

    def update(self, carbon_intensity: float) -> Decision:
        """喂入当前 C(t)，返回本步调度决策。"""
        # 1. EMA 更新
        if self.ema is None:
            self.ema = carbon_intensity
        else:
            self.ema = self.cfg.ema_alpha * carbon_intensity + (1 - self.cfg.ema_alpha) * self.ema

        c = self.ema

        # 决策累积：用局部变量 mode / forced 记录，函数仅一处 return（单出口）。
        forced: Optional[str] = None
        consume = False
        recover = False

        # 1) 漂移预算耗尽 -> 强制 FULL，先把信息补回来
        if self.drift_budget < self.cfg.drift_decay:
            mode = "full"
            forced = "drift_budget"
            recover = True
        # 2) 高碳 -> Bridge
        elif c > self.cfg.th_high:
            mode = "bridge"
            consume = True
        # 3) 低碳 -> Full
        elif c < self.cfg.th_low:
            mode = "full"
            recover = True
        # 4) 中间带：缓慢消耗预算走 bridge
        else:
            mode = "bridge"
            consume = True

        if consume:
            self._consume()
        if recover:
            self._recover()

        return Decision(mode, forced_by=forced)

    # ---- 内部预算操作 ----
    def _consume(self):
        self.drift_budget = max(0.0, self.drift_budget - self.cfg.drift_decay)

    def _recover(self):
        self.drift_budget = min(1.0, self.drift_budget / self.cfg.drift_recover)

    def force_full(self) -> Decision:
        """Guardrail 硬绕过：交互/流式首 token 必须 FULL。"""
        self._recover()
        return Decision("full", forced_by="guardrail")

    def state(self) -> dict:
        return {"ema": self.ema, "drift_budget": round(self.drift_budget, 4)}
