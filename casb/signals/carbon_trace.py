"""碳强度轨迹回放。

真实来源：Elexon（UK）、CAISO（加州）、RTE（法国）5 分钟粒度。
本模块提供 (time -> gCO2/kWh) 的查表接口，支持对抗性波动注入。
"""
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np


@dataclass
class CarbonTrace:
    """等间隔碳强度序列，单位 gCO2/kWh。"""
    timestamps: np.ndarray  # 秒
    intensities: np.ndarray  # gCO2/kWh

    def at(self, t: float) -> float:
        """最近邻查值。"""
        if len(self.timestamps) == 0:
            return 0.0
        idx = int(np.clip(round(t / self.step_seconds()), 0, len(self.intensities) - 1))
        return float(self.intensities[idx])

    def step_seconds(self) -> float:
        if len(self.timestamps) < 2:
            return 1.0
        return float(self.timestamps[1] - self.timestamps[0])

    @classmethod
    def from_dict(cls, data: Dict[str, List[float]]) -> "CarbonTrace":
        return cls(np.asarray(data["timestamps"], dtype=np.float64),
                   np.asarray(data["intensities"], dtype=np.float64))

    def spike(self, t_start: float, t_end: float, amp: float) -> "CarbonTrace":
        """对抗性波动注入：在 [t_start, t_end] 叠加 amp gCO2/kWh。"""
        out = self.intensities.copy()
        mask = (self.timestamps >= t_start) & (self.timestamps < t_end)
        out[mask] += amp
        return CarbonTrace(self.timestamps, np.clip(out, 0, None))
