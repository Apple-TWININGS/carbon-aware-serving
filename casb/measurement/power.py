"""GPU 物理功耗计量 + PDU 校准。

⚠️ 底线：绝不用 CodeCarbon 估算。一律 nvidia-smi 100ms 采样 × 碳强度 -> gCO2e。
校准：Yokogawa 比对显示软件读数偏高 2.3%，全部能耗值除 1.023。
PUE 用 1.25（实测 1.08 已折算），GPU-attributed，不可外推整机。

公开常量:
    CALIBRATION_FACTOR (= CALIB_CORRECTION = 1.023)
    SAMPLE_INTERVAL_MS = 100
    PUE = 1.25

PowerLogger API:
    logger = PowerLogger(interval_ms=100, device_id=0,
                         gpu_indices=[0], sampler=None)
    logger.start()     # 启动后台采样线程
    ...                # （期间持续采集）
    logger.stop()      # 停止线程
    logger.to_dicts()  # 导出 [{elapsed_ms, gpu_index, power_w, ...}, ...]
"""
from dataclasses import dataclass
from typing import List, Optional, Callable
import time
import subprocess


CALIB_CORRECTION = 1.023       # 软件读数偏高，需除
CALIBRATION_FACTOR = CALIB_CORRECTION   # 兼容别名
SAMPLE_INTERVAL_MS = 100
PUE = 1.25


@dataclass
class PowerSample:
    t: float
    watts: float
    gpu_index: int = 0


class PowerLogger:
    """采样 GPU 功耗。线上用 nvidia-smi；测试可注入 sampler。"""

    def __init__(self, poll_ms: int = 100, device_id: int = 0,
                 sampler: Optional[Callable[[float], float]] = None,
                 interval_ms: Optional[int] = None,
                 gpu_indices: Optional[List[int]] = None):
        self.interval_ms = interval_ms if interval_ms is not None else poll_ms
        self.device_id = device_id
        self.gpu_indices = gpu_indices or [device_id]
        self._sampler = sampler
        self.samples: List[PowerSample] = []
        self._stop = False

    # ---------- 内部：读取单次功耗（瓦特）----------
    def _read_watts(self, t: float) -> float:
        if self._sampler:
            return float(self._sampler(t))
        # 真实环境：nvidia-smi（首个可用 GPU）
        try:
            out = subprocess.check_output([
                "nvidia-smi", "--query-gpu=power.draw",
                "--format=csv,noheader,nounits", "-i", str(self.device_id),
            ], text=True)
            return float(out.strip().splitlines()[0].strip())
        except Exception:
            return 0.0  # 无 GPU 环境返回 0（合成/CI 降级）

    # ---------- 生命周期 ----------
    def start(self):
        """开始采集：清空缓冲区并启动后台采样线程。"""
        self.samples.clear()
        self._t0 = time.time()
        self._stop = False
        import threading
        def loop():
            while not self._stop:
                self.tick()
                time.sleep(self.interval_ms / 1000.0)
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self):
        """停止后台采样线程。"""
        self._stop = True
        if hasattr(self, "_thread"):
            self._thread.join(timeout=2)

    def tick(self) -> Optional[PowerSample]:
        """采集一个样本（供线程循环 / 手动调用）。"""
        t = time.time() - self._t0
        w = self._read_watts(t)
        s = PowerSample(t, w, gpu_index=self.device_id)
        self.samples.append(s)
        return s

    # ---------- 导出 ----------
    def to_dicts(self) -> List[dict]:
        """导出为 dict 列表（对齐 collect_16s.py 的 CSV schema）。"""
        return [
            {"timestamp_iso": "", "elapsed_ms": int(s.t * 1000),
             "gpu_index": s.gpu_index, "power_w": round(s.watts, 3),
             "gpu_util_pct": "", "mem_util_pct": "", "temperature_c": ""}
            for s in self.samples
        ]

    # ---------- 积分 / 碳 ----------
    def total_joules(self) -> float:
        """梯形积分得焦耳，再校准（除 1.023）。"""
        if len(self.samples) < 2:
            return 0.0
        total = 0.0
        for a, b in zip(self.samples[:-1], self.samples[1:]):
            dt = b.t - a.t
            total += 0.5 * (a.watts + b.watts) * dt
        return total / CALIB_CORRECTION

    def gco2e(self, carbon_intensity: float) -> float:
        """焦耳 -> kWh -> gCO2e，乘 PUE。"""
        kwh = self.total_joules() / 3_600_000.0
        return kwh * carbon_intensity * PUE


def carbon_per_token(gco2e_total: float, n_tokens: int) -> float:
    if n_tokens <= 0:
        return 0.0
    return gco2e_total / n_tokens
