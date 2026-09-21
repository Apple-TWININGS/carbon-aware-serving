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

# 采样状态三态：ok / no_gpu / read_failed
STATUS_OK = "ok"
STATUS_NO_GPU = "no_gpu"
STATUS_READ_FAILED = "read_failed"


class PowerReadError(RuntimeError):
    """采样读取失败且无法安全降级时抛出，拒绝给出虚假的零碳结论。"""


@dataclass
class PowerSample:
    t: float
    watts: float
    gpu_index: int = 0
    status: str = STATUS_OK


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
        # tick() 的 docstring 说它支持"手动调用", 但此前 _t0 只在 start() 里设置,
        # 手动 tick() 会直接 AttributeError。这里给一个起点时间, start() 会重置它。
        self._t0 = time.time()
        # 只对「nvidia-smi 这个可执行文件根本不存在」锁存降级。
        # ⚠️ 不要因为一次读取失败就锁存 —— 见 _read_watts 的说明。
        self._nvidia_smi_absent = False
        # 读取失败的原因（诊断用，不导出到 CSV）
        self.read_errors: List[str] = []

    # ---------- 内部：读取单次功耗（瓦特）----------
    def _read_watts(self, t: float) -> "tuple[float, str]":
        """返回 (watts, status)。三态语义见模块常量 STATUS_*。

        这里的分支形状是**刻意不对称**的，改动前请先读这段：

        · FileNotFoundError —— 可执行文件不在，这是「本机没有 nvidia-smi」的
          确定证据（CI / 沙盒）。**只有这一种情况可以锁存降级**，因为二进制不会
          在运行中途冒出来。

        · CalledProcessError —— 命令**存在**但返回非零（设备不可用、驱动异常、
          瞬时故障）。它也可能意味着"这台机器没有可用 GPU"，但**我们无法可靠区分**，
          所以取安全的一侧: 判为 read_failed 并让 total_joules() 拒绝给结论。

          早先的实现把它也算作 no_gpu 并**永久锁存**，后果很严重: 一次瞬时读取失败
          就会让该 logger 之后**每一次** total_joules() 都静默返回 0.0 ——
          也就是本项目最想根除的「完美零碳假结果」，只是换了个触发条件。

        · 其余异常（解析失败等）—— read_failed。

        无 GPU 的 CI 若因此转红，正确做法是**注入 sampler**（模块 docstring 里
        的既有路径），而不是把失败重新解释成 0 瓦。
        """
        if self._sampler:
            # 注入 sampler：视为正常读数，保持老测试路径兼容
            return float(self._sampler(t)), STATUS_OK
        # 二进制不存在（已确认过）：直接降级，不再反复探测
        if self._nvidia_smi_absent:
            return 0.0, STATUS_NO_GPU
        try:
            out = subprocess.check_output([
                "nvidia-smi", "--query-gpu=power.draw",
                "--format=csv,noheader,nounits", "-i", str(self.device_id),
            ], text=True, stderr=subprocess.STDOUT)
            return float(out.strip().splitlines()[0].strip()), STATUS_OK
        except FileNotFoundError:
            self._nvidia_smi_absent = True
            return 0.0, STATUS_NO_GPU
        except subprocess.CalledProcessError as e:
            # 命令在、但跑失败：不可判定为"无 GPU"，按真·读取失败上报
            self.read_errors.append(
                "nvidia-smi 非零返回 %s: %s" % (e.returncode, (e.output or "").strip()[:120]))
            return 0.0, STATUS_READ_FAILED
        except Exception as e:
            # 其它异常（解析失败/超时等）-> 真·读取失败，如实上报
            self.read_errors.append("%s: %s" % (type(e).__name__, str(e)[:120]))
            return 0.0, STATUS_READ_FAILED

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
        w, status = self._read_watts(t)
        s = PowerSample(t, w, gpu_index=self.device_id, status=status)
        self.samples.append(s)
        return s

    # ---------- 导出 ----------
    def to_dicts(self) -> List[dict]:
        """导出为 dict 列表（对齐 collect_16s.py 的 CSV schema）。"""
        return [
            {"timestamp_iso": "", "elapsed_ms": int(s.t * 1000),
             "gpu_index": s.gpu_index, "power_w": round(s.watts, 3),
             "gpu_util_pct": "", "mem_util_pct": "", "temperature_c": "",
             "status": s.status}
            for s in self.samples
        ]

    # ---------- 积分 / 碳 ----------
    def _has_read_failed(self) -> bool:
        return any(s.status == STATUS_READ_FAILED for s in self.samples)

    def total_joules(self) -> float:
        """梯形积分得焦耳，再校准（除 1.023）。

        read_failed 时拒绝给结论（抛 PowerReadError），不再静默返回 0；
        no_gpu（二进制确实不存在）仍返回 0，保持 CI 兼容。

        ⚠️ 这两个分支的差别就是本模块存在的意义: 「这台机器没装 nvidia-smi」
        与「这次没读到」是完全不同的事实, 后者绝不能伪装成前者 —— 前者的 0 焦耳
        会被下游算成 0 碳排, 在报告里看起来像完美结果。
        """
        if self._has_read_failed():
            why = ("; ".join(self.read_errors[:3])) or "原因未记录"
            raise PowerReadError(
                "功耗采样存在 read_failed 缺口(%d 次)，拒绝给出可能虚假的零碳结论。"
                "首个失败原因: %s。请重跑或补齐采样。" % (len(self.read_errors), why))
        if len(self.samples) < 2:
            return 0.0
        total = 0.0
        for a, b in zip(self.samples[:-1], self.samples[1:]):
            dt = b.t - a.t
            total += 0.5 * (a.watts + b.watts) * dt
        return total / CALIB_CORRECTION

    def gco2e(self, carbon_intensity: float) -> float:
        """焦耳 -> kWh -> gCO2e，乘 PUE。total_joules 失败时同样拒绝。"""
        kwh = self.total_joules() / 3_600_000.0
        return kwh * carbon_intensity * PUE


def carbon_per_token(gco2e_total: float, n_tokens: int) -> float:
    if n_tokens <= 0:
        return 0.0
    return gco2e_total / n_tokens