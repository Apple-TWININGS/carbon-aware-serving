#!/usr/bin/env python3
"""E2：节点级功耗（主机 + 卡）—— 常开 vs 进程退出式门控。

为什么必须测这个
----------------
本仓库全部头条数字都是 **GPU-only**：`nvidia-smi` 读的是加速卡，主机不在账上。
而门控省下的那一项 `(P_idle − P_floor)·H` **只是卡自己的**待机。若主机在门控期仍在
跑队列（durable-queue 服务必须如此），主机的功耗一分不少，于是节点级节省只能是

    saving_node = (P_idle − P_floor) / (P_idle + P_host)

即 GPU 的节省按「GPU 占节点空闲的比例」缩放。`PAPER.md` §3.5 把这件事写成一张敏感度
表（P_host = 0 / 20 / 40 / 80 / 150 W → 几个百分点），但那**是算术，不是测量**。
本脚本把那张表换成测量；分析侧 `eval/node_power_report.py` 负责把它读出来。

能力阶梯（如实报告用了哪一级；绝不假装高一级可用）
--------------------------------------------------
  rung 1  HTTP 智能插座（Shelly / Tasmota 风格墙插）：**整机**（主机 + 卡 + PSU 损耗）。
          --plug-url。支持的响应形状见 `parse_plug_payload()` 的文档。
  rung 2  带外管理：`ipmitool dcmi power reading` 或 Redfish `/Chassis/.../Power`。
          有 BMC 的机器才有；同样在**整机**口径上（PSU 输入侧）。
  rung 3  纯软件降级：GPU（nvidia-smi）+ 主机包 RAPL（/sys/class/powercap/*/energy_uj）。
          ⚠️ 这是**不完整的节点估计**：RAPL 不含 PSU 损耗、DRAM、磁盘、网卡。
          产物里 `node_estimate_complete = false`，分析侧会把节点数字标成上界而不是实测。
  三级都不可用 → **非零退出**并列出需要提供什么。**不编造主机数字。**

A/B 设计
--------
  ≥30 个「常开」窗口 + ≥30 个「门控」窗口，顺序可交替或随机（--order/--seed）：

    常开 (on)   ：worker 子进程常驻并**持有 CUDA 上下文**（给 --model 则载权重），
                  主机与卡都在服务态待机。
    门控 (gated)：worker 子进程**退出**（不是 `.to('cpu')`+`empty_cache()`——那条路
                  实测回不到地板，见 `remote/measure_context_residual.py`）。
                  主机默认照常运行——**这正是要测的问题本身**；只有显式给出
                  `--allow-host-sleep` 才额外让主机睡（rtcwake，产物里如实记录是否用了）。

  全程按 --sampling-hz（默认 10 = 100 ms，与 `PAPER.md` §4.1 口径一致）采样**所有**可用的
  表；每个窗口掐掉 settle 段后取中位。产物报 per-phase 中位、GPU 占节点空闲的比例、
  节点级节省百分比，以及「主机自己有没有降下来」（host 功率中位 + host_idled_down，
  判据 <10 W 取自 `EXPERIMENTS.md` E2）。

  主机睡眠有个测不了的地方，如实记录而不假装：**采样器随主机一起睡**，睡眠区间内的
  样本不存在。脚本用 wall-clock 缺口把这段标出来（`sleep.actual_s` / 窗口 `max_gap_s`），
  并明确写出「睡眠期功率需要插座自带历史或宿主机外的第二个采样器」。

  Ctrl-C 中断**不会**丢掉已测的窗口：手头的窗口照常写进产物，但标
  `interrupted=true`，并以退出码 130 结束——分析侧据此拒绝把它当完整 A/B。

产物（自描述，见 `EXPERIMENTS.md` 通用协议 §4）
-----------------------------------------------
  model / machine / started_utc / finished_utc / load_type / gpu_indices / sampling_hz /
  meters_used（每个表的 id、rung、level、source、**blind_spots**）/ rung_used /
  node_estimate_complete / host_sleep_used / 窗口参数 / rows（每窗口）/ phases（每相位）/
  derived（节省、主机是否降下来）。缺字段的产物会被分析脚本拒绝。

用法
----
    python remote/measure_node_power.py --dry-run        # 探测本机有哪些 rung，打印计划
    python remote/measure_node_power.py --selftest       # 用内嵌样例校验插座/BMC 解析
    python remote/measure_node_power.py \\
        --plug-url http://192.168.1.50/status \\
        --windows-per-arm 30 --window-seconds 60 \\
        --out /root/autodl-tmp/lever_audit/node_power.json

    # 本地：python scripts/remote_run.py remote/measure_node_power.py \\
    #           /root/autodl-tmp/lever_audit -- --plug-url ... --windows-per-arm 30
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import random
import re
import shutil
import socket
import ssl
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. 默认值与判据
# ---------------------------------------------------------------------------

DEFAULT_SAMPLING_HZ = 10.0          # 100 ms，与 PAPER.md §4.1 的 nvidia-smi 口径一致
DEFAULT_WINDOW_S = 60.0             # 每个窗口的测量段长度
DEFAULT_SETTLE_S = 15.0             # 换相位后的稳定段（进程起停、CPU 升频落频）
DEFAULT_WINDOWS_PER_ARM = 30        # EXPERIMENTS.md E2：每臂 ≥30 个窗口
MIN_WINDOWS_PER_ARM = 30
HOST_IDLE_CRITERION_W = 10.0        # EXPERIMENTS.md E2 判据：「主机在门控期确实降到 <10 W」
HOST_IDLE_DELTA_W = 5.0             # 「主机动了」的最小可分辨幅度（避免把噪声当结论）
EXIT_NO_RUNG = 2                    # 没有可用计量 rung
EXIT_BAD_CONFIG = 2

GPU_QUERY = ["nvidia-smi", "--query-gpu=index,power.draw",
             "--format=csv,noheader,nounits"]
RAPL_ROOT = Path("/sys/class/powercap")
MAX_JSON_DEPTH = 8

# 插座 JSON 里可能出现的功率键，按优先级排列（浅层优先，其次按此顺序）。
# 依据见 parse_plug_payload() 的文档。
PLUG_POWER_KEYS = (
    "power", "apower", "Power", "POWER",            # Shelly / Tasmota / 通用
    "power_w", "power_W", "Power_W",
    "active_power", "activePower", "ActivePower", "activepower",
    "load_power", "LoadPower",
    "instantaneous_power", "instantaneousPower",
    "current_power", "currentPower",
    "watts", "Watts", "W",
    "value", "Value",                               # 最后手段（ESPHome 等裸键）
)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def pct(sorted_vals: list[float], q: float) -> float:
    """最近秩分位（输入必须已排序）。"""
    if not sorted_vals:
        return float("nan")
    i = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[i]


def stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    return {"n": len(s), "median_W": statistics.median(s),
            "mean_W": statistics.fmean(s), "min_W": s[0], "max_W": s[-1],
            "p10_W": pct(s, 0.10), "p90_W": pct(s, 0.90)}


# ---------------------------------------------------------------------------
# 1. 插座 / BMC 响应解析（纯函数，--selftest 用内嵌样例校验）
# ---------------------------------------------------------------------------

_BARE_RE = re.compile(r"^(-?\d+(?:[.,]\d+)?)\s*(kw|w|mw|watt|watts)?$", re.I)
_LABELLED_RE = re.compile(
    r"(?:power|apower|watt[s]?|leistung)\s*[=:]\s*(-?\d+(?:[.,]\d+)?)\s*(kw|w|mw)?", re.I)
_VALUE_RE = re.compile(r"value\s*=\s*(-?\d+(?:[.,]\d+)?)\s*(kw|w|mw)?", re.I)


def _unit_factor(unit: str | None) -> float:
    if not unit:
        return 1.0
    u = unit.lower()
    if u.startswith("kw"):
        return 1000.0
    if u.startswith("mw"):          # 约定按毫瓦处理（大写 MW 的兆瓦在插座上是荒谬值）
        return 0.001
    return 1.0


def _num(v) -> float | None:
    """把 JSON 叶子转成 float（有些插座把数字发成字符串）。"""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = _BARE_RE.match(v.strip())
        if m:
            return float(m.group(1).replace(",", ".")) * _unit_factor(m.group(2))
    return None


def _iter_pairs(node):
    if isinstance(node, dict):
        for k, v in node.items():
            yield str(k), v
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield str(i), v


def _find_power_key(obj) -> float | None:
    """广度优先找功率：浅层优先，同层按 PLUG_POWER_KEYS 的优先级。"""
    frontier = [obj]
    for _ in range(MAX_JSON_DEPTH):
        if not frontier:
            return None
        pairs: list[tuple[str, object]] = []
        for node in frontier:
            pairs.extend(_iter_pairs(node))
        for key in PLUG_POWER_KEYS:
            for k, v in pairs:
                if k == key:
                    num = _num(v)
                    if num is not None:
                        return num
        frontier = [v for _, v in pairs if isinstance(v, (dict, list))]
    return None


def _get_path(obj, path: str):
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict):
            if part not in cur:
                return None
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return cur


def _parse_plain_power(body: str) -> float | None:
    m = _BARE_RE.match(body.strip())
    if m:
        return float(m.group(1).replace(",", ".")) * _unit_factor(m.group(2))
    for rx in (_LABELLED_RE, _VALUE_RE):
        m = rx.search(body)
        if m:
            return float(m.group(1).replace(",", ".")) * _unit_factor(m.group(2))
    return None


def parse_plug_payload(body: str, key_path: str | None = None,
                       multiplier: float = 1.0):
    """从插座 HTTP 响应体里取出功率（W）。认不出返回 None。

    支持的形状（按匹配顺序）
    ------------------------
    0. `--plug-key` 显式路径：点号分隔，数组用下标，例如
       `meters.0.power`（Shelly Gen1）、`switch:0.apower`（Shelly Gen2）、
       `StatusSNS.ENERGY.Power`（Tasmota）。路径不存在或不是数字 → None（视为配置错误）。
    1. JSON + 已知键（广度优先、浅层优先，同层按 PLUG_POWER_KEYS 顺序）：
         · Shelly Gen1  `/status`        → {"meters":[{"power":12.3,...}], ...}
         · Shelly Gen1  `/emeter/0`      → {"power":12.3,"total":...}
         · Shelly Gen2+ `/rpc/Shelly.GetStatus`
                                         → {"switch:0":{"apower":12.3,...}, ...}
         · Shelly Gen2+ `/rpc/Switch.GetStatus?id=0` → {"apower":12.3,...}
         · Tasmota      `/cm?cmnd=Status%208` 或 `Status%2010`
                                         → {"StatusSNS":{"ENERGY":{"Power":12.3,...}}}
         · ESPHome / 自建              → {"value":12.3} / {"power_w":12.3}
    2. 纯文本（非 JSON 的响应体）：
         · 裸数字            "12.3"
         · 带单位            "12.3 W" / "0.0123 kW" / "12300 mW"
         · 带标签            "Power: 12.3 W" / "power=12.3"
         · Influx 行协议     "power value=12.3"
    单位换算：kW → ×1000，mW → ÷0.001（毫瓦），无单位按 W。`--plug-multiplier` 在其后
    再乘一次，供「设备以 kW 上报但不带单位」「分流器需要标定」这类情况使用。
    """
    text = body.strip()
    obj = None
    try:
        obj = json.loads(text)
    except Exception:
        obj = None

    if key_path:
        if obj is None:
            return None
        return _num(_get_path(obj, key_path))

    if isinstance(obj, (dict, list)):
        v = _find_power_key(obj)
        if v is not None:
            return v * multiplier
    v = _parse_plain_power(text)
    if v is not None:
        return v * multiplier
    return None


_DCMI_INST_RE = re.compile(
    r"Instantaneous\s+power\s+reading\s*:\s*(-?\d+(?:\.\d+)?)\s*(Watts|W)?", re.I)
_DCMI_AVG_RE = re.compile(
    r"Average\s+power\s+reading\s+over\s+sample\s+period\s*:\s*(-?\d+(?:\.\d+)?)\s*(Watts|W)?",
    re.I)


def parse_ipmitool_dcmi(text: str):
    """解析 `ipmitool dcmi power reading` 的输出（W）。

    典型输出：
        Instantaneous power reading:                   230 Watts
        Minimum during sampling period:                225 Watts
        Maximum during sampling period:                235 Watts
        Average power reading over sample period:      230 Watts
    优先取瞬时值；没有瞬时值则退回平均值（产物里记为 `ipmi_used_average`）。
    """
    m = _DCMI_INST_RE.search(text)
    if m:
        return float(m.group(1)), "instantaneous"
    m = _DCMI_AVG_RE.search(text)
    if m:
        return float(m.group(1)), "average"
    return None, None


def parse_redfish_power(doc: dict):
    """解析 Redfish /Chassis/.../Power 的 JSON（W）。返回 (W, 来源键) 或 (None, None)。

    顺序：
      1. PowerControl[*].PowerConsumedWatts  —— 标准机箱功耗，求和（通常一项）
      2. PowerSupplies[*].PowerInputWatts    —— 各电源输入功率，求和（冗余电源会双计，
                                                但那是**真实**的两路输入，故不禁用）
      3. PowerMetrics.AverageConsumedWatts   —— 兜底：BMC 采样区间的**平均**，不是瞬时值
    """
    if not isinstance(doc, dict):
        return None, None
    pc = doc.get("PowerControl")
    if isinstance(pc, list):
        vals = [float(e["PowerConsumedWatts"]) for e in pc
                if isinstance(e, dict) and isinstance(e.get("PowerConsumedWatts"), (int, float))]
        if vals:
            return sum(vals), "PowerControl.PowerConsumedWatts"
    ps = doc.get("PowerSupplies")
    if isinstance(ps, list):
        vals = [float(e["PowerInputWatts"]) for e in ps
                if isinstance(e, dict) and isinstance(e.get("PowerInputWatts"), (int, float))]
        if vals:
            return sum(vals), "PowerSupplies.PowerInputWatts"
    pm = doc.get("PowerMetrics")
    if isinstance(pm, dict) and isinstance(pm.get("AverageConsumedWatts"), (int, float)):
        return float(pm["AverageConsumedWatts"]), "PowerMetrics.AverageConsumedWatts"
    return None, None


# ---------------------------------------------------------------------------
# 2. 计量表
# ---------------------------------------------------------------------------

class Meter:
    """一路功率表。子类实现 avail()/read()。

    level: "node"         整机（主机 + 卡，墙插或 BMC，含 PSU 损耗）
           "gpu"          只有卡（nvidia-smi）
           "host_package" 只有主机 CPU 包（RAPL）
    """

    kind = "?"
    rung = 0
    level = "?"

    def __init__(self, mid: str, source: str, blind_spots: list[str]):
        self.id = mid
        self.source = source
        self.blind_spots = blind_spots

    def info(self) -> dict:
        return {"id": self.id, "kind": self.kind, "rung": self.rung,
                "level": self.level, "source": self.source,
                "blind_spots": list(self.blind_spots)}

    def avail(self) -> tuple[bool, str]:
        raise NotImplementedError

    def read(self):
        """返回 W；无值返回 None；失败抛异常（由 Poller 计数并记录）。"""
        raise NotImplementedError

    def close(self) -> None:
        pass


class HttpPlugMeter(Meter):
    kind = "http_plug"
    rung = 1
    level = "node"

    def __init__(self, url: str, key: str | None = None, multiplier: float = 1.0,
                 timeout: float = 3.0):
        super().__init__(
            "plug", f"HTTP GET {url}（智能插座，墙插口径）",
            ["插座量的是**整机**，但包不包括显示器/交换机取决于插在哪个口上——"
             "必须在真机上核对插座的负载清单",
             "含 PSU 损耗（AC 侧），与 nvidia-smi 的 DC 侧卡功率不可直接相加相减",
             "插座自身采样与上报有延迟/平滑（部分固件是 ~1 Hz 平均），"
             "10 Hz 轮询不等于 10 Hz 真实采样——产物里记 achieved_hz",
             "插座固件若带「总是 ON」的旁路口或计量错相，会系统性偏置"])
        self.url = url
        self.key = key
        self.multiplier = multiplier
        self.timeout = timeout
        self.last_body = ""
        self.last_error = ""

    def _get(self) -> str:
        req = urllib.request.Request(self.url, headers={"Accept": "*/*"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return r.read().decode("utf-8", "replace")

    def avail(self):
        if not self.url:
            return False, "未给 --plug-url"
        try:
            body = self._get()
        except Exception as e:
            return False, f"GET 失败：{type(e).__name__}: {e}"
        self.last_body = body
        v = parse_plug_payload(body, self.key, self.multiplier)
        if v is None:
            return False, (f"响应认不出功率（{len(body)} B）。"
                           f"用 --plug-key 指定路径；响应片段：{body[:120]!r}")
        return True, f"读到 {v:.2f} W"

    def read(self):
        body = self._get()
        self.last_error = ""
        v = parse_plug_payload(body, self.key, self.multiplier)
        if v is None:
            self.last_error = f"解析失败：{body[:120]!r}"
            raise ValueError(self.last_error)
        return v


class IpmiMeter(Meter):
    kind = "ipmi_dcmi"
    rung = 2
    level = "node"

    def __init__(self, exe: str = "ipmitool", extra: str = "", timeout: float = 5.0):
        super().__init__(
            "ipmi", f"{exe} dcmi power reading {extra}".strip(),
            ["需要带外管理（BMC）可用；容器/虚拟机里通常没有",
             "量的是**整机**（PSU 输入侧），但不同厂商的 dcmi 实现口径不一，"
             "部分只在有采样时才更新（读到的可能是上一次采样的值）",
             "冗余电源可能只在某一路或合计上报，需在真机上核对",
             "dcmi 读到的瞬时值本身是 BMC 的滑动平均，不是 100 ms 分辨率"])
        self.exe = exe
        self.extra = extra
        self.timeout = timeout
        self.used_average = False

    def _run(self) -> str:
        cmd = [self.exe, "dcmi", "power", "reading"]
        if self.extra:
            cmd += self.extra.split()
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout).strip()[:200] or
                               f"exit {r.returncode}")
        return r.stdout

    def avail(self):
        if not shutil.which(self.exe):
            return False, f"找不到 {self.exe}（Debian/Ubuntu: apt install ipmitool）"
        try:
            out = self._run()
        except Exception as e:
            return False, f"{self.exe} dcmi power reading 失败：{e}"
        v, how = parse_ipmitool_dcmi(out)
        if v is None:
            return False, f"输出认不出功率。片段：{out.strip()[:160]!r}"
        self.used_average = (how == "average")
        return True, f"读到 {v:.2f} W（{how}）"

    def read(self):
        v, how = parse_ipmitool_dcmi(self._run())
        if v is None:
            raise ValueError("dcmi 输出认不出功率")
        self.used_average = (how == "average")
        return v


class RedfishMeter(Meter):
    kind = "redfish_chassis"
    rung = 2
    level = "node"

    def __init__(self, url: str, user: str = "", password: str = "",
                 verify: bool = False, timeout: float = 5.0):
        super().__init__(
            "redfish", f"Redfish GET {url}（BMC 机箱功耗）",
            ["只在有 BMC 的机器上存在",
             "PowerControl 是**整机**（含 PSU 损耗）；用 PowerSupplies 求和时"
             "冗余电源会双计（是真实输入，但不等于 IT 负载）",
             "PowerMetrics 兜底读的是 BMC 采样区间的**平均**，不是瞬时值",
             "BMC 采样间隔通常 1–5 s，10 Hz 轮询只是「读到同一个值的次数多」",
             "自签证书默认不校验（--redfish-verify 打开校验）"])
        self.url = url
        self.user = user
        self.password = password
        self.verify = verify
        self.timeout = timeout
        self._power_url: str | None = None
        self.source_key = ""

    def _ctx(self):
        ctx = ssl.create_default_context()
        if not self.verify:
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        return ctx

    def _get(self, url: str) -> dict:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        if self.user:
            tok = base64.b64encode(f"{self.user}:{self.password}".encode()).decode()
            req.add_header("Authorization", f"Basic {tok}")
        with urllib.request.urlopen(req, timeout=self.timeout, context=self._ctx()) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    def _resolve(self) -> tuple[str, dict]:
        """找到真正能给出功耗的那个 URL：给定 URL → 其 /Power → 集合成员 /Power。"""
        tried: list[str] = []
        candidates = [self.url.rstrip("/")]
        if not candidates[0].lower().endswith("/power"):
            candidates.append(candidates[0] + "/Power")
        for u in candidates:
            try:
                doc = self._get(u)
            except urllib.error.HTTPError as e:
                tried.append(f"{u}: HTTP {e.code}"
                             + ("（认证失败：检查 --redfish-user/--redfish-password）"
                                if e.code in (401, 403) else ""))
                continue
            except Exception as e:
                tried.append(f"{u}: {type(e).__name__}")
                continue
            w, key = parse_redfish_power(doc)
            if w is not None:
                self.source_key = key
                return u, doc
            members = doc.get("Members") if isinstance(doc, dict) else None
            if isinstance(members, list):
                for m in members[:8]:
                    mid = m.get("@odata.id") if isinstance(m, dict) else None
                    if not mid:
                        continue
                    u2 = f"{mid.rstrip('/')}/Power"
                    try:
                        doc2 = self._get(u2)
                    except Exception as e:
                        tried.append(f"{u2}: {type(e).__name__}")
                        continue
                    w, key = parse_redfish_power(doc2)
                    if w is not None:
                        self.source_key = key
                        return u2, doc2
            tried.append(f"{u}: 无 PowerControl/PowerSupplies")
        raise RuntimeError("Redfish 找不到机箱功耗；试过 " + "; ".join(tried[:6]))

    def avail(self):
        if not self.url:
            return False, "未给 --redfish-url"
        try:
            u, doc = self._resolve()
        except Exception as e:
            return False, str(e)
        self._power_url = u
        w, key = parse_redfish_power(doc)
        return True, f"{u} → {w:.2f} W（{key}）"

    def read(self):
        if self._power_url is None:
            self._power_url, doc = self._resolve()
            w, _ = parse_redfish_power(doc)
        else:
            w, _ = parse_redfish_power(self._get(self._power_url))
        if w is None:
            raise ValueError("Redfish 响应里没有功耗字段")
        return w


class GpuMeter(Meter):
    kind = "nvidia_smi"
    rung = 3
    level = "gpu"

    def __init__(self, indices: list[int] | None = None, timeout: float = 5.0):
        super().__init__(
            "gpu", "nvidia-smi --query-gpu=power.draw（卡自己的 DC 侧读数）",
            ["只有卡，没有主机——这正是本实验要补的那部分",
             "每张卡的板级功率，不含 PSU 损耗、不含 PCIe 供电线损耗",
             "驱动上报的是滑动平均/瞬时估计，粒度约 10–20 ms（nvidia-smi 100 ms 够用）"])
        self.indices = indices
        self.timeout = timeout
        self.n_gpus = 0

    def avail(self):
        if not shutil.which("nvidia-smi"):
            return False, "找不到 nvidia-smi"
        try:
            r = subprocess.run(GPU_QUERY, capture_output=True, text=True,
                               timeout=self.timeout)
        except Exception as e:
            return False, f"nvidia-smi 执行失败：{e}"
        if r.returncode != 0:
            return False, (r.stderr or r.stdout).strip()[:160] or f"exit {r.returncode}"
        rows = [ln for ln in r.stdout.strip().splitlines() if ln.strip()]
        if not rows:
            return False, "nvidia-smi 无输出（无 GPU？）"
        self.n_gpus = len(rows)
        return True, f"{len(rows)} 张卡可见"

    def read(self):
        r = subprocess.run(GPU_QUERY, capture_output=True, text=True,
                           timeout=self.timeout)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout).strip()[:160])
        tot, n = 0.0, 0
        for line in r.stdout.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 2:
                continue
            try:
                idx = int(parts[0])
            except ValueError:
                continue
            if self.indices is not None and idx not in self.indices:
                continue
            try:
                tot += float(parts[1])
                n += 1
            except ValueError:
                continue        # "[N/A]"：该卡不支持功率读数
        if n == 0:
            raise ValueError("nvidia-smi 没有可用的 power.draw")
        return tot


class RaplMeter(Meter):
    kind = "rapl_powercap"
    rung = 3
    level = "host_package"

    def __init__(self):
        super().__init__(
            "rapl_host", f"{RAPL_ROOT}/*/energy_uj（CPU 包累积能量差分）",
            ["**只覆盖 CPU 包**：不含 PSU 损耗、DRAM（除非单独有 dram 域）、磁盘、网卡、风扇",
             "读 energy_uj 通常需要 root；容器里常常读不到",
             "psys 域（若使用）是平台级，口径比 package 宽，但仍不含 PSU 损耗与磁盘",
             "能量计数器会回绕（用 max_energy_range_uj 处理）与在虚拟机里失真"])
        self.domains: list[dict] = []
        self.psys_fallback = False
        self._prev: dict[str, int] = {}
        self._prev_t: float | None = None

    @staticmethod
    def _read_int(p: Path):
        try:
            return int(p.read_text().strip())
        except Exception:
            return None

    def _discover(self) -> list[dict]:
        found: list[dict] = []
        if not RAPL_ROOT.is_dir():
            return found
        # ⚠️ 必须按 realpath 去重。`/sys/class/powercap` 是 sysfs 的 class 目录，
        # **同一个域会通过多条路径出现**：实测某 A800 节点上，
        #
        #     /sys/class/powercap/intel-rapl/intel-rapl:0    ┐
        #     /sys/class/powercap/intel-rapl:0               ├─ 三者 resolve 到同一 realpath
        #     /sys/class/powercap/intel-rapl:0:0/device      ┘
        #
        # 而 `glob("*") + glob("*/*")` 会把三条路径**各收一遍** ⇒ 每个 package 域被数
        # **3 次** ⇒ host 读数虚高 3×（833.83 W，而逐域实测仅 277.9 W，
        # 且超过两颗 CPU 的 470 W 物理上限）。因为 node 级节省 = GPU 节省 /(GPU+host)，
        # **虚高的 host 会把节省按比例压小，连结论方向都受影响。**
        # 本仓库的纪律是"决定性数字必须有产物"，而这条 bug 的教训是
        # **产物还必须通过物理可行性检查**（见 avail() 里的 max_uw 上界）。
        seen_real: set[str] = set()
        cands = list(RAPL_ROOT.glob("*")) + list(RAPL_ROOT.glob("*/*"))
        for p in sorted(cands):
            if not (p / "energy_uj").exists():
                continue
            try:
                rp = str(p.resolve())
            except Exception:
                rp = str(p)
            if rp in seen_real:
                continue
            seen_real.add(rp)
            name = ""
            try:
                name = (p / "name").read_text().strip()
            except Exception:
                name = p.name
            found.append({"path": str(p), "name": name,
                          "max_range": self._read_int(p / "max_energy_range_uj"),
                          "max_uw": self._read_int(p / "constraint_0_max_power_uw")})
        return found

    def avail(self):
        found = self._discover()
        if not found:
            return False, (f"{RAPL_ROOT} 下没有 energy_uj（非 Linux、内核未开 "
                           f"CONFIG_POWERCAP、或容器没映射 /sys）")
        pkgs = [d for d in found if d["name"].lower().startswith(("package", "socket"))]
        psys = [d for d in found if d["name"].lower().startswith("psys")]
        if pkgs:
            self.domains, self.psys_fallback = pkgs, False
        elif psys:
            self.domains, self.psys_fallback = psys, True
        else:
            names = ", ".join(d["name"] or d["path"] for d in found)
            return False, (f"只找到子域（{names}），没有 package/socket/psys 域。"
                           f"子域求和会漏掉 uncore 等部分，故不使用")
        for d in self.domains:
            v = self._read_int(Path(d["path"]) / "energy_uj")
            if v is None:
                return False, (f"{d['path']}/energy_uj 不可读（通常需要 root）")
            self._prev[d["path"]] = v
        # 物理上界：每个域的 constraint_0_max_power_uw 之和。**这是本实验的合理性检查** ——
        # 读数高于它说明域被发现重复了（或单位/差分写错），产物必须作废。
        try:
            self.ceiling_w = sum(int(d.get("max_uw") or 0)
                                 for d in self.domains) / 1e6
        except Exception:
            self.ceiling_w = float("nan")
        self._prev_t = time.time()
        tag = "psys（平台级，回退）" if self.psys_fallback else "package"
        ceil = (f"，物理上界 {self.ceiling_w:.1f} W"
                if self.ceiling_w == self.ceiling_w and self.ceiling_w > 0 else "")
        return True, f"{len(self.domains)} 个 {tag} 域可读{ceil}：" + \
                     ", ".join(d["name"] or d["path"] for d in self.domains)

    def read(self):
        t = time.time()
        if self._prev_t is None:
            raise RuntimeError("RAPL 未初始化（先调用 avail()）")
        dt = t - self._prev_t
        if dt <= 0:
            return None
        total_j, any_ok = 0.0, False
        new_prev: dict[str, int] = {}
        for d in self.domains:
            cur = self._read_int(Path(d["path"]) / "energy_uj")
            prev = self._prev.get(d["path"])
            if cur is None or prev is None:
                continue
            new_prev[d["path"]] = cur
            delta = cur - prev
            if delta < 0:                       # 回绕
                mr = d.get("max_range")
                if not mr:
                    continue
                delta = cur + mr - prev
            total_j += delta / 1e6
            any_ok = True
        self._prev.update(new_prev)
        self._prev_t = t
        if not any_ok:
            return None
        return total_j / dt


# ---------------------------------------------------------------------------
# 3. 采样线程
# ---------------------------------------------------------------------------

class Poller:
    """一个表一个线程，按 interval 轮询，记录 (wall_t, W)。"""

    def __init__(self, meter: Meter, interval: float):
        self.meter = meter
        self.interval = interval
        self.samples: list[tuple[float, float]] = []
        self.errors = 0
        self.last_error = ""
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None

    def start(self):
        self._stop.clear()
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()

    def stop(self):
        self._stop.set()
        if self._thr is not None:
            self._thr.join(timeout=5.0)

    def _loop(self):
        while not self._stop.is_set():
            t = time.time()
            try:
                v = self.meter.read()
                if v is not None:
                    self.samples.append((t, float(v)))
            except Exception as e:
                self.errors += 1
                self.last_error = f"{type(e).__name__}: {e}"
            dt = self.interval - (time.time() - t)
            if dt > 0:
                time.sleep(dt)

    def in_window(self, t0: float, t1: float) -> list[float]:
        return [v for t, v in self.samples if t0 <= t <= t1]

    def in_bounds(self, bounds: list[tuple[float, float]]) -> list[float]:
        out: list[float] = []
        for t, v in self.samples:
            for a, b in bounds:
                if a <= t <= b:
                    out.append(v)
                    break
        return out


# ---------------------------------------------------------------------------
# 4. worker 子进程（常开臂持有 CUDA 上下文；门控臂让它退出）
# ---------------------------------------------------------------------------

def worker_main(mode: str, model: str) -> int:
    """worker：就绪后打点并常驻，直到被父进程终止。"""
    def say(tag: str, payload: dict | None = None) -> None:
        line = f"@@{tag}@@"
        if payload is not None:
            line += json.dumps(payload, ensure_ascii=False)
        sys.stderr.write(line + "\n")
        sys.stderr.flush()

    info = {"mode": mode, "model_loaded": False, "fallback_reason": None}
    if mode in ("model", "auto"):
        if mode == "model" or model:
            try:
                import torch
                from transformers import AutoModelForCausalLM
                m = AutoModelForCausalLM.from_pretrained(
                    model, dtype=torch.bfloat16, device_map="cuda:0",
                    trust_remote_code=True)
                m.eval()
                torch.cuda.synchronize()
                info.update(mode="model", model_loaded=True,
                            torch=torch.__version__)
            except Exception as e:
                info["fallback_reason"] = f"载模型失败：{type(e).__name__}: {e}"
        else:
            info["fallback_reason"] = "未给 --model，退回仅建 CUDA 上下文"
    if not info["model_loaded"] and mode in ("model", "auto", "cuda_context"):
        try:
            import torch
            torch.zeros(1, device="cuda:0")
            torch.cuda.synchronize()
            info.update(mode="cuda_context", torch=torch.__version__)
        except Exception as e:
            if info["fallback_reason"] is None:
                info["fallback_reason"] = f"建 CUDA 上下文失败：{type(e).__name__}: {e}"
            info["mode"] = "sleep_only"
    if mode == "sleep_only":
        info["mode"] = "sleep_only"
    say("READY", info)
    while True:
        time.sleep(1.0)


class Worker:
    """管理常驻 worker 子进程：起（等 READY）、停（等退出）。"""

    def __init__(self, mode: str, model: str, ready_timeout: float,
                 exit_timeout: float):
        self.mode = mode
        self.model = model
        self.ready_timeout = ready_timeout
        self.exit_timeout = exit_timeout
        self.proc: subprocess.Popen | None = None
        self.ready_info: dict | None = None
        self.lines: list[str] = []
        self._ready = threading.Event()
        self._reader: threading.Thread | None = None
        self.starts = 0

    def _read_stderr(self):
        assert self.proc is not None and self.proc.stderr is not None
        for line in self.proc.stderr:
            line = line.strip()
            if not line:
                continue
            self.lines.append(line[:400])
            if line.startswith("@@READY@@"):
                payload = line[len("@@READY@@"):].strip()
                try:
                    self.ready_info = json.loads(payload) if payload else {}
                except Exception:
                    self.ready_info = {"raw": payload}
                self._ready.set()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ensure_running(self) -> dict:
        if self.alive():
            return {"action": "already_running", "started_s": 0.0, "pid": self.proc.pid}
        self._ready.clear()
        self.ready_info = None
        t0 = time.time()
        self.proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--worker",
             "--worker-mode", self.mode, "--model", self.model],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.starts += 1
        self._reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._reader.start()
        ok = self._ready.wait(self.ready_timeout)
        dt = time.time() - t0
        if not ok:
            return {"action": "start_timeout", "started_s": dt,
                    "pid": self.proc.pid if self.proc else None,
                    "note": f"{self.ready_timeout:.0f}s 内未收到 READY"}
        return {"action": "started", "started_s": dt,
                "pid": self.proc.pid, "worker": self.ready_info or {}}

    def stop(self) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            return {"action": "already_stopped", "exit_s": 0.0}
        t0 = time.time()
        self.proc.terminate()
        forced = False
        try:
            self.proc.wait(timeout=self.exit_timeout)
        except subprocess.TimeoutExpired:
            forced = True
            self.proc.kill()
            self.proc.wait(timeout=10.0)
        dt = time.time() - t0
        if self._reader is not None:
            self._reader.join(timeout=2.0)
        return {"action": "stopped", "exit_s": dt, "forced_kill": forced}


# ---------------------------------------------------------------------------
# 5. 主机睡眠（显式 opt-in）
# ---------------------------------------------------------------------------

def host_sleep(args, seconds: float) -> dict:
    """让主机睡 seconds 秒后自己醒来。

    ⚠️ 一旦主机真的睡了，**本脚本自己的采样线程也一起停**：睡眠区间的功率在本机
    根本采不到（这也正是为什么 §3.5 的那个数需要插座/带外表）。因此这里：
      · 用 wall clock 缺口测量**实际睡了多久**；
      · 睡眠区间的功率记为 unmeasured，而不是拿醒来后的值填进去。
    真正要拿到睡眠期功率，需要插座自带历史，或在**另一台机器**上跑采样器。
    """
    out = {"requested_s": seconds, "actual_s": 0.0, "used": False,
           "effective": False, "cmd": None, "error": None}
    cmd: list[str] | None = None
    if args.host_sleep_cmd:
        cmd = ["sh", "-c", args.host_sleep_cmd]
        out["cmd"] = args.host_sleep_cmd
    elif shutil.which("rtcwake"):
        cmd = ["rtcwake", "-m", "mem", "-s", str(int(max(1.0, seconds)))]
        out["cmd"] = " ".join(cmd)
    else:
        out["error"] = ("既没有 rtcwake 也没有 --host-sleep-cmd。"
                        "不要用裸 systemctl suspend：没有 RTC 闹钟就没人把它叫醒，"
                        "实验会挂在那里")
        return out

    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=seconds + args.sleep_wake_timeout)
        out["actual_s"] = time.time() - t0
        out["used"] = True
        if r.returncode != 0:
            out["error"] = (r.stderr or r.stdout).strip()[:200] or f"exit {r.returncode}"
            out["effective"] = False
        else:
            out["effective"] = out["actual_s"] >= max(2.0, 0.5 * seconds)
    except subprocess.TimeoutExpired:
        out["actual_s"] = time.time() - t0
        out["used"] = True
        out["error"] = (f"睡眠命令 {out['actual_s']:.0f}s 未返回"
                        f"（可能没醒过来：检查 RTC 闹钟）")
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


# ---------------------------------------------------------------------------
# 6. rung 探测
# ---------------------------------------------------------------------------

def probe(args) -> tuple[dict, dict[str, Meter], list[str]]:
    """探测三级 rung。返回 (报告, 可用的表, 问题列表)。"""
    report: dict = {}
    meters: dict[str, Meter] = {}
    problems: list[str] = []

    # --- rung 1：HTTP 插座 ---
    if args.plug_url:
        m = HttpPlugMeter(args.plug_url, args.plug_key, args.plug_multiplier,
                          args.plug_timeout)
        ok, why = m.avail()
        report["rung1_http_plug"] = {"available": ok, "detail": why,
                                     "meters": [m.info()] if ok else []}
        if ok:
            meters["plug"] = m
    else:
        report["rung1_http_plug"] = {
            "available": False,
            "detail": "未给 --plug-url（Shelly/Tasmota 风格插座：--plug-url http://<ip>/status）",
            "meters": []}

    # --- rung 2：带外管理 ---
    rung2 = {"available": False, "detail": "", "meters": []}
    notes2: list[str] = []
    if args.redfish_url:
        m = RedfishMeter(args.redfish_url, args.redfish_user, args.redfish_password,
                         args.redfish_verify, args.redfish_timeout)
        ok, why = m.avail()
        notes2.append(f"Redfish：{why}")
        if ok:
            meters["redfish"] = m
            rung2["meters"].append(m.info())
    elif not args.no_ipmi:
        notes2.append("Redfish：未给 --redfish-url")
    if not args.no_ipmi:
        m = IpmiMeter(args.ipmitool, args.ipmitool_args, args.ipmi_timeout)
        ok, why = m.avail()
        notes2.append(f"ipmitool：{why}")
        if ok:
            meters["ipmi"] = m
            rung2["meters"].append(m.info())
    else:
        notes2.append("ipmitool：--no-ipmi")
    rung2["available"] = bool(rung2["meters"])
    rung2["detail"] = "；".join(notes2)
    report["rung2_bmc"] = rung2

    # --- rung 3：纯软件 ---
    rung3 = {"available": False, "detail": "", "meters": [], "complete": False}
    gpu = None
    if not args.no_gpu:
        idxs = None
        if args.gpu_indices.strip():
            try:
                idxs = [int(x) for x in args.gpu_indices.split(",") if x.strip()]
            except ValueError:
                problems.append(f"--gpu-indices 解析失败：{args.gpu_indices!r}")
        gpu = GpuMeter(idxs, args.gpu_timeout)
        ok, why = gpu.avail()
        if ok:
            meters["gpu"] = gpu
            rung3["meters"].append(gpu.info())
            rung3["detail"] = f"GPU：{why}"
        else:
            rung3["detail"] = f"GPU：{why}"
            gpu = None
    if not args.no_rapl:
        rapl = RaplMeter()
        ok, why = rapl.avail()
        if ok:
            meters["rapl_host"] = rapl
            rung3["meters"].append(rapl.info())
            rung3["detail"] += ("；" if rung3["detail"] else "") + f"RAPL：{why}"
        else:
            rung3["detail"] += ("；" if rung3["detail"] else "") + f"RAPL：{why}"
            rapl = None
    if rung3["meters"]:
        rung3["available"] = True
        # 只有「GPU + 主机」都在，才勉强算一个节点估计；而且它**不完整**。
        have_gpu = any(m["level"] == "gpu" for m in rung3["meters"])
        have_host = any(m["level"] == "host_package" for m in rung3["meters"])
        rung3["complete"] = False
        if not (have_gpu and have_host):
            missing = "GPU" if not have_gpu else "主机 RAPL"
            rung3["detail"] += f"；⚠️ 缺 {missing}，节点估计连一半都不完整"
    report["rung3_software_fallback"] = rung3

    return report, meters, problems


def pick_rung(report: dict, meters: dict[str, Meter]) -> tuple[int | None, str | None,
                                                              str | None]:
    """返回 (rung, node_meter_id, note)。rung 1/2 的表是节点级；rung 3 靠拼。"""
    for rung, key in ((1, "rung1_http_plug"), (2, "rung2_bmc")):
        if report[key]["available"]:
            ids = [m["id"] for m in (report[key].get("meters") or [])]
            ids = [i for i in ids if i in meters]
            if ids:
                return rung, ids[0], None
    if report["rung3_software_fallback"]["available"]:
        return 3, None, ("rung 3 是**不完整的节点估计**："
                         "GPU + 主机 RAPL，缺 PSU 损耗/DRAM/磁盘/网卡")
    return None, None, None


NO_RUNG_HELP = """\
没有任何可用的计量 rung。**不编造主机数字。**请提供其中一条：

  rung 1  墙插 / 智能插座（最直接，量整机）：--plug-url http://<plug-ip>/status
          支持的响应形状见本脚本 parse_plug_payload() 的文档
          （Shelly Gen1 /status、Shelly Gen2 /rpc/Shelly.GetStatus、
            Tasmota /cm?cmnd=Status%208、裸数字/带单位文本）。
          认不出形状时加 --plug-key meters.0.power 指定路径。
  rung 2  带外管理（有 BMC 的机器才有）：
            · Redfish：--redfish-url https://<bmc>/redfish/v1/Chassis/<id>/Power
                       --redfish-user <u> --redfish-password <p>
            · 或本机装 ipmitool 并保证 `ipmitool dcmi power reading` 可读
              （若走网络 BMC：--ipmitool-args "-I lanplus -H <bmc> -U <u> -P <p>"）
  rung 3  纯软件降级（**不完整**，只能当上界）：
            · nvidia-smi 可读（GPU 表）
            · 且 /sys/class/powercap/*/energy_uj 可读（主机 RAPL，通常需要 root）

注意：本脚本运行在**容器/实例内部**时，rung 1/2 需要网络可达（插座/BMC 的地址），
rung 3 需要 /sys 映射与权限。用 `--dry-run` 先看本机到底有哪些。
"""


# ---------------------------------------------------------------------------
# 7. --selftest：用内嵌样例校验解析器（不是测量）
# ---------------------------------------------------------------------------

SELFTEST_CASES: list[tuple[str, str, str | None, float | None, float, str]] = [
    # (名字, 响应体, plug_key, 期望值（None=认不出）, multiplier, 说明)
    ("shelly_gen1_status",
     '{"relays":[{"ison":true,"has_timer":false}],'
     '"meters":[{"power":12.34,"overpower":0.0,"total":1234.5}],'
     '"temperature":42.1,"uptime":99}',
     None, 12.34, 1.0, "Shelly Gen1 /status：meters[0].power"),
    ("shelly_gen1_emeter0", '{"power":12.34,"reactive":3.2,"voltage":231.1,"total":5.5}',
     None, 12.34, 1.0, "Shelly Gen1 /emeter/0"),
    ("shelly_gen2_rpc_status",
     '{"switch:0":{"id":0,"source":"HTTP_in","output":true,"apower":12.34,'
     '"voltage":231.1,"current":0.053},"sys":{"uptime":100}}',
     None, 12.34, 1.0, "Shelly Gen2 /rpc/Shelly.GetStatus：switch:0.apower"),
    ("shelly_gen2_rpc_switch", '{"id":0,"output":true,"apower":12.34,"voltage":231.0}',
     None, 12.34, 1.0, "Shelly Gen2 /rpc/Switch.GetStatus"),
    ("tasmota_status8",
     '{"StatusSNS":{"Time":"2026-01-01T00:00:00","ENERGY":'
     '{"TotalStartTime":"2025-01-01T00:00:00","Total":1.234,"Yesterday":0.1,'
     '"Today":0.01,"Power":12.3,"ApparentPower":13.0,"ReactivePower":4.0,'
     '"Factor":0.94,"Voltage":231,"Current":0.053}}}',
     None, 12.3, 1.0, "Tasmota /cm?cmnd=Status%208：StatusSNS.ENERGY.Power"),
    ("tasmota_status10",
     '{"StatusSNS":{"ENERGY":{"Power":12.3,"Voltage":231}}}',
     None, 12.3, 1.0, "Tasmota Status 10（同键）"),
    ("plain_bare", "12.34", None, 12.34, 1.0, "裸数字"),
    ("plain_with_unit", "12.3 W", None, 12.3, 1.0, "带 W 单位"),
    ("plain_kw", "0.0123 kW", None, 12.3, 1.0, "kW → W"),
    ("plain_mw", "12300 mW", None, 12.3, 1.0, "mW → W"),
    ("plain_labelled", "Power: 12.3 W", None, 12.3, 1.0, "带标签文本"),
    ("plain_influx", "power value=12.3", None, 12.3, 1.0, "Influx 行协议"),
    ("esphome_value", '{"value":12.3}', None, 12.3, 1.0, "ESPHome 裸键"),
    ("key_path_list_index", '{"meters":[{"power":12.34}]}',
     "meters.0.power", 12.34, 1.0, "--plug-key 数组下标"),
    ("key_path_missing", '{"a":1}', "meters.0.power", None, 1.0, "路径不存在 → None"),
    ("multiplier", '{"power":0.0123}', None, 12.3, 1000.0, "--plug-multiplier=1000"),
    ("unparseable", "<html><body>Shelly</body></html>", None, None, 1.0,
     "HTML 登录页 → None"),
]


SELFTEST_BMC = [
    ("ipmitool_dcmi",
     "    Instantaneous power reading:                   230 Watts\n"
     "    Minimum during sampling period:                225 Watts\n"
     "    Maximum during sampling period:                235 Watts\n"
     "    Average power reading over sample period:      230 Watts\n"
     "    IPMI timestamp:                           Thu Jan  1 00:00:00 2026\n",
     230.0, "instantaneous"),
    ("ipmitool_dcmi_avg_only",
     "    Average power reading over sample period:      123.5 Watts\n",
     123.5, "average"),
    ("ipmitool_garbage", "Error: Unable to establish IPMI v2 / RMCP+ session\n",
     None, None),
    ("redfish_powercontrol",
     '{"PowerControl":[{"MemberId":"0","PowerConsumedWatts":185,'
     '"PowerCapacityWatts":800}]}', 185.0, "PowerControl.PowerConsumedWatts"),
    ("redfish_powersupplies_sum",
     '{"PowerSupplies":[{"PowerInputWatts":92},{"PowerInputWatts":93}]}',
     185.0, "PowerSupplies.PowerInputWatts"),
    ("redfish_metrics_fallback",
     '{"PowerMetrics":{"AverageConsumedWatts":180,"IntervalInMin":5}}',
     180.0, "PowerMetrics.AverageConsumedWatts"),
]


def selftest() -> int:
    print("=" * 78)
    print("解析器自测（**内嵌样例，不是测量**：只证明形状认得对，不证明硬件可用）")
    print("=" * 78)
    bad = 0
    print(f"\n[插座] {len(SELFTEST_CASES)} 例")
    for name, body, key, want, mult, why in SELFTEST_CASES:
        got = parse_plug_payload(body, key, mult)
        ok = (got is None and want is None) or \
             (got is not None and want is not None and abs(got - want) < 1e-6)
        bad += 0 if ok else 1
        print(f"  {'ok ' if ok else 'FAIL'} {name:<22} got={got!s:<10} "
              f"want={want!s:<10} {why}")
    print(f"\n[BMC] {len(SELFTEST_BMC)} 例")
    for name, body, want, how in SELFTEST_BMC:
        if name.startswith("redfish"):
            got, got_how = parse_redfish_power(json.loads(body))
        else:
            got, got_how = parse_ipmitool_dcmi(body)
        ok = (got is None and want is None) or \
             (got is not None and want is not None and abs(got - want) < 1e-6)
        bad += 0 if ok else 1
        print(f"  {'ok ' if ok else 'FAIL'} {name:<26} got={got!s:<8} "
              f"({got_how}) want={want!s} ({how})")
    print(f"\n{'自测通过' if not bad else f'{bad} 例失败'}")
    print("注意：这是解析器自测。**硬件是否真的可用只能由 --dry-run 在目标机器上回答。**")
    return 0 if not bad else 1


# ---------------------------------------------------------------------------
# 8. dry-run：探测能力 + 打印计划（不写产物、不做测量）
# ---------------------------------------------------------------------------

def print_plan(args, report: dict, meters: dict[str, Meter], rung: int | None,
               problems: list[str]) -> int:
    n_win = 2 * args.windows_per_arm
    est = n_win * (args.window_seconds + args.settle_seconds)
    print("=" * 78)
    print("E2 节点级功耗 —— DRY RUN（只探测能力与打印计划，不测量、不写产物）")
    print("=" * 78)
    print(f"\n本机：{socket.gethostname()} / {platform.platform()} / py{sys.version.split()[0]}")
    print("\n[能力阶梯]")
    for key, label in (("rung1_http_plug", "rung 1  HTTP 智能插座（整机墙插）"),
                       ("rung2_bmc", "rung 2  带外管理（ipmitool dcmi / Redfish）"),
                       ("rung3_software_fallback",
                        "rung 3  纯软件降级（GPU + 主机 RAPL，**不完整**）")):
        r = report[key]
        mark = "可用  " if r["available"] else "不可用"
        print(f"  {label:<44} {mark}  {r['detail']}")
        for m in r.get("meters", []) or []:
            print(f"        · {m['id']:<10} [{m['level']:<12}] {m['source']}")
            for b in m["blind_spots"]:
                print(f"            盲区: {b}")

    if rung is None:
        print("\n" + "-" * 78)
        print(NO_RUNG_HELP)
        print("-" * 78)
        print("\n[将使用的 rung] **无** —— 本机三级都不可用。")
        print(f"       真实运行（不带 --dry-run）会立即以退出码 {EXIT_NO_RUNG} 拒绝："
              "不写产物、不编造主机数字。")
    else:
        print(f"\n[将使用的 rung] rung {rung}"
              + ("  ⚠️ 不完整的节点估计（只能当上界）" if rung == 3
                 else "  （节点级口径）"))

    print("\n[计划]（下面是不带 --dry-run 时**会**执行的步骤）")
    print(f"  窗口数        ：{args.windows_per_arm} 常开 + {args.windows_per_arm} 门控 "
          f"= {n_win}"
          + ("" if args.windows_per_arm >= MIN_WINDOWS_PER_ARM
             else f"  ⚠️ <{MIN_WINDOWS_PER_ARM}，不满足 EXPERIMENTS.md E2 判据"))
    print(f"  顺序          ：{args.order}（seed={args.seed}）")
    print(f"  每窗口        ：settle {args.settle_seconds:.0f}s（不参与统计）"
          f" + 测量 {args.window_seconds:.0f}s")
    print(f"  预计墙钟      ：≈{est / 60:.0f} 分钟（{est / 3600:.1f} 小时）"
          f"，不含 worker 起停与可能的睡眠")
    print(f"  采样          ：{args.sampling_hz:.0f} Hz（{1000 / args.sampling_hz:.0f} ms）")
    if meters:
        print("  将轮询的表    ：")
        for mid, m in meters.items():
            print(f"    · {mid:<10} [{m.level:<12}] {m.kind}  ← {m.source}")
    else:
        print("  将轮询的表    ：（无）")
    print(f"  worker 模式   ：{args.worker_mode}"
          + (f"（--model {args.model}）" if args.model else "（未给 --model）"))
    print("  门控臂        ：worker 进程退出（默认主机照常运行）")
    if args.allow_host_sleep:
        print(f"  主机睡眠      ：**已开启**（--allow-host-sleep，"
              f"{args.sleep_seconds:.0f}s/窗口）")
        print("                  ⚠️ 采样器随主机一起睡，睡眠期功率采不到——"
              "那一段会被记为 unmeasured，不会用醒来后的值充数。")
    else:
        print("  主机睡眠      ：未开启（默认）。主机照常运行——这正是 E2 要回答的问题。")
    print(f"  产物          ：{args.out}")
    for p in problems:
        print(f"  ⚠️ {p}")
    print("\n[真实运行] 去掉 --dry-run 即可；产物用 "
          "`python scripts/remote_run.py` 取回本地 "
          "data/results/node_power_a800.json，再跑 eval/node_power_report.py。")
    return 0


# ---------------------------------------------------------------------------
# 9. 主流程
# ---------------------------------------------------------------------------

def build_schedule(n_per_arm: int, order: str, seed: int) -> list[str]:
    kinds = ["on"] * n_per_arm + ["gated"] * n_per_arm
    if order == "alternating":
        out = []
        for i in range(n_per_arm):
            out += ["on", "gated"] if i % 2 == 0 else ["gated", "on"]
        return out
    random.Random(seed).shuffle(kinds)
    return kinds


def machine_info() -> dict:
    info = {"hostname": socket.gethostname(), "platform": platform.platform(),
            "python": sys.version.split()[0], "cpu_count": os.cpu_count()}
    try:
        info["cpu_model"] = [ln.split(":", 1)[1].strip() for ln in
                             Path("/proc/cpuinfo").read_text().splitlines()
                             if ln.startswith("model name")][:1] or None
    except Exception:
        info["cpu_model"] = None
    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total",
                                "--format=csv,noheader"], capture_output=True,
                               text=True, timeout=10)
            info["gpus"] = [x.strip() for x in r.stdout.strip().splitlines()]
        except Exception as e:
            info["gpus"] = f"query failed: {e}"
    else:
        info["gpus"] = None
    return info


def main() -> int:
    # --- 控制台编码守卫（Windows GBK）---
    # Windows 控制台默认 GBK，而下面的汇总里有 GBK 编不出的字符（✓ ✗ ⚠️ ⇒ − Δ̄ 之类），
    # 直接写 stdout 会抛 UnicodeEncodeError —— **算完了却打不出来**，且只在本地复现
    # （远端是 UTF-8）。见 tests/test_console_encoding.py。
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(
        description="E2：节点级功耗（主机 + 卡）—— 常开 vs 进程退出式门控",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=NO_RUNG_HELP)
    # 模式
    ap.add_argument("--dry-run", action="store_true",
                    help="只探测本机有哪些 rung 并打印计划（不测量、不写产物）")
    ap.add_argument("--selftest", action="store_true",
                    help="用内嵌样例校验插座/BMC 解析器（不是测量）")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-mode", default="auto",
                    choices=["auto", "model", "cuda_context", "sleep_only"])
    # rung 1
    ap.add_argument("--plug-url", default="",
                    help="智能插座的状态 URL，如 http://192.168.1.50/status")
    ap.add_argument("--plug-key", default=None,
                    help="插座 JSON 里功率键的显式路径，如 meters.0.power")
    ap.add_argument("--plug-multiplier", type=float, default=1.0,
                    help="插座读数的额外系数（设备以 kW 上报但不带单位等）")
    ap.add_argument("--plug-timeout", type=float, default=3.0)
    # rung 2
    ap.add_argument("--redfish-url", default="",
                    help="BMC 的 Chassis 或 .../Power URL")
    ap.add_argument("--redfish-user", default="")
    ap.add_argument("--redfish-password", default="")
    ap.add_argument("--redfish-verify", action="store_true",
                    help="校验 BMC 证书（默认不校验，BMC 多为自签）")
    ap.add_argument("--redfish-timeout", type=float, default=5.0)
    ap.add_argument("--ipmitool", default="ipmitool")
    ap.add_argument("--ipmitool-args", default="",
                    help='走网络 BMC 时附加参数，如 "-I lanplus -H 10.0.0.1 -U admin -P pw"')
    ap.add_argument("--ipmi-timeout", type=float, default=5.0)
    ap.add_argument("--no-ipmi", action="store_true")
    # rung 3
    ap.add_argument("--gpu-indices", default="", help="逗号分隔；默认全部可见卡")
    ap.add_argument("--gpu-timeout", type=float, default=5.0)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--no-rapl", action="store_true")
    # A/B
    ap.add_argument("--windows-per-arm", type=int, default=DEFAULT_WINDOWS_PER_ARM)
    ap.add_argument("--window-seconds", type=float, default=DEFAULT_WINDOW_S)
    ap.add_argument("--settle-seconds", type=float, default=DEFAULT_SETTLE_S)
    ap.add_argument("--order", default="random", choices=["random", "alternating"])
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--sampling-hz", type=float, default=DEFAULT_SAMPLING_HZ)
    ap.add_argument("--meter-interval", action="append", default=[],
                    metavar="ID=SECONDS",
                    help="给某个表单独设轮询间隔（插座/BMC 扛不住 10 Hz 时用）")
    # worker
    ap.add_argument("--model", default="",
                    help="常开臂 worker 载入的模型；空则只建 CUDA 上下文")
    ap.add_argument("--worker-ready-timeout", type=float, default=300.0)
    ap.add_argument("--worker-exit-timeout", type=float, default=30.0)
    # 主机睡眠
    ap.add_argument("--allow-host-sleep", action="store_true",
                    help="门控臂额外让主机睡（显式 opt-in；默认只用进程退出门控）")
    ap.add_argument("--sleep-seconds", type=float, default=0.0,
                    help="主机睡多久；0 = 用 --window-seconds")
    ap.add_argument("--host-sleep-cmd", default="",
                    help="自定义睡眠命令（默认用 rtcwake -m mem -s N；"
                         "**必须能自己醒来**）")
    ap.add_argument("--sleep-wake-timeout", type=float, default=120.0)
    # 输出
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/node_power.json")
    args = ap.parse_args()

    if args.worker:
        return worker_main(args.worker_mode, args.model)
    if args.selftest:
        return selftest()

    if args.sampling_hz <= 0:
        print("[err] --sampling-hz 必须 > 0")
        return EXIT_BAD_CONFIG
    interval = 1.0 / args.sampling_hz
    overrides: dict[str, float] = {}
    for spec in args.meter_interval:
        if "=" not in spec:
            print(f"[err] --meter-interval 需要 ID=SECONDS，收到 {spec!r}")
            return EXIT_BAD_CONFIG
        k, v = spec.split("=", 1)
        overrides[k.strip()] = float(v)

    report, meters, problems = probe(args)
    rung, node_meter_id, rung_note = pick_rung(report, meters)

    if args.dry_run:
        return print_plan(args, report, meters, rung, problems)

    if rung is None:
        print("=" * 78)
        print("E2 节点级功耗：**没有可用的计量 rung**")
        print("=" * 78)
        print(NO_RUNG_HELP)
        return EXIT_NO_RUNG

    # ---------------- 真实测量 ----------------
    started = now_iso()
    t_run0 = time.time()
    print("=" * 78)
    print("E2 节点级功耗：常开 vs 进程退出式门控")
    print("=" * 78)
    print(f"  rung {rung}" + (f"（node 表 = {node_meter_id}）" if node_meter_id else "")
          + (f"  ⚠️ {rung_note}" if rung_note else ""))
    for mid, m in meters.items():
        print(f"  · {mid:<10} [{m.level:<12}] {m.source}")
        for b in m.blind_spots:
            print(f"      盲区: {b}")
    for p in problems:
        print(f"  ⚠️ {p}")

    pollers = {mid: Poller(m, overrides.get(mid, interval))
               for mid, m in meters.items()}
    for p in pollers.values():
        p.start()
    time.sleep(max(0.3, 2 * interval))          # 让每个表至少出第一个样本

    worker = Worker(args.worker_mode, args.model, args.worker_ready_timeout,
                    args.worker_exit_timeout)
    schedule = build_schedule(args.windows_per_arm, args.order, args.seed)
    sleep_seconds = args.sleep_seconds or args.window_seconds
    rows: list[dict] = []
    sleep_used_any = False
    interrupted = False

    try:
        for i, kind in enumerate(schedule):
            print(f"\n[窗口 {i + 1}/{len(schedule)}] {kind}"
                  + ("（worker 常驻）" if kind == "on" else "（worker 退出）"),
                  flush=True)
            win: dict = {"window": i + 1, "phase": kind}
            if kind == "on":
                win["worker"] = worker.ensure_running()
                print(f"    worker: {win['worker'].get('action')} "
                      f"{win['worker'].get('started_s', 0):.1f}s", flush=True)
            else:
                win["worker"] = worker.stop()
                print(f"    worker: {win['worker'].get('action')} "
                      f"exit {win['worker'].get('exit_s', 0):.2f}s", flush=True)
                if args.allow_host_sleep:
                    sl = host_sleep(args, sleep_seconds)
                    win["sleep"] = sl
                    sleep_used_any = sleep_used_any or sl["used"]
                    print(f"    主机睡眠: used={sl['used']} actual={sl['actual_s']:.1f}s "
                          f"effective={sl['effective']} "
                          f"{sl.get('error') or ''}", flush=True)
                else:
                    win["sleep"] = {"requested_s": 0.0, "actual_s": 0.0,
                                    "used": False, "effective": False,
                                    "cmd": None, "error": None,
                                    "note": "未开启 --allow-host-sleep：主机照常运行"}
            # settle 段：进程起停/升频落频/醒来后的瞬时都不是稳态
            time.sleep(max(0.0, args.settle_seconds))
            win["worker_alive_at_measure"] = worker.alive()
            t0 = time.time()
            time.sleep(max(0.1, args.window_seconds))
            t1 = time.time()
            win.update(t_start=t0, t_end=t1, duration_s=t1 - t0,
                       started_utc=datetime.fromtimestamp(
                           t0, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
            win["meters"] = {mid: stats(p.in_window(t0, t1))
                             for mid, p in pollers.items()}
            win["node_W"] = win["meters"].get(node_meter_id, {}).get("median_W") \
                if node_meter_id else None
            win["gpu_W"] = win["meters"].get("gpu", {}).get("median_W")
            win["rapl_host_W"] = win["meters"].get("rapl_host", {}).get("median_W")
            if win["node_W"] is not None and win["gpu_W"] is not None:
                win["host_W"] = win["node_W"] - win["gpu_W"]
            elif rung == 3 and win["gpu_W"] is not None and win["rapl_host_W"] is not None:
                win["host_W"] = win["rapl_host_W"]
                win["node_W"] = win["gpu_W"] + win["rapl_host_W"]
            else:
                win["host_W"] = None
            # 采样缺口：主机真的睡了的话，本机采样器也一起停
            ts = sorted(t for p in pollers.values() for t, _ in p.samples
                        if t0 <= t <= t1)
            win["max_gap_s"] = max((b - a for a, b in zip(ts, ts[1:])), default=0.0)
            rows.append(win)
            show = win["node_W"]
            print(f"    node={show if show is None else round(show, 2)} W  "
                  f"gpu={win['gpu_W'] if win['gpu_W'] is None else round(win['gpu_W'], 2)} W"
                  f"  host={win['host_W'] if win['host_W'] is None else round(win['host_W'], 2)} W"
                  f"  最大采样缺口 {win['max_gap_s']:.1f}s", flush=True)
    except KeyboardInterrupt:
        # 一轮 30+30 窗口要一个多小时；Ctrl-C 不该把已经测到的窗口一起丢掉。
        # 产物里如实记 interrupted=true，分析侧会把它当**不完整**的 A/B 看待。
        interrupted = True
        print("\n[中断] Ctrl-C：停止测量，写出已完成的窗口（interrupted=true，"
              "不足以支撑结论）", flush=True)
    finally:
        worker.stop()
        for p in pollers.values():
            p.stop()
        for m in meters.values():
            m.close()
        time.sleep(2 * interval)

    # ---- 每相位汇总 ----
    bounds = {ph: [(r["t_start"], r["t_end"]) for r in rows if r["phase"] == ph]
              for ph in ("on", "gated")}
    phases: dict[str, dict] = {}
    for ph, bnds in bounds.items():
        if not bnds:
            continue
        dur = sum(b - a for a, b in bnds)
        entry: dict = {"n_windows": len(bnds), "measured_s": dur, "meters": {}}
        for mid, p in pollers.items():
            vals = p.in_bounds(bnds)
            st = stats(vals)
            st["achieved_hz"] = (st.get("n", 0) / dur) if dur > 0 else 0.0
            st["errors"] = p.errors
            st["last_error"] = p.last_error
            entry["meters"][mid] = st
        entry["node_W"] = entry["meters"].get(node_meter_id, {}).get("median_W") \
            if node_meter_id else None
        entry["gpu_W"] = entry["meters"].get("gpu", {}).get("median_W")
        entry["rapl_host_W"] = entry["meters"].get("rapl_host", {}).get("median_W")
        win_nodes = [r["node_W"] for r in rows
                     if r["phase"] == ph and r["node_W"] is not None]
        entry["node_window_median_W"] = statistics.median(win_nodes) if win_nodes else None
        hosts = [r["host_W"] for r in rows if r["phase"] == ph and r["host_W"] is not None]
        entry["host_W_window_median"] = statistics.median(hosts) if hosts else None
        if rung == 3 and entry["node_W"] is None and entry["gpu_W"] is not None \
                and entry["rapl_host_W"] is not None:
            entry["node_W"] = entry["gpu_W"] + entry["rapl_host_W"]
        phases[ph] = entry

    # ---- 派生结论 ----
    derived: dict = {
        "node_estimate_complete": (rung in (1, 2)),
        "rung": rung,
        "host_sleep_used": sleep_used_any,
        "windows_per_arm": args.windows_per_arm,
        "meets_min_windows": args.windows_per_arm >= MIN_WINDOWS_PER_ARM,
        "host_idle_criterion_W": HOST_IDLE_CRITERION_W,
    }
    on, ga = phases.get("on"), phases.get("gated")
    if on and ga:
        if on.get("node_W") and ga.get("node_W"):
            derived["node_on_W"] = on["node_W"]
            derived["node_gated_W"] = ga["node_W"]
            derived["node_saving"] = 1.0 - ga["node_W"] / on["node_W"]
        if on.get("gpu_W") and ga.get("gpu_W"):
            derived["gpu_on_W"] = on["gpu_W"]
            derived["gpu_gated_W"] = ga["gpu_W"]
            derived["gpu_only_saving"] = 1.0 - ga["gpu_W"] / on["gpu_W"]
        ho, hg = on.get("host_W_window_median"), ga.get("host_W_window_median")
        if ho is not None and hg is not None:
            derived["host_on_W"] = ho
            derived["host_gated_W"] = hg
            derived["host_delta_W"] = ho - hg
            derived["host_idled_down"] = bool(hg < HOST_IDLE_CRITERION_W
                                              and (ho - hg) > HOST_IDLE_DELTA_W)
            derived["host_note"] = (
                "host_idled_down 的判据取自 EXPERIMENTS.md E2：门控期主机 <"
                f"{HOST_IDLE_CRITERION_W:.0f} W，且相对常开降幅 >"
                f"{HOST_IDLE_DELTA_W:.0f} W。"
                "host 由「节点表 − GPU 表」导出，两张表的口径不同（AC/DC），"
                "差值含 PSU 损耗，故这是**近似**的主机功率。")
        if on.get("node_W") and on.get("gpu_W"):
            derived["gpu_share_of_node_idle"] = on["gpu_W"] / on["node_W"]
    else:
        derived["note"] = "缺少某一相位的样本，未计算节省"

    # ---- 写产物 ----
    doc = {
        "model": args.model or None,
        "machine": machine_info(),
        "started_utc": started,
        "finished_utc": now_iso(),
        "load_type": "idle_ab_gating",
        "gpu_indices": [int(x) for x in args.gpu_indices.split(",") if x.strip()]
                       or "all",
        "sampling_hz": args.sampling_hz,
        "sampling_interval_s": interval,
        "meter_interval_overrides": overrides,
        "meters_used": [m.info() for m in meters.values()],
        "rung_used": rung,
        "rung_note": rung_note,
        "node_estimate_complete": rung in (1, 2),
        "node_meter_id": node_meter_id,
        "rung_probe": report,
        "windows_per_arm": args.windows_per_arm,
        "meets_min_windows": args.windows_per_arm >= MIN_WINDOWS_PER_ARM,
        "window_seconds": args.window_seconds,
        "settle_seconds": args.settle_seconds,
        "order": args.order,
        "seed": args.seed,
        "schedule": schedule,
        "worker_mode_requested": args.worker_mode,
        "worker_mode_actual": (worker.ready_info or {}).get("mode"),
        "worker_fallback_reason": (worker.ready_info or {}).get("fallback_reason"),
        "worker_restarts": worker.starts,
        "host_sleep_allowed": bool(args.allow_host_sleep),
        "host_sleep_used": sleep_used_any,
        "host_sleep_cmd": args.host_sleep_cmd or None,
        "host_sleep_seconds": sleep_seconds if args.allow_host_sleep else 0.0,
        "wall_clock_s": time.time() - t_run0,
        "interrupted": interrupted,
        "windows_completed": len(rows),
        "problems": problems,
        "honest_limits": [
            "门控臂只是「worker 进程退出」；主机是否也跟着降下来是**测量出来的**，"
            "不是假设的。",
            "节点表口径（插座/BMC）与 GPU 表口径（nvidia-smi，DC 侧）不同，"
            "host = node − gpu 里含 PSU 损耗，是近似值。",
            "rung 3 的节点数字由 GPU + 主机 RAPL 拼出，缺 PSU 损耗/DRAM/磁盘/网卡，"
            "只可当上界使用。",
            "若 --allow-host-sleep 生效，睡眠区间的功率本机采不到（采样器随主机一起停），"
            "产物里的睡眠期功率是 unmeasured，不是 0。",
            "worker 若因 torch/CUDA 不可用退化成 sleep_only，常开臂就没有持有 GPU 上下文，"
            "该轮 A/B 不能用来解释 GPU 门控（见 worker_mode_actual）。",
        ],
        "rows": rows,
        "phases": phases,
        "derived": derived,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 控制台小结 ----
    print("\n" + "=" * 78)
    print("每相位中位功率")
    print("=" * 78)
    hdr = f"  {'相位':<8}{'窗口':>5}{'node W':>10}{'GPU W':>9}{'host W':>9}"
    for mid in pollers:
        if mid not in (node_meter_id, "gpu"):
            hdr += f"{mid + ' W':>12}"
    hdr += f"{'实测 Hz':>9}"
    print(hdr)
    for ph in ("on", "gated"):
        e = phases.get(ph)
        if not e:
            continue
        line = (f"  {ph:<8}{e['n_windows']:>5}"
                f"{(e.get('node_W') or float('nan')):>10.2f}"
                f"{(e.get('gpu_W') or float('nan')):>9.2f}"
                f"{(e.get('host_W_window_median') or float('nan')):>9.2f}")
        for mid in pollers:
            if mid not in (node_meter_id, "gpu"):
                line += f"{(e['meters'][mid].get('median_W') or float('nan')):>12.2f}"
        hz = e["meters"].get(node_meter_id or "gpu", {}).get("achieved_hz", 0.0)
        line += f"{hz:>9.1f}"
        print(line)
    d = derived
    print(f"\n  GPU-only 节省   = {d.get('gpu_only_saving', float('nan')):.1%}")
    print(f"  节点级节省      = {d.get('node_saving', float('nan')):.1%}"
          + ("" if d["node_estimate_complete"]
             else "  ⚠️ 不完整节点估计（上界）"))
    print(f"  GPU 占节点空闲  = {d.get('gpu_share_of_node_idle', float('nan')):.1%}")
    print(f"  主机功率 常开/门控 = "
          f"{d.get('host_on_W', float('nan')):.1f} / "
          f"{d.get('host_gated_W', float('nan')):.1f} W"
          f"（Δ={d.get('host_delta_W', float('nan')):+.1f} W）")
    print(f"  主机是否降下来  = {d.get('host_idled_down')}"
          f"（判据 <{HOST_IDLE_CRITERION_W:.0f} W 且降幅 >{HOST_IDLE_DELTA_W:.0f} W）")
    print(f"  主机睡眠是否使用 = {sleep_used_any}")
    print(f"\n[write] {out}")
    if interrupted:
        print("⚠️ 本轮**被中断**（interrupted=true）：只完成 "
              f"{len(rows)}/{len(schedule)} 个窗口，产物不完整，不得据此下结论。")
        return 130
    print("下一步：把该文件取回本地 data/results/node_power_a800.json，"
          "然后 python eval/node_power_report.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
