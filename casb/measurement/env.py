"""环境指纹（env fingerprint）：让「两份可复现 CSV」在**两张同型号卡上**也能比对。

为什么需要这个
--------------
本仓库的采集契约是「CSV + MANIFEST = 自描述」（`data/measurements/README.md`），
但 `MANIFEST.environment` 此前只有 `load_type / gpu_indices / hostname / cmdline` 四项 ——
连 CUDA 版本都没有。于是两张同型号 A800 上采到的 `power_log.csv` **对不上时无从判断原因**：
ECC 开着还是关着、VBIOS 是不是同一版、GPU 挂在哪颗 NUMA node 上、
PCIe 是 x16 还是掉到 x8 —— 这些都不在账里。

⚠️ 但「把 `nvidia-smi -q` 全字段哈希」这个说法有个陷阱
--------------------------------------------------------
`-q` 里**混着活遥测**（Power Draw、Temperature、Utilization、当前时钟、Fan Speed…）。
直接哈希的话每次跑都不一样，哈希立刻失去意义。所以本模块给**三个**哈希，各管一件事：

| 哈希 | 覆盖什么 | 用途 |
|---|---|---|
| `env_hash` | **不变量**的策展投影：全部 query 字段里非遥测的那些 + `-q` 里解析出的板级标识 + CPU/NUMA + 软件栈 | **这就是"两张卡是不是同一台机器"的判据** |
| `q_hash` | `nvidia-smi -q` **全文**，但**删掉被判为遥测的行**再归一化 | 覆盖"全字段"的兜底：NVIDIA 新加字段会自动进来，除非我们显式归类为遥测 |
| `state_hash` | 被判为遥测的那部分 | 反向用：两次运行的**状态**是否一致（同为冷卡？同为空闲？） |

三者缺一不可：只有 `env_hash` 会漏掉新字段；只有 `q_hash` 会因为驱动改一个标签名就全变；
没有 `state_hash` 就没法知道两次采集是不是在同一状态下做的。

字段名是**实测探明的**，不是照文档抄的（A800 / driver 580.82.07 / CUDA 13.0）：
- `l2_cache_size` **不是** query 字段；`nvidia-smi -q -d ECC` 里只有 `SRAM L2 : N/A`。
  ⇒ L2 只能从 CUDA 设备属性拿（torch 的 `get_device_properties().L2_cache_size`），
  拿不到就**记 None 并写明来源缺失**，绝不填 0。
- PCIe 链路字段名是 `pcie.*`（不是 `pci.link.*`）；`-d CACHE` 这一档**不存在**。
- nvidia-smi 报的 BDF 是 `00000000:52:00.0`，而 sysfs 要 `0000:52:00.0`
  ⇒ **必须归一化**，否则 NUMA 永远读成 None（这正是"两张卡对不上"的常见真因）。
- ECC 关闭时所有 ECC 计数器都是 `[N/A]`，**不能当成 0**。

纪律（与本仓库其余部分一致）
----------------------------
- 一切从机器现读；读不到就 `None` 并记进 `sources`，**绝不编造**，绝不回退到常量。
- 归一化会把 `[N/A]` / `N/A` / 空串 / `None` 统一成 JSON `null`，
  这样同一台机器在 `--query-gpu` 与 `-q` 两条通道上得到同一个哈希。

CLI
---
    python -m casb.measurement.env                # 打印指纹摘要 + 三个哈希
    python -m casb.measurement.env --json out.json  # 落盘完整（含原始文本，便于审计）
    python -m casb.measurement.env --diff a.json b.json   # 两份指纹差在哪儿
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

SCHEMA_VERSION = "1.0"

# ---------------------------------------------------------------------------
# 一、字段清单（**实测探明**，见模块 docstring）
# ---------------------------------------------------------------------------

# 不变量：同一台机器上不应变化（除非有人改了配置——那正是我们要看见的）
INVARIANT_QUERY_FIELDS = (
    "index", "name", "uuid", "serial", "vbios_version",
    "inforom.img", "inforom.oem", "pci.bus_id", "pci.device_id", "pci.sub_device_id",
    "pcie.link.gen.max", "pcie.link.width.max",
    "memory.total", "clocks.max.sm", "clocks.max.mem", "clocks.max.graphics",
    "power.default_limit", "power.min_limit", "power.max_limit",
    "mig.mode.current", "mig.mode.pending", "persistence_mode", "compute_mode",
    "driver_version", "accounting.mode", "ecc.mode.current", "ecc.mode.pending",
)

# 遥测：会随负载/时间变化，进 state_hash，**不进 env_hash**
STATE_QUERY_FIELDS = (
    "power.draw", "power.draw.instant", "power.limit", "power.management",
    "temperature.gpu", "temperature.gpu.tlimit", "fan.speed", "performance_state",
    "utilization.gpu", "utilization.memory",
    "clocks.current.sm", "clocks.current.mem", "clocks.current.graphics",
    "memory.used", "pcie.link.gen.current", "pcie.link.width.current",
    "clocks_throttle_reasons.active", "clocks_throttle_reasons.hw_thermal_slowdown",
    "retired_pages.pending", "remapped_rows.pending",
    "ecc.errors.uncorrected.volatile.total", "ecc.errors.uncorrected.aggregate.total",
    "ecc.errors.corrected.volatile.total",
)

# `-q` 里要**额外**解析出来的板级标识（这些 query 取不到，但恰恰是"同型号两张卡
# 会对不上"的主因：板号、料号、PDI、ECC 对象版本、GSP 固件）
Q_INVARIANT_KEYS = {
    "Board ID": "board_id",
    "Board Part Number": "board_part_number",
    "GPU Part Number": "gpu_part_number",
    "GPU PDI": "gpu_pdi",
    "ECC Object": "ecc_object",
    "Inforom Version": "inforom_version",
    "GSP Firmware Version": "gsp_firmware_version",
    "Product Brand": "product_brand",
    "Product Architecture": "product_architecture",
    "Accounting Mode Buffer Size": "accounting_buffer_size",
    "GPU Recovery Action": "gpu_recovery_action",
    "Addressing Mode": "addressing_mode",
    "MultiGPU Board": "multi_gpu_board",
    "Minor Number": "minor_number",
    "Driver Model": "driver_model",
    "GPU Operation Mode": "gpu_operation_mode",
    "GPU Virtualization Mode": "gpu_virtualization_mode",
}

# 判定"这一行是遥测"的**子串**（用于 q_hash 的剔除）。**宁可多剔，不可漏剔**：
# 漏剔一条遥测 ⇒ q_hash 每次都变 ⇒ 这个哈希没人会用。
#
# ⚠️ 两个踩过的坑，都写在这里免得再犯：
#   1. 不要带尾空格（曾写成 `"SM "` / `"Memory "`——标签已经 strip 过，永远匹配不上）；
#   2. 不要指望一个词覆盖一族（`GPU Current Temp` **不含** `Temperature`，
#      所以要用 `temp` 这种短的子串；`Max Clocks` 同理用 `clock`）。
# 代价是 `Max Clocks` 这类**不变量**也会被剔出 q_hash —— 可以接受，因为
# `clocks.max.sm` 已经在策展的 env_hash 里；q_hash 只当"其余字段"的兜底。
Q_VOLATILE_LABELS = (
    "timestamp", "power draw", "power limit", "enforced power limit",
    "default power limit", "min power limit", "max power limit", "power management",
    "temp", "fan speed", "utilization", "performance state",
    "clock", "memory used", "fb memory", "bar1", "free", "used", "processes",
    "graphics", "sm", "memory", "video", "compute",
    "violation", "throttle", "sync boost", "sw power cap",
    "retired pages", "remapped rows", "ecc errors", "single bit", "double bit",
    "aggregate", "volatile", "last violation", "time",
    # ⚠️ `throughput` 是靠真机诊断补进来的：第一版连续两次跑出**不同的 q_hash**，
    # 逐行查出差的就是 `pci/tx throughput = 400 KB/s` vs `600 KB/s`。
    # 这条教训值得留着：**"我以为剔干净了"不算数，得有个可自测的性质**
    # （所以有了 `--q-stability`）。同一节里还有几个 PCIe 计数器，一并剔掉。
    "throughput", "unsupported requests", "l0 to recovery", "replay",
)

# 归一化成 null 的"没有值"写法（两条通道写法不同，必须统一，否则哈希分家）
_NULLISH = {"", "n/a", "[n/a]", "none", "null", "unknown", "not supported"}


def _norm_scalar(v: Any) -> Any:
    """把值归一化：去空白、统一空值、把带单位的数字拆成数。"""
    if v is None:
        return None
    if isinstance(v, (int, float, bool)):
        return v
    s = str(v).strip()
    if s.lower() in _NULLISH:
        return None
    # "300.00 W" / "1410 MHz" / "81920 MiB" → 数字（保留原单位另记）
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*([A-Za-z%/\.]*)", s)
    if m:
        num = float(m.group(1))
        return int(num) if num.is_integer() else num
    m = re.fullmatch(r"0x([0-9a-fA-F]+)", s)
    if m:
        return f"0x{int(m.group(1), 16):x}"          # 统一小写，去前导零
    return s


def is_volatile_field(field: str) -> bool:
    """query 字段是否属于遥测。"""
    return field in STATE_QUERY_FIELDS


def _norm_label(s: str) -> str:
    """标签归一：小写、折叠空白、去尾冒号。"""
    return re.sub(r"\s+", " ", s.strip().rstrip(":")).lower()


def _norm_value(s: str) -> str:
    """值归一：折叠空白；空值统一成空串（`[N/A]` / `N/A` / `-` 都算没有）。"""
    v = re.sub(r"\s+", " ", s.strip())
    return "" if v.lower() in _NULLISH or v == "-" else v


def _q_nodes(text: str) -> list[dict]:
    """把 `-q` 按**缩进**解析成树（`-q` 的层级是靠缩进表达的，不是靠空行）。"""
    roots: list[dict] = []
    stack: list[dict] = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        indent = len(raw) - len(raw.lstrip())
        node = {"indent": indent, "text": raw.rstrip(), "children": []}
        while stack and stack[-1]["indent"] >= indent:
            stack.pop()
        (stack[-1]["children"] if stack else roots).append(node)
        stack.append(node)
    return roots


def _has_colon_desc(node: dict) -> bool:
    return any(":" in c["text"] or _has_colon_desc(c) for c in node["children"])


def _walk_q(nodes: list[dict], path: list[str], out: list[str],
            meta: dict) -> None:
    inv_labels = {k.lower() for k in Q_INVARIANT_KEYS}
    for n in nodes:
        s = n["text"].strip()
        if ":" in s:
            label, val = s.split(":", 1)
            lab = _norm_label(label)
            # **带层级路径**——这是关键：实测 153 个叶子标签里有 28 个重名
            # （`current` 出现 7 次：MIG Mode / ECC Mode / Power Smoothing …），
            # 不带路径就分不出是哪一节在变。
            key = "/".join([*path, lab]) if path else lab
            if lab in inv_labels:
                out.append(f"{key} = {_norm_value(val)}")      # 板级不变量：先留下
                meta["kept"] += 1
            elif any(v in key for v in Q_VOLATILE_LABELS):
                meta["dropped_volatile"] += 1                   # 遥测：剔除
            else:
                out.append(f"{key} = {_norm_value(val)}")
                meta["kept"] += 1
            _walk_q(n["children"], [*path, lab], out, meta)
        elif _has_colon_desc(n):
            # 无冒号但**有带冒号的后代** ⇒ 它是节名，进路径
            _walk_q(n["children"], [*path, _norm_label(s)], out, meta)
            meta["sections"] += 1
        else:
            # 无冒号且**没有带冒号的后代** ⇒ 纯数据行（`Processes` 里的 PID/显存行）。
            # ⚠️ 必须扔掉：那些行按 PID 排序、PID 每次都不一样，
            # 留着会让 q_hash 在**有进程运行的机器上**每次都变（空闲机器上反而看不出来）。
            meta["dropped_dataline"] += 1


def normalize_q(text: str) -> tuple[list[str], dict]:
    """把 `-q` 归一成**稳定、可哈希**的规范行集合。

    三步（每一步都对应一个实测到的坑）：

    1. **层级路径**：`mig mode/current = Disabled` 而不是 `current = Disabled`
       —— 实测 153 个叶子标签里 28 个重名，`current` 一个就重 7 次。
    2. **剔除遥测**：按**完整路径**匹配遥测子串表（`宁可多剔，不可漏剔`）。
       纯数据行（进程列表）**整块丢弃**——它们按 PID 排序，留着必然抖动。
    3. **排序**：对规范行排序 ⇒ **输出顺序怎么抖都不影响哈希**。
       顺序无关性是审稿人点名的第二条：`-q` 的节顺序、进程顺序都可能变。

    返回 (规范行列表, 统计)。统计要落盘：万一哪天驱动把所有标签都改了名，
    `kept` 会塌下来，一眼就能看见，而不是拿着一个"变了但不知道为什么"的哈希。
    """
    meta = {"kept": 0, "dropped_volatile": 0, "dropped_dataline": 0,
            "sections": 0, "sorted": True, "hierarchical": True}
    out: list[str] = []
    _walk_q(_q_nodes(text), [], out, meta)
    return sorted(out), meta


def strip_volatile_q_lines(text: str) -> str:
    """`normalize_q` 的文本形式（排序后的规范行，一行一条）。"""
    lines, _meta = normalize_q(text)
    return "\n".join(lines)


def q_hash(text: str) -> str:
    """`-q` 全文的归一化哈希：带层级路径 + 剔除遥测 + **排序**。"""
    lines, _meta = normalize_q(text)
    return _sha(lines)


def _sha(obj: Any) -> str:
    """对归一化后的结构做稳定哈希（键排序、紧凑分隔符、ASCII 转义）。"""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def env_hash(invariants: dict) -> str:
    return _sha(invariants)


def state_hash(state: dict) -> str:
    """遥测快照的哈希。

    ⚠️ **它只能回答"两次采集是不是处于同一状态"，不能当作可复现性证明。**
    快照本身不稳定：`power.draw` 下一秒就是另一个值，温度随负载单调爬，
    所以两个相同的 `state_hash` 是好运，不同的 `state_hash` 也不说明谁错了。
    可复现性的判据是 `env_hash`（不变量）；`state_hash` 只用来**解释差异**
    （"这两份 CSV 一个在冷卡上空闲采的、一个在满载后采的"）。
    """
    return _sha(state)


# ---------------------------------------------------------------------------
# 二、采集（一切从机器现读；读不到记 None 与来源，绝不编造）
# ---------------------------------------------------------------------------

Runner = Callable[..., "tuple[int | None, str, str]"]
"""可注入的命令执行器：`(cmd, **kw) -> (returncode | None, stdout, stderr)`。

注入它是为了**可测**：单测里用假 runner 喂固定输出，就能把「遥测不进 env_hash」
「ECC/L2/NUMA 变了哈希必须变」这类判据在**没有 GPU 的机器上**也验证掉。
"""


def _default_runner(cmd: list[str], timeout: float = 20.0):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr.strip()[:300]
    except FileNotFoundError:
        return None, "", "not found"
    except Exception as exc:                                     # noqa: BLE001
        return None, "", f"{type(exc).__name__}: {exc}"


def normalize_bdf(bdf: str) -> str:
    """nvidia-smi 报 `00000000:52:00.0`，sysfs 要 `0000:52:00.0`。

    ⚠️ 不归一化的话 `/sys/bus/pci/devices/<bdf>/numa_node` **永远不存在**，
    于是 NUMA 静默读成 None —— 而那恰恰是"同型号两张卡对不上"的常见真因。
    """
    s = (bdf or "").strip()
    return re.sub(r"^[0-9a-fA-F]{8}:", "0000:", s) if s else ""


def _parse_query(text: str, fields: tuple[str, ...]) -> dict:
    """`--query-gpu=a,b,c --format=csv,noheader` 的一行 → dict。"""
    line = next((ln for ln in text.strip().splitlines() if ln.strip()), "")
    vals = [v.strip() for v in line.split(",")] if line else []
    if len(vals) != len(fields):
        return {f: None for f in fields}
    return {f: _norm_scalar(v) for f, v in zip(fields, vals)}


def _query_gpu(fields: tuple[str, ...], runner: Runner) -> tuple[dict, str]:
    """查一批字段；整批失败就**逐字段**退让（不同驱动的字段集不一样）。

    返回 (dict, 说明)。不编造：取不到的字段值是 None。
    """
    rc, out, err = runner(["nvidia-smi",
                           "--query-gpu=" + ",".join(fields),
                           "--format=csv,noheader"])
    if rc == 0 and out.strip():
        return _parse_query(out, fields), f"batch({len(fields)} fields)"
    got: dict = {}
    lost: list[str] = []
    for f in fields:
        rc1, o1, _e1 = runner(["nvidia-smi", f"--query-gpu={f}",
                               "--format=csv,noheader"])
        if rc1 == 0 and o1.strip():
            got[f] = _norm_scalar(o1.strip().splitlines()[0])
        else:
            got[f] = None
            lost.append(f)
    return got, (f"per-field（整批失败：{(err or '')[:60]}；"
                 f"取不到：{','.join(lost) if lost else '无'}）")


def _parse_q_invariants(q_text: str) -> dict:
    """从 `-q` 文本里抠出 query 取不到的板级标识。"""
    found: dict = {}
    for ln in q_text.splitlines():
        m = re.match(r"^\s*([^:]{2,40}?)\s*:\s*(.+)$", ln)
        if not m:
            continue
        label, val = m.group(1).strip(), m.group(2).strip()
        key = Q_INVARIANT_KEYS.get(label)
        if key and key not in found:
            found[key] = _norm_scalar(val)
    return found


def _cpu_identity(runner: Runner) -> dict:
    """CPU 身份 + NUMA 拓扑。同型号两张卡常常在这儿分家（挂在不同 node）。"""
    info: dict = {"model": None, "sockets": None, "cores_per_socket": None,
                  "threads_per_core": None, "cpu_count": os.cpu_count(),
                  "microcode": None, "numa_nodes": {}}
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        txt = cpuinfo.read_text(errors="replace")
        m = re.search(r"^model name\s*:\s*(.+)$", txt, re.M)
        info["model"] = m.group(1).strip() if m else None
        mc = sorted({x.strip() for x in re.findall(r"^microcode\s*:\s*(.+)$",
                                                   txt, re.M)})
        info["microcode"] = ",".join(mc) if mc else None
    rc, out, _e = runner(["lscpu"])
    if rc == 0 and out:
        def _one(pat: str):
            m = re.search(pat + r"\s*:\s*(\d+)", out)
            return int(m.group(1)) if m else None
        info["sockets"] = _one("Socket\\(s\\)")
        info["cores_per_socket"] = _one("Core\\(s\\) per socket")
        info["threads_per_core"] = _one("Thread\\(s\\) per core")
        if info["model"] is None:
            m = re.search(r"Model name\s*:\s*(.+)", out)
            info["model"] = m.group(1).strip() if m else None
    node_dir = Path("/sys/devices/system/node")
    if node_dir.is_dir():
        for n in sorted(node_dir.glob("node*")):
            ent: dict = {}
            for f in ("cpulist", "distance"):
                p = n / f
                if p.is_file():
                    ent[f] = p.read_text().strip()
            info["numa_nodes"][n.name] = ent
    return info


def _gpu_numa(bdf: str) -> dict:
    """GPU 挂在哪个 NUMA node + 链路速率（sysfs）。BDF 必须先归一化。"""
    nbdf = normalize_bdf(bdf)
    p = Path("/sys/bus/pci/devices") / nbdf if nbdf else None
    if not p or not p.is_dir():
        return {"bdf_sysfs": nbdf or None, "numa_node": None, "local_cpulist": None,
                "link_speed": None, "link_width": None,
                "note": "sysfs 里找不到该 BDF（BDF 未归一化或非 Linux）"}
    def _r(name: str):
        f = p / name
        return f.read_text().strip() if f.is_file() else None
    return {"bdf_sysfs": nbdf, "numa_node": _norm_scalar(_r("numa_node")),
            "local_cpulist": _r("local_cpulist"),
            "link_speed": _r("current_link_speed"),
            "link_width": _norm_scalar(_r("current_link_width"))}


def _l2_cache(runner: Runner, q_text: str) -> dict:
    """L2 cache size —— **nvidia-smi 给不出来**，只能问 CUDA 设备属性。

    实测（A800 / 580.82.07）：`l2_cache_size` 不是合法 query 字段；
    `nvidia-smi -q -d ECC` 里只有 `SRAM L2 : N/A`。所以走 torch；
    拿不到就记 None + 原因，**绝不填 0**。
    """
    code = ("import json,torch;"
            "p=torch.cuda.get_device_properties(0);"
            "print(json.dumps({'l2':getattr(p,'L2_cache_size',None),"
            "'sm':getattr(p,'multi_processor_count',None),"
            "'cc':f'{p.major}.{p.minor}',"
            "'total':getattr(p,'total_memory',None)}))")
    rc, out, err = runner([sys.executable, "-c", code], timeout=60)  # type: ignore[call-arg]
    if rc == 0 and out.strip():
        try:
            d = json.loads(out.strip().splitlines()[-1])
            l2 = d.get("l2")
            return {"l2_cache_bytes": l2,
                    "l2_cache_MiB": (round(l2 / 2**20, 3)
                                     if isinstance(l2, (int, float)) and l2 else None),
                    "multi_processor_count": d.get("sm"),
                    "compute_capability": d.get("cc"),
                    "device_total_memory_bytes": d.get("total"),
                    "source": "torch.cuda.get_device_properties"}
        except Exception as exc:                                 # noqa: BLE001
            return {"l2_cache_bytes": None, "l2_cache_MiB": None,
                    "source": f"torch 输出解析失败：{type(exc).__name__}"}
    m = re.search(r"SRAM L2\s*:\s*(.+)", q_text)
    if m:
        return {"l2_cache_bytes": None, "l2_cache_MiB": None,
                "source": f"nvidia-smi -q 只给出 {m.group(1).strip()!r}"
                          f"（不是可用数值）"}
    return {"l2_cache_bytes": None, "l2_cache_MiB": None,
            "source": f"两条通道都取不到（torch rc={rc}：{(err or '')[:60]}）"}


def redact_hostname(raw: str | None, *, keep: bool = False) -> str | None:
    """主机名的**脱敏**：默认只留一个稳定短哈希，不留明文。

    为什么要脱敏（这是一条匿名化纪律，不只是隐私洁癖）
    --------------------------------------------------
    `env.json` 会作为复现凭证入库（`.gitignore` 显式放行 `data/measurements/**`），
    而 `platform.node()` 在我们的机器上是 `OSS-EXAMPLE` 这类名字 —— **它同时暴露
    机构命名习惯与用户名**。投稿期评审若按图索骥，匿名性就没了。

    ⚠️ 关键事实：**hostname 不参与任何哈希。** `env_hash` 只由 `invariants`
    （GPU 不变量 + CPU/NUMA + 软件栈）投影而来，所以脱敏**不影响**「两份采集是否
    同一环境」这个判据 —— 那正是 `env_hash` 的职责，见 `hash_scheme`。

    既然判据不依赖它，明文就没有任何收益，只有身份风险。故默认脱敏。

    返回 `"host-<12位哈希>"`；取不到主机名时返回 None。
    设 ``CASB_KEEP_HOSTNAME=1`` 或传 ``keep=True`` 可保留明文（仅供本机自查，
    **不要把这样的产物入库**）。
    """
    if not raw:
        return None
    if keep:
        return raw
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"host-{digest}"


def _keep_hostname() -> bool:
    return os.environ.get("CASB_KEEP_HOSTNAME", "").strip() in {"1", "true", "yes"}


def collect(runner: Runner | None = None) -> dict:
    """采集完整环境指纹。**任何一步失败都只记 None + 原因，绝不让采集崩。**"""
    run: Runner = runner or _default_runner
    doc: dict = {"schema_version": SCHEMA_VERSION,
                 "collected_utc": None,
                 "sources": {}}

    rc, _o, err = run(["nvidia-smi", "--version"])
    gpu_available = rc == 0
    doc["gpu_available"] = gpu_available
    doc["sources"]["nvidia-smi"] = ("ok" if gpu_available else
                                    f"不可用（rc={rc}：{err[:60]}）")

    q_text = ""
    if gpu_available:
        _rc, q_text, _e = run(["nvidia-smi", "-q"])
    inv_q, inv_src = (_query_gpu(INVARIANT_QUERY_FIELDS, run) if gpu_available
                      else ({f: None for f in INVARIANT_QUERY_FIELDS}, "无 GPU"))
    state_q, state_src = (_query_gpu(STATE_QUERY_FIELDS, run) if gpu_available
                          else ({f: None for f in STATE_QUERY_FIELDS}, "无 GPU"))
    doc["sources"]["query_invariants"] = inv_src
    doc["sources"]["query_state"] = state_src

    cpu = _cpu_identity(run)
    bdf = inv_q.get("pci.bus_id") or ""
    numa = _gpu_numa(bdf) if gpu_available else {"numa_node": None}
    l2 = _l2_cache(run, q_text) if gpu_available else {"l2_cache_bytes": None,
                                                      "source": "无 GPU"}
    q_inv = _parse_q_invariants(q_text) if q_text else {}

    # CUDA 版本在 -q 头部；query 里没有
    m = re.search(r"CUDA Version\s*:\s*([\d.]+)", q_text)
    cuda_ver = m.group(1) if m else None

    torch_ver = None
    rc, o, _e = run([sys.executable, "-c",
                     "import torch;print(torch.__version__, torch.version.cuda)"])
    if rc == 0 and o.strip():
        torch_ver = " ".join(o.strip().split()[:2])

    software = {"python": platform.python_version(),
                "platform": platform.platform(),
                "driver_version": inv_q.get("driver_version"),
                "cuda_version": cuda_ver,
                "torch": torch_ver,
                "kernel": platform.uname().release}

    gpu_inv = {**{k: v for k, v in inv_q.items()},
               **q_inv,
               "pci.numa_node": numa.get("numa_node"),
               "pci.local_cpulist": numa.get("local_cpulist"),
               "pci.link_speed": numa.get("link_speed"),
               "pci.link_width": numa.get("link_width"),
               "l2_cache_bytes": l2.get("l2_cache_bytes"),
               "l2_cache_source": l2.get("source"),
               "multi_processor_count": l2.get("multi_processor_count"),
               "compute_capability": l2.get("compute_capability")}

    doc["host"] = {"hostname": redact_hostname(platform.node(),
                                               keep=_keep_hostname()),
                   "hostname_redacted": not _keep_hostname(),
                   "machine": platform.machine(),
                   "cpu": cpu,
                   "gpu_numa": numa}
    doc["software"] = software
    doc["gpu"] = gpu_inv
    doc["state"] = state_q
    doc["l2_cache"] = l2

    # ---- 三个哈希 ----
    invariants = {"schema_version": SCHEMA_VERSION,
                  "gpu": gpu_inv,
                  "cpu": cpu,
                  "software": software}
    doc["invariants"] = invariants
    doc["env_hash"] = env_hash(invariants)
    doc["state_hash"] = state_hash(state_q)
    doc["state_captured_utc"] = _utc_now()
    q_lines, q_meta = (normalize_q(q_text) if q_text else ([], {}))
    doc["q_hash"] = _sha(q_lines) if q_text else None
    doc["q_hash_meta"] = {
        **q_meta,
        "driver_version": inv_q.get("driver_version"),
        "note": ("`kept` 塌下来就说明驱动改了标签名（哈希变了但语义没变）——"
                 "有它才能分辨「环境真变了」和「厂商改了字段名」"),
    }
    doc["hash_scheme"] = {
        "env_hash": ("不变量投影的 sha256：query 的非遥测字段 + -q 的板级标识 + "
                     "CPU/NUMA 拓扑 + 软件栈。**两张同型号卡是否同一台机器，看它。**"
                     "它才是**可复现性的判据**。"),
        "q_hash": ("`nvidia-smi -q` 全文的归一化哈希：**带层级路径**（实测 153 个叶子"
                   "标签里 28 个重名，`current` 一个就重 7 次）+ 剔除遥测 + **排序**。"
                   "排序是为了对输出顺序抖动免疫；纯数据行（进程列表）整块丢弃，"
                   "因为它们按 PID 排、每次都不一样。`q_hash_meta` 记着 kept/dropped，"
                   "用来分辨「环境真变了」与「厂商改了标签名」。"),
        "state_hash": ("遥测部分的 sha256。⚠️ **只用于比较两次采集的状态，"
                       "不是可复现性证明**：快照本身不稳定（power.draw 下一秒就变、"
                       "温度随负载爬）。相同的 state_hash 是好运，不同的也不说明谁错——"
                       "它的用途是**解释**差异，例如「一个冷卡空闲采的、一个满载后采的」。"),
    }
    doc["state_disclaimer"] = (
        "state_hash 是**状态快照**，不是复现证明：同值不代表可复现，异值也不代表出错。"
        "复现性判据是 env_hash。")
    doc["raw"] = {"nvidia_smi_q": q_text,
                  "nvidia_smi_q_normalized": "\n".join(q_lines),
                  "query_invariants": inv_q, "query_state": state_q}
    doc["collected_utc"] = _utc_now()
    return doc


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# 三、CLI：看一眼 / 落盘 / 比对两份指纹
# ---------------------------------------------------------------------------

def summarize(doc: dict) -> str:
    g = doc["gpu"]
    c = doc["host"]["cpu"]
    lines = [
        f"env_hash    {doc['env_hash']}",
        f"q_hash      {doc['q_hash']}",
        f"state_hash  {doc['state_hash']}",
        "",
        f"GPU         {g.get('name')}  (index {g.get('index')})",
        f"  uuid/serial      {g.get('uuid')} / {g.get('serial')}",
        f"  vbios / inforom  {g.get('vbios_version')} / {g.get('inforom_version') or g.get('inforom.img')}",
        f"  board / part     {g.get('board_id')} / {g.get('board_part_number')} / {g.get('gpu_part_number')}",
        f"  PDI / ECC对象    {g.get('gpu_pdi')} / {g.get('ecc_object')}",
        f"  ECC mode         {g.get('ecc.mode.current')} (pending {g.get('ecc.mode.pending')})",
        f"  L2 cache         {doc['l2_cache'].get('l2_cache_MiB')} MiB"
        f"   [{doc['l2_cache'].get('source')}]",
        f"  SM count / CC    {g.get('multi_processor_count')} / {g.get('compute_capability')}",
        f"  PCIe             gen{g.get('pcie.link.gen.max')} x{g.get('pcie.link.width.max')}"
        f"  ({g.get('pci.link_speed')})",
        f"  NUMA node        {g.get('pci.numa_node')}  local CPUs {g.get('pci.local_cpulist')}",
        f"  memory/clocks    {g.get('memory.total')} MiB / max SM {g.get('clocks.max.sm')} MHz",
        f"  power limits     {g.get('power.min_limit')}–{g.get('power.max_limit')} W"
        f" (default {g.get('power.default_limit')})",
        f"  mig/persist      {g.get('mig.mode.current')} / {g.get('persistence_mode')}",
        "",
        f"CPU         {c.get('model')}",
        f"  sockets/cores    {c.get('sockets')} / {c.get('cores_per_socket')}"
        f" (threads/core {c.get('threads_per_core')})   microcode {c.get('microcode')}",
        f"  NUMA nodes       "
        + "; ".join(f"{k}:{v.get('cpulist')}" for k, v in c.get("numa_nodes", {}).items()),
        "",
        f"软件栈      driver {doc['software'].get('driver_version')}"
        f"  CUDA {doc['software'].get('cuda_version')}"
        f"  torch {doc['software'].get('torch')}"
        f"  python {doc['software'].get('python')}",
    ]
    return "\n".join(lines)


def diff(a: dict, b: dict) -> list[str]:
    """两份指纹差在哪儿——**逐字段**列出，只报不变量（遥测差异不构成"环境不同"）。"""
    out = []
    if a.get("env_hash") == b.get("env_hash"):
        out.append("env_hash 相同：两份采集来自**同一环境**")
    else:
        out.append(f"env_hash 不同：{a.get('env_hash')} vs {b.get('env_hash')}")
    ia, ib = a.get("invariants", {}), b.get("invariants", {})

    def walk(pa: str, x, y):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                walk(f"{pa}.{k}" if pa else k, x.get(k), y.get(k))
        elif x != y:
            out.append(f"  {pa}: {x!r} → {y!r}")

    walk("", ia, ib)
    if a.get("state_hash") != b.get("state_hash"):
        out.append("（state_hash 也不同：两次采集的**状态**不一样——冷卡/空闲/满载）")
    return out


def q_stability(runner: Runner | None = None, runs: int = 2,
                gap_s: float = 1.0) -> dict:
    """诊断：连续打 N 次 `-q`，**逐行**找出归一化后仍然会变的那几行。

    为什么要有这个：把"q_hash 稳不稳"变成一个**可自测**的性质，而不是靠眼力。
    （第一版实现自认为稳，实际连续两次跑出不同的 q_hash —— 就是靠这个查出来的。）
    返回差值明细；`stable=False` 时 CLI 会非零退出。
    """
    import time as _time
    run: Runner = runner or _default_runner
    norm: list[list[str]] = []
    metas: list[dict] = []
    for i in range(max(2, runs)):
        rc, text, err = run(["nvidia-smi", "-q"])
        if rc != 0 or not text:
            return {"stable": None, "error": f"nvidia-smi -q 不可用（rc={rc}：{err[:80]}）"}
        lines, meta = normalize_q(text)
        norm.append(lines)
        metas.append(meta)
        if i + 1 < runs:
            _time.sleep(gap_s)
    a, b = norm[0], norm[-1]
    if a == b:
        return {"stable": True, "runs": runs, "lines": len(a),
                "meta": metas[-1],
                "note": "归一化后的规范行逐行一致 ⇒ q_hash 与输出顺序/时间无关"}
    ca, cb = Counter(a), Counter(b)
    return {"stable": False, "runs": runs,
            "only_in_first": sorted((ca - cb).elements())[:40],
            "only_in_second": sorted((cb - ca).elements())[:40],
            "n_only_first": sum((ca - cb).values()),
            "n_only_second": sum((cb - ca).values()),
            "meta": metas[-1],
            "note": ("这些行仍然会变 ⇒ 它们必须在 Q_VOLATILE_LABELS 里被剔掉，"
                     "或者归一化得还不够狠")}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = list(sys.argv[1:] if argv is None else argv)
    if "--q-stability" in args:
        res = q_stability(runs=3)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return 0 if res.get("stable") else 3
    if args and args[0] == "--diff":
        if len(args) < 3:
            print("用法：python -m casb.measurement.env --diff a.json b.json")
            return 2
        a = json.loads(Path(args[1]).read_text(encoding="utf-8-sig"))
        b = json.loads(Path(args[2]).read_text(encoding="utf-8-sig"))
        for ln in diff(a, b):
            print(ln)
        return 0
    doc = collect()
    print(summarize(doc))
    if "--json" in args:
        out = Path(args[args.index("--json") + 1])
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n[write] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
