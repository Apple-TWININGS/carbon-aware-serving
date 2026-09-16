"""环境指纹的判据测试 —— 全部**不需要 GPU**（注入假 runner）。

守的是什么
----------
`casb/measurement/env.py` 要回答一句话：**两份可复现 CSV 是不是同一台机器采的**。
它成立的前提是三个哈希各司其职：

  · `env_hash` 必须**随身份变**（ECC 开关、L2 大小、NUMA 挂点、VBIOS、板号…）
    —— 否则"两张同型号卡对不上"时查不出原因，这个工具就没用；
  · `env_hash` 必须**不随遥测动**（power.draw、温度、当前时钟…）
    —— 否则每次采集都不一样，哈希等于没有；
  · `state_hash` 反过来，必须随遥测动 —— 否则没法判断两次采集是否同一状态。

前两条方向相反，必须**双向**都有测试，否则「全过」可能只是规则没生效。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_env():
    """按路径加载 casb/measurement/env.py（避免依赖包安装状态）。"""
    spec = importlib.util.spec_from_file_location(
        "casb_env_under_test", ROOT / "casb" / "measurement" / "env.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["casb_env_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


ENV = _load_env()

# 一份"真机形状"的假输出：字段名/取值形态照 A800（driver 580.82.07 / CUDA 13.0）抄
Q_TEXT = """==============NVSMI LOG==============

Timestamp                                 : Tue Sep 15 16:33:32 2026
Driver Version                            : 580.82.07
CUDA Version                              : 13.0

Attached GPUs                             : 1
GPU 00000000:52:00.0
    Product Name                          : NVIDIA A800 80GB PCIe
    Product Brand                         : NVIDIA
    Product Architecture                  : Ampere
    Persistence Mode                      : Enabled
    Addressing Mode                       : None
    MIG Mode
        Current                           : Disabled
        Pending                           : Disabled
    Serial Number                         : 1324222042343
    GPU UUID                              : GPU-380fc06a-11f5-a50a-1108-5285953856a3
    GPU PDI                               : 0x260d5a816940152e
    Minor Number                          : 1
    VBIOS Version                         : 92.00.A4.00.0D
    MultiGPU Board                        : No
    Board ID                              : 0x5200
    Board Part Number                     : 900-21001-0030-100
    GPU Part Number                       : 20F5-873-A1
    Inforom Version
        Image Version                     : 1001.0235.00.01
        OEM Object                        : 2.0
        ECC Object                        : 6.16
    GSP Firmware Version                  : 580.82.07
    GPU Recovery Action                   : None
    ECC Mode
        Current                           : Disabled
        Pending                           : Disabled
    ECC Errors
        Volatile
            Single Bit ECC                : N/A
            Double Bit ECC                : N/A
        Aggregate
            Single Bit ECC                : N/A
            Double Bit ECC                : N/A
    Temperature
        GPU Current Temp                  : 41 C
        GPU T.Limit Temp                  : N/A
    Power Readings
        Power Management                  : Supported
        Power Draw                        : 48.44 W
        Power Limit                       : 300.00 W
    Clocks
        Graphics                          : 210 MHz
        SM                                : 210 MHz
        Memory                            : 405 MHz
    Utilization
        Gpu                               : 0 %
    PCI
        Tx Throughput                     : 400 KB/s
        Rx Throughput                     : 500 KB/s
        Max Payload Size                  : 256 B
    Processes
        Process ID                        : 12345
            Type                          : C
            Process Name                  : python
            Used GPU Memory               : 18000 MiB
    Fan Speed                             : N/A
    Performance State                     : P0
"""

# query 通道的字段取值（键=字段名，值=nvidia-smi 原样输出）
FIELDS: dict[str, str] = {
    "index": "0", "name": "NVIDIA A800 80GB PCIe",
    "uuid": "GPU-380fc06a-11f5-a50a-1108-5285953856a3",
    "serial": "1324222042343", "vbios_version": "92.00.A4.00.0D",
    "inforom.img": "1001.0235.00.01", "inforom.oem": "2.0",
    "pci.bus_id": "00000000:52:00.0", "pci.device_id": "0x20F510DE",
    "pci.sub_device_id": "0x179910DE",
    "pcie.link.gen.max": "4", "pcie.link.width.max": "16",
    "memory.total": "81920 MiB", "clocks.max.sm": "1410 MHz",
    "clocks.max.mem": "1512 MHz", "clocks.max.graphics": "1410 MHz",
    "power.default_limit": "300.00 W", "power.min_limit": "150.00 W",
    "power.max_limit": "300.00 W", "mig.mode.current": "Disabled",
    "mig.mode.pending": "Disabled", "persistence_mode": "Enabled",
    "compute_mode": "Default", "driver_version": "580.82.07",
    "accounting.mode": "Disabled", "ecc.mode.current": "Disabled",
    "ecc.mode.pending": "Disabled",
    # —— 以下全是**遥测** ——
    "power.draw": "48.44 W", "power.draw.instant": "48.44 W",
    "power.limit": "300.00 W", "power.management": "Supported",
    "temperature.gpu": "41", "temperature.gpu.tlimit": "[N/A]",
    "fan.speed": "[N/A]", "performance_state": "P0",
    "utilization.gpu": "0 %", "utilization.memory": "0 %",
    "clocks.current.sm": "210 MHz", "clocks.current.mem": "405 MHz",
    "clocks.current.graphics": "210 MHz", "memory.used": "0 MiB",
    "pcie.link.gen.current": "4", "pcie.link.width.current": "16",
    "clocks_throttle_reasons.active": "0x0000000000000001",
    "clocks_throttle_reasons.hw_thermal_slowdown": "Not Active",
    "retired_pages.pending": "[N/A]", "remapped_rows.pending": "No",
    "ecc.errors.uncorrected.volatile.total": "[N/A]",
    "ecc.errors.uncorrected.aggregate.total": "[N/A]",
    "ecc.errors.corrected.volatile.total": "[N/A]",
}

LSCPU = """Architecture:        x86_64
CPU(s):              112
Model name:          Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz
Thread(s) per core:  2
Core(s) per socket:  28
Socket(s):           2
NUMA node(s):        2
NUMA node0 CPU(s):   0-27,56-83
NUMA node1 CPU(s):   28-55,84-111
"""


class FakeSmi:
    """假 runner：按命令行内容返回罐装输出；可逐字段覆盖以测灵敏度。

    `q_variants` 给多次 `-q` 调用喂**不同的**输出（用来测 q_stability 诊断本身：
    必须能分辨"只变了遥测"与"变了不变量"）。
    """

    def __init__(self, fields: dict[str, str] | None = None,
                 q_text: str | None = None, l2: int | None = None,
                 version_rc: int = 0, q_variants: list[str] | None = None):
        self.fields = dict(FIELDS if fields is None else fields)
        self.q_text = Q_TEXT if q_text is None else q_text
        self.l2 = 1 << 25 if l2 is None else l2          # 32 MiB
        self.version_rc = version_rc
        self.q_variants = q_variants
        self._q_call = 0

    def __call__(self, cmd, **kw):
        if not isinstance(cmd, (list, tuple)):
            return None, "", "bad cmd"
        head = Path(str(cmd[0])).name
        if head == "nvidia-smi":
            if "--version" in cmd:
                return self.version_rc, "nvidia-smi 580.82.07\n", ""
            if "-q" in cmd:
                if self.q_variants:
                    out = self.q_variants[self._q_call % len(self.q_variants)]
                    self._q_call += 1
                    return 0, out, ""
                return 0, self.q_text, ""
            for a in cmd:
                if str(a).startswith("--query-gpu="):
                    want = str(a).split("=", 1)[1].split(",")
                    if all(w in self.fields for w in want):
                        return 0, ",".join(self.fields[w] for w in want) + "\n", ""
                    return 1, "", "Field not valid"
            return 1, "", "unknown"
        if head.startswith("python") or head.endswith(".exe") or "python" in head:
            code = " ".join(str(c) for c in cmd[1:])
            if "get_device_properties" in code:
                return 0, json.dumps({"l2": self.l2, "sm": 108, "cc": "8.0",
                                      "total": 80 * 2**30}) + "\n", ""
            if "torch.__version__" in code:
                return 0, "2.8.0+cu128 12.8\n", ""
            return 1, "", "no torch"
        if head == "lscpu":
            return 0, LSCPU, ""
        return None, "", "not found"


def _doc(**kw) -> dict:
    return ENV.collect(FakeSmi(**kw))


def _set(doc: dict, section: str, key: str, value) -> None:
    """改 `invariants[section][key]`。

    ⚠️ `key` 里**可以带点**（如 `ecc.mode.current`）——invariants 是**扁平**的
    "点分键"字典（照抄 nvidia-smi 的字段名，便于与原输出对照），不是嵌套结构。
    第一版按点分拆路径，于是 `gpu.ecc.mode.current` 直接 KeyError。
    """
    doc["invariants"][section][key] = value


# ---------------------------------------------------------------------------
# 一、确定性
# ---------------------------------------------------------------------------

def test_same_machine_gives_same_env_hash() -> None:
    a, b = _doc(), _doc()
    assert a["env_hash"] == b["env_hash"]
    assert a["q_hash"] == b["q_hash"]
    assert a["state_hash"] == b["state_hash"]


def test_no_gpu_degrades_without_fabricating() -> None:
    """没有 nvidia-smi 时必须如实降级：不崩、不编数字、仍给出可用的哈希。"""
    doc = ENV.collect(FakeSmi(version_rc=127))
    assert doc["gpu_available"] is False
    assert doc["q_hash"] is None
    assert doc["gpu"]["uuid"] is None and doc["gpu"]["serial"] is None
    assert doc["gpu"]["l2_cache_bytes"] is None
    assert "不可用" in doc["sources"]["nvidia-smi"]
    assert len(doc["env_hash"]) == 64          # CPU/软件栈那部分照算


# ---------------------------------------------------------------------------
# 二、遥测**不得**影响 env_hash（方向一）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("field,val", [
    ("power.draw", "287.11 W"),
    ("temperature.gpu", "73"),
    ("clocks.current.sm", "1410 MHz"),
    ("utilization.gpu", "99 %"),
    ("memory.used", "18000 MiB"),
    ("ecc.errors.corrected.volatile.total", "17"),
    ("clocks_throttle_reasons.hw_thermal_slowdown", "Active"),
])
def test_telemetry_does_not_move_env_hash(field: str, val: str) -> None:
    base = _doc()
    changed = _doc(fields={**FIELDS, field: val})
    assert changed["env_hash"] == base["env_hash"], \
        f"遥测字段 {field} 动了 env_hash —— 那它每次采集都会变，等于没有"
    assert changed["state_hash"] != base["state_hash"], \
        f"遥测字段 {field} 改了但 state_hash 没动 —— 那没法判断两次采集的状态"


def test_state_fields_are_not_in_invariants() -> None:
    """反向保证：遥测字段根本不该出现在 invariants 里。

    否则将来有人把某个遥测字段挪进 INVARIANT_QUERY_FIELDS，上面那条参数化测试
    会因为「值没变」而恰好通过。
    """
    inv_dump = json.dumps(_doc()["invariants"], ensure_ascii=True)
    for f in ENV.STATE_QUERY_FIELDS:
        assert f'"' + f + '"' not in inv_dump, f"遥测字段 {f} 出现在了 invariants 里"


# ---------------------------------------------------------------------------
# 三、身份字段**必须**影响 env_hash（方向二 —— 老姚那一刀）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dotted,newval,why", [
    ("ecc.mode.current", "Enabled", "ECC 开关不同 ⇒ 同型号也不是同一台"),
    ("l2_cache_bytes", 1 << 26, "L2 大小不同"),
    ("pci.numa_node", 1, "GPU 挂在不同 NUMA node —— 最常见的真因"),
    ("vbios_version", "92.00.A4.00.0E", "VBIOS 不同"),
    ("board_id", "0x5300", "板号不同"),
    ("board_part_number", "900-21001-0040-100", "料号不同"),
    ("gpu_pdi", "0xdeadbeef", "PDI（单卡唯一）不同"),
    ("ecc_object", "6.17", "ECC 对象版本不同"),
    ("inforom_version", "1001.0235.00.02", "Inforom 版本不同"),
    ("pcie.link.width.max", 8, "链路宽度 x16 vs x8"),
    ("clocks.max.sm", 1300, "最大 SM 时钟不同"),
    ("memory.total", 40960, "显存不同"),
    ("serial", "1324222042999", "序列号不同"),
    ("mig.mode.current", "Enabled", "MIG 模式不同"),
])
def test_identity_change_moves_env_hash(dotted: str, newval, why: str) -> None:
    base = _doc()
    other = _doc()
    _set(other, "gpu", dotted, newval)
    assert ENV.env_hash(other["invariants"]) != base["env_hash"], (
        f"gpu.{dotted} 改成 {newval!r} 后 env_hash **没变** —— {why}，"
        f"而这正是「两张同型号卡对不上」时要靠它查出来的东西")


@pytest.mark.parametrize("section,dotted,newval,why", [
    ("software", "cuda_version", "12.4", "CUDA 不同"),
    ("software", "driver_version", "580.82.08", "驱动不同"),
    ("software", "torch", "2.7.0+cu126", "torch 不同"),
    ("cpu", "microcode", "0xd00038a", "CPU 微码不同"),
    ("cpu", "numa_nodes", {"node0": {"cpulist": "0-55"}, "node1": {"cpulist": "56-111"}},
     "NUMA 切分不同"),
])
def test_host_identity_change_moves_env_hash(section: str, dotted: str, newval,
                                            why: str) -> None:
    base = _doc()
    other = _doc()
    _set(other, section, dotted, newval)
    assert ENV.env_hash(other["invariants"]) != base["env_hash"], \
        f"{section}.{dotted} 改成 {newval!r} 后 env_hash 没变 —— {why}"


def test_gpu_numa_node_is_actually_in_the_hash() -> None:
    """NUMA 挂点必须在 invariants 里，且**从 sysfs 用归一化后的 BDF 读**。"""
    doc = _doc()
    assert "pci.numa_node" in doc["invariants"]["gpu"], "NUMA 挂点没进哈希"
    assert "pci.local_cpulist" in doc["invariants"]["gpu"]


def test_bdf_is_normalized_for_sysfs() -> None:
    """`00000000:52:00.0` → `0000:52:00.0`；不归一化的话 sysfs 永远找不到。"""
    assert ENV.normalize_bdf("00000000:52:00.0") == "0000:52:00.0"
    assert ENV.normalize_bdf("0000:52:00.0") == "0000:52:00.0"
    assert ENV.normalize_bdf("") == ""
    # 归一化后才有可能查到 NUMA —— 本机（非 A800）查不到就如实为 None
    got = ENV._gpu_numa("00000000:52:00.0")
    assert got["bdf_sysfs"] == "0000:52:00.0"


# ---------------------------------------------------------------------------
# 四、归一化：同一台机器的不同写法必须得到同一个哈希
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spelling", ["[N/A]", "N/A", "n/a", "", "None", "  [N/A] "])
def test_null_spellings_normalize_to_the_same_hash(spelling: str) -> None:
    """同一台机器的**同一个空值**，两条通道写法不同时也必须哈希相同。

    ⚠️ 基线必须是"空值"而不是真值：`--query-gpu` 写 `[N/A]`、`-q` 写 `N/A`、
    有些字段直接空串。若归一化没做，同一台机器会因通道不同而哈希分家。
    （第一版拿真值当基线，于是正确地失败了——但那是测试写错，不是归一化错。）
    """
    base = _doc(fields={**FIELDS, "vbios_version": "[N/A]"})
    other = _doc(fields={**FIELDS, "vbios_version": spelling})
    assert other["env_hash"] == base["env_hash"], \
        f"`{spelling}` 与 `[N/A]` 没被归一成同一个值"
    assert other["invariants"]["gpu"]["vbios_version"] is None


def test_pure_functions_normalize_scalars() -> None:
    assert ENV._norm_scalar("300.00 W") == 300
    assert ENV._norm_scalar("1410 MHz") == 1410
    assert ENV._norm_scalar("[N/A]") is None
    assert ENV._norm_scalar("0x20F510DE") == "0x20f510de"      # 统一小写
    assert ENV._norm_scalar("Ampere") == "Ampere"


# ---------------------------------------------------------------------------
# 五、q_hash：覆盖「全字段」但剔除遥测
# ---------------------------------------------------------------------------

def test_q_hash_ignores_telemetry_but_keeps_identity() -> None:
    q2 = Q_TEXT.replace("Power Draw                        : 48.44 W",
                        "Power Draw                        : 287.11 W") \
              .replace("GPU Current Temp                  : 41 C",
                       "GPU Current Temp                  : 73 C") \
              .replace("SM                                : 210 MHz",
                       "SM                                : 1410 MHz")
    assert ENV.q_hash(q2) == ENV.q_hash(Q_TEXT), "遥测改了但 q_hash 变了"


def test_q_hash_moves_on_identity_change() -> None:
    q2 = Q_TEXT.replace("Current                           : Disabled",
                        "Current                           : Enabled", 1)
    assert ENV.q_hash(q2) != ENV.q_hash(Q_TEXT), \
        "ECC Mode 从 Disabled 改成 Enabled，q_hash 必须变"


def test_strip_keeps_invariants_and_drops_telemetry() -> None:
    lines, meta = ENV.normalize_q(Q_TEXT)
    s = "\n".join(lines)
    # 规范行是**小写 + 带层级路径**的（`gpu 00000000/vbios version = …`）
    for keep in ("vbios version", "board part number", "serial number",
                 "gpu pdi", "ecc object", "inforom version",
                 "ecc mode/current", "mig mode/current"):
        assert keep in s, f"不变量 {keep} 被误删了"
    for drop in ("power draw", "gpu current temp", "fan speed",
                 "performance state", "timestamp"):
        assert drop not in s, f"遥测 {drop} 没被剔除，q_hash 会每次都变"
    assert lines == sorted(lines), "规范行必须**排序**（对输出顺序抖动免疫）"
    assert meta["sorted"] is True and meta["hierarchical"] is True
    assert meta["kept"] > 0 and meta["dropped_volatile"] > 0


def _reorder_gpu_sections(text: str) -> str:
    """把 GPU 底下 4 空格缩进的**节整体重排**（模拟 `-q` 输出顺序抖动）。"""
    head, sections, cur = [], [], None
    for ln in text.splitlines():
        if ln.startswith("    ") and not ln.startswith("        ") and ln.strip():
            if cur is not None:
                sections.append(cur)
            cur = [ln]
        elif cur is not None:
            cur.append(ln)
        else:
            head.append(ln)
    if cur:
        sections.append(cur)
    sections = sections[1:] + sections[:1]      # 首节挪到末尾
    return "\n".join(head + [x for sec in sections for x in sec])


def test_q_hash_is_invariant_to_output_order() -> None:
    """⭐ 审稿人点名的第一条：`-q` 的**节顺序**可能抖，哈希不能跟着抖。"""
    shuffled = _reorder_gpu_sections(Q_TEXT)
    assert shuffled != Q_TEXT, "测试自身失效：没真的重排"
    assert ENV.q_hash(shuffled) == ENV.q_hash(Q_TEXT), (
        "节顺序一变 q_hash 就变 —— 那这个哈希对顺序抖动毫无免疫力，等于不可用")


def test_q_hash_ignores_the_processes_block() -> None:
    """⭐ 实测发现的更严重那条：进程行按 **PID** 排，留着必然每次都变。

    空闲机器上进程块是空的（三轮探针全都是 0 行）——**恰恰在有进程运行时才炸**。
    """
    proc = ("    Processes\n"
            "        GPU instance ID                  : N/A\n"
            "        Compute instance ID              : N/A\n"
            "        Process ID                       : 12345\n"
            "            Type                          : C\n"
            "            Process Name                  : python\n"
            "            Used GPU Memory               : 18000 MiB\n")
    a = Q_TEXT + proc
    b = Q_TEXT + proc.replace("12345", "99999").replace("18000", "1234")
    assert ENV.q_hash(a) == ENV.q_hash(b), \
        "进程块进了 q_hash —— 只要机器上有进程在跑，这个哈希就每次都变"
    # 没有 `Processes` 节头的写法（有的驱动直接列数据行）也必须被丢
    bare = Q_TEXT + "        12345      python            18000MiB\n"
    bare2 = Q_TEXT + "        99999      python             1234MiB\n"
    assert ENV.q_hash(bare) == ENV.q_hash(bare2), \
        "无冒号的数据行没被丢掉"


def test_q_hash_distinguishes_a_duplicated_label() -> None:
    """实测：153 个叶子标签里 **28 个重名**，`current` 一个就重 7 次。

    不带层级路径的话，`MIG Mode/Current` 与 `ECC Mode/Current` 会撞成同一行。
    """
    lines, _m = ENV.normalize_q(Q_TEXT)
    s = "\n".join(lines)
    assert "mig mode/current" in s and "ecc mode/current" in s, \
        "规范行没带层级路径 ⇒ 重名标签分不开"
    a = Q_TEXT
    b = Q_TEXT.replace("    MIG Mode\n        Current                           : Disabled",
                       "    MIG Mode\n        Current                           : Enabled")
    assert b != a, "测试自身失效：没改成 MIG 的那一行"
    assert ENV.q_hash(a) != ENV.q_hash(b), \
        "只改了 MIG 的 Current，q_hash 却没变 ⇒ 重名标签把变化吃掉了"


def test_q_hash_meta_is_recorded_and_explains_a_shrinking_projection() -> None:
    doc = _doc()
    m = doc["q_hash_meta"]
    assert m["kept"] > 0 and m["dropped_volatile"] > 0
    assert m["sorted"] is True and m["hierarchical"] is True
    assert m["driver_version"] == "580.82.07", "要记驱动版本，好解释哈希为何变"
    assert "塌下来" in m["note"]


def test_q_hash_ignores_pcie_throughput_counters() -> None:
    """⭐ 真机上抓到的泄漏：`pci/tx throughput` 是活遥测。

    第一版归一化"自认为剔干净了"，结果连续两次跑出**不同的 q_hash**；
    逐行查出差的就是 `tx throughput = 400 KB/s` vs `600 KB/s`。
    这条测试把它钉住（`--q-stability` 是查它的工具，见下）。
    """
    a = Q_TEXT
    b = Q_TEXT.replace("Tx Throughput                     : 400 KB/s",
                       "Tx Throughput                     : 600 KB/s")
    assert b != a
    assert ENV.q_hash(a) == ENV.q_hash(b), \
        "PCIe 吞吐计数器进了 q_hash —— 它在空闲卡上都会自己变"


def test_q_stability_diagnostic_passes_on_pure_telemetry_churn() -> None:
    """诊断在"只变了遥测"时必须判稳（否则它会天天误报）。"""
    a = Q_TEXT
    b = (Q_TEXT.replace("48.44 W", "287.11 W")
              .replace("GPU Current Temp                  : 41 C",
                       "GPU Current Temp                  : 73 C")
              .replace("Tx Throughput                     : 400 KB/s",
                       "Tx Throughput                     : 600 KB/s")
              .replace("Process ID                        : 12345",
                       "Process ID                        : 99999")
              .replace("Timestamp                                 : Tue Sep 15 16:33:32 2026",
                       "Timestamp                                 : Tue Sep 15 19:07:01 2026"))
    res = ENV.q_stability(FakeSmi(q_variants=[a, b, a]), runs=3, gap_s=0.0)
    assert res["stable"] is True, f"诊断误报不稳：{res}"


def test_q_stability_diagnostic_detects_an_invariant_leak() -> None:
    """**反向对照**：若归一化漏掉了某个会变的字段，诊断必须抓住它。

    否则「诊断说稳」可能只是因为它什么都没查。
    """
    a = Q_TEXT
    b = Q_TEXT.replace("VBIOS Version                         : 92.00.A4.00.0D",
                       "VBIOS Version                         : 92.00.A4.00.0E")
    res = ENV.q_stability(FakeSmi(q_variants=[a, b]), runs=2, gap_s=0.0)
    assert res["stable"] is False, f"漏了会变的字段却没报：{res}"
    assert any("vbios" in ln.lower() for ln in res["only_in_first"]
               + res["only_in_second"]), f"没指出是哪一行：{res}"


def test_state_hash_carries_an_explicit_disclaimer() -> None:
    """⭐ 审稿人点名的第二条：`state_hash` **不能当可复现性证明**。

    快照本身不稳定（power.draw 下一秒就变）。这条说明必须同时出现在
    产物字段、hash_scheme 与函数 docstring 里——否则谁拿去当证明，我拦不住。
    """
    doc = _doc()
    joined = (doc["hash_scheme"]["state_hash"] + " " + doc["state_disclaimer"]
              + " " + (ENV.state_hash.__doc__ or ""))
    assert "不是可复现性证明" in joined, "缺了「不能当复现证明」的说明"
    assert "env_hash" in joined, "必须指明可复现性的判据是 env_hash"
    assert doc.get("state_captured_utc"), "状态快照必须带采集时刻"
    assert "可复现性的判据" in doc["hash_scheme"]["env_hash"], \
        "env_hash 的文案必须自称「可复现性的判据」，把话说死"


def test_q_hash_is_none_without_gpu() -> None:
    assert _doc(version_rc=127)["q_hash"] is None


# ---------------------------------------------------------------------------
# 六、diff：能指出差在哪个字段
# ---------------------------------------------------------------------------

def test_diff_points_at_the_differing_field() -> None:
    a = _doc()
    b = _doc(fields={**FIELDS, "ecc.mode.current": "Enabled"})
    _set(b, "gpu", "ecc.mode.current", "Enabled")
    lines = ENV.diff(a, b)
    assert any("env_hash 不同" in ln for ln in lines)
    assert any("ecc.mode.current" in ln and "Enabled" in ln for ln in lines), \
        f"diff 没指出是哪个字段不同：{lines}"
    assert "同一环境" in ENV.diff(a, _doc())[0]


def test_summarize_runs_and_mentions_the_key_fields() -> None:
    txt = ENV.summarize(_doc())
    for token in ("env_hash", "ECC mode", "L2 cache", "NUMA node", "PCIe",
                  "board", "Xeon"):
        assert token in txt, f"摘要里缺少 {token}"


# ---------------------------------------------------------------------------
# 七、接线守卫：指纹必须真的进到 MANIFEST（否则模块再好也没用）
# ---------------------------------------------------------------------------

def test_collect_16s_wires_the_fingerprint_into_the_manifest() -> None:
    """`collect_16s.py` 必须把指纹写进 MANIFEST 并落 ENV.json。

    这是**接线**守卫（静态），不是行为测试——行为由上面的假 runner 测试覆盖。
    它拦的是"有一天有人把这几行删了/重构掉了"，那会让本工具静默失效。
    """
    src = (ROOT / "scripts" / "collect_16s.py").read_text(encoding="utf-8")
    assert "from casb.measurement.env import" in src, "不 import 指纹模块了"
    for key in ('"env_hash"', '"q_hash"', '"state_hash"',
                '"invariants"', '"state"', '"full_fingerprint"'):
        assert key in src, f"MANIFEST 的 environment 里少了 {key}"
    assert '"ENV.json"' in src, "没有写出 ENV.json（原始 dump 就没地方放了）"
    assert 'SCHEMA_VERSION = "1.1"' in src, (
        "MANIFEST 结构变了（新增 environment 字段与 ENV.json）必须升 schema_version，"
        "否则消费方不知道要不要重解析")


def test_e2e_smoke_fixture_stays_in_sync() -> None:
    """复刻 fixture 的那个脚本也必须带指纹且 schema 一致。

    `scripts/_e2e_smoke.py` 自称"复刻 collect_16s 逻辑"——复刻者漂移正是本仓库
    反复栽过的坑（文档/数字跟着旧常量走）。所以它的 schema 必须与真产物一致。
    """
    src = (ROOT / "scripts" / "_e2e_smoke.py").read_text(encoding="utf-8")
    assert '"schema_version": "1.1"' in src, "fixture 的 schema 又落后于真产物了"
    assert "casb.measurement.env" in src and '"ENV.json"' in src, \
        "fixture 没有环境指纹，会与真产物结构不一致"


# ---------------------------------------------------------------------------
# 匿名化纪律：hostname 默认脱敏
#
# 为什么这是一条**测试**而不只是隐私偏好：`ENV.json` 会被 .gitignore 显式放行
# 而入库（见 tests/test_gitignore_contract.py），而 platform.node() 在本机是
# `OSS-EXAMPLE` 这类名字 —— 它同时暴露机构命名习惯与用户名。投稿期双盲评审
# 若按图索骥，匿名性就没了。
#
# ⚠️ 关键：hostname **不参与任何哈希**（env_hash 只由 invariants 投影而来），
# 所以脱敏不影响「两份采集是否同一环境」这个判据。既然判据不依赖它，
# 明文就只有身份风险、没有收益。
# ---------------------------------------------------------------------------

def test_redact_hostname_hides_plaintext():
    from casb.measurement.env import redact_hostname
    out = redact_hostname("OSS-EXAMPLE")
    assert out is not None
    assert "WANGX37" not in out and "OSS" not in out
    assert out.startswith("host-")


def test_redact_hostname_is_deterministic():
    """同一台机器必须给出同一个脱敏名——否则它就失去了「是不是同一台机器」的用途。"""
    from casb.measurement.env import redact_hostname
    a = redact_hostname("OSS-EXAMPLE")
    b = redact_hostname("OSS-EXAMPLE")
    assert a == b
    assert a != redact_hostname("OTHER-HOST")


def test_redact_hostname_handles_missing():
    from casb.measurement.env import redact_hostname
    assert redact_hostname(None) is None
    assert redact_hostname("") is None


def test_redact_hostname_opt_out_is_explicit():
    """保留明文只能靠显式开关（仅供本机自查，不得入库）。"""
    from casb.measurement.env import redact_hostname
    assert redact_hostname("OSS-EXAMPLE", keep=True) == "OSS-EXAMPLE"


def test_collect_redacts_by_default(monkeypatch):
    """端到端：collect() 落盘的 host.hostname 默认不含明文。"""
    import casb.measurement.env as E
    monkeypatch.delenv("CASB_KEEP_HOSTNAME", raising=False)
    doc = E.collect(runner=lambda *a, **k: (1, "", "no gpu"))
    host = doc["host"]["hostname"]
    assert host is None or host.startswith("host-"), f"明文 hostname 泄漏：{host!r}"
    assert doc["host"]["hostname_redacted"] is True


def test_collect_opt_in_keeps_plaintext(monkeypatch):
    import casb.measurement.env as E
    monkeypatch.setenv("CASB_KEEP_HOSTNAME", "1")
    doc = E.collect(runner=lambda *a, **k: (1, "", "no gpu"))
    assert doc["host"]["hostname_redacted"] is False


def test_redaction_does_not_change_env_hash(monkeypatch):
    """脱敏**不得**改变可复现性判据——env_hash 与 hostname 无关。"""
    import casb.measurement.env as E
    monkeypatch.delenv("CASB_KEEP_HOSTNAME", raising=False)
    a = E.collect(runner=lambda *a, **k: (1, "", "no gpu"))
    monkeypatch.setenv("CASB_KEEP_HOSTNAME", "1")
    b = E.collect(runner=lambda *a, **k: (1, "", "no gpu"))
    assert a["env_hash"] == b["env_hash"]
