"""守卫「远端脚本写出的产物」与「本地分析脚本读的键」之间的契约。

存在理由（真机事故，第二次同类）
--------------------------------
`remote/repeat_and_ci.py` 读闭环产物时写的是 `d.get("projected_corrected", {})`，
而 `remote/serve_closed_loop.py` 写出的是 `{"measured": …, "projected": …}`
——**该键从不存在**，于是拿到空 dict，在真 A800 上第二次跑实验时抛
`KeyError('E_active_J')`。上一次同类事故是关键字参数名不匹配
（见 `tests/test_call_signatures.py`）。

两次都是「只有真机才会走到」的路径，dry-run 与离线测试都覆盖不到，
而每一次都要烧一次实例开机。这类契约是**纯静态可见**的：
分析脚本需要的键，写产物的一方必须真的写出过。

为什么用手工维护的契约表，而不是自动提取
------------------------------------------
自动提取（把 reader 里所有 `.get("x")`/`["x"]` 都当成契约）会误报一大片：
reader 也会在自己构造的派生 dict 上取值，还会取 matplotlib 的 rcParams 键
（`font.sans-serif` 之类）。实测噪声比信号多。因此这里只登记**关键键**——
缺了就会硬崩（KeyError / 拒绝加载）的那些，由人工在新增字段时同步。

新增产物字段时的做法：如果分析脚本对某个键是**必需**的，就把它加进下面对应的表里。
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# (写产物的一方, 读它的一方, 读方**必需**的键)
CONTRACTS: list[tuple[str, str, list[str]]] = [
    ("remote/serve_closed_loop.py", "remote/repeat_and_ci.py",
     ["measured", "projected", "E_total_J", "E_active_J", "E_idle_J",
      "on_real_s", "tokens_served", "carbon_mean", "horizon_h", "cycles",
      "compression"]),
    ("remote/repeat_and_ci.py", "eval/uncertainty.py",
     ["model", "started_utc", "session_id", "sampling_hz", "n_repeats",
      "seed", "order", "rows", "calibration"]),
    ("remote/sweep_load_regime.py", "eval/sigma_curve.py",
     ["rows", "measurements", "p_idle_W", "lam_target"]),
    ("remote/measure_node_power.py", "eval/node_power_report.py",
     ["rows", "meters_used", "phases"]),
    ("remote/serve_vllm_levers.py", "eval/vllm_lever_summary.py",
     ["rows"]),
]


def _writes_key(writer_src: str, key: str) -> bool:
    """写方源码里是否出现过该键（作为字符串字面量）。"""
    return bool(re.search(rf"""["']{re.escape(key)}["']""", writer_src))


@pytest.mark.parametrize("writer,reader,keys", CONTRACTS,
                         ids=[f"{w.split('/')[-1]}->{r.split('/')[-1]}"
                              for w, r, _ in CONTRACTS])
def test_reader_keys_are_written_by_the_producer(
        writer: str, reader: str, keys: list[str]) -> None:
    w, r = ROOT / writer, ROOT / reader
    if not (w.exists() and r.exists()):
        pytest.skip(f"{writer} 或 {reader} 不在本机")
    wsrc = w.read_text(encoding="utf-8")
    missing = [k for k in keys if not _writes_key(wsrc, k)]
    assert not missing, (
        f"{reader} 需要 {writer} 产出的这些键，但写方源码里找不到：{missing}\n"
        f"（缺了会在真机上硬崩，而 dry-run 覆盖不到——这正是 2026-09 连烧两次实例的原因）")


def test_contract_checker_would_catch_the_known_bug() -> None:
    """反向对照：当年那个键名不匹配必须被这条规则抓出来。

    否则「全部通过」可能只是因为这些键恰好到处都是。
    """
    writer_like = '{"measured": 1, "projected": {"E_active_J": 2}}'
    assert _writes_key(writer_like, "projected")
    assert not _writes_key(writer_like, "projected_corrected"), \
        "检查器把不存在的键判成存在，反向对照失效"
