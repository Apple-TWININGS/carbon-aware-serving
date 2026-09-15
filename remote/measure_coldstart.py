#!/usr/bin/env python3
"""Scale-to-zero 的冷启动代价：σ→1 这条路到底要付多少。

为什么这是决定性的
------------------
`eval/shiftability.py` 证明：时间灵活性的实际节省 = 碳强度空间(35%) × 可搬移份额 σ。
而当前所有配置的 σ 都 < 0.4%，因为**只有活跃期可搬移，standby 一直通电**。

要让 σ→1，必须把 standby 本体也门控掉——即真正把实例释放（scale-to-zero），
在低碳窗口重新拉起。代价就是**冷启动**：

    T_cold  = 进程启动 → 可服务
    E_cold  = 这段时间的额外能量

本脚本测两种冷启动：
  warm  —— 模型权重已在 page cache 中（同机连续拉起）
  cold  —— 已 drop_caches，权重需从磁盘读

两者差别很大，而 scale-to-zero 在真实部署里遇到的是 cold（实例被回收后磁盘缓存
通常也已失效）。只报 warm 会严重低估代价，因此两者都测。

由此可以算出**盈亏平衡**：给定灵活性预算 D 与到达率 λ，一个 ON 窗口至少要多长，
冷启动才摊得回来。
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import threading
import time
from pathlib import Path
import sys

T_START = time.time()
QUERY = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"]


class Sampler:
    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()

    def _loop(self):
        while not self._stop.is_set():
            try:
                v = float(subprocess.run(QUERY, capture_output=True, text=True,
                                         timeout=5).stdout.strip().splitlines()[0])
                self.samples.append((time.time(), v))
            except Exception:
                pass
            time.sleep(self.interval)

    def start(self):
        self._stop.clear()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self._stop.set()

    def energy(self, t0: float, floor_W: float = 45.67) -> tuple[float, float]:
        """返回 (总焦耳, 超出地板的额外焦耳)。

        地板默认值与 canonical.POWER_STATES_W["floor_W"] 一致；此前写 48.53，
        是另一次测量会话的值，偏高 2.86 W。由 test_remote_floor_constants 守卫。
        """
        pts = [(t, v) for t, v in self.samples if t >= t0]
        if len(pts) < 2:
            return float("nan"), float("nan")
        tot = sum(0.5 * (a[1] + b[1]) * (b[0] - a[0]) for a, b in zip(pts, pts[1:]))
        span = pts[-1][0] - pts[0][0]
        return tot, tot - floor_W * span


def drop_caches() -> str:
    try:
        r = subprocess.run(["sync"], capture_output=True, timeout=60)
        with open("/proc/sys/vm/drop_caches", "w") as fh:
            fh.write("3\n")
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"fail: {e}"


def one_run(model: str, sampler: Sampler, do_drop: bool) -> dict:
    t0 = time.time()
    dropped = drop_caches() if do_drop else "skipped"
    sampler.start()
    marks = {"t_after_drop": time.time()}

    import torch
    torch.zeros(1, device="cuda:0")
    torch.cuda.synchronize()
    marks["t_context"] = time.time()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    marks["t_tokenizer"] = time.time()

    m = AutoModelForCausalLM.from_pretrained(
        model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    m.eval()
    torch.cuda.synchronize()
    marks["t_model"] = time.time()

    enc = tok("hello", return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        m.generate(**enc, max_new_tokens=1, do_sample=False,
                   pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    marks["t_first_token"] = time.time()
    sampler.stop()
    time.sleep(0.3)

    tot, extra = sampler.energy(t0)
    keys = ["t_after_drop", "t_context", "t_tokenizer", "t_model", "t_first_token"]
    phases = {k: marks[k] - t0 for k in keys}
    return {"mode": "cold" if do_drop else "warm",
            "drop_caches": dropped,
            "phases_s": phases,
            "t_cold_s": phases["t_first_token"],
            "E_total_J": tot, "E_extra_J": extra}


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/coldstart.json")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    sampler = Sampler()
    results = []
    for i in range(args.runs):
        for do_drop in (False, True):
            r = one_run(args.model, sampler, do_drop)
            r["run"] = i
            results.append(r)
            print(f"[{r['mode']:<4} #{i}] T_cold={r['t_cold_s']:>6.2f}s  "
                  f"E_extra={r['E_extra_J']:>8.1f} J  "
                  f"(context {r['phases_s']['t_context']:.2f}s, "
                  f"model {r['phases_s']['t_model'] - r['phases_s']['t_tokenizer']:.2f}s)  "
                  f"drop={r['drop_caches']}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "runs": results},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[write] {out}", flush=True)

    print("\n" + "=" * 76)
    print("汇总")
    print("=" * 76)
    print(f"{'模式':>6}{'T_cold s':>11}{'E_extra J':>12}{'分解':>30}")
    summary = {}
    for mode in ("warm", "cold"):
        rs = [r for r in results if r["mode"] == mode]
        if not rs:
            continue
        t = statistics.median(r["t_cold_s"] for r in rs)
        e = statistics.median(r["E_extra_J"] for r in rs)
        summary[mode] = {"T_cold_s": t, "E_extra_J": e}
        ph = rs[0]["phases_s"]
        detail = (f"ctx {ph['t_context']:.2f}s / "
                  f"tok {ph['t_tokenizer'] - ph['t_context']:.2f}s / "
                  f"model {ph['t_model'] - ph['t_tokenizer']:.2f}s")
        print(f"{mode:>6}{t:>11.2f}{e:>12.1f}{detail:>30}")

    print("\n" + "=" * 76)
    print("盈亏平衡：一个 ON 窗口至少要多长，冷启动才摊得回来")
    print("=" * 76)
    print("  判据：窗口内省下的碳 > 冷启动付出的碳")
    print("  省下的碳 = (c̄ − c*) · P_active · t_on / 3.6e6")
    print("  付出的碳 = c* · E_cold / 3.6e6")
    print("  → t_on > E_cold · c* / [(c̄ − c*) · P_active]\n")
    # ⚠️ 这里曾写死 c̄=125.1 / c*=81.3 / P_active=296.52 / thr=6651.5 —— 那些是
    # **一张 A800 的测量值**。本脚本是测量脚本，输出却嵌着另一台机器的数字：
    # 换卡运行，打印出来的「判据」就是错的，而且看不出来。
    # 现在改为从碳轨迹与 sweep 产物实际读取；读不到就明说，不再假装是算出来的。
    c_bar, p_active, thr = None, None, None
    try:
        import csv as _csv
        from pathlib import Path as _P
        trace = _P(__file__).with_name("uk_2024_full.csv")
        if trace.exists():
            with trace.open(encoding="utf-8-sig", newline="") as fh:
                vals = [float(r["carbon_intensity_gco2_kwh"]) for r in _csv.DictReader(fh)]
            c_bar = sum(vals) / len(vals)
            # 24h 灵活性的 c*：取任意长度足够小的窗口的最小均值 → 简化为全轨迹下四分位
            c_s = sorted(vals)[len(vals) // 20]
        else:
            c_s = None
        sweep = _P(__file__).with_name("audit_ext.json")
        if sweep.exists():
            import json as _json
            rows = [r for r in _json.loads(sweep.read_text(encoding="utf-8"))["rows"]
                    if r.get("kind") == "batch" and r.get("dtype") == "bfloat16"]
            if rows:
                top = max(rows, key=lambda r: r["batch"])
                p_active, thr = float(top["load_W"]), float(top["tok_per_s"])
    except Exception as e:  # noqa: BLE001
        print(f"  [warn] 无法读取判据所需的实测值：{type(e).__name__}: {e}")

    if not (c_bar and c_s and p_active and thr):
        print("  **判据跳过**：缺 c̄ / c* / P_active / throughput。")
        print(f"     c̄={c_bar}  c*={c_s}  P_active={p_active}  thr={thr}")
        print("     （这些必须来自本机的实测产物，不能用别的卡的常数代替）")
        return 0
    print(f"  判据使用的实测值：c̄={c_bar:.1f}  c*={c_s:.1f}  "
          f"P_active={p_active:.2f} W  thr={thr:.1f} tok/s\n")
    for mode, s in summary.items():
        t_need = s["E_extra_J"] * c_s / ((c_bar - c_s) * p_active)
        # 该窗口能服务多少 token
        n_tok = t_need * thr
        lam_min = n_tok / (24 * 3600.0)
        print(f"  {mode:>6}: E_cold={s['E_extra_J']:>7.1f} J  "
              f"→ 需要 ON 窗口 ≥ {t_need:>5.1f} s "
              f"（可服务 {n_tok:>9.0f} token）")
        print(f"          等价于：24h 内平均到达率 ≥ {lam_min:>6.2f} tok/s 时值得唤醒")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
