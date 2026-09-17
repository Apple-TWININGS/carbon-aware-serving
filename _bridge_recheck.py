"""独立重算 bridge vs full 的账 —— 不引用 eval/canonical.py 的任何常量。

只读两份原始日志 + speed_compare.json（唯一的吞吐产物）。
目的：定位「+3.08% → −0.63%」这个翻符号到底由哪几个数决定，以及每个数有没有原始凭据。
"""
import csv
import json
import pathlib
import statistics

CAL = 1.023
THR_RAW = 100.0   # 原始日志里低于此值算空转段（canonical 的约定）

LOGS = {
    "full": pathlib.Path("casb-real/power_log_load.csv"),
    "bridge_triton": pathlib.Path("casb-real/measurements_dsa_triton/2026-09-09T065715Z/power_log.csv"),
}


def stats(p: pathlib.Path) -> dict:
    with p.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    pw = [float(r["power_w"]) for r in rows if r.get("power_w")]
    el = [float(r["elapsed_ms"]) for r in rows if r.get("elapsed_ms")]
    load = [x for x in pw if x >= THR_RAW]
    return {
        "n": len(pw),
        "span_s": (max(el) - min(el)) / 1000.0,
        "median_dt_ms": statistics.median(
            [b - a for a, b in zip(el, el[1:])]) if len(el) > 1 else float("nan"),
        "all_mean_raw": statistics.fmean(pw),
        "load_mean_raw": statistics.fmean(load) if load else float("nan"),
        "load_mean_cal": (statistics.fmean(load) / CAL) if load else float("nan"),
        "load_frac": len(load) / len(pw),
        "max_W": max(pw),
    }


print("=" * 78)
print("1) 两份原始功率日志的独立统计")
print("=" * 78)
S = {}
for k, p in LOGS.items():
    S[k] = stats(p)
    s = S[k]
    print(f"{k:>14}  n={s['n']:>4}  span={s['span_s']:>5.1f}s  采样间隔中位={s['median_dt_ms']:>5.1f}ms  "
          f"max={s['max_W']:>6.1f}W")
    print(f"{'':>14}  全窗均值={s['all_mean_raw']:>7.2f}W  负载段({THR_RAW:.0f}W以上)均值="
          f"{s['load_mean_raw']:>7.2f}W  校准后={s['load_mean_cal']:>7.2f}W  负载占比={s['load_frac']:.1%}")

canon = {"full": (193.71278378378386, 0.909), "bridge_triton": (185.35080691642654, 0.832)}
print("\n  与 canonical 对比：")
for k in LOGS:
    cr, cf = canon[k]
    print(f"  {k:>14}  负载段原始 {S[k]['load_mean_raw']:.6f} vs canonical {cr:.6f} "
          f"({'一致' if abs(S[k]['load_mean_raw'] - cr) < 1e-6 else '不一致'})   "
          f"占比 {S[k]['load_frac']:.3f} vs {cf} "
          f"({'一致' if abs(S[k]['load_frac'] - cf) < 0.002 else '不一致'})")

print()
print("=" * 78)
print("2) 每 token 能量：这个式子把「功率」和「吞吐」两个数合起来")
print("=" * 78)
sp = json.loads(pathlib.Path("casb-real/speed_compare.json").read_text(encoding="utf-8"))
print("  speed_compare.json（唯一的吞吐原始产物）:")
for r in sp:
    print(f"    config={r['config']:<6} tokens_per_s={r['tokens_per_s']:<6} generations={r['generations']}")

THR = {"full": 49.9, "bridge_triton": 43.5}     # 43.5 只出现在手写汇总 JSON 里
J = {k: S[k]["load_mean_cal"] / THR[k] for k in THR}
print(f"\n  负载段校准功率：full={S['full']['load_mean_cal']:.2f}W  bridge={S['bridge_triton']['load_mean_cal']:.2f}W")
print(f"  代入吞吐     ：full={THR['full']} tok/s      bridge={THR['bridge_triton']} tok/s")
print(f"  => J/token   ：full={J['full']:.4f}           bridge={J['bridge_triton']:.4f}"
      f"   （bridge 高 {J['bridge_triton'] / J['full'] - 1:+.1%}）")

print("\n  3) 敏感性：结论对『bridge 吞吐』有多敏感？")
be = S["bridge_triton"]["load_mean_cal"] / J["full"]
print(f"     盈亏平衡吞吐 = {S['bridge_triton']['load_mean_cal']:.2f} / {J['full']:.4f} = **{be:.2f} tok/s**")
print(f"     也就是说：只要 bridge ≥ {be:.1f} tok/s（相对 full 的惩罚 < {1 - be / THR['full']:.1%}），"
      f"bridge 就**不差于** full。")
for thr in (49.9, 48.0, be, 46.0, 45.0, 43.5, 40.0, 34.8):
    j = S["bridge_triton"]["load_mean_cal"] / thr
    tag = ""
    if abs(thr - 49.9) < 1e-9:
        tag = "  ← full 的实测吞吐（10 generations 那次）"
    elif abs(thr - be) < 0.05:
        tag = "  ← 盈亏平衡"
    elif abs(thr - 43.5) < 1e-9:
        tag = "  ← 论文用的数（无原始产物）"
    elif abs(thr - 34.8) < 1e-9:
        tag = "  ← DSA-SDPA 变体实测（3 generations 那次）"
    print(f"       bridge {thr:>5.1f} tok/s → {j:.4f} J/token （{j / J['full'] - 1:+.1%} vs full）{tag}")
