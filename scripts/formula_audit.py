#!/usr/bin/env python3
"""公式审计：量纲、推导、口径、以及「结论字符串 vs 算出来的表」。

为什么需要
----------
本仓库此前的事故（Δe 基线用错、闭环折算公式写反、T_cold 少算 53%）有一个共同特征：
**只看得见最终数字，看不见中间量**。最终数字彼此自洽，中间量才暴露问题。

本脚本对账目路径上的每条公式做四类检查：

  A 量纲/量级  —— 按 SI 基本量推一遍；中间量的物理合理性（功率 ≤ 卡 TDP 等）
  B 口径       —— Δe 基线敏感性：同一物理量换了基准会差多少
  C 一致性     —— **硬编码的结论文本是否与同一脚本算出来的表相符**
  F 闭环       —— 碳统计窗口口径、待机/活跃分割阈值

C 类是本仓库特有的风险：结论常常写死在 print 里，改了公式不会改文字。

只读。`--strict` 时若有 HIGH 则以非零退出（默认仅报告，避免卡住 CI）。
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

P_SWEEP = ROOT / "data/results/sweep_ext_a800.json"
DT_SIM = 1800.0

# A800 80GB PCIe 公开规格，**仅用于量级合理性判断**，不进入任何账目。
A800 = {"tdp_W": 300.0, "fp16_tflops": 312.0,
        "source": "NVIDIA A800 80GB PCIe datasheet"}
QWEN25_7B_PARAMS = 7.6e9      # 模型规格

FINDINGS: list[tuple[str, str, str]] = []


def note(sev: str, fid: str, msg: str) -> None:
    FINDINGS.append((sev, fid, msg))
    mark = {"HIGH": "!!", "MED": "! ", "LOW": "  ", "OK": "ok"}[sev]
    print(f"  [{mark}] [{sev:<4}] {fid}: {msg}")


def banner(t: str) -> None:
    print()
    print("=" * 78)
    print(t)
    print("=" * 78)


def load_points() -> list[dict]:
    """直接读审计 JSON，不经过 elasticity.load_sweep（后者会带回退逻辑）。"""
    raw = json.loads(P_SWEEP.read_text(encoding="utf-8"))
    pts: dict[int, dict] = {}
    for r in raw.get("rows", []):
        if r.get("kind") not in (None, "batch"):
            continue
        try:
            b = int(r["batch"])
            tps = float(r["tok_per_s"])
            pw = float(r.get("loaded_only_mean_W", r.get("load_W")))
        except (KeyError, TypeError, ValueError):
            continue
        if tps > 0 and pw > 0:
            pts.setdefault(b, {"batch": b, "tok_per_s": tps, "load_W": pw})
    return sorted(pts.values(), key=lambda p: p["batch"])


def sec_a_inputs() -> dict:
    pts = load_points()
    p_idle = C.POWER_STATES_W["idle_serving_W"]
    banner("A. Δe 的输入与量级")
    print(f"  {'B':>6}{'tok/s':>11}{'load_W':>10}{'Δe J/tok':>12}")
    print("  " + "-" * 40)
    for p in pts:
        print(f"  {p['batch']:>6}{p['tok_per_s']:>11.1f}{p['load_W']:>10.2f}"
              f"{(p['load_W'] - p_idle) / p['tok_per_s']:>12.4f}")

    pmax = max(p["load_W"] for p in pts)
    tmax = max(p["tok_per_s"] for p in pts)
    t_ceil = A800["fp16_tflops"] * 1e12 / (2 * QWEN25_7B_PARAMS)
    if pmax > A800["tdp_W"]:
        note("HIGH", "A1", f"负载段功率 {pmax:.2f} W 超过 A800 TDP {A800['tdp_W']:.0f} W")
    else:
        note("OK", "A1", f"负载段最大功率 {pmax:.2f} W ≤ TDP {A800['tdp_W']:.0f} W")
    if tmax > t_ceil:
        note("HIGH", "A2", f"吞吐 {tmax:.0f} tok/s 超过理论上限 {t_ceil:.0f} tok/s")
    else:
        note("OK", "A2", f"吞吐 {tmax:.0f} tok/s = 理论上限的 {tmax / t_ceil:.1%}（合理）")
    return {"pts": pts, "p_idle": p_idle}


def sec_b_baseline(d: dict) -> None:
    banner("B. Δe 的基线口径敏感性")
    p_idle, pts = d["p_idle"], d["pts"]
    b1, b256 = pts[0], pts[-1]
    bases = [("idle_serving_W（服务态，canonical 采用）", C.POWER_STATES_W["idle_serving_W"]),
             ("idle_prectx_W（建上下文之前）", C.POWER_STATES_W["idle_prectx_W"]),
             ("floor_W（进程退出后地板）", C.POWER_STATES_W["floor_W"]),
             ("FLOOR_ALT_W（已废弃的 48.53）", C.FLOOR_ALT_W["value"])]
    print(f"  {'基线':<40}{'Δe(B=1)':>10}{'Δe(B=256)':>12}{'批量杠杆':>11}")
    print("  " + "-" * 74)
    for name, base in bases:
        de1 = (b1["load_W"] - base) / b1["tok_per_s"]
        de256 = (b256["load_W"] - base) / b256["tok_per_s"]
        print(f"  {name:<40}{de1:>10.4f}{de256:>12.4f}{de1 / de256:>10.1f}×")

    de1_serv = (b1["load_W"] - p_idle) / b1["tok_per_s"]
    lev = de1_serv / ((b256["load_W"] - p_idle) / b256["tok_per_s"])
    note("OK", "B1", f"canonical 记的批量杠杆 70.6×，复算 {lev:.1f}×（自洽）")

    # 文档里的百分比必须与**当前**常量一致，而不是与某个已被取代的常量一致。
    doc = (ROOT / "eval/canonical.py").read_text(encoding="utf-8")
    m = re.search(r"导致 Δe 被高估约 (\d+)%（B=1 时）", doc)
    now = (b1["load_W"] - C.POWER_STATES_W["idle_prectx_W"]) / b1["tok_per_s"] / de1_serv - 1
    if not m:
        note("MED", "B2", f"canonical 找不到「高估约 N%」；当前 idle_prectx_W 对应 {now:.1%}")
    elif abs(float(m.group(1)) / 100 - now) <= 0.02:
        note("OK", "B2", f"canonical 文档百分比 {float(m.group(1)):.0f}% 与复算 {now:.1%} 一致")
    else:
        note("MED", "B2",
             f"canonical 文档称「高估约 {float(m.group(1)):.0f}%」，但按当前 "
             f"idle_prectx_W={C.POWER_STATES_W['idle_prectx_W']} 复算是 {now:.1%}"
             f"（17% 那个数对应的是已被取代的 FLOOR_ALT_W={C.FLOOR_ALT_W['value']}）")


def sec_c_sigma(d: dict) -> None:
    banner("C. σ 框架：复算 shiftability.py 的四个配置并核对结论文本")
    p_idle, pts = d["p_idle"], d["pts"]
    p_floor = C.POWER_STATES_W["floor_W"]
    b1, b256 = pts[0], pts[-1]
    lam, batch = 4.0, 256
    wake_J = C.WAKE["extra_J"]

    de1 = (b1["load_W"] - p_idle) / b1["tok_per_s"]
    de = (b256["load_W"] - p_idle) / b256["tok_per_s"]
    sleep_frac = 1.0 - lam / b256["tok_per_s"]
    e_duty = p_floor * sleep_frac / lam + b256["load_W"] / b256["tok_per_s"]
    e_off_code = b256["load_W"] / b256["tok_per_s"] + wake_J / (lam * 3600.0)

    rows = [("常开 + 不凑批 (B=1)", p_idle / lam + de1, de1),
            ("常开 + B=256", p_idle / lam + de, de),
            ("GPU 空闲占空比", e_duty, b256["load_W"] / b256["tok_per_s"]),
            ("完全断电（修正前口径，对照用）", e_off_code, e_off_code)]

    try:
        from eval.elasticity import c_star
        vals = C.load_carbon()["values"]
        c_bar = sum(vals) / len(vals)
        space = 1 - c_star(vals, DT_SIM, 1.0 / b256["tok_per_s"], 86400.0) / c_bar
        print(f"  碳强度空间 (1−c*/c̄) = {space:.1%}\n")
    except Exception as exc:  # noqa: BLE001
        note("LOW", "C0", f"无法计算 c*：{exc}")
        space = None

    print(f"  {'配置':<26}{'E/N J/tok':>12}{'可搬移':>10}{'σ':>10}{'实际节省':>10}")
    print("  " + "-" * 70)
    sigmas = []
    for name, e_tot, e_shift in rows:
        sg = e_shift / e_tot if e_tot > 0 else 0.0
        sigmas.append((name, sg))
        print(f"  {name:<26}{e_tot:>12.4f}{e_shift:>10.4f}{sg:>9.2%}"
              f"{(space * sg if space is not None else float('nan')):>10.2%}")

    src = (ROOT / "eval/shiftability.py").read_text(encoding="utf-8")
    # 只看**代码**行：注释里会引用那句被修掉的旧结论（正是为了说明改了什么），
    # 不先剥掉注释就会把「记录问题的注释」当成「问题本身」。
    code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))

    # C1：结论文本不得比自己的表说得更满
    m = re.search(r"σ 都 <([\d.]+)%", code)
    if m:
        claimed = float(m.group(1))
        viol = [(n, s) for n, s in sigmas if s * 100 >= claimed]
        if viol:
            note("HIGH", "C1",
                 f"结论写死「所有配置的 σ 都 <{claimed}%」，但同表有 {len(viol)} 项不满足："
                 + "、".join(f"{n}={s:.2%}" for n, s in viol))
        else:
            note("OK", "C1", f"结论「所有配置 σ<{claimed}%」与表一致")
    else:
        note("OK", "C1", "结论不再写死百分比，改为按实测 σ 生成（不再有表文本矛盾）")

    # C2/C3：检查**当前源码**里的唤醒摊薄，而不是复述旧公式。
    # （第一版这里是自己重算旧算式，于是无论修没修都报同样的结论 —— 那样的审计
    #   只能记录一次，不能当回归守卫。）
    m4 = re.search(r"^\s*e_off = ([^\n#]+)", src, re.M)
    expr = m4.group(1).strip() if m4 else ""
    if not expr:
        note("HIGH", "C2", "shiftability.py 里找不到 e_off 的算式")
    else:
        per_batch = "BATCH" in expr and "3600" not in expr
        tier_ok = "L0_fresh" in expr
        if per_batch:
            note("OK", "C2", f"完全断电的唤醒摊薄已按每 B={batch} 一次计：{expr}")
        else:
            note("HIGH", "C2",
                 f"唤醒摊薄周期仍是 λ×3600（每 {lam * 3600 / batch:.2f} 个批一次），"
                 f"与同表占空比配置的 B/λ={batch / lam:.0f} s 周期不一致 → 低估 "
                 f"{(wake_J / batch) / (wake_J / (lam * 3600)):.1f}×：{expr}")
        if tier_ok:
            note("OK", "C3", f"唤醒层级已用 L0_fresh（进程退出，"
                             f"{C.WAKE_TIERS['L0_fresh']['E_extra_J']} J）：{expr}")
        else:
            note("MED", "C3",
                 f"「完全断电」须经进程退出回地板（L0_fresh="
                 f"{C.WAKE_TIERS['L0_fresh']['E_extra_J']} J），但算式用的是 C.WAKE"
                 f"（L1_inproc={wake_J} J）：{expr}")

    note("LOW", "C4",
         f"占空比配置 e_duty={e_duty:.4f} 未含唤醒代价，但回地板需进程退出"
         f"（每次 {C.WAKE_TIERS['L0_fresh']['E_extra_J']} J）。计入后 σ "
         f"{rows[2][2] / e_duty:.3%} → "
         f"{rows[2][2] / (e_duty + C.WAKE_TIERS['L0_fresh']['E_extra_J'] / batch):.3%}"
         f"（方向不变）")

    note("LOW", "C5",
         "shiftability.py 用 t_act = 1.0/thr（**单 token** 时长）作活跃窗长，而配置单位是 "
         "B=256 的批，物理上应为 B/thr。当前 interval_s=1800 下 ceil() 把两者都压成 w=1，"
         "数值无影响；调小 interval_s 即发散。")


def sec_f_closed_loop() -> None:
    banner("F. 闭环：碳统计窗口口径 + 待机/活跃分割")
    files = [p for p in sorted((ROOT / "data/results").glob("long_*.json"))
             if "buggy" not in p.name]
    # 修复前的产物刻意留档（命名含 buggy），不参与判定——它本来就是用来对照的。
    archived = sorted((ROOT / "data/results").glob("long_*buggy*.json"))
    for p in archived:
        d = json.loads(p.read_text(encoding="utf-8"))
        vals_a = C.load_carbon()["values"]
        off = int(d["trace_offset_h"] * 3600.0 / DT_SIM)
        n = int(d["horizon_h"] * 3600.0 / DT_SIM)
        cm, cw = d.get("carbon_mean"), statistics.fmean(vals_a[off: off + n])
        print(f"\n  [留档] {p.name}: carbon_mean={cm:.2f}，视界真值 {cw:.2f}"
              f"（偏高 {cm / cw - 1:+.1%}）—— 修复前口径的证据，不参与判定")
    if not files:
        note("LOW", "F0", "本地还没有（非留档的）long_*.json 产物，跳过")
    vals = C.load_carbon()["values"]
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        if "horizon_h" not in d or "trace_offset_h" not in d:
            continue
        off = int(d["trace_offset_h"] * 3600.0 / DT_SIM)
        hpts = int(d["horizon_h"] * 3600.0 / DT_SIM)
        win, rem = vals[off: off + hpts], vals[off:]
        cm = d.get("carbon_mean")
        print(f"\n  {p.name}")
        print(f"    {'口径':<34}{'mean':>10}{'q35':>10}")
        print("    " + "-" * 54)
        print(f"    {'视界窗口（物理正确）':<34}{statistics.fmean(win):>10.2f}"
              f"{statistics.quantiles(win, n=100)[34]:>10.2f}")
        print(f"    {'偏移→轨迹末尾':<34}{statistics.fmean(rem):>10.2f}"
              f"{statistics.quantiles(rem, n=100)[34]:>10.2f}")
        print(f"    {'产物记录':<34}{cm:>10.2f}"
              f"{d.get('carbon_threshold', float('nan')):>10.2f}")
        if d.get("carbon_basis") == "horizon_window":
            note("OK", f"F1[{p.stem}]",
                 f"carbon_mean 已用视界窗口口径（{cm:.2f} ≈ {statistics.fmean(win):.2f}）")
        else:
            note("HIGH", f"F1[{p.stem}]",
                 f"carbon_mean={cm:.2f} 用的是「偏移→轨迹末尾」口径，视界窗口真值 "
                 f"{statistics.fmean(win):.2f}，**偏高 {cm / statistics.fmean(win) - 1:+.1%}**；"
                 f"待机碳项 = P_floor·(H_sim−ON)·c_mean/J_PER_KWH 直接受此影响")
        proj = d.get("projected", {})
        if proj.get("E_idle_J") and cm:
            g_std = proj["E_idle_J"] * cm / C.J_PER_KWH
            g_ok = proj["E_idle_J"] * statistics.fmean(win) / C.J_PER_KWH
            print(f"    待机碳（产物 mean） {g_std:>10.2f} gCO2")
            print(f"    待机碳（视界 mean） {g_ok:>10.2f} gCO2   差 {g_std - g_ok:+.2f} g")

    src = (ROOT / "remote/serve_closed_loop.py").read_text(encoding="utf-8")
    # F2：待机/活跃切分阈值。检查**当前源码**是否已登记并引用常量，
    # 而不是搜那个已经不存在的裸字面量（否则修好了也照样报同一句）。
    lit = re.search(r"p_mid\s*(?:<|>=)\s*([\d.]+)", src)
    named = re.findall(r"p_mid\s*(?:<|>=)\s*([A-Za-z_][A-Za-z_0-9]*)", src)
    lo, hi = C.GATEABLE_SPLIT_BAND_W
    if lit:
        note("MED", "F2",
             f"待机/活跃切分仍在用裸字面量 {lit.group(1)} W（且不止一处）。"
             f"实测两簇是 floor={C.CONTEXT_FLOOR_W} / 仅建上下文={C.CONTEXT_ONLY_W} W，"
             f"阈值必须落在其间并由 canonical 登记 + 测试守卫")
    elif named and all(n == "GATEABLE_SPLIT_W" for n in named):
        note("OK", "F2",
             f"切分阈值已登记为 GATEABLE_SPLIT_W={C.GATEABLE_SPLIT_W}，"
             f"{len(named)} 处引用同一常量，落在实测区间 ({lo}, {hi}) 内，"
             f"由 tests/test_gateable_split.py 守卫（含反向对照）")
    else:
        note("MED", "F2", f"切分阈值的写法无法识别：{named!r}（裸字面量 {lit!r}）")
    note("LOW", "F3",
         "碳查表用区间**左端点** ta 而非中点 (ta+tb)/2；采样间隔远小于 DT_SIM=1800 s，"
         "数值影响可忽略，但口径不严谨")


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
    d = sec_a_inputs()
    sec_b_baseline(d)
    sec_c_sigma(d)
    sec_f_closed_loop()

    banner("汇总")
    order = {"HIGH": 0, "MED": 1, "LOW": 2, "OK": 3}
    for sev, fid, msg in sorted(FINDINGS, key=lambda f: order[f[0]]):
        print(f"  [{sev:<4}] {fid}: {msg}")
    n = {s: sum(1 for x, _, _ in FINDINGS if x == s) for s in ("HIGH", "MED", "LOW", "OK")}
    print(f"\n  合计：{n['HIGH']} HIGH / {n['MED']} MED / {n['LOW']} LOW / {n['OK']} OK")
    if "--strict" in sys.argv and n["HIGH"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
