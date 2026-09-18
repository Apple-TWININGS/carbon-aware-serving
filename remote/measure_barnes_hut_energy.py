#!/usr/bin/env python3
"""物理场的能量口径：Barnes-Hut 多极展开比暴力精确 N 体**省能量**吗？

为什么这个实验值得做
--------------------
三种场对照表里，物理场那一格推荐 Barnes-Hut —— 但**没人测过它的能量**。
而它的收益机制（远场截断）与记账开销（建树 / 交互表 / 多极矩）是两笔账，
**记账开销可能吃掉 `1/r²` 衰减的收益** —— 这与语义场那边"实现开销吃掉算法收益"
是同一个形状。所以这一格是唯一一个"推荐做但没验证过"的地方，**方向可能反转**。

先写下来的可证伪预测
--------------------
  P1 在**大 N** 下，HMMP 的 J/次力计算必须**低于**暴力精确 N 体（`O(N log N)` vs `O(N²)`）。
     若不成立 ⇒ 物理场的推荐要改。
  P2 在**小 N** 下，HMMP 的 J/次力计算应当**高于**暴力 —— 建树与交互表的固定成本
     摊不开。若小 N 也持平，说明固定成本可以忽略，那反而是好消息。

两个都必须报：只报赢的那一端不叫实验。

口径
----
  · 两条臂**精度必须同时报**：精确臂是 ground truth，HMMP 臂在给定 θ 下有一个**实测**相对误差。
    "省能量"只有在**同等精度**下才有意义，所以 θ 一并扫。
  · 能量用 **CPU package RAPL**（本实验是 CPU 负载）。域必须按 realpath 去重 ——
    `/sys/class/powercap` 是 sysfs class 目录，同一个域有多条路径（2026-09-18 实测踩过：
    E2 因此把 host 虚高 3 倍）。同时用 `constraint_0_max_power_uw` 做物理可行性检查。
  · 分开报**首次调用**（含建树）与**缓存交互表后的重复调用**（该库明确说交互表可复用）。

不测：GPU、PSU 损耗、DRAM（RAPL package 已含 dram 子域，故不重复加）、端到端科学流水线。

用法
----
    python remote/measure_barnes_hut_energy.py --dry-run
    python remote/measure_barnes_hut_energy.py --laniakea /root/autodl-tmp/laniakea
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# --------------------------------------------------------------------------
# RAPL：按 realpath 去重 + 物理上界（E2 的教训）
# --------------------------------------------------------------------------

def rapl_domains() -> tuple[list[str], float]:
    base = Path("/sys/class/powercap")
    if not base.is_dir():
        return [], float("nan")
    seen: set[str] = set()
    pkgs: list[str] = []
    ceiling_uw = 0
    for p in sorted(list(base.glob("*")) + list(base.glob("*/*"))):
        if not (p / "energy_uj").exists():
            continue
        try:
            rp = str(p.resolve())
        except Exception:
            rp = str(p)
        if rp in seen:
            continue
        seen.add(rp)
        try:
            name = (p / "name").read_text().strip().lower()
        except Exception:
            name = ""
        if not name.startswith(("package", "socket", "psys")):
            continue
        pkgs.append(str(p))
        try:
            ceiling_uw += int((p / "constraint_0_max_power_uw").read_text().strip())
        except Exception:
            pass
    return pkgs, ceiling_uw / 1e6


def _read_uj(p: str) -> float:
    try:
        return float(Path(p, "energy_uj").read_text().strip())
    except Exception:
        return float("nan")


class RaplSampler:
    def __init__(self, domains: list[str], interval: float = 0.1) -> None:
        self.domains, self.interval = domains, interval
        self.w: list[float] = []
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    def _loop(self) -> None:
        prev = [_read_uj(d) for d in self.domains]
        t0 = time.perf_counter()
        while not self._stop.wait(self.interval):
            cur = [_read_uj(d) for d in self.domains]
            t1 = time.perf_counter()
            dt = t1 - t0
            if dt > 0:
                tot = 0.0
                for a, b in zip(prev, cur):
                    if a == a and b == b and b >= a:
                        tot += (b - a) / 1e6 / dt
                self.w.append(tot)
            prev, t0 = cur, t1

    def start(self) -> None:
        self.w.clear()
        self._stop.clear()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def stop(self) -> None:
        self._stop.set()
        if self._th:
            self._th.join(timeout=5)


def plan(ns: list[int], thetas: list[float], reps: int) -> None:
    print("=" * 94)
    print("物理场的能量口径：Barnes-Hut 多极展开比暴力精确 N 体省能量吗？")
    print("=" * 94)
    print(f"  N 扫描   ：{ns}")
    print(f"  θ 扫描   ：{thetas}（精度与速度的旋钮；两臂精度必须同时报）")
    print(f"  重复     ：{reps} 次取中位；每臂分「首次（含建树）」与「缓存交互表」两种口径")
    print()
    print("  先写下来的可证伪预测：")
    print("    P1 大 N 下 HMMP 的 J/次力计算必须低于暴力 O(N²)；若不成立 ⇒ 物理场推荐要改")
    print("    P2 小 N 下应当高于暴力（固定建树成本摊不开）")
    print()
    print("  能量用 CPU package RAPL，域按 realpath 去重 + constraint_0_max_power_uw 做物理检查。")
    print("  不测：GPU、PSU 损耗、端到端科学流水线。")


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="Barnes-Hut vs 暴力精确 N 体的能量对比")
    ap.add_argument("--laniakea", default="/root/autodl-tmp/laniakea")
    ap.add_argument("--out", default="/root/autodl-tmp/laniakea/bh_energy.json")
    ap.add_argument("--ns", type=int, nargs="+", default=[2048, 4096, 8192],
                    help="本脚本会为精确臂传 batch=n（见 run_exact 的说明）；"
                         "n 越大内存越吃 (n²×3×4 字节)")
    ap.add_argument("--thetas", type=float, nargs="+", default=[0.5, 0.8])
    ap.add_argument("--grid-n", type=int, default=64)
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        plan(args.ns, args.thetas, args.reps)
        print("\n[dry-run] 未 import torch、未建树、未计时、未写产物。")
        return 0

    lan = Path(args.laniakea)
    sys.path.insert(0, str(lan))
    sys.path.insert(0, str(lan / "src"))

    import torch                                                            # noqa: PLC0415
    from laniakea_hmmp.data.synthetic import generate_particle_cloud         # noqa: PLC0415
    from laniakea_hmmp.models.barnes_hut import BarnesHutTree                # noqa: PLC0415
    from laniakea_hmmp.models.hmmp import HMMPLayer                          # noqa: PLC0415

    spec = importlib.util.spec_from_file_location("lan_exact", lan / "scripts" / "exact_nbody.py")
    lan_exact = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lan_exact)
    exact_acceleration = lan_exact.exact_acceleration

    dev = torch.device("cpu")
    doms, ceiling = rapl_domains()
    print(f"[rapl] {len(doms)} 个 package 域，物理上界 {ceiling:.1f} W："
          f"{', '.join(Path(d).name for d in doms)}", flush=True)
    if not doms:
        print("[rapl] 无可用域 ⇒ 只报时间，不报能量（如实标注）", flush=True)

    def cloud(n: int):
        p = generate_particle_cloud(n_particles=n, grid_n=args.grid_n, seed=args.seed)
        pos = torch.as_tensor(p["pos"], dtype=torch.float32)
        mass = torch.as_tensor(p["mass"], dtype=torch.float32)
        return pos, mass

    def run_exact(pos, mass):
        """⚠️ 必须传 `batch=n`。

        `exact_acceleration` 的默认 `batch=4096` 只在 `n <= 4096` 时可用：函数内
        `d = pos.unsqueeze(0) - pos[j].unsqueeze(1)` 的实际形状是 `(B, N, 3)`，
        随后的 `.sum(1)` 求和轴是 **N 而不是 B**，于是 `acc += (B, 3)` 与 `acc` 的
        `(N, 3)` 只在 `B == N` 时对得上（2026-09-18 实测：n=8192/16000 直接 RuntimeError）。
        传 `batch=n` 让循环只跑一次，此时形状与语义同时成立。
        """
        return exact_acceleration(pos, mass, args.softening, batch=int(pos.shape[0]))

    def build_hmmp(pos, mass, theta):
        size = float((pos.max(0).values - pos.min(0).values).max().item())
        tree = BarnesHutTree(pos, size=size, max_leaf=16, max_depth=24)
        moments = {k: v.to(dev) for k, v in tree.moments(mass).items()}
        interaction = tree.build_interaction_list(
            theta=theta, device=dev, opening_mode="com", com=moments["com"])
        layer = HMMPLayer(node_dim=2, hidden_dim=64, use_learned=False,
                          softening=args.softening)
        return tree, moments, interaction, layer

    def run_hmmp(tree, moments, interaction, layer, pos, mass, theta):
        far = layer.far_field_acceleration(tree, moments, pos, mass, theta=theta,
                                           interaction_list=interaction)
        leaf = layer.near_leaf_acceleration(tree, pos, mass, theta=theta,
                                            interaction_list=interaction)
        return far + leaf

    def measure(fn) -> dict:
        """直接对 energy_uj 做**差分**，而不是靠轮询采样。

        ⚠️ 轮询在短任务上必然失效：采样间隔 0.1 s 而 N=1000 的一次力计算只要 3.7 ms，
        于是采到的样本数为 0、能量全成了 nan（2026-09-18 实测踩到）。
        能量计数器是**累积**的，直接读首尾差值对任意时长都成立。
        """
        fn()                                             # warmup
        if doms:
            e0 = [_read_uj(d) for d in doms]
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        if doms:
            e1 = [_read_uj(d) for d in doms]
            dj = 0.0
            for a, b in zip(e0, e1):
                if a == a and b == b and b >= a:
                    dj += (b - a) / 1e6
            j = dj
        else:
            j = float("nan")
        return {"seconds": dt, "joules": j,
                "mean_W": j / dt if dt > 0 and j == j else float("nan")}

    rows = []
    for n in args.ns:
        pos, mass = cloud(n)
        t_exact = None
        acc_exact = run_exact(pos, mass)
        m = {}
        for r in range(args.reps):
            mm = measure(lambda: run_exact(pos, mass))
            m.setdefault("seconds", []).append(mm["seconds"])
            m.setdefault("joules", []).append(mm["joules"])
        t_exact = statistics.median(m["seconds"])
        j_exact = statistics.median(m["joules"])
        print(f"\n[N={n}] exact  {t_exact*1000:9.1f} ms  {j_exact:8.3f} J  "
              f"{j_exact/n:9.4e} J/particle", flush=True)

        for theta in args.thetas:
            tree, moments, inter, layer = build_hmmp(pos, mass, theta)
            acc = run_hmmp(tree, moments, inter, layer, pos, mass, theta)
            rel = float(torch.norm(acc - acc_exact).item() / torch.norm(acc_exact).item())
            cs = float(torch.nn.functional.cosine_similarity(
                acc.flatten(0), acc_exact.flatten(0), dim=0).item())

            first = measure(lambda: run_hmmp(*build_hmmp(pos, mass, theta), pos, mass, theta))
            cached = []
            for _ in range(args.reps):
                cached.append(measure(lambda: run_hmmp(tree, moments, inter, layer,
                                                       pos, mass, theta)))
            t_c = statistics.median([c["seconds"] for c in cached])
            j_c = statistics.median([c["joules"] for c in cached])
            ratio_t = t_c / t_exact if t_exact else float("nan")
            ratio_j = j_c / j_exact if j_exact else float("nan")
            print(f"[N={n} θ={theta}] hmmp(cached) {t_c*1000:9.1f} ms  {j_c:8.3f} J  "
                  f"{j_c/n:9.4e} J/particle   时间 {ratio_t:6.3f}×  能量 {ratio_j:6.3f}×"
                  f"   rel_err={rel:.5f} cos={cs:.6f}   (首次 {first['seconds']*1000:.1f} ms)",
                  flush=True)
            rows.append({
                "n": n, "theta": theta,
                "exact_s": t_exact, "exact_j": j_exact, "exact_j_per_particle": j_exact / n,
                "hmmp_cached_s": t_c, "hmmp_cached_j": j_c,
                "hmmp_j_per_particle": j_c / n,
                "hmmp_first_s": first["seconds"], "hmmp_first_j": first["joules"],
                "time_ratio_vs_exact": ratio_t, "energy_ratio_vs_exact": ratio_j,
                "rel_err": rel, "cosine": cs,
            })

    checks = [{"name": "rapl_available", "ok": bool(doms), "observed": len(doms)},
              {"name": "energy_within_physical_ceiling",
               "ok": all((r["exact_j"] != r["exact_j"]) or
                         (r["exact_j"] / max(r["exact_s"], 1e-9) <= ceiling or ceiling != ceiling)
                         for r in rows),
               "observed": f"ceiling={ceiling:.1f} W"}]
    failed = [c for c in checks if not c["ok"]]
    print(f"\n断言：{len(checks)-len(failed)}/{len(checks)} 通过")
    for c in checks:
        print(f"  [{'OK ' if c['ok'] else 'FAIL'}] {c['name']}  {c.get('observed')}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "schema": "bh_energy/1",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "laniakea_path": str(lan), "ns": args.ns, "thetas": args.thetas,
        "reps": args.reps, "grid_n": args.grid_n, "softening": args.softening,
        "rapl_domains": [Path(d).name for d in doms], "rapl_ceiling_W": ceiling,
        "purpose": "物理场的能量口径：Barnes-Hut 是否比暴力精确 N 体省能量（同等精度下）",
        "predictions": {"P1": "大 N 下 HMMP J/次 必须低于暴力",
                        "P2": "小 N 下 HMMP J/次 应当高于暴力（固定成本摊不开）"},
        "caveats": ["仅 CPU package RAPL；不含 PSU/磁盘/网卡/风扇",
                    "float32、单机 CPU，非 GPU",
                    "hmmp_cached 复用交互表；hmmp_first 含建树"],
        "checks": checks, "rows": rows,
    }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"[out] {out}")
    return 0 if not failed else 3


if __name__ == "__main__":
    raise SystemExit(main())
