#!/usr/bin/env python3
"""共驻（co-residency）的代价面：**同一张卡上放 K 个租户，p99 会烂到什么程度。**

为什么这是容量侧缺的最后一块
----------------------------
本仓库的头条杠杆是**容量侧**：共驻 **73.5%**、进程退出式门控 **33.7%**。
但这两个数报的都是**收益**，论文与 README 里**没有它的成本**。

一个审稿人必然要问：*"好，你把 K 个租户塞进一张卡省了 73.5% 的能量 —— 那延迟呢？"*
如果答不上来，容量侧就是"只有收益没有成本"的主张，而这正是本文一直在批评别人的那类主张。

本脚本把那个成本**量出来**：同样**每实例**的请求率下，
solo（K=1）与共驻（K=2, 4）的 per-request 延迟分布，以及 GPU 级的每 token 能量。

可证伪的两个预测（先写下来，再测）
----------------------------------
  P1 **延迟**：共驻的 p99 必须变差（争用 SM / 显存带宽 / L2）。
     若 p99 几乎不动，说明该卡的共驻在延迟上接近免费 —— 那会**加强**论文结论。
  P2 **能量**：共驻的 GPU 级 J/token 必须**更好**（空闲基线被摊薄）。
     若不变好，则"共驻省 73.5%"这条在**并发**（而非"关掉空闲实例"）的意义上不成立 ——
     那会**削弱**论文的门面杠杆，必须如实写进 §5.4 / §8。

**两条都可能翻车，所以必须跑。** 只测一面的实验不叫实验。

口径
----
  · 每个实例是**独立子进程**（真共驻，不是一份权重分时复用）
  · 每实例同请求率、同 prompt 长度、同生成长度、贪心解码（确定性）
  · 用 barrier 文件同步：全部 ready 后才开测，避免把加载期算进延迟
  · 功率采样覆盖整个测量窗口，同时记录独占性（有别人的进程 ⇒ J/token 作废）

不测
----
  · 跨机路由 / 多租户公平性 / 抢占式调度
  · 网络与队列等待（只测「模型拿到请求到吐完 token」这一段）

用法
----
    python remote/measure_coresidency_p99.py --dry-run
    python remote/measure_coresidency_p99.py --out /root/autodl-tmp/co_residency.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FILLER = ("Rayleigh scattering makes the sky blue because air molecules scatter short "
          "wavelengths far more strongly than long ones. ")


# --------------------------------------------------------------------------
# worker：独立子进程，真共驻
# --------------------------------------------------------------------------

def _worker(idx: int, args) -> int:
    import torch                                                            # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer             # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0",
        trust_remote_code=True).eval()

    text = FILLER
    while len(tok(text, add_special_tokens=False)["input_ids"]) < args.prompt_len:
        text += FILLER
    ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"][:args.prompt_len]],
                       device="cuda:0")

    ready = Path(args.barrier_dir) / f"ready_{idx}"
    ready.write_text("1")
    go = Path(args.barrier_dir) / "go"
    t0 = time.time()
    while not go.exists():
        if time.time() - t0 > args.barrier_timeout:
            print(json.dumps({"idx": idx, "error": "barrier timeout"}))
            return 3
        time.sleep(0.05)

    lat, new_tokens = [], 0
    with torch.no_grad():
        for _ in range(args.requests):
            s = time.perf_counter()
            out = model.generate(ids, max_new_tokens=args.max_new,
                                 do_sample=False, use_cache=True,
                                 pad_token_id=tok.eos_token_id)
            e = time.perf_counter()
            lat.append(e - s)
            new_tokens += int(out.shape[1]) - int(ids.shape[1])

    Path(args.worker_out.format(idx=idx)).write_text(json.dumps({
        "idx": idx, "latencies": lat, "new_tokens": new_tokens,
        "requests": args.requests,
    }))
    return 0


# --------------------------------------------------------------------------
# parent
# --------------------------------------------------------------------------

def _rd(p: str) -> float:
    try:
        return float(open(p).read().strip())
    except Exception:
        return float("nan")


def _rapl_watts(domains: list[str], seconds: float) -> float:
    a = [_rd(d + "/energy_uj") for d in domains]
    time.sleep(seconds)
    b = [_rd(d + "/energy_uj") for d in domains]
    tot = 0.0
    for x, y in zip(a, b):
        if x == x and y == y and y >= x:
            tot += (y - x) / 1e6 / seconds
    return tot


def _gpu_domains() -> list[str]:
    base = Path("/sys/class/powercap")
    if not base.exists():
        return []
    # 只取 package 级（子域会重复计数）
    return [str(p) for p in sorted(base.glob("intel-rapl:*"))
            if p.is_dir() and p.name.count(":") == 1]


class Sampler:
    def __init__(self, gpu: int, interval: float = 0.1) -> None:
        self.gpu, self.interval = gpu, interval
        self.pw: list[float] = []
        self.util: list[float] = []
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    def _loop(self) -> None:
        cmd = ["nvidia-smi", f"--id={self.gpu}",
               "--query-gpu=power.draw,utilization.gpu", "--format=csv,noheader,nounits"]
        while not self._stop.is_set():
            try:
                o = subprocess.check_output(cmd, text=True, timeout=5).strip()
                p, u = [x.strip() for x in o.splitlines()[0].split(",")[:2]]
                self.pw.append(float(p))
                self.util.append(float(u))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self) -> None:
        self.pw.clear(); self.util.clear(); self._stop.clear()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def stop(self) -> None:
        self._stop.set()
        if self._th:
            self._th.join(timeout=5)


def foreign_apps(gpu: int, allowed: set[int]) -> list[str]:
    """列出**不属于 allowed 集合**的 GPU 计算进程。空列表 = 卡是干净的。

    ⚠️ `allowed` 必须是父进程 **加上全部 worker**。本脚本的 worker 是独立子进程，
    只排除父 PID 会把**自己的 worker 判成外来进程**，于是 `exclusive` 断言必然失败
    （本次真实踩到）。barrier 之前所有 worker 都已加载完并持有显存，所以这一步必须在
    开闸**前后各查一次**，且两次都要带上完整的 allowed 集合。
    """
    try:
        o = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu}",
             "--query-compute-apps=pid,used_memory,process_name",
             "--format=csv,noheader"], text=True, timeout=10).strip()
    except Exception:
        return []
    return [ln.strip() for ln in o.splitlines()
            if ln.strip() and int(ln.split(",")[0].strip()) not in allowed]


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round(q / 100 * len(s) + 0.5)) - 1))
    return s[k]


def plan(arms: list[int], prompt_len: int, max_new: int, requests: int) -> None:
    print("=" * 94)
    print("共驻的代价面：同一张卡放 K 个租户，p99 会烂到什么程度")
    print("=" * 94)
    print(f"  臂（实例数）：{arms}   每实例 {requests} 个请求，"
          f"prompt {prompt_len} → 生成 {max_new}（贪心，确定性）")
    print()
    print("  先写下来的两个可证伪预测：")
    print("    P1 共驻 p99 必须变差（争用）。若几乎不动 ⇒ 加强论文结论")
    print("    P2 共驻 GPU 级 J/token 必须变好（空闲基线摊薄）。若不变好")
    print("       ⇒ 「共驻省 73.5%」在并发意义上不成立 ⇒ 削弱门面杠杆，必须如实写")
    print()
    print("  每实例独立子进程（真共驻）；barrier 同步，加载期不计入延迟。")
    print("  不测：跨机路由、公平性、抢占、网络/队列等待。")


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="共驻 p99 尾延迟与 GPU 级 J/token")
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/dsa_ppl_run/co_residency.json")
    ap.add_argument("--arms", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--barrier-timeout", type=float, default=600.0)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-idx", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--barrier-dir", default="", help=argparse.SUPPRESS)
    ap.add_argument("--worker-out", default="", help=argparse.SUPPRESS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.worker:
        return _worker(args.worker_idx, args)

    if args.dry_run:
        plan(args.arms, args.prompt_len, args.max_new, args.requests)
        print("\n[dry-run] 未加载模型、未跑请求、未写产物。")
        return 0

    bdir = Path("/tmp/co_res_barrier")
    if bdir.exists():
        for f in bdir.iterdir():
            f.unlink()
    bdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for k in args.arms:
        # 清 barrier
        for f in bdir.iterdir():
            f.unlink()
        wout = "/tmp/co_res_worker_{idx}.json"
        for i in range(k):
            Path(wout.format(idx=i)).unlink(missing_ok=True)

        procs = []
        for i in range(k):
            cmd = [sys.executable, "-u", os.path.abspath(__file__),
                   "--worker", "--worker-idx", str(i),
                   "--model", args.model,
                   "--prompt-len", str(args.prompt_len), "--max-new", str(args.max_new),
                   "--requests", str(args.requests),
                   "--barrier-dir", str(bdir), "--worker-out", wout,
                   "--barrier-timeout", str(args.barrier_timeout)]
            procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL))

        # 等全部 worker 就绪
        t0 = time.time()
        while len(list(bdir.glob("ready_*"))) < k:
            if time.time() - t0 > args.barrier_timeout:
                print("[error] 等 worker 就绪超时", flush=True)
                for p in procs:
                    p.kill()
                return 3
            time.sleep(0.2)
        print(f"[K={k}] {k} 个 worker 就绪（{time.time()-t0:.1f}s）", flush=True)

        # allowed = 父进程 + 全部 worker（worker 是独立 PID，不带上就会误判成外来进程）
        allowed = {os.getpid()} | {p.pid for p in procs}
        pre = foreign_apps(args.gpu, allowed)
        sampler = Sampler(args.gpu)
        sampler.start()
        r0 = time.time()
        (bdir / "go").write_text("1")            # 开闸
        for p in procs:
            p.wait()
        wall = time.time() - r0
        sampler.stop()
        post = foreign_apps(args.gpu, allowed)

        res = [json.loads(Path(wout.format(idx=i)).read_text()) for i in range(k)]
        lat = [x for r in res for x in r["latencies"]]
        ntok = sum(r["new_tokens"] for r in res)
        pw = statistics.mean(sampler.pw) if sampler.pw else float("nan")
        util = statistics.mean(sampler.util) if sampler.util else float("nan")
        per_inst_tps = (ntok / k) / wall if wall else float("nan")
        rows.append({
            "K": k, "wall_s": wall, "new_tokens_total": ntok,
            "requests_total": args.requests * k,
            "lat_p50": pct(lat, 50), "lat_p95": pct(lat, 95), "lat_p99": pct(lat, 99),
            "lat_max": max(lat) if lat else float("nan"),
            "gpu_tokens_per_s": ntok / wall if wall else float("nan"),
            "per_instance_tokens_per_s": per_inst_tps,
            "mean_W": pw, "util_mean": util,
            "j_per_token": pw / (ntok / wall) if wall and ntok else float("nan"),
            "foreign_apps": pre + post,
        })
        print(f"[K={k}] wall={wall:.1f}s  tok={ntok}  "
              f"p50={rows[-1]['lat_p50']:.3f}s p95={rows[-1]['lat_p95']:.3f}s "
              f"p99={rows[-1]['lat_p99']:.3f}s  {pw:.1f} W   "
              f"J/token={rows[-1]['j_per_token']:.5f}", flush=True)

    base = rows[0]
    checks = []
    for r in rows:
        checks.append({"name": f"K{r['K']}_exclusive_gpu", "ok": not r["foreign_apps"],
                       "observed": r["foreign_apps"] or "clean"})
        checks.append({"name": f"K{r['K']}_produced_tokens", "ok": r["new_tokens_total"] > 0,
                       "observed": r["new_tokens_total"]})
    failed = [c for c in checks if not c["ok"]]
    print(f"\n断言：{len(checks) - len(failed)}/{len(checks)} 通过")
    for c in checks:
        print(f"  [{'OK ' if c['ok'] else 'FAIL'}] {c['name']}  {c.get('observed')}")
    if failed:
        print("  ⇒ 有断言未过：相关延迟/能量数字不得引用。")

    print("\n=== 代价面 vs 收益面 ===")
    print(f"{'K':>3}{'p50':>10}{'p95':>10}{'p99':>10}{'J/token':>12}"
          f"{'p99 变化':>12}{'J/token 变化':>14}")
    for r in rows:
        print(f"{r['K']:>3}{r['lat_p50']:>10.3f}{r['lat_p95']:>10.3f}"
              f"{r['lat_p99']:>10.3f}{r['j_per_token']:>12.5f}"
              f"{(r['lat_p99'] / base['lat_p99'] - 1):>11.1%}"
              f"{(r['j_per_token'] / base['j_per_token'] - 1):>13.1%}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "schema": "co_residency_p99/1",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model, "arms": args.arms, "prompt_len": args.prompt_len,
        "max_new": args.max_new, "requests_per_instance": args.requests,
        "purpose": "把容量侧杠杆的代价面量出来：共驻 K 个租户的 p99 与 GPU 级 J/token",
        "predictions": {
            "P1": "共驻 p99 必须变差；若几乎不动 ⇒ 加强论文结论",
            "P2": "共驻 GPU 级 J/token 必须变好；若不变好 ⇒ 共驻省 73.5% 在并发意义上不成立",
        },
        "does_not_measure": ["跨机路由", "多租户公平性", "抢占", "网络/队列等待"],
        "checks": checks, "rows": rows,
    }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\n[out] {out}")
    return 0 if not failed else 3


if __name__ == "__main__":
    raise SystemExit(main())
