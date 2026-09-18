#!/usr/bin/env python3
"""DSA 稀疏的能量侧：**只报 E/N（J/token）**，并把"到底有没有稀疏"钉住。

为什么必须重做
--------------
此前那批实验报的是绝对功率「省电 −10.9%」：

    Full : 178.1 W / 49.9 tok/s = 3.569 J/token
    DSA  : 158.7 W / 43.5 tok/s = 3.648 J/token      → 每 token 反而多耗 2.2%

**低功率不等于省能量。** 稀疏实现变慢之后，功率降一点、时间涨一截，净效果是
每 token 更贵。本仓库自己的 §6 早就是这个口径（功耗 −12.3%、吞吐 −32.6%
⇒ E/N +21~31%），这批实验却报了绝对功率。

而且那批数据连"有没有稀疏"都没验：评测语料仅 14–256 token，`Nk <= window`
使掩码退回全连接 ⇒ 测的是 full 对 full 的两次实现开销对比。

本脚本
------
  · 工作负载与 PPL 实验一致（2048 token 的 prefill，use_cache=False）
  · 每条臂都断言真的稀疏（kept_frac < 1、接口被调用）
  · 报 tokens/s、**J/token**、以及功率（仅作支撑信息，不作结论）
  · 用后台线程采 nvidia-smi 的 power.draw

不测：端到端服务能效（另见 measure_bridge_vs_full.py）、decode 阶段、
      主机/节点功耗（主机不在账内）。

用法
----
    python remote/measure_dsa_energy.py --dry-run
    python remote/measure_dsa_energy.py --out /root/autodl-tmp/dsa_ppl_run/dsa_energy.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CALLS = [0]
SPARSE = [0]
KEPT = [0.0, 0]
FOREIGN: dict = {}


def _install_guard() -> None:
    import torch                                                            # noqa: PLC0415

    import casb.bridging.dsa_interface as di                                 # noqa: PLC0415

    orig = di.dsa_sparse_attention_forward

    def wrapped(module, query, key, value, attention_mask=None, **kw):
        CALLS[0] += 1
        nq, nk = int(query.shape[2]), int(key.shape[2])
        nwin = int(getattr(module, "dsa_window", 0) or 0)
        rb = getattr(module, "dsa_remote_blocks", None)
        rb = 2 if rb is None else int(rb)
        if 0 < nwin < nk:
            keep = di._sasa_bool(nq, nk, nwin, rb, device=query.device)
            f = float(keep.float().mean())
            KEPT[0] += f
            KEPT[1] += 1
            if f < 1.0:
                SPARSE[0] += 1
        else:
            KEPT[0] += 1.0
            KEPT[1] += 1
        return orig(module, query, key, value, attention_mask, **kw)

    di.ALL_ATTENTION_FUNCTIONS["dsa_sparse"] = wrapped


class PowerSampler:
    """后台线程采 power.draw（W）与 utilization.gpu（%）。

    同时记录 **foreign 计算进程**：`power.draw` 是**整卡**读数，一旦有别的进程在跑，
    J/token 立刻失真。2026-09-18 真实场景：同机的另一个实例在装 vLLM、跑 LONG 库与
    Qwen 模型。本实验当时**时间上错开且在不同机器**（产物 14:41:54 落盘，
    对方 14:46 才开始），但"错开"不能靠事后回忆断言 —— 必须现场记录、事后可查。
    """

    def __init__(self, idx: int = 0, interval: float = 0.05) -> None:
        self.idx, self.interval = idx, interval
        self.samples: list[float] = []
        self.util: list[float] = []
        self.mem: list[float] = []
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    def _loop(self) -> None:
        cmd = ["nvidia-smi", f"--id={self.idx}",
               "--query-gpu=power.draw,utilization.gpu,memory.used",
               "--format=csv,noheader,nounits"]
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, timeout=5).strip()
                pw, ut, mem = [x.strip() for x in out.splitlines()[0].split(",")[:3]]
                self.samples.append(float(pw))
                self.util.append(float(ut))
                self.mem.append(float(mem))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self) -> None:
        self.samples.clear()
        self.util.clear()
        self.mem.clear()
        self._stop.clear()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def stop(self) -> None:
        self._stop.set()
        if self._th:
            self._th.join(timeout=5)


def foreign_compute_apps(gpu: int, mine: int) -> list[str]:
    """列出**不属于本进程**的 GPU 计算进程。空列表 = 卡是干净的。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu}",
             "--query-compute-apps=pid,used_memory,process_name",
             "--format=csv,noheader"], text=True, timeout=10).strip()
    except Exception:
        return []
    bad = []
    for ln in out.splitlines():
        if not ln.strip():
            continue
        pid = ln.split(",")[0].strip()
        if pid != str(mine):
            bad.append(ln.strip())
    return bad


def _summarize(s: "PowerSampler", dt: float, n_tok: int) -> dict:
    """把采样汇总成一行结果。**同时给出功率、吞吐、util 与 J/token** —— 四者缺一，
    "功率降了" 就容易被误读成 "省电了"。"""
    tps = n_tok / dt
    pw = statistics.mean(s.samples) if s.samples else float("nan")
    ut_mean = statistics.mean(s.util) if s.util else float("nan")
    idle_frac = ((sum(1 for u in s.util if u < 50) / len(s.util))
                 if s.util else float("nan"))
    u95 = (statistics.quantiles(s.util, n=20)[-1] if len(s.util) >= 20
           else (max(s.util) if s.util else float("nan")))
    m95 = (statistics.quantiles(s.mem, n=20)[-1] if len(s.mem) >= 20
           else (max(s.mem) if s.mem else float("nan")))
    return {"j_per_token": pw / tps, "tokens_per_s": tps, "mean_W": pw,
            "seconds": dt, "n_samples": len(s.samples),
            "util_mean": ut_mean, "util_p95": u95, "idle_frac": idle_frac,
            "mem_p95_mib": m95}


def plan(max_len: int, n_chunk: int, windows: list[int]) -> None:
    print("=" * 92)
    print("DSA 稀疏的能量侧（只报 J/token，并把『有没有真稀疏』钉住）")
    print("=" * 92)
    print(f"  工作负载：prefill {n_chunk} 条 × {max_len} token，use_cache=False")
    print(f"  臂：full + DSA window {windows}")
    print()
    print("  每臂断言：接口被调用 > 0 且真的稀疏（kept_frac<1）")
    print("  报：tokens/s、**J/token**（= mean_W / (tok/s)）、mean_W（仅支撑信息）")
    print()
    print("  不测：端到端服务能效、decode 阶段、主机功耗。")
    print("  口径警告：低功率 ≠ 省能量。旧口径『省电 10.9%』实为 +2.2% J/token。")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="DSA 稀疏的能量侧（J/token 口径）")
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--parquet",
                    default="/root/autodl-tmp/wikitext/wikitext-103-raw-v1/"
                            "test-00000-of-00001.parquet")
    ap.add_argument("--out", default="/root/autodl-tmp/dsa_ppl_run/dsa_energy.json")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--n-chunk", type=int, default=40)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--windows", type=int, nargs="+", default=[1536, 1024])
    ap.add_argument("--remote-blocks", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--mode", choices=["prefill", "decode"], default="prefill",
                    help="prefill = 2048-token 前向（GPU 打满）；"
                         "decode = batch1 逐 token 自回归（GPU 未喂饱）")
    ap.add_argument("--decode-len", type=int, default=256,
                    help="decode 模式生成多少 token（含 KV cache）")
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        plan(args.max_len, args.n_chunk, args.windows)
        print("\n[dry-run] 未加载模型、未计时、未采功率、未写产物。")
        return 0

    import torch                                                            # noqa: PLC0415
    from datasets import load_dataset                                       # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer            # noqa: PLC0415

    from casb.bridging.dsa_interface import register_dsa_sparse_attn        # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    ds = load_dataset("parquet", data_files=args.parquet, split="train")
    raw = [t for t in ds["text"] if t.strip()]
    stream_ids = tok("\n\n".join(raw), add_special_tokens=False)["input_ids"]
    chunks = [stream_ids[i:i + args.max_len]
              for i in range(0, len(stream_ids) - args.max_len, args.max_len)][:args.n_chunk]
    print(f"[corpus] {len(chunks)} 条 × {len(chunks[0])} token（拼接成流再切块，"
          f"保证 window 生效）", flush=True)

    def load(impl):
        return AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda:0",
            trust_remote_code=True, attn_implementation=impl).eval()

    def measure(model):
        """返回 (J/token, tokens_per_s, mean_W, seconds, 采样数, util_p95, mem_p95)。"""
        import os                                                           # noqa: PLC0415
        mine = os.getpid()
        pre = foreign_compute_apps(args.gpu, mine)
        if pre:
            print(f"  ⚠️ 开始前卡上已有别人的计算进程：{pre}", flush=True)

        for c in chunks[:5]:                       # 预热
            ids = torch.tensor([c], device="cuda:0")
            with torch.no_grad():
                model(ids, use_cache=False)
        torch.cuda.synchronize()

        s = PowerSampler(args.gpu)
        s.start()
        t0 = time.perf_counter()
        n_tok = 0
        for _ in range(args.reps):
            for c in chunks:
                ids = torch.tensor([c], device="cuda:0")
                with torch.no_grad():
                    model(ids, use_cache=False)
                n_tok += int(ids.shape[1])
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        s.stop()
        post = foreign_compute_apps(args.gpu, mine)

        tps = n_tok / dt
        FOREIGN.setdefault("pre", []).extend(pre)
        FOREIGN.setdefault("post", []).extend(post)
        return _summarize(s, dt, n_tok)

    def measure_decode(model):
        """batch-1 自回归解码：**复现「功率降了但每 token 更费电」的那个场景**。

        为什么要单独做一次：decode 时 `_sasa_bool` 有 `if Nq == 1: keep = causal`
        的特判 ⇒ **根本没有稀疏**，只是在完整因果注意力外面套了一层 Python 侧
        掩码构造。那层活是 host 侧的 ⇒ GPU 在 kernel 之间空转 ⇒
        **按墙钟平均的 power.draw 会下降**，但墙钟涨得更多 ⇒ J/token 上升。
        只报功率就会得出"省电"的错误结论。
        """
        import os                                                           # noqa: PLC0415
        mine = os.getpid()
        pre = foreign_compute_apps(args.gpu, mine)
        if pre:
            print(f"  ⚠️ 开始前卡上已有别人的计算进程：{pre}", flush=True)

        ids = torch.tensor([stream_ids[:args.prompt_len]], device="cuda:0")
        with torch.no_grad():
            out = model(input_ids=ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
        for _ in range(5):                                   # 预热
            with torch.no_grad():
                out = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:].argmax(-1)
        torch.cuda.synchronize()

        s = PowerSampler(args.gpu)
        s.start()
        t0 = time.perf_counter()
        n_tok = 0
        for _ in range(args.reps):
            for _ in range(args.decode_len):
                with torch.no_grad():
                    out = model(input_ids=nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1:].argmax(-1)
                n_tok += 1
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        s.stop()
        FOREIGN.setdefault("pre", []).extend(pre)
        FOREIGN.setdefault("post", []).extend(foreign_compute_apps(args.gpu, mine))
        return _summarize(s, dt, n_tok)

    measure = measure_decode if args.mode == "decode" else measure

    rows = []
    m = load("sdpa")
    r_full = measure(m)
    j_full = r_full["j_per_token"]
    print(f"[full] {r_full['tokens_per_s']:8.1f} tok/s  {r_full['mean_W']:6.1f} W"
          f"  util_mean={r_full['util_mean']:5.1f}%  idle={r_full['idle_frac']:.2f}"
          f"  →  {j_full:.4f} J/token", flush=True)
    del m
    torch.cuda.empty_cache()

    for w in args.windows:
        CALLS[0] = SPARSE[0] = 0
        KEPT[0] = KEPT[1] = 0.0
        register_dsa_sparse_attn(window=w, remote_blocks=args.remote_blocks)
        m = load("dsa_sparse")
        for mod in m.modules():
            if mod.__class__.__name__.endswith("Attention"):
                mod.dsa_window = w
                mod.dsa_remote_blocks = args.remote_blocks
        _install_guard()
        r = measure(m)
        kf = (KEPT[0] / KEPT[1]) if KEPT[1] else float("nan")
        d_pw = r["mean_W"] / r_full["mean_W"] - 1
        d_tp = r["tokens_per_s"] / r_full["tokens_per_s"] - 1
        d_j = r["j_per_token"] / j_full - 1
        print(f"[w={w}] {r['tokens_per_s']:8.1f} tok/s  {r['mean_W']:6.1f} W"
              f"  util_mean={r['util_mean']:5.1f}%  idle={r['idle_frac']:.2f}"
              f"  →  {r['j_per_token']:.4f} J/token"
              f"   | 功率 {d_pw:+.1%}  吞吐 {d_tp:+.1%}  **J/token {d_j:+.1%}**"
              f"  calls={CALLS[0]} 真稀疏={SPARSE[0]} kept={kf:.3f}", flush=True)
        r.update({"window": w, "j_ratio_vs_full": r["j_per_token"] / j_full,
                  "power_ratio_vs_full": 1 + d_pw, "tps_ratio_vs_full": 1 + d_tp,
                  "calls": CALLS[0], "sparse_calls": SPARSE[0], "kept_frac": kf})
        rows.append(r)
        del m
        torch.cuda.empty_cache()

    foreign = FOREIGN.get("pre", []) + FOREIGN.get("post", [])
    checks = [{"name": "full_baseline_measured", "ok": j_full > 0, "observed": j_full},
              {"name": "gpu_was_exclusive", "ok": not foreign,
               "observed": (foreign or "clean"),
               "note": "power.draw 是整卡读数；有别人的进程 ⇒ J/token 失真不得引用"}]
    for r in rows:
        checks.append({"name": f"w{r['window']}_really_sparse",
                       "ok": r["calls"] > 0 and r["sparse_calls"] > 0 and r["kept_frac"] < 1.0,
                       "observed": {"calls": r["calls"],
                                    "sparse_calls": r["sparse_calls"],
                                    "kept_frac": r["kept_frac"]}})
    failed = [c for c in checks if not c["ok"]]
    print(f"\n断言：{len(checks) - len(failed)}/{len(checks)} 通过")
    for c in checks:
        print(f"  [{'OK ' if c['ok'] else 'FAIL'}] {c['name']}  {c.get('observed')}")
    if failed:
        print("  ⇒ 有断言未过：J/token 不得引用。")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "schema": "dsa_energy/1",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model, "mode": args.mode,
        "max_len": args.max_len, "n_chunk": args.n_chunk,
        "decode_len": args.decode_len, "prompt_len": args.prompt_len,
        "reps": args.reps, "windows": args.windows,
        "remote_blocks": args.remote_blocks,
        "purpose": "DSA 稀疏的能量侧，只报 E/N（J/token）",
        "why_redo": "旧口径报绝对功率『省电 10.9%』，实为每 token 多耗 2.2%；"
                    "且未验证真的稀疏（语料过短使掩码退回全连接）",
        "does_not_measure": ["端到端服务能效", "decode 阶段", "主机/节点功耗"],
        "exclusivity": {"foreign_apps_seen": foreign or [],
                        "note": "power.draw 是整卡读数；非空则 J/token 不得引用"},
        "full": r_full,
        "checks": checks, "rows": rows,
    }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"[out] {out}")
    return 0 if not failed else 3


if __name__ == "__main__":
    raise SystemExit(main())
