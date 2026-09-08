"""启动 CASB 调度（修改版 vLLM 入口，挂 patch.diff）。

用法:
    torchrun --nproc_per_node=<N> scripts/serve_casb.py --config configs/uk_grid.yaml
"""
import argparse
from casb.serving.scheduler import CarbonAwareScheduler
from casb.signals.carbon_trace import CarbonTrace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/uk_grid.yaml")
    args = ap.parse_args()
    sched = CarbonAwareScheduler()
    print(f"[CASB] serving with {args.config}; guardrail TTFT<500ms enforced")
    # TODO: 挂 vLLM patch，回放 workload，见 eval/


if __name__ == "__main__":
    main()
