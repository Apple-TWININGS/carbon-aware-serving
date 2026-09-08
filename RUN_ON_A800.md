# CASB · A800 真机运行手册（持久版）

> 本文档是你在 AutoDL A800 上跑真实 CASB 实验的**唯一权威步骤**，随代码入库。
> 目的：把论文幻觉数字替换成**真实可复现**数据。所有路径默认写到**数据盘 `/root/autodl-tmp`**（AutoDL 重置实例不丢），避免"忘存/关机丢数据"。

## 0. 前置检查（一次性）

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 期望：True NVIDIA A800 80GB PCIe
nvidia-smi --query-gpu=index,power.draw,temperature.gpu,utilization.gpu --format=csv
# 期望：能读到真实功耗/温度
pip install -q nvidia-ml-py3 pandas matplotlib   # pandas 仅用于解析 eGRID xlsx
```

## 1. 真实功耗采集 + 真实 Table 1（产物存持久盘）

```bash
cd /root
mkdir -p /root/autodl-tmp/casb_real

# ① 真实功耗 100ms × 60s（含校准 ÷1.023 + MANIFEST）
python scripts/collect_16s.py --duration 60 --interval-ms 100 \
    --carbon-profile flat --carbon-value 400 --out /root/autodl-tmp/casb_real/measurements

LATEST=$(ls -1dt /root/autodl-tmp/casb_real/measurements/*/ | head -1)
cp "$LATEST/power_log.csv" /root/autodl-tmp/casb_real/power_log_real.csv
cp "$LATEST/MANIFEST.json" /root/autodl-tmp/casb_real/MANIFEST_real.json

# ② 真实 full PPL
python eval/run_quality_bench.py --model Qwen/Qwen2-7B-Instruct --mode full \
    --subset 100 --out /root/autodl-tmp/casb_real/quality_qwen_full.json

# ③ 用真实功耗喂回放 → 真实 Table 1
python eval/replay_policy.py --carbon data/carbon/uk_2024_full.csv \
    --power-log /root/autodl-tmp/casb_real/power_log_real.csv \
    --out /root/autodl-tmp/casb_real/casb_full_replay.csv

# ④ 汇总
ls -la /root/autodl-tmp/casb_real/
```

## 2. 下载数据到本机（并入仓库）

AutoDL 控制台 → 文件 → `/root/autodl-tmp/casb_real/` → 下载 `power_log_real.csv`、`quality_qwen_full.json`、`casb_full_replay.csv`。
下载后放入仓库 `data/measurements/` 与 `data/results/`，即可用 `eval/make_table1.py` `/eval/plot_pareto.py` 出最终真实 Table/Pareto。

## 3. 诚实边界（重要）

- **能真跑**：真实功耗(100ms+校准)、真实 full PPL、真实 Table 1（用真实功耗替代估算 208.3W）。
- **暂不能真跑**：`--mode bridge` 的 H2O K/V masking —— 当前 `BridgeAttentionHook` 是骨架
  （只返回原输出），若强跑会得到与 full 相同的**假 PPL**。已加诚实守卫：`masking_implemented=False`
  时拒绝输出，绝不编造。真实 H2O 需在 GPU 上实现 K/V 投影 keep-mask 后置 `True` 才可用。
- **MMLU/GSM8K**：用 `lm-evaluation-harness`（真实 few-shot），本库不伪造分数。

## 4. 复现命令一览

```bash
python scripts/fetch_carbon.py --source uk --year 2024          # 真实 UK 碳强度（本机/网络）
python scripts/fetch_carbon.py --source egrid --subregion CAMX  # 真实 CAISO（需 eGRID xlsx）
bash scripts/run_casb_full.sh                                   # A800 全自动：采集→回放→Pareto→Table1
```
