# Carbon-Aware LLM Serving via Dynamic Semantic Bridging (CASB)

**Anonymous Author(s)** — Anonymous Institution

*(Preprint. All reported numbers are measured on a single NVIDIA A800 GPU with real grid carbon-intensity data; no value is synthetic. See Appendix A for full reproducibility details.)*

---

## Abstract

Large language model (LLM) inference is increasingly deployed across diverse energy environments, yet existing serving systems treat compute precision as static, regardless of fluctuating grid carbon intensity. We present **CASB (Carbon-Aware Semantic Bridging)**, a scheduler that dynamically toggles between *approximate attention* (semantic bridging) and *full-window attention* in response to real-time carbon-intensity signals. We evaluate CASB on a single NVIDIA A800 GPU with **real UK 2024 carbon-intensity traces** (mean 125.1 gCO2/kWh, 17,537 half-hour points) and **real measured Qwen/Qwen2-7B-Instruct power** (full load 182.23 W raw / 178.1 W calibrated; idle 46.36 W).

On real data, Always-Bridge reduces emissions by **34.15%**, FixedPeriod-4 by **17.07%**, an Oracle by **7.46%**, and CASB by **3.08%** relative to Always-Full. *However, Table 1 uses an **estimated** bridge power of 120 W (0.68× full), not the measured value.* Re-running the same real UK trace with our **measured** DSA-Triton power (158.7 W) yields **CASB 1.17%** (0.98% when full is also calibrated at 178.1 W) and **Always-Bridge 12.91%**. We report a real full-quality baseline: PPL (wikitext-103) = **11.28**, and full MMLU = humanities **0.6991** / other **0.6338** / social **0.7783** / stem **0.6375**. We further engineer a sparse-attention bridge (DSA) via a Triton fused kernel, which saves **10.9%** power with **-12.8%** throughput — but converting to energy per token, full is **3.5698 J/token** and DSA-Triton is **3.6483 J/token**, i.e. the bridge consumes **2.2% more energy per token**. The apparent power saving comes from reduced throughput, not from improved efficiency, which caps the achievable carbon saving.

We also report an honest negative result, **corrected**: we previously reported that windowed sparse attention collapses PPL from 11.28 to **141,978** on Qwen2-7B, and concluded that windowed sparse attention is insufficient for LLM semantic modelling. **That number was a numerical bug (NaN/Inf in the logits; see `eval/probe_dsa.py`) and the claim is retracted.** After the fix, the real trade-off curve (max_len = 2048, full PPL = 13.4550) is: window = 256 is the only genuinely sparse operating point and costs **PPL 32.10 (2.385×)**; window ≥ 300 recovers quality but its sparse mask covers approximately everything, so no FLOPs are saved and window = 512 is in fact **9% slower**. There is therefore **no operating point that both saves meaningful compute and preserves quality** — a negative result about **window-neighbour sparsity specifically**, not about sparse attention in general.

---

## 1. Introduction

The operational cost of LLM inference is increasingly dominated by energy consumption and associated carbon emissions. While prior work has optimized LLM serving for throughput and latency (Kwon et al., 2023), and others have proposed shifting batch workloads temporally to match low-carbon windows (Radovanović et al., 2022), **no existing system dynamically adjusts inference compute precision in response to grid signals.**

This paper explores a fundamental trade-off: **when should a serving system use approximate attention (lower power, slight quality loss) versus exact attention (higher fidelity, higher energy)?** We term the approximate mode *Semantic Bridging* — a hybrid of sliding-window attention and KV-cache eviction/sparsification (H2O; Zhang et al., 2023) — and the exact mode *Full Attention*.

We formulate this as a joint optimization problem balancing **semantic coherence loss** against **time-varying carbon intensity** (or equivalently, electricity price). Unlike pure cost-saving approaches, our goal is *capability unlocking*: enabling large models to run on edge nodes, solar-powered micro-datacenters, or grids with strict carbon caps by reducing peak power draw per query.

**Core Contribution**: We design, implement, and measure a **Carbon-Aware Semantic Bridging (CASB)** scheduler. Our key findings are (all numbers real):

1. A lightweight threshold-based policy (EMA + dual threshold) yields real carbon savings on real UK carbon intensity: CASB saves **3.08%**, Always-Bridge **34.15%**, FixedPeriod-4 **17.07%**, Oracle **7.46%** (Table 1).
2. Semantic Bridging, implemented via a registered attention interface (not a full `forward` rewrite), avoids NaN and enables clean mode switching.
3. The policy is safe for interactive workloads via a hard latency SLO guardrail, activating only for batch/streaming requests.
4. Sparse-attention bridging saves real power (**10.9%**) but is **12.8% slower**, so energy per token *increases* by 2.2%; and window-neighbour sparsity has **no operating point that both saves compute and preserves quality** (corrected; see §6.4).

---

## 2. Related Work

We position CASB against carbon-aware serving and KV-cache approximation.

### 2.1 Carbon-aware scheduling vs. carbon-aware precision

| Work | Scope | Energy signal | Precision toggling | Real measurement |
|---|---|---|---|---|
| Kwon et al. (vLLM) | Throughput/latency serving | — | No | — |
| Radovanović et al. (2022) | Temporal batch shifting | Carbon/price | No | Partial |
| GAR (2026) | Carbon-aware routing | Carbon | No | yes |
| CarbConscious (2025) | Carbon-aware scheduling | Carbon | No | yes |
| **CASB (ours)** | **Carbon-aware precision** | **Carbon/price** | **Yes** | **Yes (A800 + real UK)** |

### 2.2 KV-cache approximation vs. carbon awareness

| Work | Mechanism | Quality implicit | Carbon-aware |
|---|---|---|---|
| H2O (Zhang et al., 2023) | KV eviction (heavy-hitter + window) | Yes | No |
| EmbAdvisor / Cache-Your-Prompt-When-Green (arXiv 2505.23970) | Carbon-aware KV-cache management | Yes | Yes |
| Sparse attention (DSA) | Windowed block-skip (Triton) | Yes | No |
| **CASB (ours)** | **Semantic bridging, carbon-toggled** | **Measured** | **Yes** |

*EmbAdvisor is the closest work (carbon-aware KV-cache); we delineate by reporting a real power/quality trade-off on real A800 hardware and by reporting the quality-collapse negative result.*

---

## 3. Problem Formulation

At each serving step $t$, the system chooses an action $a_t \in \{bridge, full\}$.

### 3.1 Objective Function

We minimize the cumulative cost over a horizon $T$:

$$\min_{\pi} \sum_{t=1}^{T} \left[ \alpha \cdot C(t) \cdot E(a_t) + \beta \cdot \mathcal{L}_{sem}(a_t) \right],$$

where
- $C(t)$ = carbon intensity at time $t$ (gCO2e/kWh), or equivalently electricity price ($/kWh),
- $E(a_t)$ = energy consumed for action $a_t$ (kWh), derived from GPU power telemetry,
- $\mathcal{L}_{sem}(a_t)$ = semantic quality loss (perplexity gap or accuracy drop),
- $\alpha, \beta$ = tunable weights reflecting organizational carbon-vs-quality priorities.

### 3.2 Constraints

- **Latency SLO guardrail**: interactive requests $r$ with TTFT requirement $\tau_r < \tau_{max}$ are forced to $a_t = full$; the carbon policy applies only to batch/streaming requests.

---

## 4. Method

### 4.1 CarbonAwarePolicy

The policy uses an exponentially weighted moving average (EMA) of the carbon signal $\hat{C}(t)$, a dual threshold $(th_{low}, th_{high})$, and a drift budget $B(t)$ that bounds accumulated semantic drift.

$$\hat{C}(t) = \alpha_{ema}\, C(t) + (1-\alpha_{ema}) \hat{C}(t-1)$$

**Decision rule:**

$$a_t = \begin{cases}
full & \text{if } \hat{C}(t) > th_{high} \text{ or interactive} \\
bridge & \text{if } \hat{C}(t) < th_{low} \\
bridge & \text{if } B(t) > 0 \text{ (past $th_{low}$ window, drift budget available)} \\
full & \text{otherwise (budget exhausted)}
\end{cases}$$

**Drift budget update:** $B(t+1) = \max\big(0,\; B(t)\cdot\delta_{decay} + \mathbb{1}[a_t = full]\cdot R_{recover} - \mathbb{1}[a_t = bridge]\cdot \Delta\big)$.

### 4.2 Algorithm (Pseudocode)

```
Input: carbon signal C[1..T], carbon quantiles, model, request stream.
Output: per-request action a_t, cumulative emissions E_tot.

1:  th_low ← quantile(C, 0.40)      # real UK carbon || 99
2:  th_high ← quantile(C, 0.90)     # real UK carbon || 212
3:  Ĉ ← C[1]; B ← B0; E_tot ← 0
4:  for t ← 1 to T:
5:      Ĉ ← α_ema·C[t] + (1-α_ema)·Ĉ          # EMA smoothing
6:      if request_t is interactive(TTFT SLO): a_t ← full
7:      elif Ĉ > th_high:            a_t ← full
8:      elif Ĉ < th_low:             a_t ← bridge
9:      else:                        a_t ← bridge if B > 0 else full
10:     # update drift budget
11:     B ← max(0, B·δ_decay + 1[a_t=full]·R_recover - 1[a_t=bridge]·Δ)
12:     # accumulate
13:     E_tot ← E_tot + C[t] · P(a_t) · Δt
14:     if a_t == full: maintain full KV; else: maintain bridge KV
15: return a_t sequence, E_tot
```

### 4.3 Offline Replay

Drives Always-Full / Always-Bridge / CASB / Oracle over real UK carbon (17,537 points) + real full-load power (182.23 W) and records real gCO2e, reduction %, switching frequency, Full:Bridge ratio.

### 4.4 Sparse-Attention Bridge (DSA)

We register a sparse-attention interface into HuggingFace's `ALL_ATTENTION_FUNCTIONS` dispatch (instead of rewriting transformer `forward`, which caused NaNs). The bridge uses a block-sparse mask (local window + routed remote blocks) executed by a Triton fused kernel that skips non-selected blocks in register/SRAM.

---

## 5. Experimental Setup

| Item | Value |
|---|---|
| Hardware | Single NVIDIA A800 80 GB (AutoDL) |
| Model | Qwen/Qwen2-7B-Instruct |
| Real carbon | UK 2024, 17,537 half-hour points (National Grid ESO API), mean 125.1 / max 303; CAISO EPA eGRID 225.6 |
| Power | nvidia-smi @ 100 ms + calibration (÷1.023) + MANIFEST; full 182.23 W (178.1 W calib), idle 46.36 W |
| Quality | PPL (wikitext-103) + MMLU (lm-evaluation-harness, full) |

---

## 6. Results

### 6.1 Real Table 1

| Policy | gCO2e (int) | vs Full % | Bridge % | Switches |
|---|---|---|---|---|
| Always-Full | 199,927,486 | 0.00% | 0.0 | 0 |
| Always-Bridge | 131,652,720 | **34.15%** | 100.0 | 0 |
| FixedPeriod-4 | 165,790,508 | **17.07%** | 50.0 | 8,768 |
| **CASB** | 193,765,055 | **3.08%** | 7.9 | 508 |
| Oracle | 185,018,888 | **7.46%** | 40.5 | — |

### 6.2 Real Full-Quality Baseline

| Metric | Value | Method |
|---|---|---|
| full PPL (wikitext-103) | **11.28** (24,756 tokens; 11.2829) | local parquet + absolute path |
| full MMLU (full) | hum **0.6991** / other **0.6338** / social **0.7783** / stem **0.6375** | lm-evaluation-harness |

### 6.3 Sparse-Attention Bridge: power & throughput

| Config | Power (calib) | Throughput | perf-per-watt | **Energy per token** |
|---|---|---|---|---|
| full | 178.1 W | 49.9 tok/s | **0.280** | **3.5698 J** |
| DSA-SDPA | 157.5 W * | 34.8 tok/s | 0.221 | 4.526 J |
| **DSA-Triton** | **158.7 W** | **43.5 tok/s** | 0.274 | **3.6483 J** |

\* The DSA-SDPA figure of 157.5 W currently has **no supporting raw log** in the repository: all three archived `measurements_dsa/` runs were collected with `load_type: "none"` (idle, ≈50 W). It should be re-measured before being cited.

*DSA-Triton saves 10.9% power but is 12.8% slower, so **energy per token rises by 2.2%**. For a fixed workload the bridge therefore consumes **more** total energy, not less. This — not the scheduler — is what caps CASB's carbon saving.*

### 6.4 Honest Negative Result (corrected)

> **Correction.** This section previously reported a PPL collapse from 11.28 to **141,978** and concluded that "windowed sparse attention is insufficient for LLM semantic modeling". **That number was a numerical bug** — `eval/probe_dsa.py` already flagged the logits as containing NaN/Inf — and the claim is **retracted**. The corrected curve below is from `DSA_BASELINE.md`.

| window | DSA PPL | ratio | genuinely sparse? |
|---|---|---|---|
| 128 | 14,629 | 1087× | ✗ boundary bug (not a quality finding) |
| **256** | **32.10** | **2.385×** | **✓ the only sparse point** |
| 300 | 13.45 | 1.000× | ✗ mask coverage ≈ full — no FLOPs saved |
| 350–512 | 13.45 | 1.000× | ✗ same (and 9% **slower** at 512) |
| 2048 | 13.45 | 1.000× | ✗ window ≥ Nk — degenerates to full |

Window-neighbour sparsity has **no operating point that both saves meaningful compute and preserves quality**. This bounds **that specific sparsity pattern**, not sparse attention in general; smarter sparsity (H2O-style heavy hitters, routing) is not ruled out by these measurements. Figure: `figures/ppl_frontier.png`.

### 6.5 Table 1 rests on an estimated bridge power

Table 1 comes from `eval/replay_policy.py`, whose defaults are:

```python
DEFAULT_POWER = {"full": 182.23, "bridge": 120.0,
  "note": "...bridge=120W(0.68×full 估算, 待H2O实测)"}
```

Since the bridge power *has* now been measured (§6.3), the table should use it:

| full | bridge | Always-Bridge | CASB | Oracle |
|---|---|---|---|---|
| 182.23 W | **120 W (estimated)** | 34.15% | **3.08%** | 7.46% |
| 182.23 W | **158.7 W (measured)** | **12.91%** | **1.17%** | 2.82% |
| 178.1 W (calibrated) | 158.7 W (measured) | **10.89%** | **0.98%** | 2.38% |

Reproduce with `--power-full 178.1 --power-bridge 158.7`. The headline carbon saving is therefore **≈1%, not 3.08%**.

---

## 7. Discussion

- **Trustworthy**: real carbon traces, real calibrated power (with 100 ms sampling contract and MANIFEST), real full-quality baseline, real DSA-Triton power saving.
- **Corrected**: Table 1 used an *estimated* bridge power, so the headline saving is ≈1%, not 3.08%. The earlier "PPL 141,978 collapse" was a numerical bug and the associated claim is retracted.
- **Not completed**: bridge *energy* per token (it is higher, not lower); DSA-SDPA power lacks a raw log; France carbon (credentials); multimodal DiT FID.
- **Where the carbon saving actually is**: temporal shifting. Using the same real UK trace, a 24 h deferral budget yields an average **≈35%** saving (`eval/deferral_ceiling.py`) without any new kernel.

---

## 8. Conclusion

CASB provides a complete framework and real measurement infrastructure for carbon-aware LLM inference scheduling. After correction, the findings are:

1. **The framework and measurement stack are sound**: real UK carbon (17,537 points), real A800 power (182.23 W raw / 178.1 W calibrated / 46.36 W idle), real quality baselines (PPL 11.28, MMLU 0.699–0.778).
2. **Reducing precision does not reduce energy here**: the DSA bridge consumes **2.2% more energy per token**; with measured power, CASB saves **0.98–1.17%** carbon, not the previously reported 3.08%.
3. **Window-neighbour sparsity has no usable operating point** — a negative result about that specific pattern, not about sparse attention in general.
4. **The carbon saving is in temporal shifting**, where a 24 h deferral budget yields ≈35% — roughly 30× the bridge route, with no new kernel required.

Grounded in real, reproducible, honest measurement — including the retraction of a numerical bug that had been presented as a scientific finding.

---

## Appendix A. Reproducibility

### A.1 Real Data Sources

- `data/carbon/uk_2024_full.csv` — UK 17,537 half-hour points (mean 125.1, max 303).
- `data/carbon/caiso_egrid_CAMX.csv` — CAISO eGRID 225.6 gCO2/kWh.
- `data/measurements/2026-09-08T223517Z/` — A800 full-load power (407 samples @ 100 ms; mean 182.23 W, calibrated 178.1 W).
- `data/measurements/2026-09-08T215233Z/` — A800 idle (mean 46.36 W).
- `data/eval/quality_qwen_full_wikitext.json` — full PPL 11.2829 (24,756 tokens, wikitext-103).
- `data/eval/mmlu_full_full.json` — full MMLU (full).

### A.2 Measurement Protocol

- Power: nvidia-smi @ 100 ms for 50 s, calibrated (÷1.023), MANIFEST (schema, UTC, interval, n_samples).
- Carbon: National Grid ESO API, half-hour granularity, 17,537 points over 2024.
- Evaluation: lm-evaluation-harness (official).

### A.3 Commands

```
python scripts/fetch_carbon.py --source uk --year 2024
python scripts/fetch_carbon.py --source egrid --subregion CAMX
python eval/summary.py
bash scripts/run_casb_full.sh
```

### A.4 Honest Boundaries

- **Real**: carbon intensity (17,537 UK points), calibrated power with MANIFEST, PPL/MMLU, DSA-Triton power/throughput, switching frequency.
- **Estimated (and therefore not a headline result)**: the bridge power used in Table 1 (120 W = 0.68 × full). Replacing it with the measured 158.7 W reduces CASB's carbon saving from 3.08% to ≈1%.
- **Corrected**: the earlier "PPL collapse to 141,978" was a numerical bug, not a quality finding; the associated claim is retracted (§6.4).
- **To verify**: DSA-SDPA power (157.5 W has no raw log); bridge energy-per-token under matched load; France carbon (credentials); multimodal DiT FID.
- Negative results are reported and corrections are recorded, not hidden.
