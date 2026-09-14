# RESULTS_PAPER.md（已归档，勿引用）

**本文件已归档。** 它是 CASB 的旧版中文稿，头条数字（Always-Bridge +34.15%、
CASB +3.08%）建立在三重口径错误之上，**全部已撤回**：

| 错误 | 旧称 | 修正后 |
|---|---|---|
| ① bridge 功耗用**估算值** 120 W（0.68×full），从未实测 | —— | 负载段实测 **181.18 W** |
| ② 「省电 10.9%」实为**占空比差异**（full 91% vs bridge 83% 负载） | 178.1 / 158.7 W（全窗均值） | 负载段 **189.36 / 181.18 W** |
| ③ 按**功率**计而非按**每 token 能量**计，漏掉 12.8% 吞吐惩罚 | +2.2% J/token | **+9.8% J/token** |

修正后回放**符号翻转**：CASB **−0.63%**、Always-Bridge **−9.76%**、
Oracle −4.48%、FixedPeriod-4 −4.54%——**所有用 bridge 的策略都比 Always-Full 更差**。

**正文与结论一律以 [`PAPER.md`](PAPER.md) 为准**（*Selection Only Multiplies the
Shiftable Share: A Measured Lever Hierarchy for Carbon-Aware LLM Serving*），
实测证据链见 [`LEVER_AUDIT.md`](LEVER_AUDIT.md)，口径的单一事实来源是
`eval/canonical.py`（由 `tests/test_canonical.py` 从原始功耗日志重算校验）。

保留本文件只为审计痕迹：它的失效方式本身就是本工作最有价值的发现之一，
完整复盘见 `PAPER.md` §6 与 [`FORMULA_AUDIT.md`](FORMULA_AUDIT.md)。
