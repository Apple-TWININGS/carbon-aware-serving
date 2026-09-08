"""physics: 数值校验层。

HMMP (宇宙学 N 体 Barnes-Hut) 在这里的唯一职责是:
**作为质量守恒 / 力一致性的黄金参考**, 证明 CASB 的 bridge 近似不会
无声掉点. numpy 版与 torch 版签名对齐, 可用 gradient check 校验.

⚠️ 本层禁止被 casb/ 反向 import —— 单向依赖边界.
"""
