"""Sliding-Window(2048) + H2O heavy-hitter 混合 selector。

Superset cache 策略：永远按 Full 分配 slot；Bridge 模式只对非活跃 slot
做 zero_mask，避免 Bridge<->Full 切换时重算，这是复现最关键的一手工程细节。

后端：优先 torch，无 torch 时自动降级为 numpy（保证无 GPU 环境可测）。
约定:
    _xp(a) -> torch 模块（若 a 是 Tensor 且 torch 可用），否则 numpy 模块。
    判断"是否为 torch 后端"统一用 `_HAS_TORCH and isinstance(a, torch.Tensor)`，
    绝不直接写 `xp is torch`（numpy-only 环境下 `torch` 名字不存在 -> NameError）。
"""
from dataclasses import dataclass
from typing import Any, Optional

try:
    import torch
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

WINDOW = 2048  # 最近保留窗口


def _xp(a: Any):
    """返回 a 所在的后端模块（torch 或 numpy）。"""
    if _HAS_TORCH:
        import torch as _torch
        if isinstance(a, _torch.Tensor):
            return _torch
    return __import__("numpy")


def _to_bool(xp, n: int, device=None):
    if xp is not None and device is not None:
        import torch as _torch
        return _torch.zeros(n, dtype=_torch.bool, device=device)
    return xp.zeros(n, dtype=bool)


@dataclass
class KVCacheView:
    """cache 视图：Full 全分配，Bridge 仅 mask 非活跃 slot。"""
    total_slots: int
    active_mask: Any  # bool 数组, True=保留

    @classmethod
    def full(cls, n: int, device=None) -> "KVCacheView":
        if _HAS_TORCH:
            import torch as _torch
            return cls(n, _torch.ones(n, dtype=_torch.bool, device=device))
        return cls(n, __import__("numpy").ones(n, dtype=bool))

    def to_bridge(self, keep) -> "KVCacheView":
        """keep: bool 数组，标记要保留的 slot（sink + 窗口 + heavy-hitter）。"""
        return KVCacheView(self.total_slots, keep)


def select_keep_mask(attention_scores, k_h2o: int, sink: int = 4):
    """选出 Bridge 模式要保留的 token slot。

    Args:
        attention_scores: 一维数组（torch.Tensor 或 numpy.ndarray），累积注意力分数
        k_h2o: heavy-hitter 保留数
        sink: 固定保留的系统/起始 token 数
    Returns:
        keep: bool 数组，标记保留 slot
    """
    xp = _xp(attention_scores)
    n = int(attention_scores.shape[0])
    device = attention_scores.device if (_HAS_TORCH and xp is not None) else None
    keep = _to_bool(xp, n, device)

    # 1. sink（起始固定保留）
    if sink > 0:
        keep[:min(sink, n)] = True

    # 2. 最近窗口
    if n > WINDOW:
        keep[n - WINDOW:] = True

    # 3. H2O heavy-hitter（按注意力分数 top-k）
    if k_h2o > 0 and n > sink:
        cand = attention_scores[sink:]
        cand_len = int(cand.shape[0])
        if cand_len > 0:
            k = min(k_h2o, cand_len)
            if _HAS_TORCH and xp is not None:
                import torch as _torch
                topk = _torch.topk(cand, k=k, largest=True).indices
            else:
                np = __import__("numpy")
                idx = np.argsort(cand)[::-1][:k]
                topk = np.asarray(idx)
            keep[topk + sink] = True
    return keep
