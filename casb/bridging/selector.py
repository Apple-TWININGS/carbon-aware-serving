"""Sliding-Window(2048) + H2O heavy-hitter 混合 selector。

Superset cache 策略：永远按 Full 分配 slot；Bridge 模式只对非活跃 slot
做 zero_mask，避免 Bridge<->Full 切换时重算，这是复现最关键的一手工程细节。

后端：统一按输入运行时类型分派 —— numpy/Tensor 各自返回同类型 bool mask。
判断"输入是否为 torch.Tensor"用 `_was_torch`（看运行时类型），不只看模块装没装。
"""
import importlib.util
from dataclasses import dataclass
from typing import Any

_HAS_TORCH = importlib.util.find_spec("torch") is not None

WINDOW = 2048  # 最近保留窗口


def _was_torch(a: Any) -> bool:
    """判断输入是否为 torch.Tensor（按运行时类型，不只看模块装没装）。"""
    if _HAS_TORCH:
        import torch as _torch
        return isinstance(a, _torch.Tensor)
    return False


def _to_bool(a: Any, n: int, device=None):
    """按输入类型建 bool mask：numpy 输入 -> numpy，torch 输入 -> torch。

    旧版只看 _HAS_TORCH 与 device 是否非空，导致 numpy 输入也可能返回 torch 张量
    （因为 numpy 数组也有 .device 属性），造成前后端不一致。这里统一按输入类型分派。
    """
    if _was_torch(a):
        import torch as _torch
        if device is None:
            device = a.device
        return _torch.zeros(n, dtype=_torch.bool, device=device)
    return __import__("numpy").zeros(n, dtype=bool)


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
    n = int(attention_scores.shape[0])
    device = attention_scores.device if _was_torch(attention_scores) else None
    keep = _to_bool(attention_scores, n, device)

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
            # 按输入是否为 torch.Tensor 选后端（不能用 _HAS_TORCH 判断——那只看模块装没装，
            # 而数据可能是 numpy；必须看 cand 的运行时类型）
            if _was_torch(cand):
                import torch as _torch
                topk = _torch.topk(cand, k=k, largest=True).indices
            else:
                np = __import__("numpy")
                idx = np.argsort(cand)[::-1][:k]
                topk = np.asarray(idx)
            keep[topk + sink] = True
    return keep
