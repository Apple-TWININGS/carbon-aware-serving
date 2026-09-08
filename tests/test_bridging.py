"""bridge selector：sink / 窗口 / heavy-hitter 三者并集。

在无 torch 环境自动用 numpy 替身，保证测试可跑。
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---- torch 兜底：无 torch 时用 numpy 等价替身 ----
try:
    import torch  # noqa
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
    import numpy as _np

    class torch:  # type: ignore
        class Tensor: ...
        @staticmethod
        def zeros(n, **kw): return _np.zeros(n, dtype=bool)
        @staticmethod
        def randn(n): return _np.random.randn(n).astype("float32")
        @staticmethod
        def from_numpy(a): return a
        @staticmethod
        def topk(arr, k, largest=True):
            idx = _np.argsort(arr)[::-1][:k] if largest else _np.argsort(arr)[:k]
            return (arr[idx], _np.asarray(idx, dtype=_np.int64))
        @staticmethod
        def all(): return lambda x: bool(x.all())

import numpy as np  # noqa (供替身内部使用)

from casb.bridging.selector import select_keep_mask, WINDOW


def _scores(n):
    if HAVE_TORCH:
        return torch.randn(n)
    return np.random.randn(n).astype("float32")


def test_keep_contains_sink_and_window():
    n = 4000
    keep = select_keep_mask(_scores(n), k_h2o=64, sink=4)
    assert bool(keep[:4].all())
    assert bool(keep[n - WINDOW:].all())
    assert int(keep.sum()) >= 4 + WINDOW


def test_full_cache_is_all_active():
    from casb.bridging.selector import KVCacheView
    v = KVCacheView.full(100)
    assert bool(v.active_mask.all())


def test_topk_is_heavy_hitter():
    n = 200
    scores = np.zeros(n, dtype="float32"); scores[5:15] = 100.0
    if HAVE_TORCH:
        scores = torch.from_numpy(scores)
    keep = select_keep_mask(scores, k_h2o=10, sink=0)
    assert bool(keep[5:15].all())
