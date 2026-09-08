import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from casb.bridging.selector import WINDOW, select_keep_mask  # noqa: E402


def test_keep_mask_sink_always_preserved():
    import numpy as np
    mask = select_keep_mask(np.arange(100, dtype=float), k_h2o=10, sink=4)
    assert mask[:4].all()


def test_keep_mask_window_when_long():
    import numpy as np
    n = 2600
    mask = select_keep_mask(np.arange(n, dtype=float), k_h2o=10, sink=4)
    assert mask[-WINDOW:].all()  # 最近 WINDOW 个必须保留


def test_keep_mask_h2o_bounded():
    import numpy as np
    n = 2600
    mask = select_keep_mask(np.arange(n, dtype=float), k_h2o=10, sink=4)
    outside = mask.copy()
    outside[:4] = False
    outside[-WINDOW:] = False
    assert int(np.asarray(outside).sum()) <= 10


def test_keep_mask_respects_input_type():
    """numpy 输入应返回 numpy bool mask（即使装了 torch，也按输入类型分派）。"""
    import numpy as np
    mask = select_keep_mask(np.arange(50, dtype=float), k_h2o=5, sink=4)
    assert len(mask) == 50
    assert not hasattr(mask, "device") or not type(mask).__module__.startswith("torch"), \
        "numpy 输入不应返回 torch 张量"


def test_keep_mask_short_no_window():
    import numpy as np
    mask = select_keep_mask(np.arange(100, dtype=float), k_h2o=10, sink=4)
    assert not (mask[4:].all())  # n<WINDOW 时窗口不激活
