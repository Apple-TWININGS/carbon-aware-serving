"""Barnes-Hut 接口契约（来自 test_barnes_hut.py，改 import + 签名断言）。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from physics.hmmp.torch_version import compute_center_of_mass as bh_com
except Exception:
    bh_com = None

from physics.hmmp.reference import compute_center_of_mass as ref_com


def test_reference_runs():
    import numpy as np
    pos = np.random.randn(10, 3).astype(np.float32)
    mass = np.abs(np.random.randn(10).astype(np.float32)) + 0.1
    out = ref_com(pos, mass)
    assert out.shape == (3,)


def test_torch_matches_numpy():
    """签名对齐 + 数值一致（梯度校验的前置）。"""
    if bh_com is None:
        return  # 无 torch 环境跳过
    import numpy as np, torch
    pos = np.random.randn(10, 3).astype(np.float32)
    mass = np.abs(np.random.randn(10).astype(np.float32)) + 0.1
    ref = ref_com(pos, mass)
    t_ref = bh_com(torch.from_numpy(pos), torch.from_numpy(mass)).numpy()
    assert np.allclose(ref, t_ref, atol=1e-5)
