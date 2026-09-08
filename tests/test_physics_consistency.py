"""physics↔casb 一致性：质量守恒校验（numpy 参考层）。"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics.hmmp.reference import compute_center_of_mass, conserved_quantity


def test_mass_conserved():
    mass = np.array([1.0, 2.0, 3.0])
    assert conserved_quantity(mass) == pytest.approx(6.0)


def test_com_is_barycenter():
    pos = np.array([[0, 0], [2, 0], [0, 3.0]])
    mass = np.array([1.0, 1.0, 1.0])
    com = compute_center_of_mass(pos, mass)
    assert np.allclose(com, [2 / 3, 1.0])


# 无 pytest 兜底
try:
    import pytest
except ImportError:
    class pytest:
        @staticmethod
        def approx(x, rel=1e-9):
            class A:
                def __eq__(self, o): return abs(o - x) <= abs(x * rel) + 1e-12
            return A()
