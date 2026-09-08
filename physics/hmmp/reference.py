"""numpy 黄金参考：质量守恒 + COM，用于校验 torch 版。"""
import numpy as np


def compute_center_of_mass(pos: np.ndarray, mass: np.ndarray) -> np.ndarray:
    return (pos * mass[:, None]).sum(0) / mass.sum()


def conserved_quantity(mass: np.ndarray) -> float:
    """质量严格守恒（校验用）。"""
    return float(mass.sum())
