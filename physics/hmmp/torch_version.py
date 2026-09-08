"""torch 版占位：签名需与 reference.py 对齐（由 tests 校验）。"""
import torch


def compute_center_of_mass(pos: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    return (pos * mass.unsqueeze(1)).sum(0) / mass.sum()


def conserved_quantity(mass: torch.Tensor) -> torch.Tensor:
    return mass.sum()
