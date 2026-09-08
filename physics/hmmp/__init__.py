"""惰性导入：无 torch 环境也能跑 numpy 参考。"""
from . import reference  # numpy 参考层，始终可用

def __getattr__(name):
    if name == "torch_version":
        from . import torch_version as _t
        return _t
    raise AttributeError(name)
