"""命令行入口：验证 .gitignore 的复现凭证契约。

逻辑在 scripts/_gitignore_contract.py（单一来源），此处仅做 CLI 适配。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _gitignore_contract import main  # noqa: E402

if __name__ == "__main__":
    main()
