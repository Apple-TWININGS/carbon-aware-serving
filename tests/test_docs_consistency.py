"""全仓库文档一致性守卫：旧口径数字不得在无更正语境下出现。

存在理由
--------
本仓库把同一批数字手抄在 README.md / REPRODUCIBILITY.md / PAPER.md /
LEVER_AUDIT.md / eval/summary.py 多处。每一次口径修正都只改了其中
一两处，于是文档之间开始互相矛盾：README 说 full = 178.1 W，回放脚本说 189.36 W，
两者都自称「实测」。

这些错误无法靠人工复查根除——只能靠机器。本测试扫描全仓库 markdown，对每一个
**已废弃的数字**要求其附近出现更正语境（撤回 / 更正 / 旧口径 / 存档 / ⚠️ 等）。
找不到语境即判定为「漂移」，测试失败并指出文件名与位置。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

# 已废弃的数字 → 为什么废弃（用于错误信息）
SUPERSEDED_TOKENS = {
    "178.1": "full 的全窗均值；负载段校正后是 189.36 W",
    "158.7": "bridge 的全窗均值；负载段校正后是 181.18 W",
    "160.38": "bridge 的全窗均值（另一处）",
    "182.23": "full 的全窗原始均值；负载段是 193.71 W",
    "3.6483": "用 158.7 W 算的 bridge J/token；正确值是 4.1651",
    "3.5698": "用 178.1 W 算的 full J/token；正确值是 3.7947",
    "141,978": "数值 bug（logits 含 NaN/Inf），已撤回",
    "7.54 s": "进程内计时的 T_cold，漏了 11.55−7.54≈4s 的解释器与导入；只可作更正引用",
    "87.9 J": "与 7.54 s 配套的 E_cold；L0 fresh 实测为 165.9 J",
}

# 出现这些词即认为该处已如实标注为旧口径
CONTEXT_MARKERS = (
    "撤回", "更正", "旧口径", "存档", "已失效", "修正", "废弃", "不得引用",
    "retract", "superseded", "correct", "wrong", "understate", "~~", "⚠️", "⚠",
)

# 这些文件整体已带归档横幅，逐处检查仍执行，但横幅本身也算语境
DOCS = sorted(p for p in ROOT.glob("*.md") if p.name != "README.md")
DOCS.append(ROOT / "README.md")


def read(p: Path) -> str:
    """读文本并**统一换行为 \\n**。

    ⚠️ 必须归一化。本仓库在 Windows 上检出时是 CRLF，段落分隔符实际是
    `\\r\\n\\r\\n`，而 `paragraph_context` 用 `"\\n\\n"` 切段——匹配不到就返回 -1，
    段落退化成**整个文件**，守卫随之形同虚设（整个文件里当然能找到「旧口径」这类词）。

    这个 bug 只有端到端反向对照（scripts/verify_ci_gate.py）能抓到：
    在内存里拼接字符串时用的是 `\\n`，逻辑看着完全正常。
    """
    return p.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")


# 章节级豁免：标题里带这些词的章节整体视为「更正语境」
RETRACTION_HEADING = re.compile(
    r"retract|撤回|更正|superseded|归档|archive|旧口径", re.IGNORECASE)


def retraction_zones(text: str) -> list[tuple[int, int]]:
    """找出所有「撤回/归档」章节的字符区间 [start, end)。

    逐处检查 ±400 字符不够可靠：表格单元格里的一行数字，其最近的更正用语可能在
    章节标题里，距离超过 400 字符。按章节判定既更准确，也更符合实际阅读方式——
    读者是先看到「## 6. Retraction」再看到那些数字的。

    区间必须延伸到**同级或更高级**的下一个标题，否则 `### 6.1` 这样的子标题会把
    区间切断，导致同一节后半部分的数字被判为泄漏。
    """
    # ⚠️ 必须**跳过围栏代码块**。代码块里的 shell 注释以 `# ` 开头，
    # 会被标题正则误认为 Markdown 标题，从而把归档区间错误地截断。
    # 实测踩过：shell 注释行 ``# --out /tmp/r.csv --power-full 178.1``
    # 被当成一级标题，导致后面真正泄漏的数字落到区间之外。
    heads: list[tuple[int, int, str]] = []
    in_fence = False
    offset = 0
    for raw in text.splitlines(keepends=True):
        stripped = raw.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            offset += len(raw)
            continue
        if not in_fence:
            m = re.match(r"^(?:>\s*)?(#{1,4}) (.*)$", raw.rstrip("\n"))
            if m:
                heads.append((offset, len(m.group(1)), m.group(0)))
        offset += len(raw)
    zones: list[tuple[int, int]] = []
    for i, (start, level, title) in enumerate(heads):
        if not RETRACTION_HEADING.search(title):
            continue
        end = len(text)
        for j in range(i + 1, len(heads)):
            if heads[j][1] <= level:
                end = heads[j][0]
                break
        zones.append((start, end))
    return zones


def in_zone(pos: int, zones: list[tuple[int, int]]) -> bool:
    return any(a <= pos < b for a, b in zones)


# 中文标记无大小写问题，英文标记必须不敏感（"Retracted" / "retracted" 都要算）
CONTEXT_MARKERS_LOWER = tuple(k.lower() for k in CONTEXT_MARKERS)


def has_marker(ctx: str) -> bool:
    low = ctx.lower()
    return any(k in low for k in CONTEXT_MARKERS_LOWER)


def paragraph_context(text: str, pos: int) -> str:
    """取 pos 所在的**段落**（以空行为界），而不是固定字符窗口。

    ⚠️ 这里曾经用 ±400 字符的固定窗口，被反向对照（scripts/verify_ci_gate.py）
    证明是**假守卫**：往 README **末尾**追加「实测满载功耗 178.1W，bridge 158.7W」
    时测试仍然全绿——因为末尾的诚实边界段里恰好有「旧口径」一词，落在 400 字符
    窗口内，于是任何贴在那里的数字都被误判成「已标注」。

    段落级才是正确粒度：一个数字是否被如实标注，取决于**它自己那句话**，
    而不是它附近几百字里恰好出现过某个词。
    """
    start = text.rfind("\n\n", 0, pos) + 2
    end = text.find("\n\n", pos)
    if end == -1:
        end = len(text)
    return text[start:end]


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_superseded_numbers_have_correction_context(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"{path.name} 不存在")
    text = read(path)
    zones = retraction_zones(text)
    leaks: list[str] = []
    for token, why in SUPERSEDED_TOKENS.items():
        for m in re.finditer(re.escape(token), text):
            if in_zone(m.start(), zones):
                continue
            if has_marker(paragraph_context(text, m.start())):
                continue
            line = text[:m.start()].count("\n") + 1
            leaks.append(f"  {path.name}:{line} 出现 {token!r} —— {why}")
    assert not leaks, "旧口径数字出现在无更正语境处：\n" + "\n".join(leaks)


def test_canonical_values_appear_somewhere_prominent() -> None:
    """正确值必须至少出现在 README 或 PAPER 里，否则读者只看到旧值。"""
    full_W = f"{C.LOAD_PHASE_CAL_W['full']:.2f}"
    bridge_W = f"{C.LOAD_PHASE_CAL_W['bridge']:.2f}"
    combined = read(ROOT / "README.md") + read(ROOT / "PAPER.md") \
        + read(ROOT / "LEVER_AUDIT.md")
    assert full_W in combined, f"负载段 full = {full_W} W 未出现在主要文档里"
    assert bridge_W in combined, f"负载段 bridge = {bridge_W} W 未出现在主要文档里"


def test_no_doc_claims_positive_carbon_saving_from_bridge() -> None:
    """任何文档都不得再声称 bridge/精度切换带来正的碳节省。"""
    pattern = re.compile(r"(省碳|省电|saving)[^\n]{0,40}(\+?\s*3\.08%|3\.08%)")
    for p in DOCS:
        if not p.exists():
            continue
        text = read(p)
        for m in pattern.finditer(text):
            ctx = text[max(0, m.start() - 300):m.start() + 300]
            assert any(k in ctx for k in CONTEXT_MARKERS), (
                f"{p.name} 仍在无更正语境下声称 3.08% 的节省"
            )


def test_retracted_headline_is_marked_as_retracted() -> None:
    """撤回的头条（+3.08%）必须带着撤回语境留在文档里，而不是被悄悄删掉。

    删掉它会让读者以为这个数从未存在过；正确的做法是留着并写明它为什么错。
    """
    for name in ("README.md", "PAPER.md"):
        text = read(ROOT / name)
        assert "3.08%" in text, f"{name} 必须保留被撤回的头条（作为反面引用）"
        assert "撤回" in text or "retract" in text.lower(), \
            f"{name} 里的 +3.08% 必须带撤回语境"
