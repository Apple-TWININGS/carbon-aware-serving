#!/bin/bash
# 把 Overfull \hbox 精确映射到 PDF 页码。
# 日志里给的是**输入行号**；页码要靠日志中的 [n] 出页标记来定位。
cd /root/autodl-tmp/lumyn_paper

/root/miniconda3/bin/python - <<'PY'
import re, pathlib
log = pathlib.Path('main.log').read_text(errors='replace').splitlines()
page = 0
out = []
for ln in log:
    # 出页标记形如 "[3]" 或 "[3]" 附带文件信息
    for m in re.finditer(r'\[(\d+)\]', ln):
        p = int(m.group(1))
        if p >= page:
            page = p
    if 'Overfull \\hbox' in ln or 'Overfull \\vbox' in ln:
        mm = re.search(r'\(([\d.]+)pt too wide\)', ln)
        ll = re.search(r'at lines (\d+)--(\d+)', ln)
        out.append({"page_upper_bound": page,
                    "pt": float(mm.group(1)) if mm else None,
                    "lines": (ll.group(1), ll.group(2)) if ll else None,
                    "raw": ln.strip()[:110]})
print(f"{'页码(≥)':>8}{'超出pt':>9}{'输入行':>14}  说明")
print("-" * 70)
for r in out:
    print(f"{r['page_upper_bound']:>8}{r['pt']:>9.1f}"
          f"{(r['lines'][0] + '-' + r['lines'][1]) if r['lines'] else '?':>14}"
          f"  {r['raw'][:44]}")

print()
print("=== 出页标记总数（应等于页数）===")
print("  ", max((int(m.group(1)) for ln in log for m in re.finditer(r'\[(\d+)\]', ln)), default=0))
PY

echo
echo "=== 相关输入行附近的内容（判断是表格还是正文）==="
for L in 157 312 338 355 383 503; do
  echo "--- 附近 line $L ---"
  sed -n "$((L-2)),$((L+3))p" main.tex | cut -c1-100
done
