#!/bin/bash
# 核对最终一趟的日志（而非 latexmk 的累计输出），确认引用是否真的解析了。
cd /root/autodl-tmp/lumyn_paper

echo "=== 最终 main.log 里的未定义引用 / 引用 ==="
u=$(grep -c 'undefined' main.log 2>/dev/null || echo 0)
echo "  'undefined' 出现次数: $u"
grep -n 'Warning.*undefined' main.log 2>/dev/null | head -10 || echo "  (无)"

echo
echo "=== 交叉引用是否写入了 aux ==="
echo "  newlabel 数量: $(grep -c 'newlabel' main.aux 2>/dev/null || echo 0)"
echo "  bibcite  数量: $(grep -c 'bibcite'  main.aux 2>/dev/null || echo 0)"

echo
echo "=== 页数（多种办法，取能用的）==="
/root/miniconda3/bin/python - <<'PY'
import re, zlib, pathlib
d = pathlib.Path('main.log').read_text(errors='replace')
m = re.findall(r'Output written on main\.pdf \((\d+) pages?, (\d+) bytes\)', d)
if m:
    print(f"  日志记载: {m[-1][0]} 页, {m[-1][1]} 字节")
else:
    p = pathlib.Path('main.pdf').read_bytes()
    # 数页对象
    n = len(re.findall(rb'/Type\s*/Page[^s]', p))
    print(f"  PDF 对象计数: {n} 页")
    # 从 /Count 取
    c = re.findall(rb'/Count\s+(\d+)', p)
    if c:
        print(f"  /Count 字段: {max(int(x) for x in c)} 页")
PY

echo
echo "=== Overfull hbox 明细（前 12 条）==="
grep -E 'Overfull \\hbox' main.log | head -12

echo
echo "=== 是否有未解析的引用（PDF 里会显示 ??）==="
if [ -f main.out ]; then
  echo "  main.out 行数: $(wc -l < main.out)"
fi
