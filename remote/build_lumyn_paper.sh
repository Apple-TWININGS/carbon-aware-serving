#!/bin/bash
# 在远端编译 Lumyn 论文。
#
# 为什么重要：这篇论文此前**从未编译过** —— 作者环境没有 LaTeX 工具链，
# 只有 check_tex.py 做静态检查（括号/环境/引用平衡）。静态检查抓不到排版问题：
# 分页、浮动体位置、字体替换、宏包冲突。本脚本补上这一步。
set -u
cd /root/autodl-tmp/lumyn_paper

echo "=== 0. 静态检查（既有工具，先跑一遍作对照）==="
/root/miniconda3/bin/python check_tex.py main.tex 2>&1 | tail -20
echo

echo "=== 1. 编译（latexmk，自动多趟解析引用）==="
rm -f main.aux main.log main.out main.pdf main.fls main.fdb_latexmk
latexmk -pdf -interaction=nonstopmode -file-line-error main.tex > build.out 2>&1
rc=$?
echo "latexmk 退出码: $rc"

echo
echo "=== 2. 错误 / 警告 ==="
grep -nE '^(!|.*:[0-9]+:)' build.out | head -30 || echo "  (无 ! 开头的错误)"
echo "--- Overfull/Underfull 计数 ---"
echo "  Overfull  \\hbox: $(grep -c 'Overfull \\hbox' build.out)"
echo "  Underfull \\hbox: $(grep -c 'Underfull \\hbox' build.out)"
echo "  Overfull  \\vbox: $(grep -c 'Overfull \\vbox' build.out)"
echo "--- 未定义引用 / 未解析引用 ---"
grep -nE 'undefined|Undefined|multiply defined' build.out | head -10 || echo "  (无)"
echo "--- 缺字警告 ---"
grep -n 'Missing character' build.out | head -10 || echo "  (无)"

echo
echo "=== 3. 产物 ==="
if [ -f main.pdf ]; then
  ls -l main.pdf
  echo "--- 页数 ---"
  pdfinfo main.pdf 2>/dev/null | grep -E 'Pages|Page size' || \
    /root/miniconda3/bin/python -c "
d=open('main.pdf','rb').read()
import re
print('  Pages:', len(re.findall(rb'/Type\s*/Page[^s]', d)))
"
else
  echo "  ** 未生成 main.pdf **"
fi
