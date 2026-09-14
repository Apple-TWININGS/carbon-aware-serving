#!/bin/bash
# 渲染 PDF 页面为 PNG，用于**目视核对**排版问题。
# 论文 README 明确要求「在有 TeX 的机器上编译并读 PDF」——本脚本产出可读的图。
set -u
export DEBIAN_FRONTEND=noninteractive
if ! command -v pdftoppm >/dev/null 2>&1; then
  apt-get install -y --no-install-recommends poppler-utils >/dev/null 2>&1
fi
cd /root/autodl-tmp/lumyn_paper
command -v pdftoppm && pdftoppm -v 2>&1 | head -1

rm -f page-*.png
pdftoppm -png -r 110 main.pdf page
echo "=== 渲染结果 ==="
ls -l page-*.png | awk '{print "  " $9, $5 " B"}'

echo
echo "=== 每页对应的 Overfull 行号定位（把输入行号映射到页码）==="
grep -nE 'Overfull \\hbox' main.log | head -12
echo
echo "（日志里给的是**输入行号**，不是页码；下面的 PNG 用于逐页目视）"
