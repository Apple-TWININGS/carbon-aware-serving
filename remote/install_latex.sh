#!/bin/bash
# 在远端安装最小可用的 LaTeX 工具链，用于编译 Lumyn 论文。
# 论文需要的宏包：geometry amsmath amssymb booktabs graphicx microtype hyperref
set -x
export DEBIAN_FRONTEND=noninteractive

apt-get update -qq
apt-get install -y --no-install-recommends \
    texlive-latex-base \
    texlive-latex-recommended \
    texlive-latex-extra \
    texlive-fonts-recommended \
    latexmk

set +x
echo "=== 安装结果 ==="
for c in pdflatex latexmk; do
  p=$(command -v "$c" 2>/dev/null) && echo "  $c -> $p" || echo "  $c -> (仍无)"
done
echo "=== 关键宏包是否就位 ==="
for pkg in geometry amsmath amssymb booktabs graphicx microtype hyperref; do
  f=$(kpsewhich ${pkg}.sty 2>/dev/null)
  if [ -n "$f" ]; then echo "  $pkg -> $f"; else echo "  $pkg -> (缺)"; fi
done
df -h / | tail -1
