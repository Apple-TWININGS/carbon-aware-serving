#!/bin/bash
# 探测远端是否具备编译 LaTeX 的条件。
# 写成文件执行而非内联，避免上层 shell 吃掉 $ 变量。
echo '--- 存活 ---'
uptime | head -1

echo '--- 已有 TeX ---'
for c in pdflatex xelatex lualatex latexmk tectonic pandoc; do
  p=$(command -v "$c" 2>/dev/null)
  if [ -n "$p" ]; then echo "  $c -> $p"; else echo "  $c -> (无)"; fi
done

echo '--- 包管理 ---'
command -v apt-get || echo '  apt-get 无'
command -v conda   || echo '  conda 无'
ls -d /root/miniconda3 2>/dev/null && echo '  miniconda 存在'

echo '--- 磁盘 ---'
df -h / | tail -1

echo '--- 网络（apt 源可达性）---'
for u in https://mirrors.aliyun.com https://deb.debian.org http://archive.ubuntu.com; do
  code=$(timeout 8 curl -sI -o /dev/null -w '%{http_code}' "$u" 2>/dev/null)
  echo "  $u -> ${code:-失败}"
done

echo '--- 发行版 ---'
cat /etc/os-release 2>/dev/null | head -3
