#!/bin/bash
# 入侵痕迹排查：这台实例的 SSH 端口公网可达，而 root 密码曾以明文出现在
# 一份对话记录里。本脚本只做**只读**检查，不修改任何东西。
set -u

echo "=== 1. 当前登录会话 ==="
who 2>/dev/null || echo "  (who 无输出)"
echo "--- w ---"
w -h 2>/dev/null | head -10 || echo "  (w 无输出)"
echo "--- 已建立的 SSH 连接 ---"
(ss -tnp 2>/dev/null || netstat -tnp 2>/dev/null) | grep -E ':22\b' | head -10 || echo "  (读不到)"

echo
echo "=== 2. 成功登录历史（last）==="
last -n 15 2>/dev/null || echo "  (last 不可用)"
echo "--- lastlog ---"
lastlog 2>/dev/null | tail -8 || echo "  (lastlog 不可用)"

echo
echo "=== 3. 失败登录尝试（lastb / auth.log）==="
lastb -n 10 2>/dev/null || echo "  (lastb 不可用或为空)"
for f in /var/log/auth.log /var/log/secure; do
  if [ -f "$f" ]; then
    n=$(grep -c -i 'failed\|invalid\|refused' "$f" 2>/dev/null || echo 0)
    echo "  $f: 失败/无效记录 $n 条"
    grep -i 'failed password\|invalid user' "$f" 2>/dev/null | tail -5
    echo "  --- 来源 IP 统计（前 5）---"
    grep -i 'failed password\|invalid user' "$f" 2>/dev/null \
      | grep -oE '([0-9]{1,3}\.){3}[0-9]{1,3}' | sort | uniq -c | sort -rn | head -5
  else
    echo "  $f 不存在"
  fi
done

echo
echo "=== 4. 可疑进程（非本容器常规）==="
ps -eo pid,ppid,user,etime,pcpu,pmem,args --sort=-pcpu 2>/dev/null | head -15

echo
echo "=== 5. 监听端口 ==="
(ss -tlnp 2>/dev/null || netstat -tlnp 2>/dev/null) | head -15 || echo "  (读不到)"

echo
echo "=== 6. 最近改动过的敏感文件 ==="
for f in /root/.ssh/authorized_keys /root/.bashrc /root/.profile /etc/passwd /etc/shadow; do
  if [ -e "$f" ]; then
    printf "  %-32s %s\n" "$f" "$(stat -c '%y' "$f" 2>/dev/null)"
  fi
done
echo "--- authorized_keys 内容（若有）---"
if [ -f /root/.ssh/authorized_keys ]; then
  wc -l < /root/.ssh/authorized_keys | xargs echo "  行数:"
  cut -c1-80 /root/.ssh/authorized_keys 2>/dev/null | head -5
else
  echo "  (无 authorized_keys)"
fi

echo
echo "=== 7. 定时任务 ==="
ls -la /etc/cron.d/ 2>/dev/null | head
crontab -l 2>/dev/null || echo "  (root 无 crontab)"

echo
echo "=== 8. 资源异常（挖矿迹象）==="
uptime
free -g | head -2
nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader 2>/dev/null | head -3
