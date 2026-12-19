L=/c/repos/GeneralsAI/GameClient/.cache/rl-ai/ai7; S=/c/repos/GeneralsAI/GameClient/scripts
(tail -n 0 -F $L/log.jsonl 2>/dev/null | grep -E --line-buffered -o '^.{0,40}"event": "(built|excluded|servers_down|collector_died|drain_timeout|error|failed|stopped|updated|critic|critic_rejected)".{0,300}') &
c=$(ls -t $L/c*.log | head -1); p=$(grep -c '"finished"' $c); pf=$(grep -c '"game_failed"' $c); lc=$c; while true; do sleep 600
a=$(powershell -NoProfile -ExecutionPolicy Bypass -File $S/rl_alive.ps1 | tr -d '\r'); [ "$a" != "1 1" ] && echo "loop/guard alive: $a"
f=$(df -BG /c | awk 'NR==2{print $4}' | tr -d G); [ "$f" -lt 60 ] && echo "PC disk low: $f GB"
c=$(ls -t $L/c*.log | head -1); n=$(grep -c '"finished"' $c); fl=$(grep -c '"game_failed"' $c)
[ -n "$p" ] && [ "$c" = "$lc" ] && [ $((n-p)) -lt ${RL_SLOW:-10} ] && [ ! -f "${c%.log}/DONE" ] && echo "slow collection: $((n-p)) games in 10 min ($c)"
[ -n "$pf" ] && [ "$c" = "$lc" ] && [ $((fl-pf)) -ge 10 ] && echo "$((fl-pf)) games failed in 10 min ($c)"
p=$n; pf=$fl; lc=$c
up=$(timeout 30 ssh -i ~/.ssh/vast_ai -p 29032 -o ConnectTimeout=15 root@82.67.210.135 "cut -d. -f1 /proc/uptime" 2>/dev/null | tail -1)
[ -n "$up" ] && [ "$up" -lt 900 ] 2>/dev/null && echo "learner rebooted (uptime ${up}s)"; [ -z "$up" ] && echo "learner unreachable"
done
