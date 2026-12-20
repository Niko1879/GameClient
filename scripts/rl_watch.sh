L=/c/repos/GeneralsAI/GameClient/.cache/rl-ai/ai7; S=/c/repos/GeneralsAI/GameClient/scripts
(tail -n 0 -F $L/log.jsonl 2>/dev/null | grep -E --line-buffered -o '^.{0,40}"event": "(built|excluded|servers_down|collector_died|drain_timeout|error|failed|stopped|updated|critic|critic_rejected|rented|released|rent_failed|clean_failed|local_pruned)".{0,300}') &
c=$(ls -t $L/c*.log | head -1); p=$(grep -c '"finished"' $c); pf=$(grep -c '"game_failed"' $c); lc=$c; while true; do sleep 600
a=$(powershell -NoProfile -ExecutionPolicy Bypass -File $S/rl_alive.ps1 | tr -d '\r'); [ "$a" != "1 1" ] && echo "loop/guard alive: $a"
f=$(df -BG /c | awk 'NR==2{print $4}' | tr -d G); [ "$f" -lt 60 ] && echo "PC disk low: $f GB"
c=$(ls -t $L/c*.log | head -1); n=$(grep -c '"finished"' $c); fl=$(grep -c '"game_failed"' $c)
[ -n "$p" ] && [ "$c" = "$lc" ] && [ $((n-p)) -lt ${RL_SLOW:-10} ] && [ ! -f "${c%.log}/DONE" ] && echo "slow collection: $((n-p)) games in 10 min ($c)"
[ -n "$pf" ] && [ "$c" = "$lc" ] && [ $((fl-pf)) -ge 10 ] && echo "$((fl-pf)) games failed in 10 min ($c)"
po=$(grep -c '"post_failed"' $c); [ -n "$pp" ] && [ "$c" = "$lc" ] && [ $((po-pp)) -ge 3 ] && echo "$((po-pp)) posts failed in 10 min ($c)"; pp=$po
p=$n; pf=$fl; lc=$c
if [ -f $L/rented.json ]; then h=$(grep -o '"host": "[^"]*' $L/instance.json | cut -d'"' -f4); pt=$(grep -o '"port": [0-9]*' $L/instance.json | grep -o '[0-9]*$')
timeout 30 ssh -i ~/.ssh/vast_ai -p $pt -o ConnectTimeout=15 -o StrictHostKeyChecking=no root@$h true 2>/dev/null || echo "rented learner unreachable ($h:$pt)"; fi
done
