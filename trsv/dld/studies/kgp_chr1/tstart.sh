#!/bin/bash
# tstart.sh <session> <log> <command...>: run a command in a new detached tmux session, tee'd to a log
s=$1; log=$2; shift 2
if tmux has-session -t "=$s" 2>/dev/null; then echo "tmux session $s exists"; exit 1; fi
tmux new-session -d -s "$s" "set -o pipefail; $* 2>&1 | tee $log; echo EXIT=\$? | tee -a $log"
sleep 3; echo "started $s -> $log"; tail -3 "$log" 2>/dev/null
