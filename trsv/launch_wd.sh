#!/usr/bin/env bash
# launch_wd.sh <seconds> <command...> — run a launcher (launch_*.py) in the current build dir under a running-time
# watchdog. A streaming test once hung the CS-3 for 3 h (streambench sink); the system is shared, so every
# new hardware test goes through this.
#   <seconds> counts from the launch, so it has to cover the queue wait and the staging too.
#   WD_RUN=<seconds> (optional) is a second limit that counts from the moment the job starts on the system (when
#   SdkLauncher writes its wsjob-*-cluster-details.json here): a short limit for a short test behind a long queue.
#   If the command has not finished in time: it is stopped, and the job it started is cancelled. The job is the
#   newest wsjob-*-cluster-details.json that SdkLauncher wrote into this dir after the start, so only our own job of
#   this launch is touched. Exit code 124 on a watchdog stop, else the command's.
set -u
T=$1; shift
R=${WD_RUN:-0}
mark=$(mktemp)
"$@" &
pid=$!
( t0=$(date +%s); js=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep 5
    now=$(date +%s)
    if (( R > 0 && js == 0 )) &&
       [[ -n $(find . -maxdepth 1 -name 'wsjob-*-cluster-details.json' -newer "$mark" 2>/dev/null | head -1) ]]; then
      js=$now
    fi
    why=""
    (( now - t0 >= T )) && why="${T}s since the launch"
    (( R > 0 && js > 0 && now - js >= R )) && why="${R}s since the job started"
    if [[ -n $why ]] && kill -0 "$pid" 2>/dev/null; then
      echo "WATCHDOG: $why exceeded, stopping launcher $pid ($(date -u +%FT%TZ))"
      touch "$mark.fired"
      kill "$pid" 2>/dev/null; sleep 10; kill -9 "$pid" 2>/dev/null
      break
    fi
  done ) 2>/dev/null &
wd=$!
wait "$pid" 2>/dev/null; rc=$?
if [[ -f $mark.fired ]]; then
  rc=124
  wait "$wd" 2>/dev/null
  job=$(find . -maxdepth 1 -name 'wsjob-*-cluster-details.json' -newer "$mark" -printf '%T@ %f\n' 2>/dev/null \
        | sort -n | tail -1 | sed -E 's/^[0-9.]+ (wsjob-[a-z0-9]+)-cluster-details.json$/\1/')
  if [[ -n $job ]]; then
    echo "WATCHDOG: cancelling $job"
    csctl cancel job "$job" 2>&1 | tail -2
  else
    echo "WATCHDOG: no job file newer than the start in $(pwd); check 'csctl get jobs'"
  fi
else
  kill "$wd" 2>/dev/null; wait "$wd" 2>/dev/null
fi
rm -f "$mark" "$mark.fired"
exit "$rc"
