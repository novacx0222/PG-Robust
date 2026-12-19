#!/usr/bin/env bash
# Main experiments, m0 (stock PostgreSQL, no envelope): for each workload, collect m0's plans
# (collect_plans.py) and execute them (execute_plans.py), one workload after the other.
#
#   bash m0_collect_and_execute.sh                         # carver, uniform, historical
#   bash m0_collect_and_execute.sh carver                  # one workload
#   PER=2 bash m0_collect_and_execute.sh carver            # pilot: testing_0..1 of each template
#
# Environment: PER (default settings.PER = 100), NATIVE=1 (also run m0 without hints),
# ROBDP_HOME / EXPERIMENTS_HOME (see settings.py).  Run it in tmux.  The database must be
# running and nothing else may use it (error-profile generation, another experiment): the
# scripts restart it and time on it.  Output: EXPERIMENTS_HOME/main/imdb-<workload>/ (README.md),
# the log of this script in its logs/.  A rerun continues where it stopped.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
workloads=("$@")
[ ${#workloads[@]} -eq 0 ] && workloads=(carver uniform historical)
per=${PER:-}
native=${NATIVE:-0}

busy=$(ps -eo pid=,args= | grep -E 'gen_real_error_pqo|run_error_profile|plan_collect|plan_run|env_collect|run_unique|collect_plans\.py|execute_plans\.py' \
  | grep -v -e grep -e "^ *$$ " || true)
if [ -n "$busy" ]; then
  echo "something else is using the database; wait for it to finish:"
  echo "$busy"
  exit 1
fi

for w in "${workloads[@]}"; do
  exp=$(python3 "$here/settings.py" exp "$w")
  mkdir -p "$exp/logs"
  log="$exp/logs/m0_$(date +%Y%m%d_%H%M%S).log"
  perarg=()
  [ -n "$per" ] && perarg=(--per "$per")
  nativearg=()
  [ "$native" = 1 ] && nativearg=(--native)
  echo "===== $w: $exp (log $log)"
  {
    python3 "$here/collect_plans.py" --workload "$w" --pg m0 ${perarg[@]+"${perarg[@]}"}
    python3 "$here/execute_plans.py" --workload "$w" --members m0.pg ${perarg[@]+"${perarg[@]}"} ${nativearg[@]+"${nativearg[@]}"}
    python3 "$here/execute_plans.py" --workload "$w" --report ${perarg[@]+"${perarg[@]}"}
  } 2>&1 | tee -a "$log"
done
