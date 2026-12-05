#!/bin/bash
# Chain of the v1 Danube run (case Danube_v1_GMD) on one compute node; start inside tmux:
#   tmux new -s v1gmd 'bash <repo>/tests/v1_gmd/run_chain.sh [stage ...]'
# Stages (default all, in this order): check forcing grace spinup ol da dumptest collect evaluate
# Logs: $PYGLDA_V1_DATA/w3ra/runs/v1_gmd_chain/  (one log per stage, stage_times.csv, memory.csv, chain.log)
# Stops at the first failing stage (exit code != 0), records it in chain.log and in FAILED.
export PYGLDA_V1_DATA=${PYGLDA_V1_DATA:-/work/data_for_w3}
source "$PYGLDA_V1_DATA/envs/activate.sh"          # before set -u: the env's activate.d hooks read unset variables
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
T=$REPO/tests/v1_gmd
export V1GMD_VARIANT=${V1GMD_VARIANT:-gdrb}     # gdrb (19 GDRB units) or d11 (6 D11 sub-basins), see run_v1_gmd.py
OWNCOV=""
if [ "$V1GMD_VARIANT" = "d11" ]; then CASE=Danube_v1_GMD_D11; LOG=$PYGLDA_V1_DATA/w3ra/runs/v1_gmd_chain_d11; FU=D11
elif [ "$V1GMD_VARIANT" = "d11rv2" ]; then CASE=Danube_v1_GMD_D11_Rv2; LOG=$PYGLDA_V1_DATA/w3ra/runs/v1_gmd_chain_d11rv2; FU=D11
  OWNCOV="--own-cov $PYGLDA_V1_DATA/v2_reference/grace_D11/Danube_cov.hdf5"
else CASE=Danube_v1_GMD; LOG=$PYGLDA_V1_DATA/w3ra/runs/v1_gmd_chain; FU=GDRB; fi
EVAL=$PYGLDA_V1_DATA/w3ra/cases/$CASE/eval
NP=31
mkdir -p "$LOG"
STAGES=${*:-check forcing grace spinup spincheck ol da collect evaluate}
[ -f "$LOG/stage_times.csv" ] || echo "stage,start,end,seconds,rc" > "$LOG/stage_times.csv"
[ -f "$LOG/memory.csv" ] || echo "time,stage,rss_GB,cgroup_current_GB,nproc_python" > "$LOG/memory.csv"
rm -f "$LOG/FAILED"

# code state of this run (uncommitted working tree allowed): HEAD + md5 of the tracked diff and of the new files
( cd "$REPO" && H=$(git rev-parse HEAD 2>/dev/null || echo unknown)
  D=$( { git diff HEAD -- src_DA src_FlowControl src_OBS doc 2>/dev/null; cat tests/v1_filter/*.py tests/v1_gmd/*.py tests/v1_gmd/*.sh settings/Danube_v1_GMD*/*.json; } | md5sum | cut -c1-32)
  printf '{"head": "%s", "diff_md5": "%s", "note": "uncommitted working tree: git diff HEAD of src_DA, src_FlowControl, src_OBS, doc + tests/v1_filter, tests/v1_gmd, settings/Danube_v1_GMD*; variant %s", "time": "%s"}\n' "$H" "$D" "$V1GMD_VARIANT" "$(date +%FT%T)" > "$LOG/code_state.json" )

sampler() {               # every 10 s: RSS of all python processes of this user, cgroup memory.current
  while true; do
    st=$(cat "$LOG/.stage" 2>/dev/null)
    rss=$(ps -u "$(id -u)" -o rss=,comm= | awk '$2 ~ /python/ {s += $1; n++} END {printf "%.3f %d", s/1048576, n}')
    cg=$(awk '{printf "%.3f", $1/1073741824}' /sys/fs/cgroup/memory.current 2>/dev/null || echo nan)
    echo "$(date +%FT%T),$st,${rss% *},$cg,${rss#* }" >> "$LOG/memory.csv"
    sleep 10
  done
}
sampler & SPID=$!
trap 'kill $SPID 2>/dev/null' EXIT

run() {                   # run <stage> <command...>
  local s=$1; shift
  echo "$s" > "$LOG/.stage"
  local t0=$(date +%s) d0=$(date +%FT%T)
  echo "$(date +%FT%T) START $s: $*" | tee -a "$LOG/chain.log"
  ( cd "$T" && "$@" ) > "$LOG/$s.log" 2>&1
  local rc=$?
  local t1=$(date +%s)
  echo "$s,$d0,$(date +%FT%T),$((t1 - t0)),$rc" >> "$LOG/stage_times.csv"
  echo "$(date +%FT%T) END $s rc=$rc ($((t1 - t0)) s)" | tee -a "$LOG/chain.log"
  if [ $rc -ne 0 ] || grep -q "Traceback" "$LOG/$s.log"; then
    echo "$s rc=$rc" > "$LOG/FAILED"
    echo "$(date +%FT%T) CHAIN STOPPED at $s (see $LOG/$s.log)" | tee -a "$LOG/chain.log"
    exit 1
  fi
}

for s in $STAGES; do
  case $s in
    check|forcing|grace|spinup) run $s python run_v1_gmd.py $s ;;
    ol) run ol mpiexec -n $NP python run_v1_gmd.py ol ;;
    spincheck)               # informative only: never stops the chain
      echo spincheck > "$LOG/.stage"
      ( cd "$T" && python spinup_check.py --out "$LOG/spinup_check.json" ) > "$LOG/spincheck.log" 2>&1
      echo "$(date +%FT%T) END spincheck rc=$? (informative)" | tee -a "$LOG/chain.log" ;;
    da) run da bash "$T/da_with_dumptest.sh" "$LOG" $NP ;;
    dumptest) run dumptest bash -c "cd ../v1_filter && python check_published_filter.py --dump '$LOG/innov_dump_first_window.npz'" ;;
    collect) run collect python collect_v1_gmd.py --out "$EVAL" --nproc 16 ;;
    evaluate) run evaluate python evaluate_v1_gmd.py --eval "$EVAL" --chain-dir "$LOG" --case $CASE --filter-units $FU $OWNCOV \
                --innovations "$PYGLDA_V1_DATA/w3ra/cases/$CASE/DA/innovations.h5" ;;
    *) echo "unknown stage $s" | tee -a "$LOG/chain.log"; exit 2 ;;
  esac
done
echo "" > "$LOG/.stage"
echo "$(date +%FT%T) CHAIN DONE: $STAGES" | tee -a "$LOG/chain.log"
