#!/bin/bash
# DA stage with the real-data filter test on the first analysis: the DA (mpiexec, 31 ranks) runs in the background; as soon
# as rank 0 has written the dump of the first window, check_published_filter.py --dump compares EnKF_diagR with the
# published class on it. If that test fails, this DA (its own mpiexec PID only) is stopped and the stage fails.
# usage: da_with_dumptest.sh <log dir> <ranks>     (run from tests/v1_gmd)
LOG=$1; NP=$2
DUMP="$LOG/innov_dump_first_window.npz"
rm -f "$DUMP"
PYGLDA_V1_INNOV_DUMP="$DUMP" mpiexec -n "$NP" python run_v1_gmd.py da &
PID=$!
echo "DA mpiexec PID $PID"
tested=0
while kill -0 $PID 2>/dev/null; do
  if [ $tested -eq 0 ] && [ -s "$DUMP" ]; then
    sleep 5                                    # let np.savez finish
    ( cd ../v1_filter && python check_published_filter.py --dump "$DUMP" ) > "$LOG/dumptest.log" 2>&1
    rc=$?
    tested=1
    echo "$(date +%FT%T) dumptest rc=$rc (see dumptest.log)" | tee -a "$LOG/chain.log"
    if [ $rc -ne 0 ]; then
      echo "$(date +%FT%T) dumptest FAILED: stopping the DA (PID $PID)" | tee -a "$LOG/chain.log"
      kill $PID; wait $PID; exit 3
    fi
  fi
  sleep 10
done
wait $PID
rc=$?
[ $tested -eq 1 ] || { echo "no dump written: dumptest not run" | tee -a "$LOG/chain.log"; [ $rc -eq 0 ] && exit 4; }
exit $rc
