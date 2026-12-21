#!/bin/bash
# After both workers finish: rerun every job that is not .done, one at a time, in jobs.tsv order.
# FORCE_RERUN lists jobs whose .done marker was set by hand to unblock dependents.
ST=/workspace/queue; D=$(dirname "$0")
FORCE_RERUN="${FORCE_RERUN:-}"
until [ "$(grep -c 'worker finished' $ST/status.log)" -ge 2 ]; do sleep 60; done
for j in $FORCE_RERUN; do rm -f $ST/$j.done; done
for lock in $ST/locks/*; do j=$(basename "$lock"); [ -f "$ST/$j.done" ] || { rm -rf "$lock"; rm -f "$ST/$j.failed"; }; done
echo "$(date '+%F %T') [pass2] rerunning: $(ls $ST/locks | wc -l) locks kept" >> $ST/status.log
python $D/worker.py --jobs $D/jobs.tsv --state $ST --name pass2
