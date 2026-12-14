#!/bin/bash
# Wait for reps5 to print ALL DONE, then start the 16-thread R OUTRIDER 5k run
# so that the two measurement campaigns never overlap on the same node.
BASE=/home/xwj/data/work/outsemble/results/2026-11-24_scale_bench
while ! grep -q "ALL DONE" "$BASE/reps5/driver.log" 2>/dev/null; do sleep 300; done
echo "reps5 finished at $(date '+%F %T'), starting R 5k" >> "$BASE/r5k_chain.log"
bash /home/xwj/data/work/outsemble/bench/r/run_outrider.sh \
  /home/xwj/data/work/scale_bench_5k/cts_WHLBLD_s5000_g8719.tsv \
  /home/xwj/data/work/scale_bench_5k/r_5k_16t 16
echo "R 5k rc=$? at $(date '+%F %T')" >> "$BASE/r5k_chain.log"
