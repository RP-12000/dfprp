#!/bin/bash
# Tuning measurements for dfprp on one GPU (written for a V100 in FP64 mode at the 256K FFT length).
# Usage: v100_tune.sh /path/to/dfprp [n]      (about 6 minutes; each run is 20000 squarings)
# Every run must print the same RES64; the "done ... ms/iter" figure is what is compared.
D=${1:-./dfprp}
N=${2:-4280021}
M=${MODE:---fp64}
W=$(mktemp -d)
cd "$W" || exit 1
one() { "$D" "$N" 25 -iters 20000 -report 20000 $M "$@" 2>&1 | grep -E "done |RES64 |kernel ms|FATAL|WARN" | sed 's/^.\{27\}//' | tr '\n' ' '; echo " <- $*"; }

echo "== device"; "$D" "$N" 25 -iters 200 -report 200 $M 2>&1 | grep -E "device:|L=" | sed 's/^.\{27\}//'
echo "== 1. work-items per group (line kernels -wg, tail kernels -wgt) and tail columns (-tg)"
for f in "" "--fused"; do
  for wg in 128 256 512; do for wgt in 128 256 512; do for tg in 1 2 4; do one -wg $wg -wgt $wgt -tg $tg $f; done; done; done
done
echo "== 2. GPU time per kernel (-prof adds overhead to the wall time; compare 'sum' with the ms/iter above)"
one -prof
one -prof --fused
echo "== 3. twice the FFT length: about 2x the time means throughput-bound, much less means latency/launch-bound"
one -L 19
one -L 19 --fused
echo "== 4. GPU utilisation during a longer run"
( nvidia-smi --query-gpu=utilization.gpu,utilization.memory,power.draw --format=csv,noheader -l 1 > util.txt & echo $! > smi.pid )
"$D" "$N" 25 -iters 200000 -report 200000 $M --fused 2>&1 | grep "done " | sed 's/^.\{27\}//'
kill "$(cat smi.pid)"; sort util.txt | uniq -c | sort -rn | head -5
echo "== 5. two and three tests at once on this GPU (separate processes)"
for k in 2 3; do
  for i in $(seq $k); do mkdir -p p$i; ( cd p$i && "$D" $((N + 2 * i)) 25 -iters 100000 -report 100000 $M --fused 2>&1 | grep "done " | sed "s/^.\{27\}/  $k at once: /" ) & done
  wait
done
echo "== 6. the same with MPS (skipped when the daemon cannot start here)"
if command -v nvidia-cuda-mps-control >/dev/null && nvidia-cuda-mps-control -d 2>/dev/null; then
  sleep 2
  for k in 2 3 4; do
    for i in $(seq $k); do ( cd p$((i > 3 ? 3 : i)) && "$D" $((N + 2 * i)) 25 -iters 100000 -report 100000 $M --fused 2>&1 | grep -E "done |FATAL" | sed "s/^.\{27\}/  MPS, $k at once: /" ) & done
    wait
  done
  echo quit | nvidia-cuda-mps-control
else
  echo "  MPS daemon not available"
fi
