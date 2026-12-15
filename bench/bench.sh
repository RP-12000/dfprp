#!/bin/bash
# Old vs new (line-pass patch) dfprp on this GPU, run once by the worker before it takes work
# (template: image tag :bench, DFPRP_TUNE=1, TUNE_SCRIPT=/opt/dfprp/bench.sh). The worker sends the whole output
# to the work server as 'bench' reports. Production keeps using the old binary /opt/dfprp/dfprp.
OLD=/opt/dfprp/dfprp
NEW=/opt/dfprp/new/dfprp
N=4200013
W=$(mktemp -d)
cd "$W" || exit 1
strip() { sed 's/^.\{27\}//'; }

echo "== device"; "$OLD" "$N" 25 -iters 200 -report 200 --fp64 2>&1 | grep -E "device:|L=" | strip

echo "== 1. correctness: n=20011 -fresh -B 100 (need RES64 D6077DAFC085AB4C, composite, checksum CECB788E)"
ok=1
for v in OLD NEW; do
  exe=${!v}; mkdir -p "c$v"
  out=$(cd "c$v" && "$exe" 20011 25 -fresh -B 100 2>&1)
  echo "$out" | grep -E "RES64|checksum|composite|prime|FATAL" | strip | sed "s/^/  $v: /"
  if ! echo "$out" | grep -q "D6077DAFC085AB4C" || ! echo "$out" | grep -q "CECB788E" || ! echo "$out" | grep -qi "composite"; then
    echo "  $v: WRONG RESULT"; ok=0
  fi
done
if [ $ok = 0 ]; then echo "STOP: a self-check failed, no timings"; exit 1; fi

echo "== 2. single stream: n=$N -iters 60000 -report 15000 --fp64 --fused -wg X, two runs each (raw lines)"
for wg in 64 128 256; do
  for v in OLD NEW; do
    exe=${!v}
    for r in 1 2; do
      mkdir -p "s$v$wg$r"
      (cd "s$v$wg$r" && "$exe" "$N" 25 -fresh -iters 60000 -report 15000 --fp64 --fused -wg $wg 2>&1) \
        | grep -E "ms/iter|FATAL" | strip | sed "s/^/  $v wg=$wg run$r: /"
    done
  done
done | tee sec2.log

# best -wg per binary: the lowest ms/iter on a report line after the first segment
bestwg() {
  grep "^  $1 wg=" sec2.log | grep -E " iter [0-9]+/" | grep -v " iter 15000/" |
    sed -E 's/^  [A-Z]+ wg=([0-9]+) .* ([0-9]+\.[0-9]+) ms\/iter.*/\2 \1/' | sort -n | head -1
}
echo "== best single-stream (ms/iter, -wg)"
for v in OLD NEW; do echo "  $v: $(bestwg $v)"; done

echo "== 3. three at once under MPS, each binary at its best -wg (60000 iterations each)"
if command -v nvidia-cuda-mps-control >/dev/null && nvidia-cuda-mps-control -d 2>/dev/null; then
  sleep 2
  for v in OLD NEW; do
    exe=${!v}; wg=$(bestwg $v | awk '{print $2}'); wg=${wg:-128}
    for i in 1 2 3; do
      mkdir -p "m$v$i"
      ( cd "m$v$i" && "$exe" $((N + 2 * i)) 25 -fresh -iters 60000 -report 15000 --fp64 --fused -wg $wg 2>&1 |
          grep -E "ms/iter|FATAL" | strip | sed "s/^/  $v MPS wg=$wg copy$i: /" ) &
    done
    wait
  done
  echo quit | nvidia-cuda-mps-control
else
  echo "  MPS daemon not available"
fi
echo "== end"
