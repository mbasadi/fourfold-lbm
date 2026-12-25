#!/bin/bash
# Offset-averaged bubbles (vapour inside; box/R = 8; R 20, 30, 40, 60; four initial radii rt + 0.3 + 0.25 k, as in
# the maps) at the Lambda values around the zero of B. Phase 1: R 60 (4 threads each); phase 2: the rest.
L_OF() { echo $((8*$1)); }
steps() { case $1 in 20) echo 150000;; 30) echo 300000;; 40) echo 400000;; 60) echo 700000;; esac; }
: > jobs1.txt; : > jobs2.txt
for lam in 0.125 0.1667 0.25 0.35; do for rt in 60 40 30 20; do for k in 0 1 2 3; do
  r0=$(python3 -c "print($rt+0.3+0.25*$k)"); L=$(L_OF $rt); st=$(steps $rt)
  [ "$lam $rt $k" = "0.125 20 0" ] && st=600000  # this bubble is still moving at 150000 steps
  if [ $rt = 60 ]; then echo "4 $L $r0 $st $lam $rt $k" >> jobs1.txt; else echo "1 $L $r0 $st $lam $rt $k" >> jobs2.txt; fi
done; done; done
run() { th=$1; L=$2; R=$3; st=$4; lam=$5; rt=$6; k=$7; c=$((L/2)); f=out/bub_L${L}_R${rt}_k${k}_${lam}.bin
  [ -f $f ] && { echo "skip $f"; return; }
  OMP_NUM_THREADS=$th TRT_LAMBDA=$lam ./solver/sc2d $L $R $c $c $st $f 1.0 -5.5 2.853086805802012 0.055759661281720184 2.2469301651685667 $((st/2))
  rm -f $f.0; echo "done $f"; }
export -f run
mkdir -p out
N=$(nproc)
cat jobs1.txt | xargs -r -P $((N/4)) -L 1 bash -c 'run "$@"' _
cat jobs2.txt | xargs -r -P $N -L 1 bash -c 'run "$@"' _
