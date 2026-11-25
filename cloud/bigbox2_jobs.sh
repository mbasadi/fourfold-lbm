#!/bin/bash
# Larger drops (R 60, 80; box/R = 6) to pin down the R -> infinity limit of a4 and of the flux.
# threads L R steps Lambda; half-time snapshot for the convergence check.
cat > jobs.txt <<J
6 480 80 1200000 0.125
6 480 80 1200000 0.1667
6 480 80 1200000 0.25
6 480 80 1200000 0.35
2 360 60 700000 0.125
2 360 60 700000 0.1667
2 360 60 700000 0.25
2 360 60 700000 0.35
J
run() { th=$1; L=$2; R=$3; st=$4; lam=$5; c=$((L/2)); f=out/bb_L${L}_R${R}_${lam}.bin
  OMP_NUM_THREADS=$th TRT_LAMBDA=$lam ./solver/sc2d $L $R $c $c $st $f 1.0 -5.5 2.853086805802012 2.2469301651685667 0.055759661281720184 $((st/2))
  echo "done $f"; }
export -f run
mkdir -p out
cat jobs.txt | xargs -P 8 -L 1 bash -c 'run "$@"' _
