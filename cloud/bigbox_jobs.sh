#!/bin/bash
# Large-box steady drops (box/R = 8) for the closure of B: fields saved for theory/interface_stress.py.
# One line per job: threads L R steps Lambda. Final field + half-time snapshot (convergence check).
cat > jobs.txt <<J
2 320 40 800000 0.0625
2 320 40 800000 0.125
2 320 40 800000 0.1667
2 320 40 800000 0.2
2 320 40 800000 0.25
2 320 40 800000 0.35
2 320 40 800000 0.5625
2 320 40 800000 1.0
1 240 30 500000 0.0625
1 240 30 500000 0.125
1 240 30 500000 0.1667
1 240 30 500000 0.2
1 240 30 500000 0.25
1 240 30 500000 0.35
1 240 30 500000 0.5625
1 240 30 500000 1.0
1 160 20 300000 0.0625
1 160 20 300000 0.125
1 160 20 300000 0.1667
1 160 20 300000 0.2
1 160 20 300000 0.25
1 160 20 300000 0.35
1 160 20 300000 0.5625
1 160 20 300000 1.0
J
run() { th=$1; L=$2; R=$3; st=$4; lam=$5; c=$((L/2)); f=out/bb_L${L}_R${R}_${lam}.bin
  OMP_NUM_THREADS=$th TRT_LAMBDA=$lam ./solver/sc2d $L $R $c $c $st $f 1.0 -5.5 2.853086805802012 2.2469301651685667 0.055759661281720184 $((st/2))
  echo "done $f"; }
export -f run
mkdir -p out
cat jobs.txt | xargs -P 24 -L 1 bash -c 'run "$@"' _
