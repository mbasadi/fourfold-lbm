#!/bin/bash
# Second-order inner problem, long slab, converged set-up (notes Parts 39-40). One job per (kind, angle), 2 BLAS threads
# each, all in parallel. Outputs: out/<kind>_<deg>.npz (profiles), out/<kind>_<deg>.json (row), out/<kind>_<deg>.log
cd /opt/ff/theory
export LSLAB=288 WIN=60 TAPER=8 EXT2=3,16,48 FLUXW=16,48,3,16,48 KCUT=8 FLUXC=1 MSHEAR=1 UT2=0 DTH=6e-3 FAM3=1 OSEEN=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT=/opt/ff/out
JOBS=""
for d in 2.0 3.0 4.0 6.0 7.0 9.07 12.5 21.0 25.07 29.0 33.07 37.0; do JOBS="$JOBS drop:$d"; done
for d in 2.0 3.0 4.0 5.0 6.0 7.0 9.07 12.5 17.07 21.0 25.07 29.0 33.07 37.0 41.07; do JOBS="$JOBS bubble:$d"; done
# JOBLIST (e.g. "bubble:4.0 bubble:6.0") overrides the default list, to shard the scan over several spot instances
[ -n "$JOBLIST" ] && JOBS="$JOBLIST"
for j in $JOBS; do
  k=${j%%:*}; d=${j##*:}
  [ -f "$OUT/${k}_$d.npz" ] && continue
  ( KIND=$k SAVE=$OUT/${k}_$d.npz OUTJSONL=$OUT/${k}_$d.json timeout 30000 python3.11 inner2.py 0.25 $d 0.0 > $OUT/${k}_$d.log 2>&1 ) &
  sleep 2
done
wait
