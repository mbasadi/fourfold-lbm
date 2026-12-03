#!/bin/bash
# shard C: bubble angles replacing the unstable 12.5 / 21 deg solves (first order blew up at DTH 6e-3)
set -x
shutdown -h +540
BUCKET=torus-lbm-778812951108-use1
PREFIX=fourfold-lbm/inner2
exec > >(tee /var/log/fourfold.log) 2>&1
dnf install -y python3.11 python3.11-pip tar gzip
python3.11 -m pip install --quiet numpy scipy sympy
mkdir -p /opt/ff && cd /opt/ff
aws s3 cp "s3://$BUCKET/$PREFIX/code.tar.gz" . && tar xzf code.tar.gz
mkdir -p out
( while true; do aws s3 sync out "s3://$BUCKET/$PREFIX/outC" --only-show-errors; aws s3 cp /var/log/fourfold.log "s3://$BUCKET/$PREFIX/logC.txt" --only-show-errors; sleep 300; done ) &
cd theory
export KIND=bubble LSLAB=288 WIN=60 TAPER=8 EXT2=3,16,48 FLUXW=16,48,3,16,48 KCUT=8 FLUXC=1 MSHEAR=1 UT2=0 FAM3=1 OSEEN=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for j in 6e-3:11.0 6e-3:14.0 6e-3:19.0 6e-3:23.0 1e-2:12.5 1e-2:21.0; do
  h=${j%%:*}; d=${j##*:}; n=bubble_${d}_h$h
  ( DTH=$h SAVE=/opt/ff/out/$n.npz OUTJSONL=/opt/ff/out/$n.json timeout 30000 python3.11 -u inner2.py 0.25 $d 0.0 > /opt/ff/out/$n.log 2>&1 ) &
  PIDS="$PIDS $!"; sleep 2
done
wait $PIDS   # not a bare wait: that would also wait for the sync loop (the first run of this shard idled to its 9 h limit)
cd /opt/ff
aws s3 sync out "s3://$BUCKET/$PREFIX/outC"
aws s3 cp /var/log/fourfold.log "s3://$BUCKET/$PREFIX/logC.txt"
aws s3 cp /dev/null "s3://$BUCKET/$PREFIX/DONEC"
shutdown -h now
