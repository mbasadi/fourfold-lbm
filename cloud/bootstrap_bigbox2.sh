#!/bin/bash
# EC2 user data (Amazon Linux 2023): large-box 2D drops. Self-terminates when done, hard limit 7 h.
set -x
shutdown -h +420
BUCKET=torus-lbm-778812951108-use1
PREFIX=fourfold-lbm/bigbox2
exec > >(tee /var/log/fourfold.log) 2>&1
dnf install -y gcc make tar gzip
mkdir -p /opt/ff && cd /opt/ff
aws s3 cp "s3://$BUCKET/$PREFIX/code.tar.gz" . && tar xzf code.tar.gz
make solver/sc2d CFLAGS="-O3 -fopenmp -march=native"
( while true; do aws s3 sync out "s3://$BUCKET/$PREFIX/out" --only-show-errors; aws s3 cp /var/log/fourfold.log "s3://$BUCKET/$PREFIX/log.txt" --only-show-errors; sleep 300; done ) &
bash cloud/bigbox2_jobs.sh
aws s3 sync out "s3://$BUCKET/$PREFIX/out"
aws s3 cp /var/log/fourfold.log "s3://$BUCKET/$PREFIX/log.txt"
aws s3 cp /dev/null "s3://$BUCKET/$PREFIX/DONE"
shutdown -h now
