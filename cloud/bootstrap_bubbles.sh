#!/bin/bash
# EC2 user data (Amazon Linux 2023): offset-averaged 2D bubbles. Self-terminates when done, hard limit 9 h.
# Resumable: finished outputs already in S3 are pulled first and skipped.
set -x
shutdown -h +540
BUCKET=torus-lbm-778812951108-use1
PREFIX=fourfold-lbm/bubbles
exec > >(tee /var/log/fourfold.log) 2>&1
dnf install -y gcc make tar gzip
mkdir -p /opt/ff && cd /opt/ff
aws s3 cp "s3://$BUCKET/$PREFIX/code.tar.gz" . && tar xzf code.tar.gz
make solver/sc2d CFLAGS="-O3 -fopenmp -march=native"
mkdir -p out && aws s3 sync "s3://$BUCKET/$PREFIX/out" out --only-show-errors
( while true; do aws s3 sync out "s3://$BUCKET/$PREFIX/out" --only-show-errors; aws s3 cp /var/log/fourfold.log "s3://$BUCKET/$PREFIX/log.txt" --only-show-errors; sleep 300; done ) &
bash cloud/bubbles_jobs.sh
aws s3 sync out "s3://$BUCKET/$PREFIX/out"
aws s3 cp /var/log/fourfold.log "s3://$BUCKET/$PREFIX/log.txt"
aws s3 cp /dev/null "s3://$BUCKET/$PREFIX/DONE"
shutdown -h now
