#!/bin/bash
# EC2 user data (Amazon Linux 2023): second-order inner problem, 27 jobs. Self-terminates when done, hard limit 9 h.
# Resumable: finished outputs already in S3 are pulled first and skipped. For a shard, set JOBLIST (and TAG, the log
# name) at the top when generating the user data, e.g. JOBLIST="bubble:4.0 bubble:6.0" TAG=A.
set -x
shutdown -h +540
BUCKET=torus-lbm-778812951108-use1
PREFIX=fourfold-lbm/inner2
export JOBLIST="${JOBLIST:-}"; TAG="${TAG:-}"
exec > >(tee /var/log/fourfold.log) 2>&1
dnf install -y python3.11 python3.11-pip tar gzip
python3.11 -m pip install --quiet numpy scipy sympy
mkdir -p /opt/ff && cd /opt/ff
aws s3 cp "s3://$BUCKET/$PREFIX/code.tar.gz" . && tar xzf code.tar.gz
mkdir -p out && aws s3 sync "s3://$BUCKET/$PREFIX/out" out --only-show-errors
( while true; do aws s3 sync out "s3://$BUCKET/$PREFIX/out" --only-show-errors; aws s3 cp /var/log/fourfold.log "s3://$BUCKET/$PREFIX/log$TAG.txt" --only-show-errors; sleep 300; done ) &
bash cloud/inner2_jobs.sh
aws s3 sync out "s3://$BUCKET/$PREFIX/out"
aws s3 cp /var/log/fourfold.log "s3://$BUCKET/$PREFIX/log$TAG.txt"
aws s3 cp /dev/null "s3://$BUCKET/$PREFIX/DONE$TAG"
shutdown -h now
