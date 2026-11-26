#!/bin/bash
# EC2 user data (Amazon Linux 2023), 3D sphere map. Resumes from an existing map.jsonl in S3.
# Terminates itself when done, or after a hard limit of 9 hours.
set -x
shutdown -h +720
BUCKET=torus-lbm-778812951108-use1
PREFIX=fourfold-lbm/map3d26
exec > >(tee /var/log/fourfold.log) 2>&1
dnf install -y gcc make python3-pip tar gzip
pip3 install numpy scipy
mkdir -p /opt/ff && cd /opt/ff
aws s3 cp "s3://$BUCKET/$PREFIX/code.tar.gz" . && tar xzf code.tar.gz
make solver/sc3d
aws s3 cp "s3://$BUCKET/$PREFIX/map.jsonl" map.jsonl || true
( while true; do aws s3 cp map.jsonl "s3://$BUCKET/$PREFIX/map.jsonl" --only-show-errors; aws s3 cp /var/log/fourfold.log "s3://$BUCKET/$PREFIX/log.txt" --only-show-errors; sleep 120; done ) &
python3 scripts/map_runs.py map.jsonl --three-d --r26 --threads 16 --procs $(( $(nproc) / 16 ))
aws s3 cp map.jsonl "s3://$BUCKET/$PREFIX/map.jsonl"
aws s3 cp /var/log/fourfold.log "s3://$BUCKET/$PREFIX/log.txt"
aws s3 cp /dev/null "s3://$BUCKET/$PREFIX/DONE"
shutdown -h now
