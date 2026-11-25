#!/bin/bash
# EC2 user data (Amazon Linux 2023) for the (Lambda, R) map. BUCKET and PREFIX are substituted at launch.
# The instance terminates itself when the runs finish, or after a hard limit of 4 hours.
set -x
shutdown -h +240
BUCKET=__BUCKET__
PREFIX=__PREFIX__
exec > >(tee /var/log/fourfold.log) 2>&1
dnf install -y gcc make python3-pip tar gzip
pip3 install numpy scipy
mkdir -p /opt/ff && cd /opt/ff
aws s3 cp "s3://$BUCKET/$PREFIX/code.b64" . && base64 -d code.b64 > code.tar.gz && tar xzf code.tar.gz
make solver/sc2d
( while true; do aws s3 cp map.jsonl "s3://$BUCKET/$PREFIX/map.jsonl" --only-show-errors; aws s3 cp /var/log/fourfold.log "s3://$BUCKET/$PREFIX/log.txt" --only-show-errors; sleep 120; done ) &
python3 scripts/map_runs.py map.jsonl --procs "$(nproc)" __ARGS__
python3 scripts/map_summary.py map.jsonl > summary.txt
aws s3 cp map.jsonl "s3://$BUCKET/$PREFIX/map.jsonl"
aws s3 cp summary.txt "s3://$BUCKET/$PREFIX/summary.txt"
aws s3 cp /var/log/fourfold.log "s3://$BUCKET/$PREFIX/log.txt"
aws s3 cp /dev/null "s3://$BUCKET/$PREFIX/DONE"
shutdown -h now
