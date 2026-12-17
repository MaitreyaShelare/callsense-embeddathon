#!/bin/bash
# Restart the CallSense server using a pid file (never pattern-kill).
cd "$(dirname "$0")/../.."
[ -f cache/server.pid ] && kill "$(cat cache/server.pid)" 2>/dev/null && sleep 2
nohup /mnt/data/research/envs/ml/bin/python -I src/app/server.py > cache/server.log 2>&1 &
echo $! > cache/server.pid
for i in $(seq 1 90); do grep -q ready cache/server.log && break; sleep 2; done
tail -2 cache/server.log
