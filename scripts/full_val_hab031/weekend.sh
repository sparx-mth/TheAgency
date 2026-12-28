#!/usr/bin/env bash
# Detached weekend campaign: each dataset runs to completion (driver.py resumes failed shards),
# then publish.py commits and pushes its evidence in the background while the next dataset starts.
# HM3D is not listed: at fb0536f3 its starts fail the published-geodesic check on Habitat 0.3.1.
set -u
CAMPAIGN="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY="$HOME/miniconda3/envs/ascent_nav/bin/python"
DATASETS=(mp3d)
cd "$CAMPAIGN"
echo "$$" > logs/orchestrator.pid
for dataset in "${DATASETS[@]}"; do
  echo "$(date -Is) start $dataset"
  "$PY" -u driver.py "$dataset" full >> "logs/${dataset}_full.log" 2>&1
  echo "$(date -Is) $dataset driver exit $?"
  setsid nohup "$PY" -u publish.py "$dataset" >> "logs/${dataset}_publish.log" 2>&1 < /dev/null &
  echo "$(date -Is) $dataset publisher pid $!"
done
wait
echo "$(date -Is) weekend done"
