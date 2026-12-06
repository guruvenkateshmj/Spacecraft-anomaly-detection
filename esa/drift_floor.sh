#!/bin/sh
# Milestone 3: score all 3 seeds with both moving floors (src/drift_floor.py).
# Only rescoring, no training. About 1 hour on my MacBook.
#
# Needs results/esa_floors_seed<n>.csv from pick_floor.py (own_floor.sh made
# them), because both moving floors start from my Milestone 2 floor.
#
# Run it from the project folder with the venv on:
#   nohup caffeinate -i sh esa/drift_floor.sh > drift_floor.log 2>&1 &
#   tail -f drift_floor.log

set -e    # stop at the first error instead of carrying on

for seed in 0 1 2; do
    python -u -m esa.score_esa --seed $seed --drift-floor rolling
    python -u -m esa.score_esa --seed $seed --drift-floor aci
done

echo "drift floors: all 3 seeds finished"
