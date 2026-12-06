#!/bin/sh
# Overnight: my own error floor (pick_floor.py) for all 3 seeds.
#
# Seed 0 was trained before train_esa.py saved validation predictions, so it
# gets trained again (same seed). Its first predictions are backed up first,
# and compare_seed0.py checks whether the retrain reproduced them.
#
# About 5.5 hours. Seeds 1 and 2 go first, so their results are ready in
# about 25 minutes.
#
# Run it from the project folder with the venv on:
#   nohup caffeinate -i sh own_floor.sh > own_floor.log 2>&1 &
#   tail -f own_floor.log

set -e    # stop at the first error instead of carrying on

# 1. Seeds 1 and 2 already have validation predictions: floors, then scores.
for seed in 1 2; do
    python -u pick_floor.py --seed $seed
    python -u score_esa.py --seed $seed --own-floor
done

# 2. Seed 0: back up the first predictions (only once, so running this
#    script again can never overwrite the originals), retrain, compare.
mkdir -p predictions_esa/seed0_original
for f in predictions_esa/channel_4?_seed0.npz; do
    backup=predictions_esa/seed0_original/$(basename "$f")
    [ -f "$backup" ] || cp "$f" "$backup"
done
python -u train_esa.py --seed 0 --retrain
python -u compare_seed0.py

# 3. Seed 0 scored with all three floors, so every seed-0 number comes from
#    the same model.
python -u pick_floor.py --seed 0
python -u score_esa.py --seed 0
python -u score_esa.py --seed 0 --esa-pruned
python -u score_esa.py --seed 0 --own-floor

echo "own floor: all 3 seeds finished"
