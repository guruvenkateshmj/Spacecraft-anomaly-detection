#!/bin/sh
# Seeds 1 and 2 on ESA-ADB, one after the other. Each seed is scored right
# after it finishes training: once with telemanom's error floor, once with
# ESA-ADB's 0.007. About 5 hours per seed on my MacBook.
#
# Run it from the project folder with the venv on:
#   nohup caffeinate -i sh seeds_esa.sh > seeds_esa.log 2>&1 &
#   tail -f seeds_esa.log

set -e    # stop at the first error instead of carrying on

for seed in 1 2; do
    python -u train_esa.py --seed $seed
    python -u score_esa.py --seed $seed
    python -u score_esa.py --seed $seed --esa-pruned
done

echo "seeds 1 and 2 finished"
