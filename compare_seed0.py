"""Did retraining seed 0 reproduce the original model?

Seed 0 was trained before train_esa.py saved validation predictions, so
own_floor.sh backs up its first predictions to predictions_esa/seed0_original/
and trains seed 0 again with the same seed. If training on my Mac is fully
deterministic, the new test predictions match the old ones exactly and every
seed-0 number in the README still stands.

This only reports. It never stops the overnight run.
"""

from pathlib import Path

import numpy as np

from src.esa_data import ESA_CHANNELS

NEW = Path("predictions_esa")
OLD = NEW / "seed0_original"

print("\nseed 0: original vs retrained")
all_same = True
for channel in ESA_CHANNELS:
    old = np.load(OLD / f"{channel}_seed0.npz")
    new = np.load(NEW / f"{channel}_seed0.npz")
    same = bool(np.array_equal(old["predicted"], new["predicted"]))
    biggest = float(np.abs(old["predicted"] - new["predicted"]).max())
    all_same = all_same and same
    print(f"  {channel}: predictions {'identical' if same else 'DIFFERENT'}   "
          f"largest difference {biggest:.2e}   "
          f"epochs {len(old['history'])} -> {len(new['history'])}")

if all_same:
    print("  retraining reproduced seed 0 exactly")
else:
    print("  retraining did NOT reproduce seed 0 exactly, so seed 0 gets rescored")
    print("  with all three floors from the new model (the old files stay in")
    print("  predictions_esa/seed0_original/ and in git history)")
