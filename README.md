# Spacecraft telemetry anomaly detection

A PyTorch reimplementation of NASA JPL's telemanom LSTM detector
(Hundman et al., KDD 2018) on the SMAP and MSL telemetry, checked line by
line against the original code, followed by my own experiments on where and
why it fails.

**Status:** Milestone 1 (NASA SMAP/MSL) done; full write-up in progress.
Milestone 2 (ESA-ADB) next.

## Headline numbers (82 label rows, 105 anomalies, 3 seeds)

| | Precision | Recall | F0.5 |
|---|---|---|---|
| This port (mean ± SD) | 79.6 ± 2.4% | 75.6 ± 4.0% | 0.787 ± 0.026 |
| Paper | 87.5% | 80.0% | — |

![versions](figures/versions.png)

## Run it

```
pip install -r requirements.txt
python run_all.py --seed 0      # train 81 channels, then detect and score
python make_figures.py          # rebuild the figures from results/
```

The dataset (~260 MB) is not in the repo; see `src/data.py` for where it goes.
