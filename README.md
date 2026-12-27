# PitchSim recreation

This is a recreation of [PitchSim](https://github.com/caldred/PitchSim) by [caldred](https://github.com/caldred). The original idea, method and run values are theirs. This version rebuilds the method step by step, with some changes listed below. It is not the official project. It's a part of a larger analysis to compare stuff models from different methods.


## Files

Listed in the order they are used:

| File | What it does |
| --- | --- |
| `fuzzy_clusters.py` | Groups pitches into 8 overlapping clusters, weighted by the traits that drive called strikes and whiffs (CSW) |
| `location_distributions.py` | Finds where each cluster is thrown, by count, pitcher hand and batter hand |
| `stuff_calculation.py` | Trains 13 XGBoost models, one per split in the pitch outcome tree, and turns them into grades |
| `movement_by_cluster_2024_sample.png` | Sample plot of pitch movement, colored by cluster |

The input is Statcast pitch data. The models are trained with `ml_helpers.py`, which is in the parent folder and has to be importable.

## Grades

- **Stuff grade:** expected runs over the typical locations and counts for that kind of pitch.

This is runs per 100 pitches for the batting team, so lower is better for the pitcher.

## Differences from the original

- Bunts, pitchouts and intentional balls are left out.
- There is no double play model, so nothing depends on outs or runners.
- Location distributions use every pitch, weighted by its cluster membership. The original smooths a random sample of 100,000 pitches, drawn using the same weights.

## Credit

All credit for the original work goes to caldred: https://github.com/caldred/PitchSim

PitchSim is released under the MIT License, Copyright (c) 2023 caldred. See the [original license](https://github.com/caldred/PitchSim/blob/main/LICENSE).
