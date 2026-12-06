# Egg and frass label check scripts

One-off analysis scripts behind [`docs/label-check/findings.md`](../../docs/label-check/findings.md) (6 Dec 2026). They were run once, outside the repo, so the file paths at the top of each script (the ndjson, the image folder and `splits/split_v1.csv`) are hard-coded and need editing before a rerun.

- `stats.py`: box size and boxes-per-image statistics per FAW class, and the egg/frass overlap table (`results/label-check/egg_overlap.csv`). It also saves `boxes.pkl`, which the other two scripts read.
- `dual.py`: finds photos that exist in two annotation versions and compares their egg, frass and damage counts.
- `figs.py`: draws the figures in `docs/label-check/figures/`.
