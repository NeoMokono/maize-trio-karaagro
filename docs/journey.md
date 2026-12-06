# Project journey

How the study went from proposal to results, and the decisions we made along the way. The day-to-day record (locked plan, run tracker, handover log and report draft) is in the team's Google Doc.

## Timeline

| When | What happened | Where it is |
|---|---|---|
| Mid Nov | Proposal: an imbalance study of the FAW classes, with oversampling, focal or class-weighted loss, copy-paste and tiling as candidate fixes | [`proposal/`](proposal/) |
| 21–22 Nov | Data audit of the ndjson export from the [Ultralytics Platform](https://platform.ultralytics.com/ultralytics/datasets/kara-agro-ai-maize), used because the Dataset Ninja links had expired and Harvard Dataverse was giving problems. The shipped test split has no labels, the shipped split leaks Roboflow copies across splits, and eggs are rare but have the largest boxes | `notebooks/01-data-audit.ipynb`, `src/audit*.py` |
| 22–23 Nov | Our own split, `split_v1`: grouped by filename stem, stratified on all six classes, at least 40 egg images in val and test. Fixed so that val and test match train in image resolution | `src/split.py`, `splits/split_v1.csv`, `notebooks/02-split.ipynb` |
| 23–24 Nov | All 16,444 split images downloaded, resized to a 1280 px long side and stored on the shared Drive | `src/fetch_images.py`, `src/make_yolo_dataset.py` |
| 24 Nov | Plan locked: five core runs, one change each, best run picked on val, test used once | Google Doc, "Locked plan" |
| 25–27 Nov | Training, oversampling (repeat factor sampling) and evaluation code written and tested on a small synthetic set | `src/train.py`, `src/oversample.py`, `src/evaluate.py`, `src/compare.py`, [`imbalance-runs.md`](imbalance-runs.md) |
| 28 Nov | Neo's YOLO26n baseline finished (1280 px, best epoch 57 of 87). YOLO26s and YOLO26m baselines were trained too. Training logged to Weights & Biases | `src/train_baseline.py`, `src/wandb_utils.py`, [`baseline_yolo26n_results.md`](baseline_yolo26n_results.md) |
| 29 Nov | All runs matched to the baseline's settings and moved to Neo's GPU machine. R04 frass undersampling added as a fifth core run. Second seeds, the 960 px run and the robustness test cut for time | `configs/`, `src/undersample.py`, [`neo-handoff.md`](neo-handoff.md) |
| 30 Nov | R01 to R04 trained and evaluated on val and test. No run met the success rule | `results/comparison_val.md`, `results/comparison_test.md` |
| 30 Nov | Larva audit: larva is about as rare as egg but scores about 86 AP50, with no leak and no size shortcut | [`larva_audit.md`](larva_audit.md) |
| 5 Dec | Analysis of R00 to R04. Rarity is not the main cause, and the model mixes up egg and frass | Google Doc, "Run tracker" |
| 6 Dec | Three follow-up checks on why eggs fail: a literature search, an egg and frass label check, and sliced inference (SAHI) on R00. All three point to inconsistent labels | [`related-work.md`](related-work.md), [`label-check/`](label-check/), `results/sahi/` |
| 6 Dec | Report finished and submitted | [`../report/`](../report/) |

## Key decisions

| Decision | What we did | Why |
|---|---|---|
| Own split | Grouped, stratified 70/15/15 split, seed 42 | The shipped test split is unlabelled, and the shipped split leaks across copies and dates |
| Grouping key | Loose filename stem | A wrong merge only makes a group a little bigger, while a missed copy is leakage |
| Class set | Six classes: egg, larva, frass, damage, healthy maize, streak | This gives a graded imbalance from damage down to eggs, and healthy maize and streak teach the model what is not FAW |
| Odd labels | "Healthy images" merged into healthy maize. "None healthy" kept as background images | Same content as healthy maize; "none healthy" shows none of our classes |
| Input size | 1280 px for every run (the plan was 640 px) | Matches the finished baseline, so it did not need retraining |
| One change per run | R01 to R04 each change one thing from R00 | So that any difference can be attributed to that change |
| No copy-paste | Dropped from the plan | Ultralytics copy-paste needs instance masks, and the dataset only has boxes |
| Model selection | Best run picked on val only (highest egg AP50, tie-break macro AP50) | So that the test numbers stay unbiased |

## What we would do differently

- Check the labels of the target class (eggs) before planning the experiments, not after. The label problems explain the results better than imbalance does.
- Budget for a second seed of the baseline, so that run-to-run noise can be measured.
