# Handoff: running R01 to R04 on Neo's GPU machine (29 Nov)

Everything is on branch `exp/imbalance-runs`. It is your `exp/r00-base` branch (with your results write-up) plus `feat/oversample`, which `exp/r00-base` did not have yet. The configs now match your finished YOLO26n baseline, copied from its `args.yaml`: `data/weights/yolo26n.pt`, imgsz 1280, 100 epochs, patience 30, batch 16, optimizer auto, seed 42 and deterministic. **R00 is your existing `baseline_yolo26n` run, so do not retrain it.** Each new run changes exactly one thing:

| Run | Change vs R00 | Dataset |
|---|---|---|
| R01-mixup | `mixup: 0.3` | `data/yolo/dataset.yaml` |
| R02-rfs | repeat factor sampling, t = 0.3 (train images repeated; val and test unchanged) | `data/yolo_rfs/dataset.yaml` (built in step 2) |
| R03-clspw | `cls_pw: 0.5` (built-in Ultralytics class weighting) | `data/yolo/dataset.yaml` |
| R04-frassdown | frass cut down towards the egg count by removing frass images that have no egg or larva (your README problem 1) | `data/yolo_frassdown/dataset.yaml` (built in step 2) |

Your R00 took about 2 min per epoch and stopped early at epoch 87, which came to about 3.3 h. Expect up to about 3.5 h per run, and about 4 h for R02, because it has ~17% more train images. R04 has ~14% fewer train images (9,934), so it is a bit quicker.

Run every command from the repo root, in **the same Python environment you used for R00** (same Ultralytics version).

## 0. Get the branch and check the machine

```bash
git fetch origin exp/imbalance-runs && git checkout exp/imbalance-runs
python -c "import ultralytics; print(ultralytics.__version__)"   # same as R00's log
nvidia-smi                                                       # how many GPUs are free
ls data/yolo/dataset.yaml data/weights/yolo26n.pt                # both must exist
mkdir -p logs
```

## 1. Dry run (no GPU, a few seconds)

```bash
python -m src.train configs/R01-mixup.yaml --data data/yolo/dataset.yaml --dry-run
```

Check that it prints `imgsz: 1280`, `epochs: 100`, `patience: 30`, `optimizer: auto` and `mixup: 0.3`.

## 2. Build the oversampled set for R02 and the frass-undersampled set for R04 (a minute or two each, symlinks only)

```bash
python -m src.oversample --src data/yolo --out data/yolo_rfs
```

It prints a per-class table. Check that the egg images come out at roughly ×4 and the train images go from about 11,500 to about 13,400. Save the printout for the methods section, for example by running the command again with `| tee logs/rfs_table.txt` (it refuses if `data/yolo_rfs` already exists, so delete that folder first).

```bash
python -m src.undersample --src data/yolo --out data/yolo_frassdown | tee logs/frassdown_table.txt
```

It removes whole train images that contain frass and no egg or larva (random order, seed 42) until frass reaches the egg box count, or until no such images are left. On split_v1 it should print roughly: train 11,500 to 9,934 images, frass 10,519 to 3,550 boxes, damage 26,749 to 11,611, and a warning that it stopped at 3,550 because the remaining frass sits in larva images. Egg and larva keep every box. That warning is expected (see the note in `src/undersample.py`).

## 3. Start the four runs, one per GPU, in the background

`--project` must be an absolute path, otherwise Ultralytics puts it under `runs/detect/`.

```bash
P=$(pwd)/runs/imbalance
nohup python -m src.train configs/R01-mixup.yaml --data data/yolo/dataset.yaml     --project $P --set device=0 > logs/R01.log 2>&1 &
nohup python -m src.train configs/R02-rfs.yaml   --data data/yolo_rfs/dataset.yaml --project $P --set device=1 > logs/R02.log 2>&1 &
nohup python -m src.train configs/R03-clspw.yaml --data data/yolo/dataset.yaml     --project $P --set device=2 > logs/R03.log 2>&1 &
nohup python -m src.train configs/R04-frassdown.yaml --data data/yolo_frassdown/dataset.yaml --project $P --set device=3 > logs/R04.log 2>&1 &
tail -f logs/R01.log      # Ctrl+C stops watching, not the run
```

- **Fewer than 4 free GPUs:** start in this order and queue the rest as GPUs free up: R02, R04, R01, R03. The plan says R03 is the first to cut if time runs out.
- **Two runs on one GPU:** this only works if `nvidia-smi` shows less than half the memory in use during a run. Keep batch 16. If you get an out-of-memory error, give that run its own GPU. Don't lower the batch unless you have to, and if you do, note it in the run tracker.
- **If a run dies:** add `--resume` to the same command and it continues from `weights/last.pt`.
- **For R03,** copy the `Class weights: [...]` line into the run tracker: `grep "Class weights" logs/R03.log`.

## 4. Evaluate on val (all five runs, R00 included, so every run gets the same metrics)

Always use the plain `data/yolo/dataset.yaml`, R02 and R04 included. `--imgsz` now defaults to 1280, the same as training.

```bash
W=runs/imbalance
python -m src.evaluate --run R00-base  --weights runs/detect/runs/baseline/baseline_yolo26n/weights/best.pt --data data/yolo/dataset.yaml --split val --out results/R00-base --device 0
python -m src.evaluate --run R01-mixup --weights $W/R01-mixup/weights/best.pt --data data/yolo/dataset.yaml --split val --out results/R01-mixup --device 0
python -m src.evaluate --run R02-rfs   --weights $W/R02-rfs/weights/best.pt   --data data/yolo/dataset.yaml --split val --out results/R02-rfs   --device 0
python -m src.evaluate --run R03-clspw --weights $W/R03-clspw/weights/best.pt --data data/yolo/dataset.yaml --split val --out results/R03-clspw --device 0
python -m src.evaluate --run R04-frassdown --weights $W/R04-frassdown/weights/best.pt --data data/yolo/dataset.yaml --split val --out results/R04-frassdown --device 0
python -m src.compare --results results --split val
```

R00 can be evaluated now, while the others train. Check that its val AP50 per class matches `results/baseline_yolo26n_val.csv`. The script also checks itself and prints whether its AP50 equals Ultralytics' number.

`results/comparison_val.md` has the tables for the Google Doc run tracker: AP50 per class, recall at precision 0.5 (R@P0.5) for every class, egg and larva 95% CIs, the success rule, and the best run on val. Report R@P0.5 next to AP50 for every run. Pick the best run on val only.

## 5. Test, once, after val is done

Run the same five commands with `--split test`, then `python -m src.compare --results results --split test`. Change nothing after this.

## 6. Save and share

- Commit `results/R0*/` (the metrics CSVs, JSONs and plots, which are small) and `results/comparison_*.{md,csv}` on this branch. Never commit weights or `runs/`, which the `.gitignore` already excludes.
- Copy each run folder (`weights/best.pt`, `results.csv`, `args.yaml`, `run_config.yaml`, `run_info.json`) to the shared Drive `baseline` folder, next to your yolo26n and yolo26s folders.
- Tell Hawa when the val tables are in, so the results section can be written.
