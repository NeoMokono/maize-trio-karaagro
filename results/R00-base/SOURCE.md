# R00-base: source run

R00-base is the existing YOLO26n baseline run. It was **not retrained** for this study.

| Item | Value |
|---|---|
| Source run folder | `runs/detect/runs/baseline/baseline_yolo26n/` (local, gitignored) |
| Weights evaluated | `weights/best.pt`, sha256 `af9abc9ed57bae14084a81381bb1153b21045f8ed3230a689c34eac56219f2ab` |
| Trained with | Ultralytics 8.4.220 (recorded in best.pt), seed 42, `src/train_baseline.py` |
| Training settings | `args.yaml` in this folder: yolo26n, imgsz 1280, epochs 100, patience 30, batch 16, optimizer auto |
| Optimizer actually used | MuSGD (`auto` resolved by Ultralytics; recorded in best.pt `train_args`) |
| Epochs run | 87 of 100 (early stopping); best epoch 57 |
| Data | `data/yolo` built from `splits/split_v1.csv` (train 11,500 / val 2,477 / test 2,467) |
| Config | `configs/R00-base.yaml` (matches args.yaml on all 33 keys it sets) |

## How the numbers here were produced

```
python -m src.evaluate --run R00-base \
    --weights runs/detect/runs/baseline/baseline_yolo26n/weights/best.pt \
    --data data/yolo/dataset.yaml --split val --imgsz 1280 --device 0 --out results/R00-base
python -m src.compare --results results --split val --runs R00-base --baseline R00-base
```

- Split: **val only**. The test split was not used.
- Evaluation imgsz 1280 (the training size), batch 16, conf 0.001, iou 0.7. Other runs evaluated by
  `src.evaluate` with its default imgsz 640 are NOT directly comparable with these numbers.
- AP50 check: PASS (max difference 0.00e+00).
- Cross-check: precision, recall, AP50 and AP50-95 for all six classes and the mean match
  `results/baseline_yolo26n_val.csv` to 4 decimals (largest difference 0).

## Not saved here

`run_config.yaml` and `run_info.json` are written by `src.train`, which did not run for this baseline.
