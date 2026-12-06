"""Baseline YOLO26 training and per-class evaluation on the published split.

Trains one model per size on the dataset built by ``src.make_yolo_dataset`` and
writes a per-class metrics table (precision, recall, AP50, AP50-95) for val and
test to ``results/baseline_<model>_<split>.csv``. Egg and larva recall are the
numbers that matter for the research question, so they are reported on their own.

Usage:
    python -m src.train_baseline --data /path/to/yolo/dataset.yaml \
        --models yolo26n yolo26s yolo26m --imgsz 1280 --epochs 100 --device 0
"""
from __future__ import annotations

import argparse
import os

import pandas as pd
from ultralytics import YOLO

from src.split import SEED
from src.wandb_utils import attach_ultralytics_callbacks, init_run, log_eval


def per_class_table(metrics, names: dict[int, str]) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(metrics.ap_class_index):
        rows.append(dict(cls=names[int(c)], precision=metrics.box.p[i], recall=metrics.box.r[i],
                         ap50=metrics.box.ap50[i], ap50_95=metrics.box.ap[i]))
    rows.append(dict(cls="ALL", precision=metrics.box.mp, recall=metrics.box.mr,
                     ap50=metrics.box.map50, ap50_95=metrics.box.map))
    return pd.DataFrame(rows)


def run(data: str, models: list[str], imgsz: int, epochs: int, batch: int, device: str,
        project: str, results_dir: str, weights_dir: str, seed: int = SEED,
        skip_train: bool = False, use_wandb: bool = True) -> None:
    """project must be absolute: Ultralytics prefixes relative paths with runs/detect/.

    With use_wandb, each model gets one wandb run holding the training curves (via the
    Ultralytics callbacks) and the per-class val/test tables. Without a key in .env the
    script warns and carries on untracked.
    """
    project = os.path.abspath(project)
    os.makedirs(results_dir, exist_ok=True)
    for m in models:
        wb_run = None
        if use_wandb:
            wb_run = init_run(f"baseline_{m}", dict(model=m, data=data, imgsz=imgsz, epochs=epochs,
                                                    batch=batch, seed=seed, skip_train=skip_train),
                              tags=["eval-only"] if skip_train else None, save_dir=project)
        try:
            if not skip_train:
                model = YOLO(os.path.join(weights_dir, f"{m}.pt"))
                if wb_run:
                    attach_ultralytics_callbacks(model)
                model.train(data=data, imgsz=imgsz, epochs=epochs, batch=batch, device=device,
                            project=project, name=f"baseline_{m}", seed=seed, deterministic=True,
                            patience=30, exist_ok=True)
            best = YOLO(os.path.join(project, f"baseline_{m}", "weights", "best.pt"))
            for split in ("val", "test"):
                met = best.val(data=data, split=split, imgsz=imgsz, batch=batch, device=device,
                               project=project, name=f"baseline_{m}_{split}", exist_ok=True)
                df = per_class_table(met, best.names)
                out = os.path.join(results_dir, f"baseline_{m}_{split}.csv")
                df.to_csv(out, index=False, float_format="%.4f")
                print(f"\n{m} on {split}:\n{df.to_string(index=False)}\n-> {out}")
                if wb_run:
                    log_eval(wb_run, split, df)
        except BaseException:
            if wb_run:
                wb_run.finish(exit_code=1)
            raise
        if wb_run:
            wb_run.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--models", nargs="+", default=["yolo26n", "yolo26s", "yolo26m"])
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--project", default="runs/baseline")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--weights-dir", default="data/weights")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--skip-train", action="store_true",
                   help="only evaluate best.pt already in --project/baseline_<model>/weights")
    p.add_argument("--no-wandb", action="store_true", help="do not log to Weights & Biases")
    a = p.parse_args()
    run(a.data, a.models, a.imgsz, a.epochs, a.batch, a.device, a.project, a.results_dir,
        a.weights_dir, a.seed, a.skip_train, use_wandb=not a.no_wandb)


if __name__ == "__main__":
    main()
