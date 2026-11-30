"""Upload finished and in-progress baseline runs to Weights & Biases after the fact.

Reads each ``<runs-dir>/baseline_<model>/`` folder (results.csv, args.yaml, plots) and
the per-class tables in ``results/``. Safe to re-run: every model maps to one wandb run
(its id is kept in ``.wandb_sync.json`` in the run folder) and only epochs newer than those already uploaded are added.
That makes it usable for runs that are still training: run it again later to catch up.

Limits: wandb timestamps the rows at upload time, not when the epoch happened. The
original wall-clock training time is kept as the ``train_time_s`` metric.

Usage:
    python -m src.backfill_wandb --runs-dir runs/detect/runs/baseline
"""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import pandas as pd
import yaml

from src.wandb_utils import REPO_ROOT, init_run, load_wandb_key, log_eval

RUN_PLOTS = ("results.png", "labels.jpg", "confusion_matrix.png", "confusion_matrix_normalized.png",
             "BoxPR_curve.png", "BoxF1_curve.png", "BoxP_curve.png", "BoxR_curve.png",
             "train_batch0.jpg", "train_batch1.jpg", "train_batch2.jpg")
EVAL_PLOTS = ("confusion_matrix.png", "confusion_matrix_normalized.png", "BoxPR_curve.png",
              "BoxF1_curve.png", "BoxP_curve.png", "BoxR_curve.png")


def log_images(run, folder: Path, names: tuple[str, ...], prefix: str) -> None:
    import wandb
    imgs = {f"{prefix}/{Path(n).stem}": wandb.Image(str(folder / n)) for n in names if (folder / n).exists()}
    if imgs:
        run.log(imgs)


def backfill_one(model: str, runs_dir: Path, results_dir: Path, upload_weights: bool) -> None:
    run_dir = runs_dir / f"baseline_{model}"
    df = pd.read_csv(run_dir / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"time": "train_time_s"})
    args = yaml.safe_load((run_dir / "args.yaml").read_text())

    # Local record of what is already uploaded: the server's summary lags behind uploads, and a
    # deleted run's id can never be reused, so a new run gets a fresh id.
    marker = run_dir / ".wandb_sync.json"
    state = json.loads(marker.read_text()) if marker.exists() else {}
    run_id = state.get("run_id") or f"baseline_{model}_{uuid.uuid4().hex[:6]}"
    done = int(state.get("epoch", 0))
    new = df[df["epoch"] > done]
    val_csv = results_dir / f"baseline_{model}_val.csv"
    test_csv = results_dir / f"baseline_{model}_test.csv"
    finished = val_csv.exists() and test_csv.exists()  # the eval step runs after training ends
    print(f"{model}: {len(df)} epochs on disk, {done} already in wandb, uploading {len(new)}"
          f" ({'finished' if finished else 'in progress or not evaluated'})")

    run = init_run(f"baseline_{model}", {**args, "backfilled": True}, run_id=run_id, resume="allow",
                   tags=["backfilled"], save_dir=str(runs_dir))
    if run is None:
        raise SystemExit("no wandb key; add it to .env")
    try:
        for _, row in new.iterrows():
            run.log({k: float(v) for k, v in row.items()})
        fit = 0.1 * df["metrics/mAP50(B)"] + 0.9 * df["metrics/mAP50-95(B)"]  # Ultralytics' fitness
        best = df.loc[fit.idxmax()]
        run.summary["best_epoch"] = int(best["epoch"])
        run.summary["epoch"] = int(df["epoch"].max())
        for k in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"):
            run.summary[f"best/{k}"] = float(best[k])

        if finished:
            log_images(run, run_dir, RUN_PLOTS, "plots")
            for split, csv in (("val", val_csv), ("test", test_csv)):
                log_eval(run, split, pd.read_csv(csv))
                log_images(run, runs_dir / f"baseline_{model}_{split}", EVAL_PLOTS, f"plots/{split}")
            best_pt = run_dir / "weights" / "best.pt"
            if upload_weights and best_pt.exists():
                import wandb
                art = wandb.Artifact(name=f"baseline_{model}_model", type="model")
                art.add_file(str(best_pt))
                run.log_artifact(art, aliases=["best"])
    except BaseException:
        run.finish(exit_code=1)
        raise
    run.finish()
    marker.write_text(json.dumps(dict(run_id=run_id, epoch=int(df["epoch"].max()))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="runs/detect/runs/baseline")
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--models", nargs="+", default=["yolo26n", "yolo26s", "yolo26m"])
    p.add_argument("--no-weights", action="store_true", help="do not upload best.pt of finished runs")
    a = p.parse_args()
    if not load_wandb_key():
        raise SystemExit("no wandb key in .env")
    for m in a.models:
        if not (Path(a.runs_dir) / f"baseline_{m}" / "results.csv").exists():
            print(f"{m}: no results.csv in {a.runs_dir}, skipping")
            continue
        backfill_one(m, Path(a.runs_dir), Path(a.results_dir), upload_weights=not a.no_weights)


if __name__ == "__main__":
    main()
