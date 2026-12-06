"""Weights & Biases helpers shared by the training script and the backfill script.

The API key is read from ``.env`` in the repo root. Either ``WANDB_API_KEY`` or a
plain ``wandb`` entry works. The key is never printed or written anywhere else.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROJECT = "maize-trio-karaagro"
METRIC_PREFIXES = ("train", "lr", "metrics", "val")


def load_wandb_key(env_file: Path = REPO_ROOT / ".env") -> bool:
    """Put the key from .env into WANDB_API_KEY. Return True if a key is available."""
    from dotenv import dotenv_values
    vals = dotenv_values(env_file)
    for k, v in vals.items():  # WANDB_ENTITY, WANDB_PROJECT, WANDB_BASE_URL ...; real env vars win
        if k.startswith("WANDB_") and v:
            os.environ.setdefault(k, v.strip())
    if os.environ.get("WANDB_API_KEY"):
        return True
    key = vals.get("WANDB_API_KEY") or vals.get("wandb")
    if not key:
        return False
    os.environ["WANDB_API_KEY"] = key.strip()
    return True


def init_run(name: str, config: dict, *, run_id: str | None = None, resume: str | None = None,
             tags: list[str] | None = None, group: str = "baseline", save_dir: str | None = None):
    """Start a wandb run with the project's metric layout. Returns None if wandb is unusable."""
    if not load_wandb_key():
        print("wandb: no key found in .env (WANDB_API_KEY or wandb=...); tracking is off")
        return None
    import wandb
    run = wandb.init(entity=os.environ.get("WANDB_ENTITY"), project=os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT), name=name, id=run_id,
                     resume=resume, config=config, tags=tags, group=group, dir=save_dir)
    for prefix in METRIC_PREFIXES:
        run.define_metric(f"{prefix}/*", step_metric="epoch")
    return run


def attach_ultralytics_callbacks(model) -> None:
    """Hook Ultralytics' own wandb callbacks onto this model.

    They log into the run already started by ``init_run``. Skipped when the global
    Ultralytics ``wandb`` setting is on, because Ultralytics then registers them itself.
    """
    from ultralytics import settings
    if settings["wandb"]:
        return
    from ultralytics.utils.callbacks import wb as wb_callbacks
    for event, fn in wb_callbacks.callbacks.items():
        model.add_callback(event, fn)


def log_eval(run, split: str, df: pd.DataFrame) -> None:
    """Log a per-class metrics table, and per-class numbers into the run summary."""
    import wandb
    run.log({f"eval/{split}/per_class": wandb.Table(dataframe=df)})
    for _, r in df.iterrows():
        for metric in ("precision", "recall", "ap50", "ap50_95"):
            run.summary[f"eval/{split}/{r['cls']}/{metric}"] = float(r[metric])
