"""Frass undersampling for run R04: build a copy of the YOLO dataset where frass is as rare as egg.

Why: the baseline write-up (docs/baseline_yolo26n_results.md) shows eggs are confused with frass,
and README problem 1 proposes cutting a common class such as frass down to the egg count. If frass
detection falls to egg level when it has as few examples, rarity explains a lot of the egg result;
if egg detection improves when frass becomes rare, the egg/frass confusion is part of the story.

Method (our choice, recorded so the methods section can state it):
  target  = number of egg boxes in train (override with --target)
  remove whole train images that contain frass and contain no egg or larva box,
  in a random order (seed 42), until the train set has at most `target` frass boxes.
Whole images are removed, never single boxes: deleting a frass box but keeping the image would
leave real frass unlabelled, which teaches the model that frass is background.
Egg and larva images are never removed, so the two rare classes keep every example. Removing
images also removes the other boxes in them (mostly damage); the printed table shows by how much.
If the frass boxes in protected images alone exceed the target, it stops when no candidates
are left and says so.

Expected on split_v1 (checked against splits/split_v1.csv, 29 Nov): larva images hold 3,459 frass
boxes, so with egg and larva protected frass only gets down to 3,550 (from 10,519; egg has 715),
train goes from 11,500 to 9,934 images, and damage drops from 26,749 to 11,611 boxes.
With --protect 0 (egg only) frass reaches 710, but larva drops from 1,057 to 323 boxes.

Kept train images are symlinked (labels copied). Val and test are linked unchanged, so evaluation
is the same as every other run.

Usage (from the repo root):
    python -m src.undersample --src data/yolo --out data/yolo_frassdown
Then train R04 with --data data/yolo_frassdown/dataset.yaml.

Writes <out>/undersample_manifest.csv (every original train image, kept or removed) and
undersample_settings.yaml, and prints per-class box and image counts before and after.
"""
from __future__ import annotations

import argparse
import os
import shutil

import numpy as np
import pandas as pd
import yaml

from src.oversample import IMG_EXT, SEED, _link_dir

FRASS, EGG, LARVA = 2, 0, 1


def read_train_boxes(src: str, n_classes: int) -> pd.DataFrame:
    """One row per train image: image name, stem, extension, and a box count per class id."""
    img_dir = os.path.join(src, "images", "train")
    lbl_dir = os.path.join(src, "labels", "train")
    rows = []
    for name in sorted(os.listdir(img_dir)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in IMG_EXT:
            continue
        counts = [0] * n_classes
        lp = os.path.join(lbl_dir, stem + ".txt")
        if os.path.exists(lp):
            with open(lp) as f:
                for line in f:
                    if line.strip():
                        counts[int(float(line.split()[0]))] += 1
        rows.append((name, stem, ext, *counts))
    return pd.DataFrame(rows, columns=["image", "stem", "ext", *range(n_classes)])


def choose_removals(table: pd.DataFrame, target: int, seed: int = SEED,
                    protect: tuple[int, ...] = (EGG, LARVA)) -> pd.Series:
    """Boolean Series, True = keep. Removes frass images without a protected class until frass boxes <= target."""
    keep = pd.Series(True, index=table.index)
    mask = table[FRASS] > 0
    for c in protect:
        mask &= table[c] == 0
    cand = table.index[mask].to_numpy().copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(cand)
    frass = int(table[FRASS].sum())
    for i in cand:
        if frass <= target:
            break
        keep[i] = False
        frass -= int(table.at[i, FRASS])
    return keep


def build(src: str, out: str, target: int | None = None, seed: int = SEED, copy_images: bool = False,
          protect: tuple[int, ...] = (EGG, LARVA)) -> pd.DataFrame:
    with open(os.path.join(src, "dataset.yaml")) as f:
        ds = yaml.safe_load(f)
    names_map = ds["names"]
    names = [names_map[i] for i in sorted(names_map)] if isinstance(names_map, dict) else list(names_map)

    table = read_train_boxes(src, len(names))
    if table.empty:
        raise FileNotFoundError(f"no train images found in {src}/images/train")
    egg_boxes = int(table[EGG].sum())
    target = egg_boxes if target is None else target
    table["keep"] = choose_removals(table, target, seed, protect)

    if os.path.exists(os.path.join(out, "images", "train")):
        raise FileExistsError(f"{out} already has a train folder; delete it or pick another --out")
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(out, sub, "train"), exist_ok=True)
        for s in ("val", "test"):
            if os.path.isdir(os.path.join(src, sub, s)):
                _link_dir(os.path.join(src, sub, s), os.path.join(out, sub, s))

    place = shutil.copy2 if copy_images else (lambda a, b: os.symlink(os.path.abspath(a), b))
    for r in table[table["keep"]].itertuples():
        place(os.path.join(src, "images", "train", r.image), os.path.join(out, "images", "train", r.image))
        lbl = os.path.join(src, "labels", "train", r.stem + ".txt")
        dst = os.path.join(out, "labels", "train", r.stem + ".txt")
        if os.path.exists(lbl):
            shutil.copyfile(lbl, dst)
        else:
            open(dst, "w").close()

    ds_out = dict(ds)
    ds_out["path"] = os.path.abspath(out)
    with open(os.path.join(out, "dataset.yaml"), "w") as f:
        yaml.safe_dump(ds_out, f, sort_keys=False)
    table[["image", "keep"]].to_csv(os.path.join(out, "undersample_manifest.csv"), index=False)
    frass_after = int(table.loc[table["keep"], FRASS].sum())
    with open(os.path.join(out, "undersample_settings.yaml"), "w") as f:
        yaml.safe_dump({"method": "remove train images with frass and no egg/larva, random order, until "
                                  "frass boxes <= target", "target": target, "egg_boxes": egg_boxes,
                        "frass_boxes_after": frass_after, "protected_classes": [names[c] for c in protect], "seed": seed, "source": os.path.abspath(src)},
                       f, sort_keys=False)

    kept = table[table["keep"]]
    report = pd.DataFrame({
        "class": names,
        "boxes_before": [int(table[c].sum()) for c in range(len(names))],
        "boxes_after": [int(kept[c].sum()) for c in range(len(names))],
        "images_before": [int((table[c] > 0).sum()) for c in range(len(names))],
        "images_after": [int((kept[c] > 0).sum()) for c in range(len(names))],
    })
    print(f"target = {target} frass boxes (egg boxes in train: {egg_boxes}), seed = {seed}")
    print(report.to_string(index=False))
    print(f"\ntrain images: {len(table)} -> {len(kept)} (removed {len(table) - len(kept)}); "
          f"val and test unchanged (symlinked)")
    if frass_after > target:
        print(f"WARNING: only reached {frass_after} frass boxes: the rest sit in egg or larva images, "
              f"which are never removed. Report this number.")
    print(f"wrote {out}/dataset.yaml and undersample_manifest.csv")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="YOLO dataset built by make_yolo_dataset, e.g. data/yolo")
    p.add_argument("--out", required=True, help="new folder, e.g. data/yolo_frassdown")
    p.add_argument("--target", type=int, help="frass boxes to keep (default: the egg box count)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--protect", nargs="+", type=int, default=[EGG, LARVA],
                   help="class ids whose images are never removed (default: 0 egg, 1 larva)")
    p.add_argument("--copy", action="store_true", help="copy images instead of symlinking (e.g. on Windows)")
    a = p.parse_args()
    build(a.src, a.out, a.target, a.seed, a.copy, tuple(a.protect))


if __name__ == "__main__":
    main()
