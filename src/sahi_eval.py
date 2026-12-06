"""Plain vs SAHI sliced inference for one trained YOLO model, scored with one evaluator.

Question: are eggs missed because they are too small? If so, slicing the image
(so each tile is upscaled to the model's input size) should raise egg AP50 and recall.

Both settings are scored by the same code below (Ultralytics-style IoU 0.5 class-aware
matching + Ultralytics ap_per_class), so the comparison is like for like. The "plain"
AP50 here will be close to, but not exactly, the Ultralytics val number (19.9 egg for R00),
because val uses batched rectangular letterboxing and conf 0.001. The script prints both.

Usage (Colab, GPU):
    python sahi_eval.py --weights best.pt --data /content/yolo/dataset.yaml --split val \
        --out results_sahi --slices 640 512 --overlap 0.2 --conf 0.01
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
import yaml

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_split(data_yaml: str, split: str):
    d = yaml.safe_load(open(data_yaml))
    root = d.get("path", os.path.dirname(data_yaml))
    img_dir = os.path.join(root, d[split])
    lbl_dir = img_dir.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")
    names = d["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    imgs = sorted(p for p in glob.glob(os.path.join(img_dir, "*")) if p.lower().endswith(IMG_EXT))
    return imgs, lbl_dir, names


def read_gt(lbl_dir: str, img_path: str, w: int, h: int) -> np.ndarray:
    """(n, 5) cls, x1, y1, x2, y2 in pixels."""
    p = os.path.join(lbl_dir, os.path.splitext(os.path.basename(img_path))[0] + ".txt")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return np.zeros((0, 5))
    a = np.loadtxt(p, ndmin=2)
    c, cx, cy, bw, bh = a.T
    return np.stack([c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], 1)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (n,4), b (m,4) xyxy -> (n,m)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def match(gt: np.ndarray, pred: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Ultralytics match_predictions at one IoU: class-aware, highest IoU pairs first, one-to-one.
    pred (k, 6) x1 y1 x2 y2 conf cls -> bool tp (k,)."""
    tp = np.zeros(len(pred), bool)
    if len(gt) == 0 or len(pred) == 0:
        return tp
    iou = iou_matrix(gt[:, 1:5], pred[:, :4])
    iou = iou * (gt[:, 0:1] == pred[None, :, 5])
    m = np.array(np.nonzero(iou >= thr)).T  # (gt, pred)
    if len(m):
        m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
        m = m[np.unique(m[:, 1], return_index=True)[1]]
        m = m[np.unique(m[:, 0], return_index=True)[1]]
        tp[m[:, 1]] = True
    return tp


def score(records, names, conf_report=0.25):
    """records: list of (gt, pred, tp). Returns per-class DataFrame."""
    from ultralytics.utils.metrics import ap_per_class
    tp = np.concatenate([r[2] for r in records])[:, None]
    conf = np.concatenate([r[1][:, 4] for r in records])
    pcls = np.concatenate([r[1][:, 5] for r in records])
    tcls = np.concatenate([r[0][:, 0] for r in records])
    out = ap_per_class(tp, conf, pcls, tcls)
    ap, uc = out[5], out[6]
    ap50 = {int(c): float(ap[i, 0]) for i, c in enumerate(uc)}
    rows = []
    for c, n in enumerate(names):
        n_gt = int((tcls == c).sum())
        sel = pcls == c
        order = np.argsort(-conf[sel])
        t = tp[sel, 0][order]
        ctp, cfp = np.cumsum(t), np.cumsum(~t)
        prec = ctp / np.maximum(ctp + cfp, 1)
        rec = ctp / max(n_gt, 1)
        ok = prec >= 0.5
        r_at_p = float(rec[ok].max()) if ok.any() else 0.0
        hi = conf[sel][order] >= conf_report
        rec25 = float(t[hi].sum() / max(n_gt, 1))
        prec25 = float(t[hi].sum() / max(hi.sum(), 1))
        rows.append(dict(cls=n, gt_boxes=n_gt, ap50=ap50.get(c, 0.0), r_at_p05=r_at_p,
                         recall_at_conf25=rec25, precision_at_conf25=prec25))
    df = pd.DataFrame(rows)
    df.loc[len(df)] = dict(cls="macro (6)", gt_boxes=int(len(tcls)), ap50=df.ap50.mean(),
                           r_at_p05=df.r_at_p05.mean(), recall_at_conf25=df.recall_at_conf25.mean(),
                           precision_at_conf25=df.precision_at_conf25.mean())
    return df


def egg_confusion(records, names, conf=0.25):
    """Of the GT eggs: matched as egg, matched as another class (IoU>=0.5 with a pred of that class), missed."""
    e = names.index("egg") if "egg" in names else 0
    res = {"egg": 0, "missed": 0}
    for gt, pred, _ in records:
        g = gt[gt[:, 0] == e]
        p = pred[pred[:, 4] >= conf]
        if len(g) == 0:
            continue
        iou = iou_matrix(g[:, 1:5], p[:, :4])
        for i in range(len(g)):
            hits = np.nonzero(iou[i] >= 0.5)[0]
            if len(hits) == 0:
                res["missed"] += 1
                continue
            best = hits[np.argmax(p[hits, 4])]
            k = names[int(p[best, 5])]
            res[k] = res.get(k, 0) + 1
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default="results_sahi")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--slices", type=int, nargs="+", default=[640])
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--postprocess", default="NMS",
                    help="NMS (IoU 0.5, what SAHI itself switches to when conf < 0.1) or GREEDYNMM")
    ap.add_argument("--batch", type=int, default=8, help="slices per forward pass")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (smoke test)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-ultralytics-val", action="store_true")
    a = ap.parse_args()

    import torch
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    from ultralytics import YOLO

    device = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    imgs, lbl_dir, names = load_split(a.data, a.split)
    # dataset.yaml uses long names ("fall armyworm egg"); use the short ones in tables
    short = {"fall armyworm egg": "egg", "fall armyworm larva": "larva", "fall armyworm frass": "frass",
             "fall armyworm larval damage": "damage", "healthy maize": "healthy",
             "maize streak disease": "streak"}
    names = [short.get(n, n) for n in names]
    if a.limit:
        imgs = imgs[: a.limit]
    print(f"{len(imgs)} {a.split} images, classes {names}, device {device}")

    yolo = YOLO(a.weights)
    sahi_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=a.weights, confidence_threshold=a.conf,
        device=device, image_size=a.imgsz)

    settings = ["plain"] + [f"sahi{s}" for s in a.slices]
    recs = {k: [] for k in settings}
    times = {k: 0.0 for k in settings}
    for i, path in enumerate(imgs):
        bgr = cv2.imread(path)  # cv2 applies EXIF orientation, like Ultralytics
        h, w = bgr.shape[:2]
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        gt = read_gt(lbl_dir, path, w, h)

        t = time.time()
        r = yolo.predict(bgr, imgsz=a.imgsz, conf=a.conf, max_det=300, verbose=False, device=device)[0]
        pred = r.boxes.data.cpu().numpy()[:, :6] if len(r.boxes) else np.zeros((0, 6))
        times["plain"] += time.time() - t
        recs["plain"].append((gt, pred, match(gt, pred)))

        for s in a.slices:
            t = time.time()
            res = get_sliced_prediction(
                rgb, sahi_model, slice_height=s, slice_width=s,
                overlap_height_ratio=a.overlap, overlap_width_ratio=a.overlap,
                perform_standard_pred=True, postprocess_type=a.postprocess,
                postprocess_match_metric="IOS" if a.postprocess != "NMS" else "IOU",
                postprocess_match_threshold=0.5, verbose=0, batch_size=a.batch,
                force_postprocess_type=True)
            ops = res.object_prediction_list
            pred = np.array([[*o.bbox.to_xyxy(), o.score.value, o.category.id] for o in ops]) \
                if ops else np.zeros((0, 6))
            times[f"sahi{s}"] += time.time() - t
            recs[f"sahi{s}"].append((gt, pred, match(gt, pred)))
        if (i + 1) % 100 == 0 or i + 1 == len(imgs):
            print(f"  {i + 1}/{len(imgs)}  " + "  ".join(f"{k} {v / (i + 1):.2f}s/img" for k, v in times.items()))

    import pickle  # keep raw predictions so scoring can be redone without re-running inference
    pickle.dump({"names": names, "imgs": imgs, "recs": recs, "times": times},
                open(os.path.join(a.out, f"{a.split}_predictions.pkl"), "wb"))

    tables, conf_rows = [], []
    ie, fr = names.index("egg"), names.index("frass")
    def remap(arr, col):  # frass -> egg, for the merged "egg or frass" score
        arr = arr.copy(); arr[arr[:, col] == fr, col] = ie; return arr
    for k in settings:
        df = score(recs[k], names)
        r30 = [(g, p, match(g, p, 0.3)) for g, p, _ in recs[k]]
        df["ap30"] = score(r30, names)["ap50"].values
        mg = [(remap(g, 0), remap(p, 5)) for g, p, _ in recs[k]]
        mg = [(g, p, match(g, p)) for g, p in mg]
        merged = score(mg, names).set_index("cls").loc["egg"]
        df.loc[len(df)] = dict(cls="egg+frass merged", gt_boxes=int(merged.gt_boxes), ap50=merged.ap50,
                               r_at_p05=merged.r_at_p05, recall_at_conf25=merged.recall_at_conf25,
                               precision_at_conf25=merged.precision_at_conf25, ap30=float("nan"))
        df.insert(0, "setting", k)
        tables.append(df)
        ec = egg_confusion(recs[k], names)
        ec["setting"] = k
        conf_rows.append(ec)
    full = pd.concat(tables, ignore_index=True)
    full.to_csv(os.path.join(a.out, f"{a.split}_plain_vs_sahi.csv"), index=False)
    eggc = pd.DataFrame(conf_rows).fillna(0)
    eggc.to_csv(os.path.join(a.out, f"{a.split}_egg_outcomes_conf025.csv"), index=False)

    pct = lambda x: f"{100 * x:.1f}"
    lines = [f"# Plain vs SAHI sliced inference ({a.split}, {len(imgs)} images)", "",
             f"Weights `{a.weights}`, imgsz {a.imgsz}, conf {a.conf}, overlap {a.overlap}, "
             f"postprocess {a.postprocess}, full-image pass kept in SAHI.", "",
             "## AP50 per class (%)", "",
             "| Setting | " + " | ".join(names) + " | macro | s/img |",
             "|---|" + "---|" * (len(names) + 2)]
    for k in settings:
        d = full[full.setting == k].set_index("cls")
        lines.append(f"| {k} | " + " | ".join(pct(d.loc[n, 'ap50']) for n in names)
                     + f" | {pct(d.loc['macro (6)', 'ap50'])} | {times[k] / len(imgs):.2f} |")
    lines += ["", "## AP at IoU 0.3 per class (%): if much higher than AP50, the model finds the thing but box extents disagree with labels", "",
              "| Setting | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in settings:
        d = full[full.setting == k].set_index("cls")
        lines.append(f"| {k} | " + " | ".join(pct(d.loc[n, 'ap30']) for n in names) + " |")
    lines += ["", "## Egg and frass treated as one class, AP50 / R@P0.5 (%): if far above egg alone, the problem is telling them apart", ""]
    for k in settings:
        d = full[full.setting == k].set_index("cls").loc["egg+frass merged"]
        lines.append(f"- {k}: AP50 {pct(d.ap50)}, R@P0.5 {pct(d.r_at_p05)}")
    lines += ["", "## Recall at precision >= 0.5 (%)", "",
              "| Setting | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in settings:
        d = full[full.setting == k].set_index("cls")
        lines.append(f"| {k} | " + " | ".join(pct(d.loc[n, 'r_at_p05']) for n in names) + " |")
    lines += ["", "## Egg boxes at conf 0.25: what the model says (counts)", "",
              "| " + " | ".join(eggc.columns) + " |", "|" + "---|" * len(eggc.columns)]
    lines += ["| " + " | ".join(str(int(v)) if not isinstance(v, str) else v for v in r) + " |"
              for r in eggc[["setting"] + [c for c in eggc.columns if c != "setting"]].itertuples(index=False)]
    lines[-len(eggc) - 2] = "| setting | " + " | ".join(c for c in eggc.columns if c != "setting") + " |"

    if not a.skip_ultralytics_val and not a.limit:
        m = yolo.val(data=a.data, split=a.split, imgsz=a.imgsz, batch=16, conf=0.001, iou=0.7,
                     plots=False, verbose=False, device=device)
        uv = {names[int(c)]: float(m.box.ap50[i]) for i, c in enumerate(m.box.ap_class_index)}
        lines += ["", "## Cross-check: Ultralytics val (conf 0.001), AP50 %", "",
                  "| " + " | ".join(names) + " |", "|" + "---|" * len(names),
                  "| " + " | ".join(pct(uv.get(n, 0)) for n in names) + " |"]
    md = "\n".join(lines) + "\n"
    open(os.path.join(a.out, f"{a.split}_plain_vs_sahi.md"), "w").write(md)
    json.dump(vars(a), open(os.path.join(a.out, "settings.json"), "w"), indent=1)
    print(md)


if __name__ == "__main__":
    main()
