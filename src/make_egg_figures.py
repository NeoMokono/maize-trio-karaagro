"""Build side-by-side ground truth vs prediction panels for the YOLO26n baseline write-up.

Each panel is one test image: left = ground-truth boxes, right = baseline predictions.
The class in focus (egg by default) is drawn thick so the rare class stands out; others are thin.
Output goes to docs/figures/ (small JPEGs that are safe to commit, unlike data/ and runs/).

Usage:
    python -m src.make_egg_figures --conf 0.10
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["egg", "larva", "frass", "damage", "healthy", "streak"]
# BGR. Egg is magenta and thick; the rest are thin.
COLOURS = [(255, 0, 255), (0, 200, 0), (0, 140, 255), (200, 200, 200), (255, 150, 0), (0, 220, 220)]

# (output name, test image file). Chosen from the per-image probe: see docs/baseline_yolo26n_results.md.
PANELS = {
    # eggs the baseline finds (partly)
    "egg_hit_a": "ds__1627552857816__dd1d93c083.jpg",
    "egg_hit_b": "ds__1628196381550__831c62c2bb.jpg",
    # large, clearly visible eggs that are still missed
    "egg_miss_large_a": "ds__1628340424610__16369e8c73.jpg",
    "egg_miss_large_b": "ds__1627566986805__d719058b59.jpg",
    # egg predicted as frass
    "egg_as_frass": "ds__1627554753658__78aaf9cc46.jpg",
    "egg_as_frass_cluster": "ds__1627567030270__f6e97eb125.jpg",
    # many small eggs: one low-resolution source, one phone photo
    "egg_small_lowres": "ds__2FDE280F-AEF4-47B6-A2F4-0B800668AA74-5_9_26_jpeg.rf.a715b49c8b45b5db3e269ff9eb05a66b__b15e0218fb.jpg",
    "egg_small_partial": "ds__image-6_16_11_jpg.rf.9cd6edffaa3ad0d4ded61cf0b779adb5__27fe532a5d.jpg",
}
# contrast: the class the baseline does well on (class index 1 = larva)
CONTRAST = {
    "larva_hit": ("ds__1626005415794__a30771e40a.jpg", 1),
}


def read_gt(label_path):
    out = []
    for line in open(label_path).read().strip().splitlines():
        p = line.split()
        c, x, y, w, h = int(p[0]), *map(float, p[1:5])
        out.append((c, (x - w / 2, y - h / 2, x + w / 2, y + h / 2), None))
    return out


def draw(img, boxes, title, focus=0):
    im = img.copy()
    H, W = im.shape[:2]
    t = max(2, W // 400)
    # draw eggs last so they sit on top of the frass/damage boxes that overlap them
    for c, (x1, y1, x2, y2), s in sorted(boxes, key=lambda b: b[0] == focus):
        p1, p2 = (int(x1 * W), int(y1 * H)), (int(x2 * W), int(y2 * H))
        cv2.rectangle(im, p1, p2, COLOURS[c], t * 2 if c == focus else t)
        if s is not None and c == focus:
            cv2.putText(im, f"{s:.2f}", (p1[0], max(p1[1] - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                        W / 1400, COLOURS[c], t, cv2.LINE_AA)
    bar = np.full((int(W * 0.07), W, 3), 30, np.uint8)
    cv2.putText(bar, title, (10, int(bar.shape[0] * 0.7)), cv2.FONT_HERSHEY_SIMPLEX,
                bar.shape[0] / 45, (255, 255, 255), max(1, t // 2), cv2.LINE_AA)
    return np.vstack([bar, im])


def panel(model, name, image, conf, out_dir, focus=0, max_side=1100):
    path = os.path.join(ROOT, "data/yolo/images/test", image)
    img = cv2.imread(path)
    gt = read_gt(os.path.join(ROOT, "data/yolo/labels/test", os.path.splitext(image)[0] + ".txt"))
    r = model.predict(path, imgsz=1280, conf=conf, verbose=False)[0]
    H, W = r.orig_shape
    pred = [(int(c), tuple(b / np.array([W, H, W, H])), float(s)) for c, b, s in
            zip(r.boxes.cls.cpu().numpy(), r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
    n_gt = sum(g[0] == focus for g in gt)
    n_pr = sum(p[0] == focus for p in pred)
    # scale down first so line widths and fonts are drawn at output size
    k = max_side / max(H, W)
    img = cv2.resize(img, (int(W * k), int(H * k)), interpolation=cv2.INTER_AREA)
    both = np.hstack([draw(img, gt, f"ground truth: {n_gt} {NAMES[focus]}", focus),
                      draw(img, pred, f"prediction (conf>={conf}): {n_pr} {NAMES[focus]}", focus)])
    out = os.path.join(out_dir, f"{name}.jpg")
    cv2.imwrite(out, both, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=os.path.join(ROOT, "runs/detect/runs/baseline/baseline_yolo26n/weights/best.pt"))
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model = YOLO(a.weights)
    for name, image in PANELS.items():
        print(panel(model, name, image, a.conf, a.out))
    for name, (image, focus) in CONTRAST.items():
        print(panel(model, name, image, a.conf, a.out, focus))


if __name__ == "__main__":
    main()
