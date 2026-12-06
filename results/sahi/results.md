# Sliced inference (SAHI) on R00: does it help eggs?

Val split (split_v1), 2,477 images, run 6 Dec 2026 on a Colab T4. Notebook: [`notebooks/05-sahi-eggs.ipynb`](../../notebooks/05-sahi-eggs.ipynb), script: [`src/sahi_eval.py`](../../src/sahi_eval.py). Test was not used.

## Results paragraph (draft for the report)

To test whether eggs are missed because they are too small, we re-ran the baseline model (R00, YOLO26n, 1280 px) on the validation set with Slicing Aided Hyper Inference (SAHI; Akyon et al., 2022). Each image was cut into 640 px or 512 px tiles with 20% overlap. Each tile was upscaled to the model's 1280 px input, and the tile predictions were merged with a full-image pass using class-aware NMS (IoU 0.5). We scored plain and sliced inference with the same evaluator. Our evaluator's plain-inference egg AP50 (19.5) matched the Ultralytics validation figure (20.0). Slicing did not help. Egg AP50 fell from 19.5 to 16.9 (640 px tiles) and 15.9 (512 px tiles), and egg recall at precision 0.5 fell from 11.9% to 8.4% and 6.3%. Large classes suffered most, because slicing cuts whole plants into fragments: healthy maize AP50 fell from 74.7 to 45.0 and maize streak from 77.2 to 35.7. Slicing did reveal a few more of the 143 labelled eggs: at confidence 0.25, missed eggs fell from 119 to 105. However, the extra detections were mostly labelled frass (8 rising to 21), not egg (16 rising to 17). This agrees with the label check, which found that egg boxes are the largest of the fall armyworm classes (median 2.9% of the image), so small object size is not the main obstacle. Two further checks on the same predictions point to annotation ambiguity instead. First, lowering the matching threshold from IoU 0.5 to 0.3 almost doubled frass AP (21.7 to 40.2) and raised damage AP from 31.9 to 51.9 and egg AP from 19.5 to 28.0. The larger classes gained only about 5 points. The model often finds these regions, but its boxes do not match the loosely drawn labels. Second, scoring egg and frass as one class gave AP50 22.5, barely above either class alone. Mixing up the two classes is therefore not the only issue; both are hard to localise consistently. Together with the duplicate photos that carry conflicting egg and frass labels (see the label check), this supports annotation ambiguity, not object size or class imbalance, as the main limit on egg detection.

## Table: plain vs sliced inference, val (%)

| Setting | Egg AP50 | Egg R@P0.5 | Frass AP50 | Damage AP50 | Larva AP50 | Healthy AP50 | Streak AP50 | Macro AP50 | s/img (T4) |
|---|---|---|---|---|---|---|---|---|---|
| Plain (1280) | **19.5** | **11.9** | **21.7** | **31.9** | **82.6** | **74.7** | **77.2** | **51.3** | 0.02 |
| SAHI 640 px tiles | 16.9 | 8.4 | 18.9 | 25.7 | 79.5 | 45.0 | 35.7 | 37.0 | 0.18 |
| SAHI 512 px tiles | 15.9 | 6.3 | 17.5 | 22.8 | 71.0 | 35.6 | 29.3 | 32.0 | 0.24 |

Supporting checks (plain inference):

| Check | Egg | Frass | Damage | Larva | Healthy | Streak |
|---|---|---|---|---|---|---|
| AP50 | 19.5 | 21.7 | 31.9 | 82.6 | 74.7 | 77.2 |
| AP at IoU 0.3 | 28.0 | 40.2 | 51.9 | 87.9 | 81.3 | 83.3 |
| Gain | +8.5 | +18.5 | +20.0 | +5.3 | +6.6 | +6.1 |

Egg and frass merged into one class: AP50 22.5 (plain), 19.7 (SAHI 640), 18.5 (SAHI 512).

What the model says about the 143 val egg boxes at confidence 0.25:

| Setting | Egg | Frass | Missed |
|---|---|---|---|
| Plain | 16 | 8 | 119 |
| SAHI 640 | 17 | 21 | 105 |
| SAHI 512 | 13 | 23 | 106 |

## Notes and caveats

- Inference used conf 0.01 for both settings, so plain AP is slightly below the Ultralytics val numbers (conf 0.001, batched rectangular letterboxing): larva 82.6 vs 85.8, egg 19.5 vs 20.0. The comparison between settings is like for like.
- The model was trained on whole images, never on zoomed-in tiles. Akyon et al. pair sliced inference with slice-aided fine-tuning. We only tested inference-time slicing, so sliced fine-tuning remains untested.
- The Drive images were downsized to 1280 px on the long side (originals are up to 3072 x 4096). The tiles were therefore upscaled from already-reduced pixels and added no real detail. Slicing the full-resolution originals could behave differently, but the label check suggests egg size is not the bottleneck.
- The egg and frass merged score is dominated by frass, because val has 2,402 frass boxes and 143 egg boxes.
- Label check: [`docs/label-check/findings.md`](../../docs/label-check/findings.md) (duplicate photos with conflicting egg and frass labels, egg crop review, box sizes).
