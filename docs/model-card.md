# Model card: R00-base, YOLO26n fall armyworm detector

> **Review note for the team.** Text in <span style="color:red">red</span> is new framing or a fact taken from an outside source in December 2026. Check it against the source listed, then remove the red styling. GitHub does not show inline colours, so review this file in a Markdown preview that does (for example VS Code) or in the raw file. All results come from `results/R00-base/` and `results/comparison_*.md`.

## Model details

| Item | Value |
|---|---|
| Name | R00-base (the team's YOLO26n baseline, `baseline_yolo26n`) |
| Architecture | Ultralytics YOLO26n, a one-stage object detector, fine-tuned from COCO-pretrained weights (`yolo26n.pt`) |
| Parameters | <span style="color:red">About 2.4 million (5.5 GFLOPs at 640 px), as listed in the Ultralytics YOLO26 documentation for the fused model</span> |
| Framework | Ultralytics 8.4.220 (recorded in `best.pt`), PyTorch |
| Classes | 6: FAW egg, FAW larva, FAW frass, FAW larval damage, healthy maize, maize streak disease |
| Input size | 1280 px (long side) |
| Weights | `best.pt`, sha256 `af9abc9e…19f2ab` (full hash in `results/R00-base/SOURCE.md`); 5.5 MB; on the team's shared Drive, not in the repository |
| Developers | Hawa Ibrahim and Neo Mokono (mAIze Trio), supervised by Dr Olaperi Okuboyejo, AIMS AI Research Foundations capstone, December 2026 |
| Status | Research prototype. Not validated in the field. |

Why this model: R00 was the best of five runs on validation (see Evaluation). The four imbalance fixes (R01 mixup, R02 repeat factor sampling, R03 class-weighted loss, R04 frass undersampling) did not beat it on eggs. YOLO26s and YOLO26m baselines did not do better either (val egg AP50 21.9 and 17.0, macro mAP50 about 52), so the smallest model was kept.

## How it was trained

- Data: the train split of `split_v1` (11,500 images), images resized to a 1280 px long side.
- Settings (`configs/base.yaml`, `results/R00-base/args.yaml`): up to 100 epochs, early stopping with patience 30 (stopped at epoch 87, best epoch 57), batch 16, optimizer `auto` (resolved by Ultralytics to MuSGD, lr0 0.01), seed 42, deterministic mode, mixed precision.
- Augmentation and loss: Ultralytics defaults (mosaic 1.0, closed for the last 10 epochs, horizontal flip 0.5, HSV jitter, translate 0.1, scale 0.5; box 7.5, cls 0.5, dfl 1.5). No class weighting, no resampling.
- Hardware: one local GPU, about 2 minutes per epoch, about 3.3 hours in total.
- Script: `src/train_baseline.py`; `src/train.py` with `configs/R00-base.yaml` reproduces the same settings.

## Intended use and users

- **Intended use:** research on detecting fall armyworm stages in maize photos and on how class imbalance and label quality affect such detectors.
- **Intended users:** researchers, students and agritech teams building pest detectors. <span style="color:red">In South Africa this includes groups such as the Agricultural Research Council (ARC), universities and Grain SA, which have worked on fall armyworm since its arrival in 2017. They are possible partners, not current users.</span>
- **Larva detection** (about 86 AP50 and 88 to 90% recall at precision 0.5) is good enough to study as a decision-support aid, with a person confirming each result.

## Out-of-scope uses

- Any farm decision (spraying, replanting, insurance or loan decisions) made from the model's output alone.
- Telling a farmer a field is free of fall armyworm. The model misses most eggs, so "no egg found" means nothing.
- <span style="color:red">Use on South African farms, or anywhere outside the Ghanaian conditions in the training data, before it has been tested on local photos.</span>
- Other crops or pests.

## Training and evaluation data

KaraAgro AI Maize (Ghana, CC0 1.0), split by us into `split_v1`: train 11,500, val 2,477, test 2,467 images, grouped by filename stem so Roboflow copies never cross splits. See [`dataset-card.md`](dataset-card.md).

## Evaluation

**Measures.** Per-class AP50 and AP50-95; recall at precision 0.5 (R@P0.5), which says how many objects the model finds when at least half its detections are right; bootstrap 95% intervals for egg and larva AP50 (1,000 resamples of evaluation images, seed 42); confusion matrices at confidence 0.25. Evaluation at 1280 px, confidence 0.001, NMS IoU 0.7 (`src/evaluate.py`). The run was chosen on validation; test was scored once afterwards.

**Results for R00 (%).**

| Class | Val AP50 | Val R@P0.5 | Test AP50 | Test R@P0.5 |
|---|---|---|---|---|
| Egg | 19.9 (95% CI 13.1 to 28.6) | 11.9 | 9.9 (95% CI 5.6 to 16.0) | 0.0 |
| Larva | 85.8 | 88.3 | 85.4 | 90.1 |
| Frass | 21.8 | 13.6 | 23.2 | 17.4 |
| Larval damage | 31.7 | 28.7 | 27.8 | 24.4 |
| Healthy maize | 77.5 | 86.5 | 76.4 | 85.7 |
| Maize streak | 79.7 | 83.8 | 78.1 | 82.9 |
| **Macro (6)** | **52.7** | 52.1 | **50.1** | 50.1 |

Macro mAP50-95: 27.6 (val) and 25.9 (test). Comparison with R01 to R04: `results/comparison_val.md` and `results/comparison_test.md`.

**Follow-up checks.** Sliced inference (SAHI) lowered egg AP50 from 19.5 to 16.9 and 15.9 (640 and 512 px tiles), so small object size is not the cause. Loosening box matching to IoU 0.3 almost doubled frass AP, which points to loose boxes (`results/sahi/results.md`).

## Limitations

- **Eggs.** At confidence 0.25, R00 misses 115 of 143 validation eggs, and many egg detections are called frass. The label check found egg and frass labelled inconsistently, so the egg score is limited by the labels as much as by the model.
- **Small test numbers.** Only 143 val and 168 test egg boxes in about 45 images each; the egg intervals are wide.
- **One seed** per run, so differences of a few points between runs may be noise.
- **Reduced images.** Trained on 1280 px copies of photos up to 3072 × 4096 px.
- <span style="color:red">**Domain shift.** Trained only on Ghanaian photos. Maize varieties, growth stages, light, soil, camera and farm scale in South Africa may differ, and we have no South African photos to measure the effect.</span>
- Not tested for speed or accuracy on a phone, offline, or on blurred, compressed or low-light photos.

## Risks and how they are reduced

| Risk | Who could be harmed | How we reduce it |
|---|---|---|
| False reassurance: eggs missed, field called healthy | Farmers, through late action and crop loss | Report eggs separately so the failure cannot hide in the mean; state that "no egg found" means nothing; recommend use only with a person scouting the field |
| False alarm: frass or damage called egg | Farmers, through unnecessary pesticide cost and exposure | Show confidence scores; a person confirms before any action; no automatic spray advice |
| Over-trust in a single score | Readers of the results | Per-class results, R@P0.5, confidence intervals and a written label-quality caveat |
| <span style="color:red">Use in a new country without testing</span> | <span style="color:red">South African farmers and extension services</span> | <span style="color:red">Out-of-scope statement above; plan to test on a labelled South African set before any pilot (see `docs/responsible-innovation.md`)</span> |
| Misuse of the weights | Anyone relying on them | Weights are kept out of the public repository; anyone given them should get this card with them |

<span style="color:red">

## Sources for the red text

- Ultralytics. YOLO26 model documentation, performance table (YOLO26n: 2.4 M parameters, 5.5 GFLOPs). https://docs.ultralytics.com/models/yolo26/ (read 6 December 2026).
- Grain SA. Fall armyworm update (meeting of 24 February 2017 with DAFF, SANSOR, ARC-GCI and North-West University). https://grainsa.co.za/pages/grain-research/fall-armyworm-update (read 6 December 2026).

</span>
