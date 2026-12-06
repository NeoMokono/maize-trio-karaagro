# Egg vs frass label check (6 Dec)

Data: Ultralytics ndjson labels + `splits/split_v1.csv`; images from the shared Drive folder (1280 px). No saved model predictions exist in the repo, so this check is about the **labels**, not about which predicted frass boxes hit eggs. Visual judgements are mine (not an entomologist) and need an expert look before they go in the report as fact.

## 1. The same photo is labelled "egg" in one copy and "frass" in another (strongest finding)

17 photos exist in the dataset in two annotation versions (file names ending `_jpeg.rf.` and `_jpeg_jpg.rf.`, two augmented copies each). In 8 of them, version 1 has **zero** egg boxes and labels the cream/tan particles as frass, while version 2 labels the same particles as egg (see `figures/fig_dual_annotation.png`).

| Split | Egg boxes, version 1 | Egg boxes, version 2 | Frass boxes, version 1 | Frass boxes, version 2 |
|---|---|---|---|---|
| train | 0 | 44 | 95 | 42 |
| val | 0 | 2 | 8 | 4 |
| test | 0 | 6 | 18 | 2 |

So 44 of the 715 train egg boxes (6%) come from photos that are also in train with the same material labelled frass. The model is literally taught both answers for the same pixels. Damage counts also differ a lot between versions (338 vs 114 in train), so the two versions were annotated with different rules, not just different care.

## 2. Egg and frass boxes do not overlap, so this is cross-image inconsistency, not double labelling

Of 1,026 egg boxes, only 0.2% overlap a frass box at IoU ≥ 0.3, and only 20% of egg images contain any frass at all. Annotators did not box the same spot twice; they chose one class per image, and that choice was not consistent across images.

## 3. What is inside the egg boxes (48 random val egg boxes, `figures/crops_egg_val.png`)

My rough tally:
- **13 (27%)** compact cream/white clusters. These could be real egg masses. They are mostly the small boxes (under 1.5% of the image).
- **24 (50%)** scattered cream or tan flecks, debris in the whorl, or chewed leaf. These look the same as the frass crops (`figures/crops_frass_other.png`).
- **11 (23%)** nothing clearly visible (blurry patch, plain leaf, or a box much larger than anything in it).

Larva crops (`figures/crops_larva_val.png`) are one distinct caterpillar per box, which fits larva AP ≈ 86.

## 4. Box statistics (all splits, `figures/fig_box_size.png`)

| Class | Boxes | Median area (% of image) | 90th pct | Median side at 1280 px | Boxes per image (median) |
|---|---|---|---|---|---|
| Egg | 1,026 | 2.9% | 11.9% | 186 px | 3 |
| Larva | 1,511 | 2.1% | 7.9% | 157 px | 1 |
| Frass | 15,217 | 1.3% | 7.5% | 120 px | 4 |
| Damage | 38,076 | 1.0% | 5.6% | 108 px | 5 |

Eggs are **not** small: they are the largest FAW class, and a third of egg boxes cover more than 5% of the image (frass 16%). Large egg boxes are loose regions, not tight boxes around an egg mass. Size is not the reason for poor egg detection; inconsistent box extent and class meaning are more likely.

## 5. How this fits the model results

- R00 val: 38% of true eggs are predicted as frass (test confusion matrix) and 115 of 143 val eggs are missed at conf 0.25.
- R04 (frass undersampling) raised egg recall from 19 to 31.5 but 100 true frass boxes became "egg". Removing frass examples moved the shared look towards the egg label, which is what you expect if the two labels cover the same visual material.
- Larva is about as rare as egg in train (1,057 vs 715) and scores 86 AP50, so rarity is not the bottleneck.

## Paragraph for the limitations / discussion section (draft)

> The poor egg results are better explained by label ambiguity than by class imbalance. Rebalancing (mixup, repeat-factor sampling, class-weighted loss, frass undersampling) never raised egg AP50 above the baseline, while larva, which is about as rare as egg, reached 86 AP50. A label check showed that egg and frass boxes rarely overlap (0.2% of egg boxes at IoU ≥ 0.3), but the same visual material is labelled differently across images: 8 photos appear in the dataset in two annotation versions, one with no eggs and the cream particles labelled frass, the other with the same particles labelled egg. These contribute 44 of 715 training egg boxes. In a random sample of 48 validation egg boxes, about half contained scattered flecks or debris that looked like the frass examples, and about a quarter contained no clearly visible object. Egg boxes are also the largest of the fall armyworm classes (median 2.9% of the image, a third above 5%), which suggests they often mark an affected region rather than an egg mass. Under these conditions, rebalancing cannot separate the two classes, and egg AP mainly measures agreement with inconsistent annotations. An expert review of egg and frass labels is needed before the egg class can be used for early warning. These visual judgements were made by the authors, not by an entomologist.

## Not done / caveats
- No R00 prediction files are available here, so I could not crop the specific frass predictions that hit true eggs. If Neo can share `best.pt`, that is a 10-minute add.
- The 48-box tally is one non-expert's judgement.
