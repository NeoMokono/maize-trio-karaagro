# YOLO26n baseline: results and where it struggles

The baseline works for larvae and whole-plant labels and fails on eggs. Egg AP50 is 0.10 on the test set, and the model finds only about 1 in 15 egg boxes at a normal confidence threshold. This page shows the numbers, then pictures of what the failures look like.

**Setup.** YOLO26n, 1280 px input, 100 epochs max (early stopping, patience 30; best epoch 57), seed from `src/split.py`, trained on the deduplicated split in `splits/split_v1.csv`. Numbers come from `results/baseline_yolo26n_val.csv` and `results/baseline_yolo26n_test.csv`. Only the nano model has been evaluated so far.

## 1. Per-class results

| Class | Val P | Val R | Val AP50 | Test P | Test R | Test AP50 | Test AP50-95 |
|---|---|---|---|---|---|---|---|
| Egg | 0.30 | 0.19 | 0.20 | 0.24 | 0.11 | **0.10** | 0.03 |
| Larva | 0.79 | 0.86 | 0.86 | 0.81 | 0.83 | **0.85** | 0.34 |
| Frass | 0.41 | 0.22 | 0.22 | 0.43 | 0.22 | 0.23 | 0.07 |
| Larval damage | 0.47 | 0.31 | 0.32 | 0.48 | 0.26 | 0.28 | 0.10 |
| Healthy maize | 0.62 | 0.81 | 0.78 | 0.66 | 0.79 | 0.76 | 0.46 |
| Maize streak | 0.68 | 0.77 | 0.80 | 0.66 | 0.76 | 0.78 | 0.55 |
| **All** | 0.55 | 0.53 | 0.53 | 0.55 | 0.50 | 0.50 | 0.26 |

P and R are precision and recall at the confidence Ultralytics picks for its summary (the best F1 point), so they are not a fixed threshold you can quote for deployment.

What stands out:

- **Larva is the surprise.** It is one of the rarest labels (1,057 training boxes) and its boxes are small, yet it scores AP50 0.85 on both splits. Rarity alone does not explain the egg result. The AP50-95 of 0.34 says the boxes are found but not tightly fitted.
- **Egg is the weakest class and gets worse on test.** AP50 halves from 0.20 (val) to 0.10 (test), and recall drops from 0.19 to 0.11. Larva barely moves (0.86 to 0.85). The egg test number rests on only 46 images (168 boxes), so expect it to be noisy.
- **Healthy maize, maize streak and larva are fine; frass and larval damage are not.** Frass and larval damage have recall around 0.22 to 0.26 even though they have the most training boxes (10,519 and 26,749). So the problem is not only a lack of examples. One possible reason is that these labels are hard to box consistently; the pictures in section 3 show the same issue for eggs.

![Normalised confusion matrix on the test set](figures/confusion_matrix_test_normalized.png)

*Test-set confusion matrix, normalised per true class, computed at a very low confidence (0.001). Of true eggs, 40% are matched as eggs, 38% as frass, 5% as damage and 17% are missed. The model does sense that something is there, but it calls it frass about as often as it calls it an egg.*

## 2. How badly the egg class fails

I ran the best weights on all 46 test images that contain eggs and matched predictions to egg boxes at IoU 0.5. A box counts as found if any egg prediction overlaps it.

| Confidence threshold | Egg boxes found (of 168) | Found only as frass | Extra egg boxes in these 46 images |
|---|---|---|---|
| 0.25 | 11 (6.5%) | 11 (6.5%) | 5 |
| 0.10 | 21 (12.5%) | 22 (13.1%) | 33 |
| 0.05 | 35 (20.8%) | 25 (14.9%) | 80 |
| 0.001 | 95 (56.5%) | 44 (26.2%) | 1,210 |

At a normal threshold the model finds very few eggs. To find more, the threshold has to drop so far that it produces about 26 unwanted egg boxes per image. There is no operating point where both recall and precision are useful, which is what an early-warning tool needs. (These counts use any-prediction matching, so they will not equal the one-to-one matching behind the confusion matrix above.)

At 0.25 the 11 found boxes sit in just 9 of the 46 images.

## 3. What the egg failures look like

All images below are from the **test split**, which the model never trained on. Left is ground truth, right is the model's prediction at confidence 0.10. The class in focus is drawn thick (egg = magenta, larva = green); other ground-truth and predicted boxes are thin (frass = orange, damage = grey). Numbers above predicted egg boxes are confidence scores. Figures are rebuilt by `python -m src.make_egg_figures`.

### 3.1 Contrast: a larva the model gets right

![Larva ground truth and prediction](figures/larva_hit.jpg)

One distinct object on a plain background, confidence 0.80. This is the kind of target the model handles well.

### 3.2 Eggs it partly finds

![Egg hit, example A](figures/egg_hit_a.jpg)

Three labelled egg regions; the model draws six egg boxes with low confidence (roughly 0.1 to 0.3), several piled on top of each other. It is "finding" eggs only in the loose sense that some boxes overlap the right area.

![Egg hit, example B](figures/egg_hit_b.jpg)

A cleaner case: six labelled patches, seven predictions at 0.13 to 0.36, most landing on the right leaf patches. Even here no score reaches 0.4, so any sensible threshold throws most of these away.

### 3.3 Large, obvious egg labels that are still missed

These are not small-object failures. The labelled egg boxes take up a big part of the image (about 15% and 12% of the image area) and the model still returns nothing for them.

![Large egg boxes missed, example A](figures/egg_miss_large_a.jpg)

Three egg boxes. Two cover broad areas of scraped leaf with scattered tan residue. The model's only egg box (0.12) is a poor fit, and it adds two large frass boxes over the same area.

![Large egg boxes missed, example B](figures/egg_miss_large_b.jpg)

Three overlapping egg boxes over a leaf with tan debris. The model outputs one big frass box and no egg.

### 3.4 Eggs called frass

![Egg predicted as frass](figures/egg_as_frass.jpg)

One labelled egg box around a clump of tan material. The model predicts three nested frass boxes over the same clump and no egg.

![Egg cluster predicted as frass](figures/egg_as_frass_cluster.jpg)

Six egg boxes spread over leaves covered in tan flecks. The model gives frass for the two upper boxes and the lower-right one and nothing for the rest.

### 3.5 Many small eggs

![Small eggs, low-resolution source](figures/egg_small_lowres.jpg)

Eleven small egg boxes on a 487 x 1080 image (the lowest-resolution egg image in the test set). The model produces no egg boxes. It does draw frass boxes on four of them and a larva box on the real larva.

![Small eggs, phone photo](figures/egg_small_partial.jpg)

Six small egg boxes. The model finds two at 0.11 and 0.14 and misses the other four. At 0.25 it finds none.

## 4. Likely causes

What the numbers show:

1. **Rarity.** There are 715 egg boxes in training against 10,519 frass and 26,749 damage boxes, a ratio of about 15 to 1 and 37 to 1. Eggs make up 1.8% of training images (210 of 11,500).
2. **Size is not the main driver.** The median egg box covers 2.9% of the image, more than larva (2.1%), frass (1.3%) or damage (1.1%). Larva is smaller, rare, and works. This bears on problem 1 in the README (rarity and size are mixed up): in this baseline they do not move together, so the planned rarity experiment (cutting frass down to the egg count) is the right test and size is a weaker suspect than assumed.
3. **Operating point.** The model's egg scores are low and spread out (section 2), so egg detections are lost at normal thresholds.

What the pictures suggest, but I have not checked:

4. **Egg and frass look alike, and the labels may overlap.** In sections 3.3 to 3.5 the egg boxes mostly enclose patches of leaf with scattered tan residue, not clearly separate eggs, and the model's confusion with frass matches this. I am not an agronomist, so I can't say which of these boxes are correct. It is worth having someone with FAW field experience review a sample of egg and frass boxes. If the labels are inconsistent, no loss function or oversampling fix will rescue egg recall. It would also change how the egg result should be reported.
5. **Box scale.** Egg boxes range from tiny single clutches to patches covering a quarter of the leaf. A single "egg" class that covers both is harder to learn.

## 5. Limits of this baseline

- One seed, one model size (nano). The small and medium models were trained but are not evaluated here.
- The egg test result is based on 46 images, many of them from the same plots, so differences of a few points in egg AP50 are not meaningful.
- The per-image counts in section 2 are my own analysis of the best weights at imgsz 1280, not output of the training script.
- Nothing here tests camera differences or degraded images (problem 3 in the README).

## 6. What this means for the experiment plan

- Report egg and larva **recall at a fixed precision** (as the plan already says) rather than mAP. The egg curve in section 2 shows why: AP hides how much precision is given up to get recall.
- Before the oversampling, loss and copy-paste fixes, do a **label audit** on egg versus frass (point 4). If it shows overlapping labels, decide whether egg and frass should be merged or re-labelled before comparing methods, otherwise the fixes are measured against a noisy target.
- The planned **frass downsampling** experiment is now more informative than before: it separates rarity from egg/frass similarity.
- The **larva** result (0.85 AP50) is a useful reference point: a rare, small class can be learned when its labels are clean and distinct.

![Precision-recall curves on the test set](figures/pr_curve_test.png)

*Test-set precision-recall curves for all classes, from the Ultralytics validation run.*
