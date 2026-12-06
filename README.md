<p align="center"><img src="docs/assets/kente-banner.svg" alt="Catching fall armyworm early: a YOLO class-imbalance study on the KaraAgro AI Maize dataset, by mAIze Trio" width="100%"></p>

<p align="center">
  <a href="https://neomokono.github.io/maize-trio-karaagro/"><img src="https://img.shields.io/badge/View%20the%20website-plain--language%20guide-F6B40E?style=for-the-badge&labelColor=111111" alt="View the website"></a>
  <a href="https://doi.org/10.7910/DVN/CXUMDS"><img src="https://img.shields.io/badge/data-CC0%201.0-0B7A3E?style=for-the-badge&labelColor=111111" alt="Dataset licence: CC0 1.0"></a>
  <a href="#key-results"><img src="https://img.shields.io/badge/model-YOLO26n-CE1126?style=for-the-badge&labelColor=111111" alt="Model: YOLO26n"></a>
</p>

# Class imbalance in a fall armyworm detector

**A YOLO study on the KaraAgro AI Maize dataset.** AIMS AI Research Foundations capstone, team mAIze Trio.

Can a small object detector catch fall armyworm early, at the egg and larva stage, even though those are among the rarest labels in the data? And which simple fix for class imbalance helps most? We trained YOLO26n on a leakage-safe split of the KaraAgro AI Maize dataset and compared a baseline with three imbalance fixes and one diagnostic run. Each run changes exactly one thing.

**Short answer.** Larvae, yes: about 86 AP50 and 90% recall at precision 0.5 on test. Eggs, no. No fix raised egg AP50 above the baseline (val 19.9, test 9.9), so the main hypothesis is not supported. A sliced-inference test and a check of the labels suggest that the limit is inconsistent egg, frass and damage labels, not class imbalance or object size.

**New to the project?** Start with the [project website](https://neomokono.github.io/maize-trio-karaagro/): a plain-language, interactive guide to the problem, what we tested and what we found, with a glossary and an egg-or-frass quiz.

> The model is a research prototype. It has not been validated in the field and must not be used for farm decisions without agronomic oversight.

<img src="docs/assets/kente-strip.svg" alt="" width="100%">

## Contents

- [Motivation and impact](#motivation-and-impact)
- [Dataset](#dataset)
- [Sample images](#sample-images)
- [Method](#method)
- [Key results](#key-results)
- [Limitations](#limitations)
- <span style="color:red">[Responsible innovation](#responsible-innovation)</span>
- [Future work](#future-work)
- [Project journey](#project-journey)
- [Repository structure](#repository-structure)
- [Setup and installation](#setup-and-installation)
- [How to reproduce](#how-to-reproduce)
- [Project website](#project-website)
- [Team](#team)
- <span style="color:red">[Sources for the impact framing](#sources-for-the-impact-framing)</span>
- [License and citation](#license-and-citation)

## Motivation and impact

> <span style="color:red">**Review note (6 Dec 2026):** red text in this README is the new South African framing and the facts behind it. Each fact has a source number [S1] to [S10], listed under [Sources for the impact framing](#sources-for-the-impact-framing). GitHub does not show inline colours, so review in a Markdown preview that does (for example VS Code), then remove the red styling and this note.</span>

<span style="color:red">**An African problem, studied with Ghanaian data, with lessons that transfer to South Africa.** Fall armyworm (FAW, *Spodoptera frugiperda*) is native to the Americas. It was first reported in Africa in early 2016, in Nigeria, Benin, São Tomé and Príncipe and Togo [S3]. South Africa confirmed it on 3 February 2017, first from larvae collected in Limpopo [S1, S2], and by May 2017 it had been found in eight of the nine provinces [S1]. Without control, FAW was estimated to put 8.3 to 20.6 million tonnes of maize a year at risk in 12 African maize-producing countries, worth US$2.5 to 6.2 billion [S4].</span>

<span style="color:red">South Africa has a large stake in this. It is the biggest maize producer among the African countries in the USDA's November 2026 world production report (15.0 million tonnes projected for 2026/27, ahead of Nigeria at 11.5) [S5], and FAO forecasts a 2026 South African maize harvest of 17.1 million tonnes [S6]. Smallholders are exposed as well: in a survey of 63 small-scale maize farmers in two Limpopo villages, FAW was in every farmer's field, but only 6% scouted their fields to check for it [S7]. Grain SA has noted that FAW is often misidentified because good visual reference material is lacking [S8].</span>

Maize is a staple crop <span style="color:red">across Africa, including Ghana, where our data comes from, and South Africa, where our team is based</span>, and fall armyworm can destroy a field quickly. It threatens food security across sub-Saharan Africa. Control works best when eggs and young larvae are found early, before the leaf damage shows. Those early stages are also the rarest labels in the available data, so a detector trained on that data is the most likely to miss them.

A model that scores well on average but overlooks eggs gives false reassurance: a farmer may be told a field is healthy when an infestation is just starting. Labelled agricultural data from Africa is scarce and rarely balanced, so we need methods that cope with imbalance instead of depending on more images. This project therefore reports results **class by class**, including recall at a fixed precision, so that a rare-class failure cannot hide behind a good mean.

<span style="color:red">**Who has the problem, and who this work is for.** Maize farmers have the problem, especially smallholders who rarely scout, together with the extension officers and scouts who check fields. The direct users of *this* study are the researchers, students and agritech teams in South Africa and elsewhere in Africa who want to build pest detectors with little labelled local data, for example at the Agricultural Research Council (ARC), universities and Grain SA, which have worked on FAW together since 2017 [S8]. What we deliver is a tested method and a lesson, not a farm app, so we do not claim to reach farmers directly.</span>

<span style="color:red">**Why Ghanaian data.** We are the AIMS South African cohort, but we did not find an open, expert-labelled FAW image dataset from South Africa (needs checking before submission). KaraAgro AI Maize is public domain (CC0), comes from African smallholder fields and labels all four FAW stages, so we chose it knowingly. The gap in South African data is itself a finding.</span>

<span style="color:red">**What transfers to South Africa.**</span>

1. <span style="color:red">**The lesson.** Rebalancing did not help eggs; inconsistent egg and frass labels did the damage. A South African team building a pest detector should audit its labels and agree a labelling rule before spending effort on rebalancing or bigger models.</span>
2. <span style="color:red">**The pipeline.** The audit (copies, leakage), the grouped split and the per-class evaluation do not depend on the country. They run on South African photos as they are, given an Ultralytics ndjson export.</span>
3. <span style="color:red">**The evaluation habit.** Report rare classes separately, with recall at a fixed precision and confidence intervals, so a failed early-warning class cannot hide.</span>

<span style="color:red">**What does not transfer yet.** The trained weights. A model trained on Ghanaian fields is not proven on South African farms, where maize varieties, growth stages, light, soil, cameras and farm scale may differ. It must be tested on labelled South African photos before anyone relies on it (see [Responsible innovation](#responsible-innovation)).</span>

<span style="color:red">**The change we aim for, and how to measure it.** These are proposed targets, not results. (1) After the egg labels are reviewed, raise validation egg recall at precision 0.5 from 12% (R00) to at least 50%, measured with the same evaluator. (2) On a South African test set, keep larva recall at precision 0.5 within 10 points of the Ghanaian figure (88%). (3) In a later field pilot, increase the share of infested fields that are flagged at the egg or young-larva stage rather than at visible damage, compared with scouting alone.</span>

<span style="color:red">**Fit with local conditions.** YOLO26n is small (about 2.4 million parameters [S10]), so offline use on a mid-range phone is plausible, but we have not tested it. Data and code are free. A farmer-facing tool would also need local languages and would have to work through extension services, which farmers already trust.</span>

<span style="color:red">**Path to real use.** (1) Review the KaraAgro egg labels with an FAW expert, using AI-assisted flagging. (2) Collect and label South African photos with partners such as ARC and Grain SA. (3) Retrain and test on a South African test set. (4) Pilot it as decision support for extension officers, with a person confirming every call.</span>

## Dataset

<span style="color:red">**Dataset card:** [`docs/dataset-card.md`](docs/dataset-card.md) (source, contents, coverage, quality checks, privacy, licence, limitations and split).</span>

[KaraAgro AI Maize](https://doi.org/10.7910/DVN/CXUMDS): field photographs of maize from Ghana with bounding-box labels, released under CC0 1.0. We downloaded it from the [Ultralytics platform](https://platform.ultralytics.com/ultralytics/datasets/kara-agro-ai-maize) as an ndjson export (16,543 images, 92,932 boxes).

**Audit findings** (`notebooks/01-data-audit.ipynb`, `src/audit*.py`):

- The shipped test split has no labels (99 images), so it cannot be used for evaluation.
- The shipped split leaks. 44% of images are Roboflow copies (`.rf.` in the file name), and 13% of images sit in copy groups that span splits.
- Within the FAW classes, boxes range from 38,076 (larval damage) down to 1,026 (egg), a ratio of about 37 to 1.
- Rare is not the same as small. Eggs are the rarest FAW class but have the *largest* median box (2.9% of the image), while frass and damage have the smallest.

**Our split, `split_v1`** (`src/split.py`, `splits/split_v1.csv`). This is a 70/15/15 split with seed 42, **grouped by filename stem** so that an original photo and all its Roboflow copies land in the same split. It is stratified on the presence of each class and balanced on image size. It has 16,444 images in 12,578 groups, and no group appears in two splits. A second split grouped by capture date (`splits/split_v1_dategroups.csv`) was kept for a sensitivity check only.

**Six classes:** FAW egg, FAW larva, FAW frass, FAW larval damage, healthy maize, maize streak disease. "Healthy images" was merged into healthy maize. "None healthy" images were kept as background images with no boxes.

| Class | Train images (boxes) | Val images (boxes) | Test images (boxes) |
|---|---|---|---|
| Egg | 210 (715) | 45 (143) | 46 (168) |
| Larva | 1,015 (1,057) | 218 (231) | 218 (223) |
| Frass | 2,357 (10,519) | 507 (2,402) | 508 (2,296) |
| Larval damage | 3,594 (26,749) | 769 (5,575) | 772 (5,752) |
| Healthy maize | 3,223 (16,196) | 692 (3,550) | 692 (3,279) |
| Maize streak | 4,342 (9,620) | 930 (1,971) | 932 (2,016) |
| Background | 130 | 29 | 28 |
| **All images** | **11,500** | **2,477** | **2,467** |

**Data access.** The images and labels are not in this repository. The dataset is released under **CC0 1.0** (public domain; checked on its Harvard Dataverse record, version 4), so it can be shared freely.

- **Where we got it:** the [Ultralytics platform](https://platform.ultralytics.com/ultralytics/datasets/kara-agro-ai-maize), as an ndjson export with labels and signed image URLs. We used this copy because the Dataset Ninja Dropbox links had expired and the Harvard Dataverse site was not working reliably when we downloaded the data.
- **Original source and licence:** [Harvard Dataverse, doi:10.7910/DVN/CXUMDS](https://doi.org/10.7910/DVN/CXUMDS), the record to cite. The dataset is also listed on the [AIMS capstone dataset page](https://capstone.aims.ac.za/datasets/karaagro-maize/).
- **Our copy:** the 16,444 images of `split_v1`, resized to a 1280 px long side, plus the ndjson, are in the team's [shared Drive folder](https://drive.google.com/drive/folders/1Nko5z48MaMwqo0YdY5t8PxItqDCuYsOv) (`DATASETS/data`). Access is on request.
- **To rebuild it yourself:** run `src/fetch_images.py` (see [How to reproduce](#how-to-reproduce)).

## Sample images

What the six classes look like, and why eggs are hard. All images are from the dataset (CC0).

| Larva: one distinct caterpillar per box | Egg labels: about half look like frass |
|---|---|
| ![Larva crops](docs/label-check/figures/crops_larva_val.png) | ![Egg crops](docs/label-check/figures/crops_egg_val.png) |

**The same photo, labelled two ways.** In the top row (version 1), the cream particles are labelled frass (orange) and there are no egg boxes. In the bottom row (version 2), the same particles are labelled egg (magenta).

![Same photo, two annotation versions](docs/label-check/figures/fig_dual_annotation.png)

| R00 finds an egg mass | R00 calls an egg mass frass |
|---|---|
| ![Egg hit](docs/figures/egg_hit_a.jpg) | ![Egg predicted as frass](docs/figures/egg_as_frass.jpg) |

More examples are in [`docs/baseline_yolo26n_results.md`](docs/baseline_yolo26n_results.md) and [`docs/label-check/findings.md`](docs/label-check/findings.md).

## Method

All runs fine-tune a COCO-pretrained **YOLO26n** with Ultralytics 8.4.220. They use the same split, environment and settings (`configs/base.yaml`): 1280 px input, up to 100 epochs with early stopping (patience 30), batch 16, optimizer auto (MuSGD), seed 42, deterministic, default augmentation and loss gains. Each run changes exactly one thing from the baseline:

| Run | What changes from R00 | Why |
|---|---|---|
| R00-base | Nothing (baseline) | Reference point for every other run |
| R01-mixup | mixup 0.3 | Best augmentation setting in Crasto (2024) |
| R02-rfs | Repeat factor sampling, t = 0.3 (train images only) | Shows rare-class images more often (Gupta et al. 2019); egg images about 4 times as often |
| R03-clspw | Class-weighted classification loss, `cls_pw` 0.5 | Damped inverse-frequency weights (Cui et al. 2019) |
| R04-frassdown | Frass undersampled towards the egg box count | Diagnostic: is the egg failure about rarity, or about eggs looking like frass? |

**Evaluation** (`src/evaluate.py`, `src/compare.py`). Every run is evaluated on validation, and the best run is picked on validation only. All five runs were then scored once on test. We report per-class AP50 and AP50-95, recall at precision 0.5 (R@P0.5), bootstrap 95% intervals for egg and larva AP50 (1,000 resamples), and confusion matrices.

**Success rule (from the proposal).** A fix succeeds if it raises egg AP50 by at least 10 points over R00 on validation, while none of damage, healthy maize or streak drops by more than 2 points.

**Follow-up checks after the runs:**

- **Sliced inference (SAHI)** on R00 (`notebooks/05-sahi-eggs.ipynb`, `src/sahi_eval.py`) tests whether eggs are missed because they are too small.
- **An egg and frass label check** (`docs/label-check/`) looks at duplicate photos, box sizes and egg crops.

<img src="docs/assets/kente-strip.svg" alt="" width="100%">

## Key results

<span style="color:red">**Model card:** [`docs/model-card.md`](docs/model-card.md) (architecture, training, intended and out-of-scope uses, evaluation, limitations and risks).</span>

Full tables: [`results/comparison_val.md`](results/comparison_val.md) and [`results/comparison_test.md`](results/comparison_test.md).

**AP50 per class (%), validation**

| Run | Egg | Larva | Frass | Damage | Healthy | Streak | mAP50 | Egg AP50 95% CI | Meets rule? |
|---|---|---|---|---|---|---|---|---|---|
| **R00-base** | **19.9** | 85.8 | 21.8 | 31.7 | 77.5 | 79.7 | 52.7 | 13.1 to 28.6 | (baseline) |
| R01-mixup | 18.8 | 89.1 | 22.0 | 31.0 | 78.1 | 78.8 | 53.0 | 12.7 to 27.1 | no |
| R02-rfs | 11.4 | 86.7 | 20.4 | 29.3 | 76.7 | 78.7 | 50.5 | 6.8 to 18.5 | no |
| R03-clspw | 16.0 | 87.7 | 21.7 | 31.6 | 76.5 | 78.5 | 52.0 | 10.7 to 24.0 | no |
| R04-frassdown | 11.6 | 85.6 | 11.1 | 23.5 | 77.4 | 78.0 | 47.9 | 6.8 to 18.0 | no |

**AP50 per class (%), test** (scored once, after R00 was picked on validation)

| Run | Egg | Larva | Frass | Damage | Healthy | Streak | mAP50 | Egg AP50 95% CI |
|---|---|---|---|---|---|---|---|---|
| **R00-base** | **9.9** | 85.4 | 23.2 | 27.8 | 76.4 | 78.1 | 50.1 | 5.6 to 16.0 |
| R01-mixup | 8.8 | 85.3 | 23.2 | 27.8 | 76.6 | 79.1 | 50.1 | 5.2 to 14.6 |
| R02-rfs | 8.7 | 86.7 | 20.6 | 25.2 | 76.1 | 77.7 | 49.2 | 4.9 to 14.7 |
| R03-clspw | 10.7 | 84.5 | 21.5 | 27.4 | 75.0 | 77.6 | 49.5 | 5.5 to 18.4 |
| R04-frassdown | 4.7 | 86.0 | 10.0 | 19.3 | 75.6 | 77.8 | 45.6 | 2.7 to 8.5 |

What the results show:

1. **No rebalancing beat R00 on eggs.** Every fix lowered egg AP50 on validation, and none met the success rule. R00 stays the best run (val egg AP50 19.9). **The main hypothesis is not supported.**
2. **Rarity does not explain the egg gap.** Larva has about as few training boxes as egg (1,057 against 715), yet it reaches about 86 AP50 on both splits.
3. **Undersampling frass turned frass detections into egg detections.** In R04, egg recall rose from 19% to 32%, but egg AP50 fell, because frass-like material was now called egg.
4. **Size does not explain it either.** With sliced inference, egg AP50 fell from 19.5 to 16.9 (640 px tiles) and 15.9 (512 px tiles). Loosening box matching from IoU 0.5 to 0.3 almost doubled frass AP (21.7 to 40.2) and raised damage AP from 31.9 to 51.9, which points to loosely drawn boxes ([`results/sahi/results.md`](results/sahi/results.md)).
5. **The labels are inconsistent.** Eight photos appear in the dataset in two annotation versions: one labels the cream particles as frass, the other labels the same particles as egg. In a sample of 48 validation egg boxes, about half contained material that looked like frass and a quarter contained nothing clearly visible ([`docs/label-check/findings.md`](docs/label-check/findings.md)).

**Conclusion.** In this dataset, the limit on egg detection is inconsistent egg, frass and damage labels rather than class imbalance or object size. Until the egg labels are reviewed, egg AP measures agreement with those labels more than the ability to find eggs.

**Larger models do not help.** We also trained YOLO26s and YOLO26m baselines, with no imbalance fix. On val, egg AP50 is 21.9 for YOLO26s and 17.0 for YOLO26m, against 19.9 for YOLO26n, and macro mAP50 is about the same (52.2 and 52.4). On test, YOLO26s egg AP50 is 10.2 (`results/yolo26s/`, `results/yolo26m/`, `results/baseline_yolo26s_*.csv`).

## Limitations

- **Label quality.** The visual judgements in the label check were made by the authors on a sample of 48 boxes, not by an entomologist, and no labels were corrected.
- **Single seed and few eggs.** Each run was trained once (seed 42). Validation has 143 egg boxes in 45 images and test has 168 in 46, so differences between runs may be within training noise.
- **One input size, on reduced images.** All runs use 1280 px images; the originals are up to 3072 × 4096 px. SAHI was tested at inference time only, without slice-aided fine-tuning.
- **Confounds.** R02 sees about 17% more iterations than R00. R04 also removes more than half of the damage boxes and about 14% of the training images.
- **Test use.** All five runs were scored on test. The best run was chosen on validation alone, and no choice was based on test.
- **Residual leakage.** Copies are detected from file names only, and the date-grouped sensitivity check was not run.
- **Scope.** All images come from Ghana. <span style="color:red">We have no South African photos, so we cannot say how well the model works on South African farms; this is the main gap between our data and our cohort's local context.</span> Camera watermarks and robustness to blur, compression or low light were not measured.
- **Cut for time:** second seeds, the 960 px run, robustness tests, fixes on larger models, focal loss and copy-paste.

## Responsible innovation

<span style="color:red">Full plan: [`docs/responsible-innovation.md`](docs/responsible-innovation.md) (stakeholders, risks and harms, fairness, privacy, governance blueprint and sustainability).</span>

- <span style="color:red">**Choices it changed.** Per-class reporting with recall at precision 0.5 and intervals, so a failed early-warning class cannot hide; our own leak-free split; a diagnostic run and a label check before blaming imbalance; and ‘research prototype’ wording with an out-of-scope list everywhere.</span>
- <span style="color:red">**Main risks.** False reassurance (missed eggs) and false alarms (extra spraying). Any future tool only suggests, and a trained person confirms each call.</span>
- <span style="color:red">**Fairness.** South African and other non-Ghanaian farms are not in the data; the model must be tested on local photos before use there.</span>
- <span style="color:red">**Privacy.** The data is CC0 with no personal fields in its metadata. Future South African photos would need informed consent and coarse locations only, in line with POPIA.</span>
- <span style="color:red">**Ownership.** The code stays open. A South African version should be owned by a partner with a long-term pest mandate, such as ARC or a university.</span>

## Future work

- **AI-assisted relabelling, then retrain.** Use the trained model and a confident-learning check (such as CLOD, Chachuła et al. 2022) to flag the most likely egg and frass errors. Have someone with FAW field experience review them, starting with the 8 duplicate photos with conflicting labels and the largest egg boxes. Agree on a written rule for what an egg box encloses, then retrain the baseline and the fixes.
- **Train on tiles from the full-size originals** with slice-aided fine-tuning (Akyon et al. 2022), which gives the model real extra detail.
- **Stronger evaluation:** second seeds, a TIDE breakdown of egg errors (Bolya et al. 2020), and photos from other regions, including South Africa, before any claim about field use.
- <span style="color:red">**A South African dataset.** Collect and label South African maize photos with AI-assisted labelling (the trained model proposes boxes, a person corrects them), working with partners such as ARC and Grain SA, then run the same audit, split and evaluation on them. A labelled South African test set comes first, so the Ghanaian model's domain shift can be measured.</span>

## Project journey

[`docs/journey.md`](docs/journey.md) gives the timeline from proposal to results, with the key decisions and why we made them. [`docs/proposal/`](docs/proposal/) has the original proposal. The related-work search is in [`docs/related-work.md`](docs/related-work.md).

<img src="docs/assets/kente-strip.svg" alt="" width="100%">

## Repository structure

```
README.md            this file
requirements.txt     Python dependencies
configs/             training configs: base.yaml plus one override file per run (R00–R04)
src/                 all code, run from the repo root as python -m src.<module>
  audit.py, audit_checks.py    data audit
  split.py                     grouped, stratified split -> splits/split_v1.csv
  fetch_images.py              download and resize images from the ndjson
  make_yolo_dataset.py         build the YOLO dataset folder from the split
  oversample.py                R02 repeat factor sampling
  undersample.py               R04 frass undersampling
  train.py                     training for R00–R04 (base config + one override)
  train_baseline.py            Neo's original baseline training script (YOLO26n/s/m)
  wandb_utils.py, backfill_wandb.py   Weights & Biases logging (key read from .env)
  evaluate.py, compare.py      per-class metrics and run comparison tables
  make_egg_figures.py          figures of egg hits and misses
  sahi_eval.py                 plain vs sliced inference (SAHI)
  label_check/                 one-off scripts behind docs/label-check
notebooks/           Colab notebooks, in order
  01-data-audit.ipynb   data audit
  02-split.ipynb        split, images, YOLO dataset
  03-train.ipynb        train one run
  04-evaluate.ipynb     evaluate runs and build comparison tables
  05-sahi-eggs.ipynb    sliced inference on R00 (Colab T4)
splits/              split_v1.csv (used) and split_v1_dategroups.csv (sensitivity check)
results/             metrics, plots and comparison tables
  R00-base/ … R04-frassdown/   val and test metrics, confusion matrices, PR curves
  yolo26s/, yolo26m/           larger baselines (val)
  baseline_yolo26{n,s}_{val,test}.csv   Neo's first baseline evaluation
  comparison_{val,test}.{md,csv}
  rfs_table.txt, frassdown_table.txt   R02 and R04 dataset tables
  sahi/                        sliced-inference results
  label-check/                 egg and frass overlap table
docs/                notes behind the results
  journey.md                   timeline and key decisions
  proposal/                    original proposal and first README
  dataset-card.md              dataset card
  model-card.md                model card for R00
  responsible-innovation.md    stakeholders, risks, fairness, privacy, governance
  imbalance-runs.md            how the runs and the evaluation work (design note)
  baseline_yolo26n_results.md  baseline results and failure pictures
  larva_audit.md               why larva works although it is rare
  label-check/                 egg and frass label check (findings and figures)
  related-work.md              literature search on egg and frass detection
  neo-handoff.md               commands used to run R01–R04 on the GPU machine
  figures/                     sample images and plots used in the docs
report/              final capstone report
website/            plain-language project website (GitHub Pages)
.github/workflows/  pages.yml deploys website/ to GitHub Pages
```

## Setup and installation

Python 3.10 or later. A GPU is needed for training. We used Colab and a local GPU machine.

```bash
git clone https://github.com/NeoMokono/maize-trio-karaagro.git
cd maize-trio-karaagro
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install ultralytics==8.4.220                    # the version every run used
pip install sahi                                    # only for the SAHI check
```

Get the dataset export: download the ndjson of KaraAgro AI Maize from the [Ultralytics platform](https://platform.ultralytics.com/ultralytics/datasets/kara-agro-ai-maize) and save it as `data/kara-agro-ai-maize.ndjson`. `data/` is gitignored, because the ndjson holds signed image URLs. The YOLO26n starting weights go in `data/weights/yolo26n.pt`.

## How to reproduce

Run every command from the repo root. The notebooks in `notebooks/` run the same steps on Colab.

<span style="color:red">**Running order and seeds.** Run the notebooks in number order (01 audit, 02 split, 03 train, 04 evaluate, 05 SAHI), or the steps below in order. Every random step uses seed 42: the split (`src/split.py`), R02 stochastic rounding (`src/oversample.py`), R04 image removal (`src/undersample.py`), training (`seed: 42`, `deterministic: true` in `configs/base.yaml`) and the bootstrap intervals (`src/evaluate.py`). GPU training is not bit-for-bit repeatable even with these settings, so expect small differences.</span>

**1. Split** (already in the repo; rerun only to check):

```bash
python -m src.split --ndjson data/kara-agro-ai-maize.ndjson --out splits/split_v1.csv
```

**2. Images and YOLO dataset** (images are resized to a 1280 px long side):

```bash
python -m src.fetch_images --ndjson data/kara-agro-ai-maize.ndjson --out <images folder> --split-csv splits/split_v1.csv
python -m src.make_yolo_dataset --split-csv splits/split_v1.csv --images <images folder> \
    --ndjson data/kara-agro-ai-maize.ndjson --out data/yolo
python -m src.oversample  --src data/yolo --out data/yolo_rfs --t 0.3     # R02 only
python -m src.undersample --src data/yolo --out data/yolo_frassdown      # R04 only
```

On Windows, add `--copy` to the last two commands (they use symlinks by default).

**3. Train** (one run per command; check the merged settings first with `--dry-run`):

```bash
python -m src.train configs/R00-base.yaml      --data data/yolo/dataset.yaml            --project runs/imbalance
python -m src.train configs/R01-mixup.yaml     --data data/yolo/dataset.yaml            --project runs/imbalance
python -m src.train configs/R02-rfs.yaml       --data data/yolo_rfs/dataset.yaml        --project runs/imbalance
python -m src.train configs/R03-clspw.yaml     --data data/yolo/dataset.yaml            --project runs/imbalance
python -m src.train configs/R04-frassdown.yaml --data data/yolo_frassdown/dataset.yaml  --project runs/imbalance
```

Our R00 is Neo's existing `baseline_yolo26n` run (`src/train_baseline.py`), and `configs/base.yaml` copies its settings. Each run took about 3.5 hours on one GPU.

**4. Evaluate** (always on the plain `data/yolo/dataset.yaml`, also for R02 and R04):

```bash
python -m src.evaluate --run R01-mixup --weights runs/imbalance/R01-mixup/weights/best.pt \
    --data data/yolo/dataset.yaml --split val --out results/R01-mixup
python -m src.compare --results results --split val
```

Repeat for each run. Then run the same commands once with `--split test`.

**5. Sliced inference (optional, Colab GPU):**

```bash
python src/sahi_eval.py --weights <R00 best.pt> --data data/yolo/dataset.yaml --split val \
    --out results_sahi --slices 640 512 --overlap 0.2 --conf 0.01
```

Model weights and training run folders are not in the repo. They are on the team's shared Drive (`baseline` folder). Training can optionally log to Weights & Biases: put `WANDB_API_KEY` in a `.env` file in the repo root (gitignored).

## Project website

A plain-language, interactive version of this project for non-specialist readers is published at **[neomokono.github.io/maize-trio-karaagro](https://neomokono.github.io/maize-trio-karaagro/)**. It covers the problem, the four fixes in simple terms, the results, the egg and frass label puzzle (with a quiz), future work, sample photos with their labels, and a glossary.

The site lives in [`website/`](website/). It is a single static page with no build step: open `website/index.html` in a browser to preview it. The workflow in [`.github/workflows/pages.yml`](.github/workflows/pages.yml) deploys it to GitHub Pages on every push to `dev` or `main` that changes `website/`. The design uses the colours of Ghana's flag and kente cloth, with simplified Adinkra symbols.

<img src="docs/assets/kente-strip.svg" alt="" width="100%">

## Team

- **Hawa Ibrahim**
- **Neo Mokono**
- **Dr Olaperi Okuboyejo** (supervisor)

AIMS AI Research Foundations capstone, December 2026.

## Sources for the impact framing

<span style="color:red">Read on 6 December 2026. Please check each one before submission.</span>

- <span style="color:red">[S1] South African Government (Department of Agriculture, Forestry and Fisheries). *Agriculture, Forestry and Fisheries on Spodoptera frugiperda status*, 11 May 2017. Confirmed in South Africa on 3 February 2017; detections in eight of nine provinces. https://www.gov.za/speeches/spodoptera-frugiperda-11-may-2017-0000</span>
- <span style="color:red">[S2] IPPC. *First detection of Fall Army Worm (Spodoptera frugiperda)*, pest report ZAF-33/1, South Africa, 10 February 2017. Identified from larvae collected in Limpopo. https://www.ippc.int/en/countries/south-africa/pestreports/2017/02/first-detection-of-fall-army-worm-spodoptera-frugiperda/</span>
- <span style="color:red">[S3] Goergen, G., Kumar, P.L., Sankung, S.B., Togola, A. and Tamò, M. (2016). First report of outbreaks of the fall armyworm *Spodoptera frugiperda* (J E Smith), a new alien invasive pest in West and Central Africa. *PLoS ONE* 11(10): e0165632. https://doi.org/10.1371/journal.pone.0165632</span>
- <span style="color:red">[S4] CABI (2017). *Fall Armyworm: Impacts and Implications for Africa*. Evidence note, September 2017 (Day, R. et al.). 12 countries, 8.3 to 20.6 million tonnes a year, US$2,481 to 6,187 million, without control. https://www.gov.uk/dfid-research-outputs/fall-armyworm-impacts-and-implications-for-africa</span>
- <span style="color:red">[S5] USDA Foreign Agricultural Service. *World Agricultural Production*, November 2026 (WAP 11-26), corn production table: South Africa 15.0, Nigeria 11.5, Ethiopia 10.5 million tonnes (2026/27 projections). https://apps.fas.usda.gov/psdonline/circulars/production.pdf</span>
- <span style="color:red">[S6] FAO GIEWS. *Country brief: South Africa*, 22 April 2026. 2026 maize output forecast at 17.1 million tonnes. https://www.fao.org/giews/countrybrief/country.jsp?code=ZAF</span>
- <span style="color:red">[S7] Makgoba, M.C., Tshikhudo, P.P., Nnzeru, L.R. and Makhado, R.A. (2021). Impact of fall armyworm (*Spodoptera frugiperda*) (J.E. Smith) on small-scale maize farmers and its control strategies in the Limpopo province, South Africa. *Jàmbá: Journal of Disaster Risk Studies* 13(1), a1016. https://doi.org/10.4102/jamba.v13i1.1016 (63 farmers, two villages; small, non-random sample.)</span>
- <span style="color:red">[S8] Grain SA. *Fall armyworm update* (2017 posts: 24 February 2017 research meeting with DAFF, SANSOR, ARC-GCI and North-West University; permanent FAW steering committee; note on misidentification). https://grainsa.co.za/pages/grain-research/fall-armyworm-update</span>
- <span style="color:red">[S9] AIMS. *KaraAgro AI Maize* capstone dataset page (notes on agronomic oversight and camera artefact bias). https://capstone.aims.ac.za/datasets/karaagro-maize/</span>
- <span style="color:red">[S10] Ultralytics. *YOLO26* documentation, performance table (YOLO26n: 2.4 million parameters, 5.5 GFLOPs at 640 px). https://docs.ultralytics.com/models/yolo26/</span>

## License and citation

**Dataset.** The KaraAgro AI Maize Dataset, CC0 1.0, Harvard Dataverse (original source; we downloaded it from the Ultralytics platform), [doi:10.7910/DVN/CXUMDS](https://doi.org/10.7910/DVN/CXUMDS). Viewer and class statistics: [Dataset Ninja](https://datasetninja.com/kara-agro-ai-maize). Please cite it as:

```bibtex
@misc{karaagro_maize_2022,
  author    = {Akogo, Darlington and Samori, Issah and Acquaye, Christabel and Addo, Michael and Amoako, Emmanuel and Ezroa-Cudjoe, Frank and Buaba, Jerry and Seloame, Tatu Nyaku and Mavis, Agyeiwaa and Bright, Hodasi and Kezia, Gyasi-Darko and Ababio, Yao Owusu and Clinton, Darkwa Asare},
  title     = {The {KaraAgro AI} Maize Dataset},
  publisher = {Harvard Dataverse},
  year      = {2022},
  version   = {V4},
  doi       = {10.7910/DVN/CXUMDS}
}
```

**Code.** License to be confirmed by the team (MIT proposed).

**Key references.** Akyon et al. 2022 (SAHI); Crasto 2024 (class imbalance in YOLO, arXiv:2403.07113); Cui et al. 2019 (class-balanced loss); Gupta et al. 2019 (LVIS, repeat factor sampling); Lin et al. 2017 (focal loss); Oksuz et al. 2021 (imbalance problems in object detection). The full list is in the report.
