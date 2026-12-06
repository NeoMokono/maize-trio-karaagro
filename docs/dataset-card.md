# Dataset card: KaraAgro AI Maize, as used in this study (`split_v1`)

> **Review note for the team.** Text in <span style="color:red">red</span> is new framing or a fact taken from an outside source in December 2026. Check it against the source listed, then remove the red styling. GitHub does not show inline colours, so review this file in a Markdown preview that does (for example VS Code) or in the raw file. All other facts come from this repository (`notebooks/01-data-audit.ipynb`, `src/split.py`, `results/`).

## Summary

| Item | Value |
|---|---|
| Name | The KaraAgro AI Maize Dataset (Akogo et al. 2022), version 4 |
| Original source | Harvard Dataverse, [doi:10.7910/DVN/CXUMDS](https://doi.org/10.7910/DVN/CXUMDS) |
| Where we downloaded it | [Ultralytics platform](https://platform.ultralytics.com/ultralytics/datasets/kara-agro-ai-maize), ndjson export (labels plus signed image URLs) |
| Licence | CC0 1.0 (public domain), checked on the Dataverse record |
| Task | Object detection (bounding boxes) |
| Country | Ghana |
| Size of the export | 16,543 images, 92,932 boxes, 8 original classes |
| Size used here | 16,444 images in `split_v1` (train 11,500 / val 2,477 / test 2,467), 6 classes |
| Image format | JPEG, originals up to 3072 × 4096 px; we resized to a 1280 px long side |
| Label format | YOLO txt (class, x-centre, y-centre, width, height, normalised), built by `src/make_yolo_dataset.py` |
| Language | Class names and metadata in English; the images contain no text to read |

## Where the data comes from

The dataset was created by the KaraAgro AI Foundation with University of Ghana partners and released in 2022 as field photographs of healthy and pest- or disease-affected maize in Ghana (description in the Ultralytics export; release details on [Dataset Ninja](https://datasetninja.com/kara-agro-ai-maize)). <span style="color:red">Neither the Dataverse summary we read, the Ultralytics export, Dataset Ninja nor the [AIMS capstone dataset page](https://capstone.aims.ac.za/datasets/karaagro-maize/) states the cameras or phones used, the regions of Ghana, the collection dates or who drew the boxes. Needs checking: if the Dataverse record or a KaraAgro paper gives these, add them here.</span>

What we can see in the data ourselves: most originals are 3072 × 4096 px phone-style photos, and the file names carry Roboflow export suffixes (`.rf.`), which shows the labels passed through Roboflow at some point.

## Intended use

- **In this study:** training and evaluating a research detector for four fall armyworm (FAW) stages and two other maize conditions, and measuring how class imbalance affects it.
- <span style="color:red">**More widely:** a starting point and benchmark for teams in other African countries, including South Africa, that want to build FAW detectors but do not yet have local labelled photos. It is not a substitute for local data: see Limitations.</span>
- **Not intended for:** making spraying or other farm decisions without agronomic oversight, or claiming that a model trained on it works outside the conditions it covers.

## What it contains

Six classes after our class decision (agreed by the team, 2026): FAW egg, FAW larva, FAW frass, FAW larval damage, healthy maize and maize streak disease. The original class "healthy images" was merged into healthy maize. The 187 "none healthy" images were kept as background images with their boxes dropped.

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

## Coverage and diversity

- **Rare and common cases.** Within the FAW classes, boxes range from 38,076 (larval damage) to 1,026 (egg), a ratio of about 37 to 1. Eggs and larvae are the rare cases and the ones that matter most for early warning.
- **Rare is not small.** Egg boxes have the largest median size of the FAW classes (2.9% of the image), while frass and damage boxes are the smallest.
- **Who and where is represented.** All photos are from Ghana. <span style="color:red">Farms in other countries, including South Africa, are not represented. South African maize farms may differ from these fields in farm scale, maize varieties, planting dates, light and soil, and the data cannot show how much. We did not find an open, labelled FAW image dataset from South Africa (needs checking before submission).</span>
- **Capture dates.** 90 of 95 capture dates appear in both the shipped train and validation sets, so photos from the same day and field are spread across splits in the shipped version.

## Quality checks

We ran these checks ourselves (`notebooks/01-data-audit.ipynb`, `src/audit_checks.py`, `docs/label-check/`):

1. **Missing labels.** The shipped test split (99 images) has no labels, so we did not use it.
2. **Duplicates and leakage.** 44% of image names contain `.rf.` (Roboflow copies), and 13% of images sit in copy groups that span the shipped splits. Our split groups copies together (below).
3. **Class counts and box sizes** per class and per split (table above).
4. **Label consistency (egg and frass).** Eight photos appear twice with different annotation versions: one labels the cream particles as frass and has no egg boxes, the other labels the same particles as egg (44 of 715 train egg boxes). In a sample of 48 validation egg boxes, about half contained material that looked like frass and about a quarter showed nothing clearly visible. These judgements were made by the authors, not by an entomologist. Details: `docs/label-check/findings.md`.
5. **No image-size shortcut.** A small tree model given only image size gained 1.7 points, so image size does not give the classes away.

**Synthetic data.** The dataset has no synthetic images. Our only generated data are the training-time augmentations (mosaic, flips, colour jitter, and mixup in R01) and the repeated images in R02; these never enter validation or test.

## Personal and sensitive data

The photos show maize plants and leaves. The metadata in the export holds only file names, image sizes, split names and boxes; it has no names, locations or GPS fields. <span style="color:red">We did not inspect all 16,444 images for people, faces or hands, or for EXIF location data in the original files. Needs checking: a sample check before release. If any image shows an identifiable person, it should be removed from any copy we share.</span> Our copy of the images is in a team Drive folder with access on request; the signed image URLs in the ndjson are kept out of the repository (`data/` is gitignored).

## Licence

CC0 1.0 (public domain dedication), as stated on the Harvard Dataverse record (version 4) and on Dataset Ninja. Cite it as Akogo et al. 2022, doi:10.7910/DVN/CXUMDS (BibTeX in the root README).

## Limitations and known biases

- **Label inconsistency** between egg, frass and damage (quality check 4). This limits what any model can learn about eggs and makes egg AP a measure of agreement with these labels.
- **Loose boxes.** Lowering the box-matching threshold from IoU 0.5 to 0.3 nearly doubled frass AP and raised damage AP by 20 points, which points to loosely drawn boxes.
- **One country.** <span style="color:red">Ghana only, so a model trained on it may learn Ghanaian field conditions, maize varieties and camera habits along with the pest. The AIMS dataset page warns that camera differences "can teach artefact bias rather than biology". Any use in South Africa needs a South African test set first.</span>
- **Camera watermarks** appear on some images; we did not measure whether the model uses them.
- **Unknown collection protocol** (devices, regions, dates, annotators), so we cannot check sampling bias.

## How the data was split

`split_v1` (`src/split.py`, `splits/split_v1.csv`): 70/15/15, seed 42, **grouped by filename stem** so an original photo and all its Roboflow copies land in the same split (16,444 images in 12,578 groups, no group in two splits). It is stratified on the presence of each class, with rarest classes placed first, and balanced on image size. A second split grouped by capture date (`splits/split_v1_dategroups.csv`) was kept for a sensitivity check that we did not run. Validation was used to pick the best run; test was scored once per run after that choice.

<span style="color:red">

## Sources for the red text

- AIMS. KaraAgro AI Maize, capstone dataset page. https://capstone.aims.ac.za/datasets/karaagro-maize/ (read 6 December 2026).
- Dataset Ninja. KaraAgro AI Maize. https://datasetninja.com/kara-agro-ai-maize (read 6 December 2026).

</span>
