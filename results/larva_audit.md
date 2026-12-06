# Why are larva scores so high?

Model: yolo26n baseline, `split_v1`, val set (231 larva boxes in 218 images, 143 egg boxes). Test gives the same picture (223 larva boxes, recall 0.83).

**Short answer:** the larva score looks real. Larva is easy because it is one large, distinct object per image, with clean labels. It is not a leak and not a size effect. The surprise is the README's assumption that larva is "rare *and tiny*": it is rare, but it is not small.

| Class | Val recall | Val AP50 | Boxes in dataset | Boxes per image | Median box (% of image area) |
|---|---|---|---|---|---|
| Larva | 0.86 | 0.86 | 1,511 | 1.04 | 2.1% |
| Egg | 0.19 | 0.20 | 1,026 | 3.4 | 2.9% |
| Frass | 0.22 | 0.22 | 15,217 | 4.5 | 1.3% |
| Larval damage | 0.31 | 0.32 | 38,076 | 7.4 | 1.0% |

## What I checked

1. **Box size.** A median larva box is about 14% of the image side, larger than frass or damage boxes. Detection hit rate by size (IoU ≥ 0.5, correct class): ≤0.5% of image area 67% (n=15), 0.5–1% 89%, 1–2% 86%, 2–4% 94%, 4–10% 91%, >10% 58% (n=24). Eggs stay at 0–27% in every size bin. Size does not explain the gap.
2. **Near-duplicate leak.** I hashed (perceptual hash, 256 bits) every larva image and compared val/test to the nearest train image. The median distance is 100 of 256 bits, and <1% are within 40 bits. No groups span splits. I found no leak, and the egg images look the same way (median 104).
3. **Camera or format shortcut.** Larva rate varies by image size (23% of 2448×3264 images have larva, 0% of 3024×4032), so camera is a mild signal. It is not a clean shortcut: no single format identifies larva.
4. **Context.** 82% of larva images also contain larval damage boxes. This is not enough to explain 0.79 precision on a class with 1 box per image.
5. **Looking at the images** (`results/larva_examples.png`). Larvae are a single brown caterpillar against green leaf, usually a close-up in the whorl. The boxes are tight and consistent. Egg boxes in the same sheet are large and loose, drawn over frass or damaged leaf patches, with no clearly visible egg mass inside. That is my impression from four images, not a measurement.

## Examples

`results/larva_examples.png`. Green box is the larva label, red is the egg label, white is other classes. Image names are in `data/yolo/images/val/`.

- **Larva, detected (row 1 and row 2 col 1):** `ds__1623273141726_jpg.rf.377903ab…`, `ds__1624202432244__3ff6914583`, `ds__1631345378032__5ca99b6175`, `ds__1636094857225__353d4a3017`, `ds__1624272863396__ea1f2b91b7`.
- **Larva, missed (row 2 cols 2–4):** `ds__1625908256537__ac24bd0dfc` (tiny, at a leaf junction), `ds__877083F4-…-22_54_56_jpeg.rf.3cb770eb…` (small, partly hidden), `ds__1636094352676__eda6f11379`.
- **Egg (row 3):** `ds__1622282301135_jpg.rf.f97942f2…` and `…rf.cd332976…` (the same photo, one flipped, both in val), `ds__1631344252727__0b2737c52d`, `ds__1628199750476__3c284f7250`.

## What this means for the study

- **Rarity versus size (problem 1 in the README).** Larva is the second-rarest class and the best detected, so rarity alone is not what hurts. Egg has a similar count and is the worst, so how clearly the label is defined and how it looks seems to matter more than the count. The frass-downsampling test is still the right way to separate the two, but "larva = rare and tiny" should be removed from the plan.
- **Larva numbers need a caveat.** With 231 val and 223 test boxes, the scores carry a few points of uncertainty. Report them with that.
- **Eggs may be a label problem, not only a data problem.** If egg boxes are loose and sit on damage, copy-paste and oversampling may not fix them. Someone with agronomy knowledge (Dr Okuboyejo?) should review about 30 egg images before we spend runs on fixes.
- **Not checked:** I did not measure label noise directly, and I only looked at one model (yolo26n).
