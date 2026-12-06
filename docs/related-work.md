# Related work: tiny, look-alike pest classes under imbalance
Searched 6 Dec 2026. Every source below was opened and read (abstract or full text), except where marked.

## 1. Prior work on KaraAgro / fall armyworm
| Source | What they did | Relevance to us |
|---|---|---|
| [KaraAgro AI Maize, Dataset Ninja](https://datasetninja.com/kara-agro-ai-maize) | Class stats: egg 1,026 boxes in 301 images vs larval damage 38,076, frass 15,218. No benchmark results listed. | Confirms egg is the rarest class (~1% of boxes). No published per-class baseline exists to compare with. |
| [AIMS capstone dataset page](https://capstone.aims.ac.za/datasets/karaagro-maize/) | Suggests "Disease Detector" and "Imbalance Study" tasks; warns about camera-quality artefacts. Cites no papers. | Our framing matches the suggested task. Camera artefacts are a stated risk worth one line in limitations. |
| [Phong et al. 2026, Springer LNEE (CSA 2025)](https://link.springer.com/chapter/10.1007/978-981-95-7896-2_23) | YOLOv11 + EfficientNetV2 on "a large public maize disease dataset", 93% detection accuracy. Cites KaraAgro but paywalled, so unclear if used; no per-class results. | Closest thing to a KaraAgro benchmark. Reports only an aggregate number, which hides rare classes like eggs. |
| [Oyege et al. 2024, ML with Applications](https://doaj.org/article/9fd95103a937476abe8968fe5ff0dc7f) | CNNs and YOLOv8 on FAW, African armyworm, stem borer; YOLOv8 98-100% precision/recall. | Shows FAW detection looks "solved" at the whole-insect level, unlike tiny eggs. |
| [Tchokogoué et al. 2025, Data in Brief](https://pmc.ncbi.nlm.nih.gov/articles/PMC11905841/) | Cameroon corn leaf pest dataset (FAW, blight, grasshopper). No egg class, no baselines. | Another African FAW dataset; eggs are not labelled at all. Suggests egg-level labels are rare. |
| [Sandhya et al. 2025, Frontiers in Agronomy](https://www.frontiersin.org/journals/agronomy/articles/10.3389/fagro.2025.1629681/pdf) | Thermal + RGB FAW vs healthy, simple CNN, ~99% accuracy. | Image-level only; no eggs/frass. |
| [Automated counting of S. frugiperda eggs, Machine Vision & Applications 2026](https://link.springer.com/article/10.1007/s00138-026-01882-1) | **Not opened (site error).** Title says egg counting in multilayer egg-mass images. | Only egg-specific FAW paper found. Worth opening yourself if you have access. |

## 2. Small / tiny object detection (eggs are tiny)
| Source | What they did | Relevance |
|---|---|---|
| [SAHI, Akyon et al. 2022 (ICIP)](https://arxiv.org/abs/2202.06934) | Slice images for inference and fine-tuning; +6.8% AP inference-only, up to +14.5% with sliced fine-tuning (VisDrone, xView). | Already in project files. Most direct fix for eggs; works on top of YOLO. |
| [Aphid-YOLO, Zheng et al. 2025, IEEE Trans. AgriFood Electronics](https://eprints.whiterose.ac.uk/id/eprint/230321/1/Trans_Agrifood_Aphid_YOLO%20%2822%29.pdf) | Tiny aphids (100-400 px area) in field images. Added P2 head, NWD loss, Mosaic9. mAP50 0.719 to 0.834; recall 0.665 to 0.789. | Closest analogue to our eggs: tiny insects on leaves in the field. Gains came from architecture/scale, not rebalancing. |
| [Forestpest-YOLO, Li et al. 2025, arXiv](https://arxiv.org/abs/2510.00547) | 70% of targets < 32x32 px. SPD-Conv + new neck + Varifocal loss; AP_small 0.112 to 0.131. Notes rocks/leaves that look like pests cause false positives. | Same "look-alike background" issue as egg vs frass; also notes lack of negative images. |
| [Yolo-pest, Scientific Reports 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12019348/) | YOLOv8x at 800 px, label smoothing for imbalance, high NMS IoU for dense insects. No ablation; inconsistent mAP. | Cite with care: weak evidence. |
| [Cheng et al., Small Object Detection survey (SODA), TPAMI 2023](https://arxiv.org/abs/2207.14096) | Survey + benchmarks; small objects have poor appearance and noisy features. | General citation for "small objects are intrinsically hard". |

## 3. Imbalance vs difficulty, errors and label noise
| Source | What they did | Relevance |
|---|---|---|
| [Oksuz et al., Imbalance Problems in Object Detection: A Review (TPAMI)](https://arxiv.org/abs/1909.00169) | Taxonomy of imbalance in detection (class, scale, spatial, objective). | Lets us say eggs suffer *scale* imbalance as well as *class* imbalance; resampling only addresses the latter. |
| [Information Density Imbalance in Visual Object Detection, Zhao et al., arXiv](https://arxiv.org/pdf/2609.02369) | On Pascal VOC, class instance count vs AP correlation is only -0.171; small total object area predicts low AP. | Strong support for our finding: frequency is not the main driver; tiny area is. |
| [Equalization Loss, Tan et al. CVPR 2020](https://arxiv.org/abs/2003.05176) | Rare classes get suppressed by other classes' positives; ignoring those gradients gives +4.1 AP on LVIS rare. | A loss-side remedy we did not try (our cls_pw is a cruder version). Future work. |
| [TIDE, Bolya et al. ECCV 2020](https://arxiv.org/abs/2008.08115) | Splits mAP loss into classification, localisation, background, missed, duplicate errors. | Tool to show egg errors are mostly missed/confused-with-frass rather than rare-class bias. |
| [Combating noisy labels in detection datasets (CLOD), Chachuła et al. arXiv 2022](https://arxiv.org/abs/2211.13993) | Confident-learning method flags missing/mislabelled boxes; cleaning raised mAP 16-46%. | Supports our egg-vs-frass label check; could quantify how much of the 38% confusion is annotation noise. |

## Keywords to search yourself
- "fall armyworm egg detection", "Spodoptera frugiperda egg mass" + "deep learning"
- "KaraAgro" + "YOLO"; "maize pest detection Africa dataset"
- "tiny object detection" / "small object detection" + "pest" or "insect"
- "SAHI" / "image tiling" / "sliced inference" + "agriculture"
- "P2 detection head" / "SPD-Conv" / "NWD loss" + "small insect"
- "fine-grained object detection" / "inter-class similarity" / "confusing classes"
- "long-tailed object detection" / "equalization loss" / "seesaw loss"
- "class imbalance vs object size detection" / "scale imbalance"
- "label noise object detection" / "annotation errors bounding boxes"
- "TIDE error analysis object detection"
Good places: Google Scholar, arXiv, Papers with Code, Frontiers in Plant Science, Computers and Electronics in Agriculture, MDPI Agronomy/Insects.

## Takeaways for the discussion
1. **No one has published per-class KaraAgro results.** The only papers using similar data report one aggregate number, so our per-class egg analysis is a genuine contribution, not a re-run.
2. **Eggs fail because they are tiny and look like frass, not because they are rare.** The information-density paper shows class count barely predicts AP; tiny-pest papers (Aphid-YOLO, Forestpest-YOLO) got their gains from scale fixes (P2 head, SPD-Conv, NWD loss, tiling), not resampling. This matches our R01-R04 null result.
3. **Next steps that the literature backs:** SAHI tiling or a P2 head for scale, TIDE to separate "missed" from "confused with frass", and a label-noise check (CLOD-style) on egg/frass boxes.
