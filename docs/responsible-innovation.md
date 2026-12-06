# Responsible innovation and governance

<span style="color:red">

> **Review note for the team.** This whole file is new (6 December 2026) and is shown in red so you can check it. It follows the judging checklist: stakeholders, risks and harms, fairness, privacy, governance and sustainability. Facts from outside sources are numbered [S1] to [S8] and listed in the root README under "Sources for the impact framing". Remove the red styling once reviewed.

</span>

<span style="color:red">

## Context

This is a research study, not a deployed product. It trained a fall armyworm (FAW) detector on Ghanaian photos and found that class-imbalance fixes did not help eggs, and that inconsistent egg and frass labels are the likely limit. Our team is in the AIMS South African cohort, so we ask what it would take to use this work responsibly in South Africa, where FAW was confirmed in February 2017 and spread to eight of the nine provinces within months [S1, S2].

</span>

## <span style="color:red">Stakeholders</span>

| <span style="color:red">Who</span> | <span style="color:red">What they need</span> | <span style="color:red">What they fear</span> |
|---|---|---|
| <span style="color:red">Smallholder maize farmers (for example in Limpopo, where few farmers scout [S7])</span> | <span style="color:red">Early warning that is cheap, works offline and is in their language</span> | <span style="color:red">Being told a field is clean when it is not; paying for pesticide they did not need; tools that ignore what they already know</span> |
| <span style="color:red">Commercial maize producers and their scouts</span> | <span style="color:red">Faster, more consistent scouting across large areas</span> | <span style="color:red">Missed outbreaks; tools that add work without saving time</span> |
| <span style="color:red">Extension officers (provincial departments of agriculture)</span> | <span style="color:red">Support in confirming a pest, and evidence for advice</span> | <span style="color:red">Being blamed for a wrong automated call; extra reporting burden</span> |
| <span style="color:red">Researchers and pest bodies (ARC, universities, Grain SA, national Department of Agriculture)</span> | <span style="color:red">Good labelled data and honest results; Grain SA has noted that FAW is often misidentified for lack of good visual reference material [S8]</span> | <span style="color:red">Results that do not hold up; data used without credit</span> |
| <span style="color:red">Dataset creators (KaraAgro AI Foundation, University of Ghana partners)</span> | <span style="color:red">Credit and correct use of their CC0 data</span> | <span style="color:red">Their data being blamed for, or misused in, a tool they did not build</span> |
| <span style="color:red">Our team and AIMS</span> | <span style="color:red">A reproducible, honest study</span> | <span style="color:red">Over-claiming impact</span> |

## <span style="color:red">Risks and harms, and what we did about them</span>

<span style="color:red">These shaped real choices in the study, not only this document.</span>

1. <span style="color:red">**A good average hiding a failed rare class.** A model with mAP50 52.7 still misses most eggs. *Design choice:* we report every class separately, add recall at precision 0.5 and bootstrap intervals for egg and larva, and set a success rule that needs an egg gain without hurting other classes.</span>
2. <span style="color:red">**False reassurance or false alarms in the field.** *Design choice:* the model is called a research prototype everywhere (README, website, model card), with an explicit out-of-scope list; any future tool would show confidence and ask a person to confirm.</span>
3. <span style="color:red">**Results inflated by leakage.** 44% of images are Roboflow copies. *Design choice:* we built our own split grouped by filename stem, so copies never cross splits, and used test once per run after choosing on validation.</span>
4. <span style="color:red">**Blaming imbalance for a label problem.** *Design choice:* we added a diagnostic run (R04), a sliced-inference test and a label check before drawing conclusions, and we report the negative result.</span>
5. <span style="color:red">**More pesticide use.** If a tool raised false alarms, farmers could spray more. Any pilot should track spray decisions against confirmed infestations.</span>

## <span style="color:red">Fairness</span>

- <span style="color:red">**Groups left out.** All photos are from Ghana. South African farmers, and farmers in other agro-ecological zones, are not represented. The model must not be assumed to work for them until tested on their photos.</span>
- <span style="color:red">**Classes left behind.** Eggs, the stage that gives the most time to act, are the class the model serves worst. We report this openly rather than average it away.</span>
- <span style="color:red">**Access.** A tool that needs a new phone, mobile data or English would leave out many smallholders. YOLO26n is small (about 2.4 million parameters [S10]), which makes offline use on a phone plausible, but we have not tested it.</span>

## <span style="color:red">Privacy</span>

- <span style="color:red">The dataset is CC0 and its metadata holds no names, locations or GPS fields. We did not check every image for people or for EXIF location data; that check is listed in the dataset card as needed.</span>
- <span style="color:red">Our copy of the images is in a team Drive with access on request. Signed image URLs and API keys (`.env`) are gitignored.</span>
- <span style="color:red">If South African farmers contribute photos in future, they should give informed consent, and farm locations should be stored at a coarse level only. This must follow the Protection of Personal Information Act (POPIA) when photos or metadata can identify a person or a farm owner (needs checking with the AIMS or partner ethics process).</span>

## <span style="color:red">Governance blueprint</span>

| <span style="color:red">Question</span> | <span style="color:red">Answer for this study</span> | <span style="color:red">Answer for a future pilot (proposal)</span> |
|---|---|---|
| <span style="color:red">Who is responsible?</span> | <span style="color:red">Hawa Ibrahim and Neo Mokono, supervised by Dr Olaperi Okuboyejo</span> | <span style="color:red">A named research partner (for example an ARC or university team) owns the model; extension services own field advice</span> |
| <span style="color:red">How do humans stay in control?</span> | <span style="color:red">No automated decisions; results are read by people</span> | <span style="color:red">The tool only suggests; an extension officer or trained scout confirms every egg or larva call before advice is given</span> |
| <span style="color:red">How are risks monitored?</span> | <span style="color:red">Per-class metrics, intervals, success rule, label check</span> | <span style="color:red">Monthly check of a sample of predictions against expert labels; track missed infestations and false alarms per region and season</span> |
| <span style="color:red">What happens when something goes wrong?</span> | <span style="color:red">Errors are reported in the README and report</span> | <span style="color:red">Users report wrong calls in the app or to their extension officer; if recall for a class falls below an agreed level, the tool stops showing that class until it is retrained</span> |
| <span style="color:red">Versioning</span> | <span style="color:red">Fixed seeds, configs and Ultralytics version; weight hash recorded</span> | <span style="color:red">Each released model gets a model card, a version number and a dated test report</span> |

## <span style="color:red">Sustainability</span>

- <span style="color:red">**Cost.** Data (CC0) and code are free. Training one run took about 3.5 hours on a single GPU. The main future cost is expert labelling time.</span>
- <span style="color:red">**Ownership.** The code stays open in this repository. A South African version should be owned by a partner with a long-term mandate for pest work (for example ARC or a university), not by a student team.</span>
- <span style="color:red">**Updates.** Plan: (1) relabel the KaraAgro eggs with expert review and AI-assisted flagging; (2) collect and label South African photos with partners such as ARC and Grain SA, which have worked on FAW together since 2017 [S8]; (3) retrain and test on a South African test set; (4) retrain each season as new photos arrive, publishing a new model card each time.</span>
