# Responsible innovation and governance

This plan covers stakeholders, risks and harms, fairness, privacy, governance and sustainability. Facts from outside sources are numbered [S1] to [S8] and listed in the root README under "Sources for the impact framing".

## Context

This is a research study, not a deployed product. It trained a fall armyworm (FAW) detector on Ghanaian photos and found that class-imbalance fixes did not help eggs, and that inconsistent egg and frass labels are the likely limit. Our team is in the AIMS South African cohort, so we ask what it would take to use this work responsibly in South Africa, where FAW was confirmed in February 2017 and spread to eight of the nine provinces within months [S1, S2].

## Stakeholders

| Who | What they need | What they fear |
|---|---|---|
| Smallholder maize farmers (for example in Limpopo, where few farmers scout [S7]) | Early warning that is cheap, works offline and is in their language | Being told a field is clean when it is not; paying for pesticide they did not need; tools that ignore what they already know |
| Commercial maize producers and their scouts | Faster, more consistent scouting across large areas | Missed outbreaks; tools that add work without saving time |
| Extension officers (provincial departments of agriculture) | Support in confirming a pest, and evidence for advice | Being blamed for a wrong automated call; extra reporting burden |
| Researchers and pest bodies (ARC, universities, Grain SA, national Department of Agriculture) | Good labelled data and honest results; Grain SA has noted that FAW is often misidentified for lack of good visual reference material [S8] | Results that do not hold up; data used without credit |
| Dataset creators (KaraAgro AI Foundation, University of Ghana partners) | Credit and correct use of their CC0 data | Their data being blamed for, or misused in, a tool they did not build |
| Our team and AIMS | A reproducible, honest study | Over-claiming impact |

## Risks and harms, and what we did about them

These shaped real choices in the study, not only this document.

1. **A good average hiding a failed rare class.** A model with mAP50 52.7 still misses most eggs. *Design choice:* we report every class separately, add recall at precision 0.5 and bootstrap intervals for egg and larva, and set a success rule that needs an egg gain without hurting other classes.
2. **False reassurance or false alarms in the field.** *Design choice:* the model is called a research prototype everywhere (README, website, model card), with an explicit out-of-scope list; any future tool would show confidence and ask a person to confirm.
3. **Results inflated by leakage.** 44% of images are Roboflow copies. *Design choice:* we built our own split grouped by filename stem, so copies never cross splits, and used test once per run after choosing on validation.
4. **Blaming imbalance for a label problem.** *Design choice:* we added a diagnostic run (R04), a sliced-inference test and a label check before drawing conclusions, and we report the negative result.
5. **More pesticide use.** If a tool raised false alarms, farmers could spray more. Any pilot should track spray decisions against confirmed infestations.

## Fairness

- **Groups left out.** All photos are from Ghana. South African farmers, and farmers in other agro-ecological zones, are not represented. The model must not be assumed to work for them until tested on their photos.
- **Classes left behind.** Eggs, the stage that gives the most time to act, are the class the model serves worst. We report this openly rather than average it away.
- **Access.** A tool that needs a new phone, mobile data or English would leave out many smallholders. YOLO26n is small (about 2.4 million parameters [S10]), which makes offline use on a phone plausible, but we have not tested it.

## Privacy

- The dataset is CC0 and its metadata holds no names, locations or GPS fields. We did not check every image for people or for EXIF location data; that check is listed in the dataset card as needed.
- Our copy of the images is in a team Drive with access on request. Signed image URLs and API keys (`.env`) are gitignored.
- If South African farmers contribute photos in future, they should give informed consent, and farm locations should be stored at a coarse level only. This must follow the Protection of Personal Information Act (POPIA) when photos or metadata can identify a person or a farm owner.

## Governance blueprint

| Question | Answer for this study | Answer for a future pilot (proposal) |
|---|---|---|
| Who is responsible? | Hawa Ibrahim and Neo Mokono, supervised by Dr Olaperi Okuboyejo | A named research partner (for example an ARC or university team) owns the model; extension services own field advice |
| How do humans stay in control? | No automated decisions; results are read by people | The tool only suggests; an extension officer or trained scout confirms every egg or larva call before advice is given |
| How are risks monitored? | Per-class metrics, intervals, success rule, label check | Monthly check of a sample of predictions against expert labels; track missed infestations and false alarms per region and season |
| What happens when something goes wrong? | Errors are reported in the README and report | Users report wrong calls in the app or to their extension officer; if recall for a class falls below an agreed level, the tool stops showing that class until it is retrained |
| Versioning | Fixed seeds, configs and Ultralytics version; weight hash recorded | Each released model gets a model card, a version number and a dated test report |

## Sustainability

- **Cost.** Data (CC0) and code are free. Training one run took about 3.5 hours on a single GPU. The main future cost is expert labelling time.
- **Ownership.** The code stays open in this repository. A South African version should be owned by a partner with a long-term mandate for pest work (for example ARC or a university), not by a student team.
- **Updates.** Plan: (1) relabel the KaraAgro eggs with expert review and AI-assisted flagging; (2) collect and label South African photos with partners such as ARC and Grain SA, which have worked on FAW together since 2017 [S8]; (3) retrain and test on a South African test set; (4) retrain each season as new photos arrive, publishing a new model card each time.
