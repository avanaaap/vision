# Cross-Hospital Chest X-Ray Generalization with Augmentation + AdaBN

## 1. Summary

_(TODO — David to add 2–3 sentence project summary)_

---

## 2. Code map

| Path                                                        | What it does                                                                                                                                                        |
| :---------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
|                                                             |
| `cs117_cross_hospital/create_augmentation_summary_table.py` | Aggregates per-seed JSONs (`results/runs/*.json`) and `results/augmentation_summary.json` into the Table 1 multi-seed AUROC summary (`results/runs/figs/table1.md`) |
| `cs117_cross_hospital/analyze_results.py`                   | Computes patient-level bootstrap 95% CIs and renders the 3-case qualitative error X-ray panel (`results/runs/figs/errors.png`)                                      |
| `cs117_cross_hospital/tests/`                               | Automated unit and end-to-end tests covering augmentations, AdaBN, and pipeline scripts                                                                             |
| `data/sample/`                                              | Sample X-rays (including the 3 failure-case NIH radiographs) and split CSVs for local smoke testing                                                                 |
| `results/`                                                  | Saved per-seed evaluation JSONs (`runs/*.json`), `augmentation_summary.json`, `runs/figs/table1.md`, and `runs/figs/errors.png`                                     |

## 3. Borrowed code, models, and data

_(TODO — David to add dataset links/sizes and Pavana to add TorchVision/pretrained model attribution and AI tool usage)_

---

## 4. Setup and experiments

_(TODO — Pavana to add baseline demo command and Noah to add fresh-clone setup, checkpoint Drive links/sizes, quick-run mode, and full experiment commands)_

---

## 5. Results

Please note that the submitted slides do not have labeled figure / table numbers, so we have added those values [in these slides](https://docs.google.com/presentation/d/1zllSTaMUSUCGuuiVHETKQTDyvh4Y_mf4/edit?slide=id.p3#slide=id.p3). The content is the same as the submitted slides. The [video slides](https://docs.google.com/presentation/d/1zllSTaMUSUCGuuiVHETKQTDyvh4Y_mf4/edit?slide=id.p3#slide=id.p3) have the same but less figures compared to the [presentation slides](https://docs.google.com/presentation/d/1mVNrz1qjKRYCqcXBqeDDJ_F1TRptJKic/edit?slide=id.p1#slide=id.p1).

| Result                                                                                                                                                                                                                                                                          | Produced by                                                                                                               | Saved output                                                                              |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------ | :---------------------------------------------------------------------------------------- |
| [Presentation Slide 2 Figure 1](https://docs.google.com/presentation/d/1mVNrz1qjKRYCqcXBqeDDJ_F1TRptJKic/edit?slide=id.p2#slide=id.p2) + [Presentation Slide 3 Figure 4](https://docs.google.com/presentation/d/1mVNrz1qjKRYCqcXBqeDDJ_F1TRptJKic/edit?slide=id.p3#slide=id.p3) | TODO: Pavana                                                                                                              | TODO: Pavana                                                                              |
| [Presentation Slide 3 Figure 2 & 3](https://docs.google.com/presentation/d/1mVNrz1qjKRYCqcXBqeDDJ_F1TRptJKic/edit?slide=id.p3#slide=id.p3) — Representative CheXpert & NIH sample X-ray images                                                                                  | TODO: Pavana                                                                                                              | TODO: Pavana                                                                              |
| [Presentation Slide 5 Table 1](https://docs.google.com/presentation/d/1mVNrz1qjKRYCqcXBqeDDJ_F1TRptJKic/edit?slide=id.p5#slide=id.p5) (Multi-seed AUROC across Baseline, Mild, Strong × AdaBN OFF/ON)                                                                           | `python cs117_cross_hospital/run_experiments.py`, then `python cs117_cross_hospital/create_augmentation_summary_table.py` | `results/augmentation_summary.json`, `results/runs/*.json`, `results/runs/figs/table1.md` |
| [Presentation Slide 6 Figure 5](https://docs.google.com/presentation/d/1mVNrz1qjKRYCqcXBqeDDJ_F1TRptJKic/edit?slide=id.p6#slide=id.p6) — Error X-ray panel                                                                                                                      | `python cs117_cross_hospital/analyze_results.py`                                                                          | `results/runs/figs/errors.png`                                                            |
