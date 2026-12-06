# Cross-Hospital Chest X-Ray Generalization with Augmentation + AdaBN

## 1. Summary

Our project investigates how well a DenseNet-121 model trained on CheXpert generalizes to NIH ChestX-ray14 and whether image augmentation and Adaptive Batch Normalization (AdaBN) can reduce the performance drop. Averaged across three seeds, our baseline without AdaBN achieved a macro-AUROC of 0.894 on the CheXpert internal test set and 0.753 on the NIH test set, a decrease of 0.141. Strong augmentation combined with AdaBN achieved the highest mean NIH macro-AUROC of 0.764, showing a small improvement.

## 2. Code map

| Path | What it does |
| --- | --- |
| `cs117_cross_hospital/dataset_loader.py`                    | Loads chest X-ray images, labels, and masks for uncertain or missing labels. |
| `cs117_cross_hospital/prepare_data.py`                      | Extracts prepared split CSVs and NIH images from the downloaded dataset ZIPs. |
| `cs117_cross_hospital/create_augmentation_summary_table.py` | Aggregates per-seed JSONs (`results/runs/*.json`) and `results/augmentation_summary.json` into the Table 1 multi-seed AUROC summary (`results/runs/figs/table1.md`) |
| `cs117_cross_hospital/analyze_results.py`                   | Computes patient-level bootstrap 95% CIs and renders the 3-case qualitative error X-ray panel (`results/runs/figs/errors.png`)                                      |
| `cs117_cross_hospital/tests/`                               | Automated unit and end-to-end tests covering augmentations, AdaBN, and pipeline scripts                                                                             |
| `data/sample/`                                              | Sample X-rays (including the 3 failure-case NIH radiographs) and split CSVs for local smoke testing                                                                 |
| `results/`                                                  | Saved per-seed evaluation JSONs (`runs/*.json`), `augmentation_summary.json`, `runs/figs/table1.md`, and `runs/figs/errors.png`                                     |

## 3. Borrowed code, models, and data

### Datasets

- [CheXpert](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays): Used as our source dataset for model training, validation, and internal testing.
- [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC): Used as our target dataset for external testing and unlabeled AdaBN adaptation.

We selected three medical findings shared by both datasets: cardiomegaly, pleural effusion, and pneumothorax.

### Data preparation and splits

| Split | Images | Use |
| --- | ---: | --- |
| CheXpert training | 20,000 | Train model weights |
| CheXpert internal validation | 2,000 | Select the best checkpoint |
| CheXpert internal test | 3,000 | Evaluate source performance |
| CheXpert official validation | 202 | Additional source evaluation |
| NIH adaptation | 1,000 | Update BatchNorm statistics without labels |
| NIH test | 5,000 | Evaluate target performance |

The CheXpert training, internal validation, and internal test splits were separated at the patient level to prevent data leakage. The internal test split was created from the original CheXpert training pool and is not the official CheXpert test set. The NIH adaptation and test splits are also patient-disjoint.

Uncertain (-1) and missing CheXpert labels are masked during training and evaluation. NIH labels are represented as 0 or 1. Differences in labeling methods between the two datasets are a limitation of our cross-dataset comparison.

### Prepared dataset files

The prepared dataset files are available in our [CS117 Project Google Drive folder](https://drive.google.com/drive/folders/1atPdeRmJQdg2HJ5TnYEfa0T8MrL2ZPQa).

| File | Size |
| --- | ---: |
| `CheXpert-v1.0-small.zip` | 10.75 GB |
| `chexpert_train.csv` | 1.3 MB |
| `chexpert_validation.csv` | 136 KB |
| `chexpert_test.csv` | 204 KB |
| `chexpert_official_validation.csv` | 15 KB |
| `nih_adaptation.csv` | 28 KB |
| `nih_test.csv` | 140 KB |
| `nih_images/` | Approximately 2.4 GB |

The CheXpert images are loaded directly from the ZIP archive, so extraction is not required. The NIH image folder contains the 6,000 selected adaptation and test images.

### Borrowed code and pretrained models

_TODO — Pavana to add TorchVision/pretrained model attribution and AI tool usage._


### Borrowed code and pretrained models

_TODO — Pavana to add TorchVision/pretrained model attribution and AI tool usage._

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
