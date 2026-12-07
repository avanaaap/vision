# Cross-Hospital Chest X-Ray Generalization with Augmentation + AdaBN

## 1. Summary

Our project investigates how well a DenseNet-121 model trained on CheXpert generalizes to NIH ChestX-ray14 and whether image augmentation and Adaptive Batch Normalization (AdaBN) can reduce the performance drop. Averaged across three seeds, our baseline without AdaBN achieved a macro-AUROC of 0.894 on the CheXpert internal test set and 0.753 on the NIH test set, a decrease of 0.141. Strong augmentation combined with AdaBN achieved the highest mean NIH macro-AUROC of 0.764, showing a small improvement.

## 2. Code map

| Path                                                        | What it does                                                                                                                                                         |
| ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cs117_cross_hospital/dataset_loader.py`                    | Loads chest X-ray images, labels, and masks for uncertain or missing labels.                                                                                         |
| `cs117_cross_hospital/prepare_data.py`                      | Extracts prepared split CSVs and NIH images from the downloaded dataset ZIPs.                                                                                        |
| `cs117_cross_hospital/train.py`                             | Trains DenseNet-121 on CheXpert and keeps the best checkpoint by internal validation; `--aug-level` selects the augmentation strength. |
| `cs117_cross_hospital/evaluate.py`                          | Computes per-label and macro-AUROC on CheXpert and NIH; `--adabn off/on/both` also scores NIH after AdaBN. |
| `cs117_cross_hospital/augmentations.py`                     | Defines the `baseline`, `mild`, and `strong` training augmentations (brightness/contrast, blur, grayscale noise). |
| `cs117_cross_hospital/adabn.py`                             | AdaBN: recomputes BatchNorm statistics on 1,000 unlabeled NIH images, with all learned weights frozen. |
| `cs117_cross_hospital/audit_augmentations.py`               | Checks each augmentation strength on real CheXpert images (example grids and clipping statistics) before training. |
| `cs117_cross_hospital/run_experiments.py`                   | Runs the 3 strengths × 3 seeds training runs, evaluates each with AdaBN OFF and ON, and writes the mean ± std summary. |
| `cs117_cross_hospital/create_augmentation_summary_table.py` | Aggregates per-seed JSONs (`results/runs/*.json`) and `results/augmentation_summary.json` into the Table 1 multi-seed AUROC summary (`results/runs/figs/table1.md`). |
| `cs117_cross_hospital/analyze_results.py`                   | Computes patient-level bootstrap 95% CIs and renders the three-case qualitative error X-ray panel (`results/runs/figs/errors.png`).                                  |
| `cs117_cross_hospital/tests/`                               | Automated unit and end-to-end tests covering augmentations, AdaBN, and pipeline scripts.                                                                             |
| `data/sample/`                                              | Sample X-rays, including the three failure-case NIH radiographs, and split CSVs for local smoke testing.                                                             |
| `results/`                                                  | Saved per-seed evaluation JSONs (`runs/*.json`), `augmentation_summary.json`, `runs/figs/table1.md`, and `runs/figs/errors.png`.                                     |

## 3. Borrowed code, models, and data

### Datasets

- [CheXpert](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays): Used as our source dataset for model training, validation, and internal testing.
- [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC): Used as our target dataset for external testing and unlabeled AdaBN adaptation.

We selected three medical findings shared by both datasets: cardiomegaly, pleural effusion, and pneumothorax.

### Data preparation and splits

| Split                        | Images | Use                                        |
| ---------------------------- | -----: | ------------------------------------------ |
| CheXpert training            | 20,000 | Train model weights                        |
| CheXpert internal validation |  2,000 | Select the best checkpoint                 |
| CheXpert internal test       |  3,000 | Evaluate source performance                |
| CheXpert official validation |    202 | Additional source evaluation               |
| NIH adaptation               |  1,000 | Update BatchNorm statistics without labels |
| NIH test                     |  5,000 | Evaluate target performance                |

The CheXpert training, internal validation, and internal test splits were separated at the patient level to prevent data leakage. The internal test split was created from the original CheXpert training pool and is not the official CheXpert test set. The NIH adaptation and test splits are also patient-disjoint.

Uncertain (-1) and missing CheXpert labels are masked during training and evaluation. NIH labels are represented as 0 or 1. Differences in labeling methods between the two datasets are a limitation of our cross-dataset comparison.

### Prepared dataset files

The prepared dataset files are available in our [CS117 Project Google Drive folder](https://drive.google.com/drive/folders/1atPdeRmJQdg2HJ5TnYEfa0T8MrL2ZPQa).

| File                               |                 Size |
| ---------------------------------- | -------------------: |
| `CheXpert-v1.0-small.zip`          |             10.75 GB |
| `chexpert_train.csv`               |               1.3 MB |
| `chexpert_validation.csv`          |               136 KB |
| `chexpert_test.csv`                |               204 KB |
| `chexpert_official_validation.csv` |                15 KB |
| `nih_adaptation.csv`               |                28 KB |
| `nih_test.csv`                     |               140 KB |
| `nih_images/`                      | Approximately 2.4 GB |

The CheXpert images are loaded directly from the ZIP archive, so extraction is not required. The NIH image folder contains the 6,000 selected adaptation and test images.

### Borrowed code and pretrained models

We started from the official [PyTorch Vision repository](https://github.com/pytorch/vision) and [commit 4260301](https://github.com/avanaaap/vision/commit/4260301135e34180d865426765487113f84e7707). It provided the DenseNet-121 model and its ImageNet pretrained weights (`DenseNet121_Weights.IMAGENET1K_V1`). We changed the model's final layer to predict our three findings and added the code to prepare the data, train and evaluate the model, run the augmentation and AdaBN experiments, and analyze the results.

### AI assistance

We used AI tools (Claude/ChatGPT) to help draft and revise parts of the data preparation, loading, training, and evaluation code, as well as documentation. Our team prepared the datasets, ran the experiments, and checked the reported numbers against the saved results. The model architecture and pre-trained weights came from torchvision.

## 4. Setup and experiments

Run these commands from the fork's root after preparing the data with `cs117_cross_hospital/README.md`. Replace the ZIP path with the location of your local CheXpert ZIP.

```bash
python cs117_cross_hospital/train.py \
  --chexpert-zip /path/to/CheXpert-v1.0-small-001.zip \
  --epochs 5 --batch-size 16 --seed 42

python cs117_cross_hospital/evaluate.py \
  --chexpert-zip /path/to/CheXpert-v1.0-small-001.zip \
  --checkpoint cs117_cross_hospital/checkpoints/best.pt \
  --include-nih
```

The evaluation saves the single-seed result to `cs117_cross_hospital/results/baseline.json`. The 0.894 CheXpert and 0.753 NIH scores reported here are **averages over three seeds** from `results/augmentation_summary.json`.

### 4.1 Fresh-clone setup

```bash
git clone https://github.com/avanaaap/vision.git
cd vision
python3 -m venv cs117_cross_hospital/.venv
source cs117_cross_hospital/.venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r cs117_cross_hospital/requirements.txt pytest
```

Download the dataset ZIPs from the [CS117 Project Google Drive folder](https://drive.google.com/drive/folders/1atPdeRmJQdg2HJ5TnYEfa0T8MrL2ZPQa) (Section 3), then extract the split CSVs and NIH images. CheXpert stays zipped.

```bash
python cs117_cross_hospital/prepare_data.py --downloads ~/Downloads --nih-images
```

This writes `cs117_cross_hospital/data/` (split CSVs plus `nih_images/adaptation/` and `nih_images/test/`). The folder is ignored by Git.

### 4.2 Trained checkpoints

The nine trained models (3 augmentation strengths × seeds 42, 43, 44) are on Google Drive, so the results can be re-scored without retraining.

| Checkpoints                        | Link                                                                                                   |  Size |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------ | ----: |
| `baseline/seed_{42,43,44}/best.pt` | [Drive Link](https://drive.google.com/drive/folders/1KxoIlH5dPgWRBI3q2x6ImAsdEd_ZXJdy?usp=drive_link_) | 81 MB |
| `mild/seed_{42,43,44}/best.pt`     | [Drive Link](https://drive.google.com/drive/folders/15oMX6thMTpdh1N2X6rlfWYyixvdGmZ8X?usp=drive_link)  | 81 MB |
| `strong/seed_{42,43,44}/best.pt`   | [Drive Link](https://drive.google.com/drive/folders/1JtHTW4T9avYWExPgTetMhG9q-AfHZ5g4?usp=drive_link)  | 81 MB |

Place them under `cs117_cross_hospital/checkpoints/augmentation/<level>/seed_<seed>/best.pt`, which is where `run_experiments.py` looks for them.

### 4.3 Quick-run mode (no full training)

1. Run the automated tests. They use small synthetic images, so no dataset download is needed. The 41 unit tests take under a minute; drop `-m "not slow"` to also run end-to-end runs of every script (about 2 minutes).

```bash
cd cs117_cross_hospital && python -m pytest -m "not slow" && cd ..
```

2. Score one downloaded checkpoint on NIH with AdaBN OFF and ON (no training):

```bash
python cs117_cross_hospital/evaluate.py \
  --chexpert-zip /path/to/CheXpert-v1.0-small-001.zip \
  --checkpoint cs117_cross_hospital/checkpoints/augmentation/strong/seed_42/best.pt \
  --include-nih --adabn both \
  --output results/quick_strong_seed42.json
```

3. Print every command the full experiment would run, without running anything:

```bash
python cs117_cross_hospital/run_experiments.py \
  --chexpert-zip /path/to/CheXpert-v1.0-small-001.zip \
  --results-dir results/runs --dry-run
```

---

## 5. Results

Please note that the submitted slides do not have labeled figure / table numbers, so we have added those values [in these slides](https://docs.google.com/presentation/d/1zllSTaMUSUCGuuiVHETKQTDyvh4Y_mf4/edit?slide=id.p3#slide=id.p3). The content is the same as the submitted slides. The [video slides](https://docs.google.com/presentation/d/1zllSTaMUSUCGuuiVHETKQTDyvh4Y_mf4/edit?slide=id.p3#slide=id.p3) have the same but less figures compared to the [presentation slides](https://docs.google.com/presentation/d/1mVNrz1qjKRYCqcXBqeDDJ_F1TRptJKic/edit?slide=id.p1#slide=id.p1).

| Result                                                                                                                                                                                                                                                                                                                                           | Produced by                                                                                                                                 | Saved output / source                                                                                                                                                                                                                                                       |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Presentation Slide 2 Figure 1](https://docs.google.com/presentation/d/1mVNrz1qjKRYCqcXBqeDDJ_F1TRptJKic/edit?slide=id.p2#slide=id.p2) and [Presentation Slide 3 Figure 4](https://docs.google.com/presentation/d/1mVNrz1qjKRYCqcXBqeDDJ_F1TRptJKic/edit?slide=id.p3#slide=id.p3): three-seed baseline CheXpert and NIH macro-AUROC and the drop | `python cs117_cross_hospital/run_experiments.py` produced the per-seed evaluations and their summary; the values were placed in the slides. | `results/augmentation_summary.json`, entry `baseline/adabn_off` (CheXpert 0.894, NIH 0.753, drop 0.141); underlying per-seed files in `results/runs/`.                                                                                                                      |
| [Presentation Slide 3 Figures 2 and 3](https://docs.google.com/presentation/d/1mVNrz1qjKRYCqcXBqeDDJ_F1TRptJKic/edit?slide=id.p3#slide=id.p3): representative CheXpert and NIH X-rays                                                                                                                                                            | Copied unchanged from the team's dataset ZIPs; they are input examples, not model predictions.                                              | CheXpert: `train/patient14164/study1/view1_frontal.jpg` in `CheXpert-v1.0-small-001.zip` (training split). NIH: `nih_images/adaptation/00027231_000.png` in the Google Drive ZIP ending `-006.zip` (adaptation split). The source images are not stored in this repository. |
| [Presentation Slide 5 Table 1](https://docs.google.com/presentation/d/1mVNrz1qjKRYCqcXBqeDDJ_F1TRptJKic/edit?slide=id.p5#slide=id.p5): multi-seed AUROC across baseline, mild, and strong augmentation with AdaBN off/on                                                                                                                         | `python cs117_cross_hospital/run_experiments.py`, then `python cs117_cross_hospital/create_augmentation_summary_table.py`                   | `results/augmentation_summary.json`, `results/runs/*.json`, `results/runs/figs/table1.md`                                                                                                                                                                                   |
| [Presentation Slide 6 Figure 5](https://docs.google.com/presentation/d/1mVNrz1qjKRYCqcXBqeDDJ_F1TRptJKic/edit?slide=id.p6#slide=id.p6): error X-ray panel                                                                                                                                                                                        | `python cs117_cross_hospital/analyze_results.py`                                                                                            | `results/runs/figs/errors.png`                                                                                                                                                                                                                                              |
