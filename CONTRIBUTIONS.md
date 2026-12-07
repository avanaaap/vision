# CS117 team contributions

This file describes the files our team added to its fork of `pytorch/vision`. The original torchvision library and pretrained DenseNet-121 weights are from the upstream project, not our work.

| File added                                   | Why it was added                                                                                                                                           |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cs117_cross_hospital/dataset_loader.py`     | Loads the team's CheXpert and NIH splits, returning images, three labels, and masks for missing or uncertain labels. Adapted from David Ciobanu's handoff. |
| `cs117_cross_hospital/prepare_data.py`       | Extracts the prepared split CSVs and, when requested, NIH images from the Drive export ZIPs into a local, ignored data directory.                          |
| `cs117_cross_hospital/train.py`              | Trains the CheXpert-only DenseNet-121 baseline and chooses a checkpoint using internal validation data.                                                    |
| `cs117_cross_hospital/evaluate.py`           | Computes per-label and macro-AUROC on held-out CheXpert and NIH splits without fitting the model.                                                          |
| `cs117_cross_hospital/requirements.txt`      | Lists the Python packages needed to run the baseline.                                                                                                      |
| `cs117_cross_hospital/README.md`             | Documents data placement, exact commands, evaluation boundaries, and current project scope.                                                                |
| `cs117_cross_hospital/.gitignore`            | Prevents local images, split copies, checkpoints, logs, and virtual environments from being committed.                                                     |
| `cs117_cross_hospital/results/baseline.json` | Records the measured CheXpert and NIH baseline AUROCs and the source-to-target drop.                                                                       |
| `CONTRIBUTION.md`                            | Separates team-written files from upstream torchvision code, as the course requires.                                                                       |

## Noah Takashima

- Implemented the augmentation-strength comparison and AdaBN test-time adaptation in `cs117_cross_hospital/augmentations.py` (`baseline`, `mild`, `strong` with grayscale-preserving noise), `cs117_cross_hospital/adabn.py` (recomputing BatchNorm running statistics on 1,000 unlabeled NIH images with frozen weights), `cs117_cross_hospital/audit_augmentations.py`, and `cs117_cross_hospital/run_experiments.py`
- Extended `cs117_cross_hospital/train.py` (`--aug-level`, `--device`, `--no-pretrained`) and `cs117_cross_hospital/evaluate.py` (`--adabn off/on/both`), and added 56 automated tests in `cs117_cross_hospital/tests/` and `cs117_cross_hospital/pytest.ini`
- Audited augmentation intensity saturation on 200 real CheXpert images (tuning `strong` to brightness/contrast $\pm 0.20$, blur kernel $5$, noise $\sigma = 0.03$)
- Wrote `README.md` Sections 4.1–4.3: 4.1 fresh-clone setup and data preparation, 4.2 trained checkpoint downloads, and 4.3 quick-run mode (synthetic-data tests, scoring one checkpoint with AdaBN OFF/ON, and a dry run that prints the experiment commands)
- Presentation: Slide 3 (implementation pipeline, augmentation strengths, and AdaBN workflow)

## Connie Yang

- Aggregated multi-seed macro-AUROC (`mean ± std`) and patient-level bootstrap 95% confidence intervals across all 18 evaluation conditions (`baseline`, `mild`, `strong` $\times$ seeds `42, 43, 44` $\times$ `AdaBN OFF/ON`) via `create_augmentation_summary_table.py`, confirming strong augmentation improved NIH macro-AUROC to `0.764 ± 0.001` while AdaBN changed scores by less than `0.005`
- Conducted qualitative error and calibration analysis on NIH test predictions via `analyze_results.py`, identifying high-confidence portable AP false positives (pleural effusion `0.99 -> 1.00`) and false negatives caused by `224×224` downsampling blurring thin pneumothorax pleural lines (`0.02 -> 0.05`)
- Committed final summary metrics and failure-case visualizations (`results/runs/figs/table1.md`, `results/runs/figs/errors.png`, `data/sample/`) and authored `README.md` Section 5 (Results traceability table linking every slide figure and table to its exact command and saved output)
- Presentation & Video: Slides 5–6 (multi-seed quantitative comparison, qualitative error analysis, and clinical next steps) and final teaser video outcome segment

## David Ciobanu

- Collected and prepared the CheXpert and NIH ChestX-ray14 datasets, focusing on cardiomegaly, pleural effusion, and pneumothorax.
- Prepared patient-disjoint training, validation, adaptation, and test splits and standardized labels across both datasets, including handling uncertain and missing CheXpert labels.
- Developed the original dataset loader and provided the data handoff used to adapt `cs117_cross_hospital/dataset_loader.py`.
- Organized the datasets and prepared split CSV files in the shared Google Drive folder for team access.
- Wrote `README.md` Section 1 (project summary), contributed to Section 2 (code map), and documented the datasets, splits, download links, and file sizes in Section 3.
- Created the implementation pipeline diagram for the project presentation.
- Presentation & Video: Presented the project motivation, problem statement, datasets, baseline performance, and proposed methods.

## Pavana Upadhyaya

- Forked `pytorch/vision` and organized the initial `cs117_cross_hospital/` project files, including the baseline scripts, dependency list, README, and Git ignore rules.
- Integrated an adapted version of David’s data loader into the fork and added `prepare_data.py` to set up the local split CSVs and NIH images.
- Set up and ran the ImageNet-pretrained DenseNet-121 baseline. Trained on 20,000 CheXpert images, selected a checkpoint using the 2,000-image validation split, and evaluated it on the 3,000-image CheXpert internal test and 5,000-image NIH test splits.
- Saved the initial measured baseline in `results/baseline.json` and documented the commands and data setup needed to reproduce it. This was a single-seed run; the final three-seed averages were compiled separately.
- Created and presented the data and baseline slides for the project presentation. Created the corresponding slide and speaking script for the project video.
