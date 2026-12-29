# Lightweight Multi-Task Attention U-Net for Semantic Segmentation of Precipitates in Nickel-Based Superalloys

The proposed model combines a lightweight U-Net backbone, Attention Gates, and joint mask–edge learning for segmentation of γ′ precipitates in DZ411 nickel-based superalloy SEM images. The repository includes the proposed model, five baseline implementations, ablation studies, numerical results, cross-validation records, and trained checkpoints.

## Repository contents

| Directory                 | Contents                                                                                          |
| ------------------------- | ------------------------------------------------------------------------------------------------- |
| `Full Train/`             | Fixed train/validation/test experiment, logs, CSVs, and checkpoint                                |
| `5-CSV Train/`            | Proposed-model specimen-level five-fold cross-validation, per-fold results, and shared split plan |
| `Comparative Experiment/` | U-Net++, nnU-Net, DeepLabV3+, FCN-8s, and PSPNet training/evaluation scripts and CV results       |
| `Ablation Study/`         | Attention Gate and edge-module ablation scripts and results                                       |

Each experiment has its own **`second_train.py`** source file. The `*.csv` files provide fold-level, image-level, and/or specimen-level metrics, as indicated by their filenames. The shared specimen-level partition is recorded in `shared_specimen_5fold_split_plan.json`. 

## Installation

The reported experiments used **Windows 11, Python 3.8.20, PyTorch 2.4.1, and an NVIDIA RTX 4060 GPU**, with 400 × 400 input images.
Install a PyTorch build compatible with your GPU/CUDA environment if necessary.

## Running the code

The scripts expect an authorized input folder named **`train_sample/`** in the working directory, containing SEM images and matching Labelme polygon annotations named `<image>-lab.json`. The original dataset is not included.

Example: fixed-split experiment (run from the repository root):

```bash
cd "Full Train"
python second_train.py
```

For proposed-model five-fold CV:

```bash
cd "5-CSV Train"
python second_train.py
```

Before running five-fold CV, copy the archived `cv5_specimen_level/shared_specimen_5fold_split_plan.json` into `features_output/cv5_specimen_level/` under the experiment's working directory to reuse the published specimen assignments. Run each baseline or ablation script from its own experiment directory, with the required authorized input data and, for CV, the same shared split plan. 
**A fresh run may overwrite archived outputs; back them up first.**

## Trained model weights

Small checkpoints are included in their experiment directories. Large five-fold baseline checkpoints can be downloaded from **[GitHub Release V1.0](https://github.com/GuangqiX/Lightweight-Multi-Task-Attention-U-Net-for-Semantic-Segmentation/releases/tag/V1.0)**, including DeepLabV3+, FCN-8s, nnU-Net, and PSPNet. Release assets are named by model and fold. Download the appropriate checkpoint and place it at the path expected by the corresponding script; do not mix architectures or folds.

## Evaluation and reported results

The comparison uses **106 images from 39 independent specimens** and specimen-level five-fold cross-validation. The same CLAHE preprocessing, three-view test-time augmentation, **0.55 mask threshold**, and morphological mask post-processing are used for the compared models. The proposed model uses an additional **0.65 auxiliary edge threshold**. Edge Dice evaluates the proposed edge branch versus mask-derived edges for baselines; Boundary F1 evaluates final mask boundaries using a common two-pixel tolerance.
The reported FLOPs were computed with `fvcore` for **one** 1 × 3 × 400 × 400 network forward pass; preprocessing, TTA and post-processing are excluded. The model-comparison significance analysis uses paired specimen-level results (39 specimens), two-sided Wilcoxon signed-rank tests, and Holm correction across 25 comparisons. See the manuscript and the released CSVs for the full numerical results.

## Data and figure availability

**Original SEM images, annotations, and project-restricted image-based figures are not publicly available due to research-project confidentiality requirements.** The repository provides source code, available model checkpoints, numerical CSV results, and specimen-level partition records instead. Full independent training and image-based evaluation require access to the restricted dataset; the public files alone do not permit complete reproduction. Any data-access request is subject to project authorization and confidentiality restrictions.