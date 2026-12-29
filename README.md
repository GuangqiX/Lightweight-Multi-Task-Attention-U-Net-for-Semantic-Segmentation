# Lightweight-Multi-Task-Attention-U-Net-for-Semantic-Segmentation
This repository documents a lightweight multi-task Attention U-Net for semantic segmentation and area-fraction estimation of γ′ precipitates in the directionally solidified nickel-based superalloy DZ411. It also contains the fixed-split experiments, specimen-level five-fold cross-validation, five comparison models, and component ablation studies reported in the manuscript.
**Data confidentiality:** Original SEM images, annotations, and image-based experimental figures are not publicly distributed because of project confidentiality restrictions. The numerical results, source code, split records, and available trained checkpoints are shared to the extent permitted. The restricted images and annotations are required for independent rerunning of training or inference.
1. Method overview
The proposed architecture uses:
A four-stage lightweight U-Net encoder–decoder, with encoder feature channels 28, 56, 112, and 224 and a 448-channel bottleneck.
Attention Gates on all four encoder–decoder skip connections.
An auxiliary edge-prediction branch and a mask-refinement module that combines shared decoder features, edge features, initial mask logits, and edge probabilities.
Joint mask, edge, and boudary supervision.
The input resolution is 400 × 400 pixels. The model uses three-view test-time augmentation (original, horizontal flip, and vertical flip), averaging the restored prediction logits. The segmentation mask threshold is 0.55; the proposed model additionally uses an auxiliary edge threshold of 0.65. Final predicted masks undergo morphological opening with a 3 × 3 elliptical kernel, followed by external-contour filling. CLAHE preprocessing is applied to the CIELAB luminance channel (clip limit 2.0; 8 × 8 tile grid). The same mask preprocessing, TTA, thresholding, and morphological post-processing procedure is used for the comparison models.
The reported FLOPs are measured with `fvcore` for one network forward pass with input shape `1 × 3 × 400 × 400`. They do not include CLAHE, multiple TTA forward passes, prediction aggregation, thresholding, or OpenCV post-processing, and should not be interpreted as complete inference-pipeline FLOPs.

