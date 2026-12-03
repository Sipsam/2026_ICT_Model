# P0 models, policy and evaluation

## Inspection policy

P0 localizes inspection regions in the original image with RF-DETR Large 512, crops at original coordinates, and applies model-specific resizing and normalization. ConvNeXt V2-Tiny classifies each crop in the order normal, cold solder, misalignment, short, missing component and tombstone. Sharded PatchCore scores anomalies against normal-reference features using a Wide ResNet50-2 encoder. The engine keeps raw and calibrated evidence and maps boxes and available heatmaps back to the image.

| P0 rule | Value |
| --- | ---: |
| Detector score floor | 0.001 |
| Raw score ROI gate | 0.25 |
| Calibrated localization threshold | 0.19429536 |
| Calibrated classifier defect threshold with a non-normal top class | 0.90 |
| Calibrated anomaly review threshold | 0.74336973 |

A qualified classifier defect supports automatic defect. Anomaly-only evidence routes to review. The default profile supplies no expected-region reference, qualified image domain or quality criterion. Normal crop predictions can contribute to a research normal candidate. With those profile checks unavailable, the default P0 cannot automatically return image-level normal. ROI and heatmaps show where the models responded. External mask coverage is insufficient to validate pixel-level explanation accuracy.

## Common Selection comparison

The study screened 19 architecture or scale candidates across nine model families. The 42 Selection records count completed runs, including repeated Pilots with different training budgets, batch sizes, input resolutions or tuning profiles. The archives contain 30 Pilot evaluations and 12 completed Full Training or Expanded Fit evaluations. The run key is the `candidate` field in the matching `training_runs` entry. [Candidate inventory and training decisions](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/gpu-training-pilot.md#v2-step-73-nine-model-training) · [Recorded full-run training and validation curves](../results/model-comparison/training-curves.svg)

Each task uses a fixed Selection cohort and its own evaluation unit and metrics. Selection was a development split also used for checkpoint selection where applicable. Calibration and Policy use separate cohorts. Mean inference latency is the FP32 batch-one predictor call on an NVIDIA RTX A5000, including transforms and device transfer. N/A marks an unavailable metric. [Dataset roles and counts](data-access.md)

Selection status records whether a checkpoint entered the composition matrix, remained a supplemental full-run reference, or became part of P0. Pilot rows record development runs.

### Object detection (16 evaluations)

Each run scored 1,874 original images with 3,928 `inspection_region` annotations. The raw score floor was 0.001. Precision, recall and misses use confidence 0.25 and matching IoU 0.50. Unmatched predictions can include unlabeled background regions. [Detection Selection records](../results/detection/selection.json)

| Model family | Variant | Run key | Input (px) | Training stage | Images | mAP@50 | mAP@50–95 | Precision | Recall | Missed regions | Mean latency (ms) | Selection status |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| RF-DETR | Small | `rf_detr/pilot-bf16-b4` | 512 × 512 | Pilot | 1,874 | 0.9510 | 0.8434 | 0.8480 | 0.9460 | 212 | 15.36 | Pilot |
| RF-DETR | Small | `rf-b16` | 512 × 512 | Pilot | 1,874 | 0.6652 | 0.5324 | 0.4565 | 0.7727 | 893 | 15.35 | Pilot |
| RF-DETR | Small | `rf-b4` | 512 × 512 | Pilot | 1,874 | 0.8821 | 0.7577 | 0.6552 | 0.9137 | 339 | 15.30 | Pilot |
| RF-DETR | Small | `rf-b8` | 512 × 512 | Pilot | 1,874 | 0.8238 | 0.6948 | 0.5417 | 0.8949 | 413 | 15.65 | Pilot |
| Faster R-CNN | ResNet50-FPN V2 | `faster-b4-pilot` | 512 × 512 | Pilot | 1,874 | 0.9615 | 0.7952 | 0.7160 | 0.9763 | 93 | 20.98 | Pilot |
| Faster R-CNN | ResNet50-FPN V2 | `faster-full-retry` | 512 × 512 | Full Training | 1,874 | 0.9825 | 0.8887 | 0.8843 | 0.9824 | 69 | 21.01 | Composition candidate |
| RF-DETR | Small | `rf-detr-full` | 512 × 512 | Full Training | 1,874 | 0.9812 | 0.9188 | 0.9245 | 0.9723 | 109 | 15.14 | Composition candidate |
| RF-DETR | Large | `rf-detr-large-512-full` | 512 × 512 | Full Training | 1,874 | 0.9794 | 0.9080 | 0.8386 | 0.9789 | 83 | 15.96 | **Selected for P0** |
| RF-DETR | Large | `rf-detr-large-512-pilot` | 512 × 512 | Pilot | 1,874 | 0.9532 | 0.8501 | 0.8460 | 0.9524 | 187 | 15.78 | Pilot |
| RF-DETR | Large | `rf-detr-large-704-pilot` | 704 × 704 | Pilot | 1,874 | 0.9519 | 0.8452 | 0.8381 | 0.9514 | 191 | 23.23 | Pilot |
| RF-DETR | Medium | `rf-detr-medium-512-pilot` | 512 × 512 | Pilot | 1,874 | 0.9541 | 0.8468 | 0.8650 | 0.9496 | 198 | 15.99 | Pilot |
| RF-DETR | Medium | `rf-detr-medium-576-pilot` | 576 × 576 | Pilot | 1,874 | 0.9498 | 0.8408 | 0.8578 | 0.9463 | 211 | 17.63 | Pilot |
| YOLO26 | yolo26l | `yolo26-l-pilot` | 512 × 512 | Pilot | 1,874 | 0.5224 | 0.2685 | 0.6547 | 0.4084 | 2,324 | 11.22 | Pilot |
| YOLO26 | yolo26m | `yolo26-m-pilot` | 512 × 512 | Pilot | 1,874 | 0.5340 | 0.2541 | 0.6835 | 0.3898 | 2,397 | 8.59 | Pilot |
| YOLO26 | yolo26s | `yolo26-s-full` | 512 × 512 | Full Training | 1,874 | 0.9690 | 0.8533 | 0.9133 | 0.9445 | 218 | 7.53 | Composition candidate |
| YOLO26 | yolo26s | `yolo26-s-pilot` | 512 × 512 | Pilot | 1,874 | 0.7575 | 0.5224 | 0.7359 | 0.6767 | 1,270 | 8.33 | Pilot |

### Classification (15 evaluations)

These six-class argmax scores use 2,203 supplied labeled crops. The aggregate records provide accuracy, macro F1 and balanced accuracy. Macro Precision and Macro Recall have no separate recorded values. [Classification Selection records](../results/classification/selection.json)

| Model family | Variant | Run key | Training stage | Crops | Accuracy | Macro Precision | Macro Recall | Macro F1 | Mean latency (ms) | Selection status |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| EfficientNetV2 | S | `efficientnetv2_s/pilot-bf16-b8` | Pilot | 2,203 | 0.9424 | N/A | N/A | 0.9325 | 7.15 | Pilot |
| EfficientNetV2 | S | `eff-b16` | Pilot | 2,203 | 0.5538 | N/A | N/A | 0.5083 | 7.36 | Pilot |
| EfficientNetV2 | S | `eff-b32` | Pilot | 2,203 | 0.4798 | N/A | N/A | 0.4140 | 7.54 | Pilot |
| EfficientNetV2 | S | `eff-b8` | Pilot | 2,203 | 0.6450 | N/A | N/A | 0.5958 | 7.25 | Pilot |
| ConvNeXt V2 | Tiny | `convnext-224-b8-pilot` | Pilot | 2,203 | 0.9410 | N/A | N/A | 0.9334 | 3.70 | Pilot |
| ConvNeXt V2 | Tiny | `convnext-full` | Full Training | 2,203 | 0.9719 | N/A | N/A | 0.9689 | 3.83 | **Selected for P0** |
| EfficientNetV2 | S | `efficientnet-full` | Full Training | 2,203 | 0.9728 | N/A | N/A | 0.9682 | 7.05 | Composition candidate |
| ConvNeXt V2 | Base | `convnextv2-base-pilot` | Pilot | 2,203 | 0.9369 | N/A | N/A | 0.9244 | 7.32 | Pilot |
| EfficientNetV2 | M | `efficientnetv2-m-full` | Full Training | 2,203 | 0.9646 | N/A | N/A | 0.9589 | 9.52 | Supplemental |
| EfficientNetV2 | M | `efficientnetv2-m-pilot` | Pilot | 2,203 | 0.9483 | N/A | N/A | 0.9399 | 9.47 | Pilot |
| DINOv3 | ViT-B/16 (frozen encoder) | `dinov3-base-pilot` | Pilot | 2,203 | 0.8974 | N/A | N/A | 0.8825 | 6.55 | Pilot |
| DINOv3 | ViT-L/16 (partial tuning) | `dinov3-large-partial-full` | Full Training | 2,203 | 0.9605 | N/A | N/A | 0.9536 | 16.22 | Composition candidate |
| DINOv3 | ViT-L/16 (partial tuning) | `dinov3-large-partial-pilot` | Pilot | 2,203 | 0.9492 | N/A | N/A | 0.9391 | 16.26 | Pilot |
| DINOv3 | ViT-L/16 (frozen encoder) | `dinov3-large-pilot` | Pilot | 2,203 | 0.9147 | N/A | N/A | 0.9032 | 16.21 | Pilot |
| DINOv3 | ViT-S/16 (frozen encoder) | `dinov3-small-pilot` | Pilot | 2,203 | 0.8774 | N/A | N/A | 0.8627 | 4.01 | Pilot |

### Anomaly detection (11 evaluations)

The raw-score ranking metrics pool 2,297 defect crops against 1,631 provider-normal crops. The known and other comparisons use 1,299 and 998 positive crops, respectively, against the same 1,631 provider normals. Sharded PatchCore is recorded with stage `full` and used a memory-bank fit with shard-local coresets. [Anomaly Selection records](../results/anomaly/selection.json)

| Model family | Variant | Run key | Training stage | Crops | AUROC | AP | Known AUROC / AP | Other AUROC / AP | Mean latency (ms) | Selection status |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PatchCore | Wide ResNet50-2 | `patchcore/pilot-fp32-b8` | Pilot | 3,928 | 0.8007 | 0.8204 | 0.8111 / 0.7281 | 0.7872 / 0.6678 | 4.09 | Pilot |
| Dinomaly | Small | `dinomaly-pilot` | Pilot | 3,928 | 0.8073 | 0.8403 | 0.8232 / 0.7631 | 0.7866 / 0.6966 | 8.86 | Pilot |
| PatchCore | Wide ResNet50-2 | `patchcore-1024` | Pilot | 3,928 | 0.8804 | 0.8871 | 0.8862 / 0.8194 | 0.8729 / 0.7795 | 7.58 | Pilot |
| PatchCore | Wide ResNet50-2 | `patchcore-512` | Pilot | 3,928 | 0.8565 | 0.8711 | 0.8612 / 0.7955 | 0.8504 / 0.7558 | 5.91 | Pilot |
| EfficientAD | Small | `efficientad-256-b1-pilot` | Pilot | 3,928 | 0.5408 | 0.6399 | 0.5164 / 0.4619 | 0.5725 / 0.4985 | 5.04 | Pilot |
| Dinomaly | Small | `dinomaly-full` | Full Training | 3,928 | 0.9010 | 0.9203 | 0.9155 / 0.8848 | 0.8822 / 0.8250 | 8.17 | Supplemental |
| EfficientAD | Small | `efficientad-full` | Full Training | 3,928 | 0.5639 | 0.6624 | 0.5210 / 0.4635 | 0.6196 / 0.5555 | 4.98 | Supplemental |
| PatchCore | Sharded Wide ResNet50-2 | `patchcore-full` | Expanded Fit | 3,928 | 0.9449 | 0.9477 | 0.9477 / 0.9131 | 0.9413 / 0.8900 | 46.77 | **Selected for P0** |
| Dinomaly | Base | `dinomaly-base-fp32-full` | Full Training | 3,928 | 0.9228 | 0.9367 | 0.9333 / 0.9081 | 0.9092 / 0.8558 | 16.70 | Composition candidate |
| Dinomaly | Base | `dinomaly-base-pilot` | Pilot | 3,928 | 0.8212 | 0.8565 | 0.8391 / 0.7887 | 0.7979 / 0.7225 | 16.59 | Pilot |
| EfficientAD | Medium | `efficientad-medium-pilot` | Pilot | 3,928 | 0.5760 | 0.6688 | 0.5625 / 0.5066 | 0.5935 / 0.5178 | 10.09 | Pilot |

## Representative final comparison

The following comparisons use the completed Full Training and Expanded Fit checkpoints. Each table keeps a common Selection cohort, unit and scoring protocol. Model-specific preprocessing and input sizes follow the run profiles.

### Detection finalists

| Model | mAP@50 | mAP@50–95 | Precision | Recall | Missed regions | Small regions matched | Mean latency (ms) | Selection result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| RF-DETR Small | 0.9812 | 0.9188 | 0.9245 | 0.9723 | 109 | 1,077/1,139 | 15.14 | **Highest mAP@50–95** |
| RF-DETR Large 512 | 0.9794 | 0.9080 | 0.8386 | 0.9789 | 83 | 1,088/1,139 | 15.96 | **Selected for P0** |
| Faster R-CNN ResNet50-FPN V2 | 0.9825 | 0.8887 | 0.8843 | 0.9824 | 69 | 1,096/1,139 | 21.01 | Fewest misses |
| YOLO26s | 0.9690 | 0.8533 | 0.9133 | 0.9445 | 218 | 1,045/1,139 | 7.53 | Fastest detector |

RF-DETR Small led mAP@50–95. RF-DETR Large 512 matched more annotated regions at the operating point, cutting misses from 109 to 83 and increasing small-region matches from 1,077 to 1,088. Faster R-CNN missed 69 regions at 21.01 ms per predictor call versus 15.96 ms for Large. Small regions have an original bounding box shorter side below 128 px. Large yielded the strongest evidence interception in the end-to-end matrix with ConvNeXt and Sharded PatchCore. [Detector matching and composition diagnostics](../results/fusion/selection.json)

### Classification finalists

| Model | Accuracy | Macro F1 | Known defect recall | Provider-normal FPR | Mean latency (ms) | Selection result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| ConvNeXt V2-Tiny | 0.9719 | 0.9689 | 98.31% | 2.10% | 3.83 | **Highest macro F1 and selected for P0** |
| EfficientNetV2-S | 0.9728 | 0.9682 | 98.15% | 1.55% | 7.05 | Highest accuracy |
| DINOv3 ViT-L/16 (partial tuning) | 0.9605 | 0.9536 | 98.31% | 3.10% | 16.22 | Composition candidate |
| EfficientNetV2-M | 0.9646 | 0.9589 | 97.92% | 2.65% | 9.52 | Supplemental |

EfficientNetV2-S led supplied-crop accuracy and flagged 14/904 provider normals. ConvNeXt V2-Tiny led macro F1, captured 1,277/1,299 known defects, and flagged 19/904 provider normals. Its 3.83 ms predictor call and the integrated composition's evidence interception supported selection. [Classification Selection records](../results/classification/selection.json)

### Anomaly detection finalists

| Model | AUROC | AP | Known AUROC / AP | Other AUROC / AP | Mean latency (ms) | Selection result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Sharded PatchCore | 0.9449 | 0.9477 | 0.9477 / 0.9131 | 0.9413 / 0.8900 | 46.77 | **Highest pooled AUROC and AP and selected for P0** |
| Dinomaly Base | 0.9228 | 0.9367 | 0.9333 / 0.9081 | 0.9092 / 0.8558 | 16.70 | Composition candidate |
| Dinomaly Small | 0.9010 | 0.9203 | 0.9155 / 0.8848 | 0.8822 / 0.8250 | 8.17 | Supplemental |
| EfficientAD Small | 0.5639 | 0.6624 | 0.5210 / 0.4635 | 0.6196 / 0.5555 | 4.98 | Supplemental |

Sharded PatchCore led pooled AUROC and AP. Dinomaly Base averaged 16.70 ms per crop compared with 46.77 ms for Sharded PatchCore. It remained in the matrix as a faster option. [Anomaly Selection records](../results/anomaly/selection.json)

## Defect-specific performance

The selected ConvNeXt V2-Tiny checkpoint was scored on 2,203 supplied Selection crops using the recorded six-class order. Support counts labeled crops. [Class metrics and confusion matrices](../results/classification/selection.json)

| Class | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Normal | 904 | 0.9757 | 0.9790 | 0.9774 |
| Cold Solder | 184 | 1.0000 | 0.9946 | 0.9973 |
| Misalignment | 277 | 0.9485 | 0.9314 | 0.9399 |
| Short | 130 | 0.9270 | 0.9769 | 0.9513 |
| Missing Component | 446 | 0.9841 | 0.9686 | 0.9763 |
| Tombstone | 262 | 0.9660 | 0.9771 | 0.9715 |

### ConvNeXt V2-Tiny confusion matrix

Rows are actual classes and columns are predicted classes. The matrix uses raw six-class argmax predictions on supplied crops.

| Actual class / Predicted class | Normal | Cold Solder | Misalignment | Short | Missing Component | Tombstone | Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 885 | 0 | 12 | 4 | 2 | 1 | 904 |
| Cold Solder | 1 | 183 | 0 | 0 | 0 | 0 | 184 |
| Misalignment | 14 | 0 | 258 | 2 | 1 | 2 | 277 |
| Short | 1 | 0 | 2 | 127 | 0 | 0 | 130 |
| Missing Component | 4 | 0 | 0 | 4 | 432 | 6 | 446 |
| Tombstone | 2 | 0 | 0 | 0 | 4 | 256 | 262 |

<details>
<summary>Class metrics for the other 14 Classification Selection evaluations</summary>

#### Normal

| Run key | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| `efficientnetv2_s/pilot-bf16-b8` | 904 | 0.9526 | 0.9569 | 0.9547 |
| `eff-b16` | 904 | 0.8273 | 0.5830 | 0.6840 |
| `eff-b32` | 904 | 0.7094 | 0.5564 | 0.6237 |
| `eff-b8` | 904 | 0.8373 | 0.6206 | 0.7128 |
| `convnext-224-b8-pilot` | 904 | 0.9412 | 0.9735 | 0.9570 |
| `efficientnet-full` | 904 | 0.9737 | 0.9845 | 0.9791 |
| `convnextv2-base-pilot` | 904 | 0.9535 | 0.9535 | 0.9535 |
| `efficientnetv2-m-full` | 904 | 0.9702 | 0.9735 | 0.9718 |
| `efficientnetv2-m-pilot` | 904 | 0.9550 | 0.9624 | 0.9587 |
| `dinov3-base-pilot` | 904 | 0.9427 | 0.9104 | 0.9263 |
| `dinov3-large-partial-full` | 904 | 0.9755 | 0.9690 | 0.9723 |
| `dinov3-large-partial-pilot` | 904 | 0.9562 | 0.9668 | 0.9615 |
| `dinov3-large-pilot` | 904 | 0.9396 | 0.9292 | 0.9344 |
| `dinov3-small-pilot` | 904 | 0.9229 | 0.8872 | 0.9047 |

#### Cold Solder

| Run key | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| `efficientnetv2_s/pilot-bf16-b8` | 184 | 0.9672 | 0.9620 | 0.9646 |
| `eff-b16` | 184 | 0.6250 | 0.4620 | 0.5312 |
| `eff-b32` | 184 | 0.3203 | 0.4891 | 0.3871 |
| `eff-b8` | 184 | 0.6465 | 0.3478 | 0.4523 |
| `convnext-224-b8-pilot` | 184 | 0.9889 | 0.9674 | 0.9780 |
| `efficientnet-full` | 184 | 0.9945 | 0.9783 | 0.9863 |
| `convnextv2-base-pilot` | 184 | 0.8738 | 0.9783 | 0.9231 |
| `efficientnetv2-m-full` | 184 | 0.9786 | 0.9946 | 0.9865 |
| `efficientnetv2-m-pilot` | 184 | 0.9780 | 0.9674 | 0.9727 |
| `dinov3-base-pilot` | 184 | 0.9205 | 0.8804 | 0.9000 |
| `dinov3-large-partial-full` | 184 | 0.9837 | 0.9837 | 0.9837 |
| `dinov3-large-partial-pilot` | 184 | 0.9886 | 0.9402 | 0.9638 |
| `dinov3-large-pilot` | 184 | 0.9333 | 0.9130 | 0.9231 |
| `dinov3-small-pilot` | 184 | 0.8410 | 0.8913 | 0.8654 |

#### Misalignment

| Run key | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| `efficientnetv2_s/pilot-bf16-b8` | 277 | 0.8927 | 0.8412 | 0.8662 |
| `eff-b16` | 277 | 0.4000 | 0.4188 | 0.4092 |
| `eff-b32` | 277 | 0.4507 | 0.2310 | 0.3055 |
| `eff-b8` | 277 | 0.4749 | 0.6498 | 0.5488 |
| `convnext-224-b8-pilot` | 277 | 0.9163 | 0.8303 | 0.8712 |
| `efficientnet-full` | 277 | 0.9515 | 0.9206 | 0.9358 |
| `convnextv2-base-pilot` | 277 | 0.9414 | 0.8123 | 0.8721 |
| `efficientnetv2-m-full` | 277 | 0.9575 | 0.8953 | 0.9254 |
| `efficientnetv2-m-pilot` | 277 | 0.9000 | 0.8448 | 0.8715 |
| `dinov3-base-pilot` | 277 | 0.7763 | 0.8267 | 0.8007 |
| `dinov3-large-partial-full` | 277 | 0.9025 | 0.9025 | 0.9025 |
| `dinov3-large-partial-pilot` | 277 | 0.8901 | 0.8773 | 0.8836 |
| `dinov3-large-pilot` | 277 | 0.8321 | 0.8051 | 0.8183 |
| `dinov3-small-pilot` | 277 | 0.7639 | 0.7942 | 0.7788 |

#### Short

| Run key | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| `efficientnetv2_s/pilot-bf16-b8` | 130 | 0.8750 | 0.9154 | 0.8947 |
| `eff-b16` | 130 | 0.2078 | 0.8615 | 0.3348 |
| `eff-b32` | 130 | 0.1921 | 0.8923 | 0.3161 |
| `eff-b8` | 130 | 0.4409 | 0.7462 | 0.5543 |
| `convnext-224-b8-pilot` | 130 | 0.8978 | 0.9462 | 0.9213 |
| `efficientnet-full` | 130 | 0.9270 | 0.9769 | 0.9513 |
| `convnextv2-base-pilot` | 130 | 0.8601 | 0.9462 | 0.9011 |
| `efficientnetv2-m-full` | 130 | 0.8993 | 0.9615 | 0.9294 |
| `efficientnetv2-m-pilot` | 130 | 0.8947 | 0.9154 | 0.9049 |
| `dinov3-base-pilot` | 130 | 0.8310 | 0.9077 | 0.8676 |
| `dinov3-large-partial-full` | 130 | 0.8944 | 0.9769 | 0.9338 |
| `dinov3-large-partial-pilot` | 130 | 0.9070 | 0.9000 | 0.9035 |
| `dinov3-large-pilot` | 130 | 0.8531 | 0.9385 | 0.8938 |
| `dinov3-small-pilot` | 130 | 0.8496 | 0.8692 | 0.8593 |

#### Missing Component

| Run key | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| `efficientnetv2_s/pilot-bf16-b8` | 446 | 0.9578 | 0.9664 | 0.9621 |
| `eff-b16` | 446 | 0.6819 | 0.6345 | 0.6574 |
| `eff-b32` | 446 | 0.6555 | 0.5247 | 0.5828 |
| `eff-b8` | 446 | 0.7146 | 0.7803 | 0.7460 |
| `convnext-224-b8-pilot` | 446 | 0.9833 | 0.9260 | 0.9538 |
| `efficientnet-full` | 446 | 0.9909 | 0.9753 | 0.9831 |
| `convnextv2-base-pilot` | 446 | 0.9451 | 0.9641 | 0.9545 |
| `efficientnetv2-m-full` | 446 | 0.9818 | 0.9664 | 0.9740 |
| `efficientnetv2-m-pilot` | 446 | 0.9581 | 0.9731 | 0.9655 |
| `dinov3-base-pilot` | 446 | 0.9590 | 0.8924 | 0.9245 |
| `dinov3-large-partial-full` | 446 | 0.9690 | 0.9798 | 0.9744 |
| `dinov3-large-partial-pilot` | 446 | 0.9687 | 0.9709 | 0.9698 |
| `dinov3-large-pilot` | 446 | 0.9581 | 0.9238 | 0.9406 |
| `dinov3-small-pilot` | 446 | 0.9114 | 0.8991 | 0.9052 |

#### Tombstone

| Run key | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| `efficientnetv2_s/pilot-bf16-b8` | 262 | 0.9472 | 0.9580 | 0.9526 |
| `eff-b16` | 262 | 0.5215 | 0.3702 | 0.4330 |
| `eff-b32` | 262 | 0.4545 | 0.1908 | 0.2688 |
| `eff-b8` | 262 | 0.4914 | 0.6527 | 0.5607 |
| `convnext-224-b8-pilot` | 262 | 0.8893 | 0.9504 | 0.9188 |
| `efficientnet-full` | 262 | 0.9697 | 0.9771 | 0.9734 |
| `convnextv2-base-pilot` | 262 | 0.9531 | 0.9313 | 0.9421 |
| `efficientnetv2-m-full` | 262 | 0.9485 | 0.9847 | 0.9663 |
| `efficientnetv2-m-pilot` | 262 | 0.9621 | 0.9695 | 0.9658 |
| `dinov3-base-pilot` | 262 | 0.8179 | 0.9427 | 0.8759 |
| `dinov3-large-partial-full` | 262 | 0.9761 | 0.9351 | 0.9552 |
| `dinov3-large-partial-pilot` | 262 | 0.9472 | 0.9580 | 0.9526 |
| `dinov3-large-pilot` | 262 | 0.8681 | 0.9542 | 0.9091 |
| `dinov3-small-pilot` | 262 | 0.8381 | 0.8893 | 0.8630 |

</details>

## Integrated model comparison

The 24 raw Architecture D2 combinations use the same 1,874 Selection images and 3,928 annotated regions. Automatic recall and evidence interception use 2,297 annotated defects. Evidence interception counts an automatic defect decision or a review with positive anomaly evidence. The FPR denominator is 1,631 provider-normal annotations. Timings are synchronized FP32 batch-one inspections on the same 32 images. The source also retains C and D1 ablations and paired ROI diagnostics. [Composition matrix](../results/fusion/selection.json) · [Selection criteria and alternatives](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/gpu-training-pilot.md#step-8-detector-generated-roi-selection)

| Detector | Classifier | Anomaly detector | Auto defect recall | Evidence interception | Provider-normal FPR | p50 (ms) | p95 (ms) | Selection status |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| RF-DETR Small | ConvNeXt V2-Tiny | Sharded PatchCore | 71.53% | 84.37% | 1.78% | 117.59 | 169.92 | Evaluated |
| RF-DETR Small | ConvNeXt V2-Tiny | Dinomaly Base | 71.53% | 82.41% | 1.78% | 55.84 | 77.53 | Evaluated |
| RF-DETR Small | EfficientNetV2-S | Sharded PatchCore | 71.70% | 83.72% | 1.84% | 123.52 | 177.48 | Evaluated |
| RF-DETR Small | EfficientNetV2-S | Dinomaly Base | 71.70% | 81.67% | 1.84% | 63.11 | 87.34 | Evaluated |
| RF-DETR Small | DINOv3 ViT-L/16 (partial tuning) | Sharded PatchCore | 72.96% | 84.28% | 3.56% | 141.07 | 205.48 | Evaluated |
| RF-DETR Small | DINOv3 ViT-L/16 (partial tuning) | Dinomaly Base | 72.96% | 81.89% | 3.56% | 81.55 | 115.83 | Evaluated |
| RF-DETR Large 512 | ConvNeXt V2-Tiny | Sharded PatchCore | 72.18% | 85.29% | 2.02% | 116.93 | 269.82 | **Selected for P0** |
| RF-DETR Large 512 | ConvNeXt V2-Tiny | Dinomaly Base | 72.18% | 82.93% | 2.02% | 56.79 | 117.98 | Evaluated |
| RF-DETR Large 512 | EfficientNetV2-S | Sharded PatchCore | 72.62% | 84.94% | 1.84% | 124.42 | 286.77 | Evaluated |
| RF-DETR Large 512 | EfficientNetV2-S | Dinomaly Base | 72.62% | 82.24% | 1.84% | 64.20 | 137.52 | Evaluated |
| RF-DETR Large 512 | DINOv3 ViT-L/16 (partial tuning) | Sharded PatchCore | 73.75% | 85.02% | 3.37% | 143.16 | 332.73 | Evaluated |
| RF-DETR Large 512 | DINOv3 ViT-L/16 (partial tuning) | Dinomaly Base | 73.75% | 82.32% | 3.37% | 82.35 | 183.98 | Evaluated |
| Faster R-CNN ResNet50-FPN V2 | ConvNeXt V2-Tiny | Sharded PatchCore | 72.14% | 83.50% | 1.96% | 125.40 | 228.14 | Evaluated |
| Faster R-CNN ResNet50-FPN V2 | ConvNeXt V2-Tiny | Dinomaly Base | 72.14% | 82.46% | 1.96% | 64.84 | 106.28 | Evaluated |
| Faster R-CNN ResNet50-FPN V2 | EfficientNetV2-S | Sharded PatchCore | 72.75% | 83.33% | 1.90% | 133.21 | 242.25 | Evaluated |
| Faster R-CNN ResNet50-FPN V2 | EfficientNetV2-S | Dinomaly Base | 72.75% | 81.85% | 1.90% | 71.22 | 120.05 | Evaluated |
| Faster R-CNN ResNet50-FPN V2 | DINOv3 ViT-L/16 (partial tuning) | Sharded PatchCore | 73.97% | 83.76% | 3.68% | 151.90 | 280.20 | Evaluated |
| Faster R-CNN ResNet50-FPN V2 | DINOv3 ViT-L/16 (partial tuning) | Dinomaly Base | 73.97% | 82.24% | 3.68% | 90.15 | 158.02 | Evaluated |
| YOLO26s | ConvNeXt V2-Tiny | Sharded PatchCore | 68.61% | 79.36% | 1.72% | 110.89 | 162.18 | Evaluated |
| YOLO26s | ConvNeXt V2-Tiny | Dinomaly Base | 68.61% | 77.27% | 1.72% | 50.81 | 71.37 | Low-latency alternative |
| YOLO26s | EfficientNetV2-S | Sharded PatchCore | 68.26% | 79.41% | 1.53% | 116.77 | 171.50 | Evaluated |
| YOLO26s | EfficientNetV2-S | Dinomaly Base | 68.26% | 76.88% | 1.53% | 58.11 | 82.90 | Evaluated |
| YOLO26s | DINOv3 ViT-L/16 (partial tuning) | Sharded PatchCore | 70.27% | 79.54% | 3.19% | 136.81 | 202.01 | Evaluated |
| YOLO26s | DINOv3 ViT-L/16 (partial tuning) | Dinomaly Base | 70.27% | 76.97% | 3.19% | 76.06 | 110.05 | Evaluated |

### Architecture D selection

RF-DETR Large 512, ConvNeXt V2-Tiny and Sharded PatchCore had the highest evidence interception at 1,959/2,297. The combination made 1,658/2,297 automatic defect decisions and flagged 33/1,631 provider-normal regions automatically. Of 83 annotated regions missed by the detector, 62 were defects. With the same detector and classifier, adding PatchCore review to Architecture C intercepted another 301 defects, including 296 other defects. This added evidence flags on 72 provider-normal regions and kept the automatic false-defect count at 33.

With the selected detector, EfficientNetV2-S and Sharded PatchCore raised automatic recall to 72.62% and reduced provider-normal FPR to 1.84%, with 84.94% evidence interception and p95 of 286.77 ms. Faster R-CNN with DINOv3 had the highest automatic recall (73.97% with either anomaly model) and a 3.68% provider-normal FPR. The fastest alternative, YOLO26s with ConvNeXt V2-Tiny and Dinomaly Base, ran at p95 71.37 ms and intercepted 77.27% with evidence. The selected combination ran at p95 269.82 ms and was the sole candidate advanced to Calibration. Overall image-level accuracy and specificity are unavailable because complete normal image status is unverified. [Composition diagnostics](../results/fusion/selection.json)

### Calibration

The reserved Calibration fit population contained 1,857 images, 3,836 eligible annotations and 4,485 predicted ROIs before target filtering. On the same Selection regions as the raw D2 candidate, the resulting P0 policy captured 1,569/2,297 defects automatically and intercepted 2,025/2,297 with evidence. [Calibration bins and fit parameters](../results/fusion/calibration.json) · [Selection replay and policy diagnostics](../results/fusion/p0-policy.json)

| Model | Calibration method | Eligible predictions | Brier score type | Before | After |
| --- | --- | ---: | --- | ---: | ---: |
| Detector | Logistic | 3,902 | Binary | 0.03814 | 0.01762 |
| Classifier | Temperature | 2,105 | Multiclass | 0.04339 | 0.04011 |
| Anomaly detector | Logistic | 3,741 | Binary | N/A | 0.07559 |

## Policy cohort and external diagnostics

### P0 operating points

The Policy cohort comprises 1,815 images, 3,754 annotations and 4,496 predicted ROIs. The operating-point search evaluated 56 classifier and anomaly threshold pairs. It prioritized evidence interception under provider-normal evidence caps, with correct automatic types and review burden among the tie-breakers. [All 56 operating points and ablations](../results/fusion/p0-policy.json)

| Policy metric | P0 balanced (retained) | Recall-prioritized | Evidence suppression |
| --- | --- | --- | --- |
| Classifier / anomaly thresholds | 0.90 / 0.74336973 | 0.50 / 0.40672258 | 0.99 / 0.92030924 |
| Normal evidence cap | 10.00% | 20.00% | 5.00% |
| Automatic defect recall | 67.69% (1,477/2,182) | 70.81% (1,545/2,182) | 54.54% (1,190/2,182) |
| Evidence interception | 89.00% (1,942/2,182) | 94.59% (2,064/2,182) | 79.56% (1,736/2,182) |
| Known defect automatic recall | 96.77% (1,138/1,176) | 97.70% (1,149/1,176) | 89.37% (1,051/1,176) |
| Other defect automatic recall | 33.70% (339/1,006) | 39.36% (396/1,006) | 13.82% (139/1,006) |
| Provider-normal automatic FPR | 0.25% (4/1,572) | 0.89% (14/1,572) | 0.06% (1/1,572) |
| Provider-normal evidence flag rate | 9.92% (156/1,572) | 19.97% (314/1,572) | 4.90% (77/1,572) |
| ROI review-required rate | 59.41% (2,671/4,496) | 56.09% (2,522/4,496) | 69.24% (3,113/4,496) |

P0 used the balanced 10% provider-normal evidence cap, with 156/1,572 provider-normal regions flagged for automatic defect or review with positive evidence. It correctly typed 1,118/1,176 known defects. The recall-prioritized point, labeled P1 in the Step 8 diagnostic, increased interception and raised provider-normal evidence flags to 314/1,572. The 5% suppression point lowered evidence flags to 77/1,572 with lower defect capture and more review-required ROIs. [P0 selection rationale and historical labels](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/gpu-training-pilot.md#step-81-inspection-error-and-policy-diagnostics)

### P1 normal-decision replay

Step 21 replayed 360 normal-acceptance candidates on Policy and external stress-test data. The grid crosses six localization floors, six classifier defect ceilings and five anomaly ceilings, with and without a geometry guard. The P1 replay preserves P0 automatic defect and positive evidence decisions and proposes accepting some reviews as normal. The middle setting uses a localization floor of 0.80 and classifier/anomaly ceilings of 0.02/0.05. The loosest uses the P0 localization floor and two 0.20 ceilings. The guard rejects frame-touching and overlapping crops. [Full P1 grid, baseline and ablations](../results/fusion/p1-normal-replay.json) · [Replay protocol and limits](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/gpu-training-pilot.md#v2-step-21-research-normal-decision-replay)

| Policy metric | P0 baseline | P1 middle | P1 middle + guard | P1 loosest |
| --- | --- | --- | --- | --- |
| Automatic defect recall | 67.69% (1,477/2,182) | 67.69% (1,477/2,182) | 67.69% (1,477/2,182) | 67.69% (1,477/2,182) |
| Evidence interception | 89.00% (1,942/2,182) | 89.00% (1,942/2,182) | 89.00% (1,942/2,182) | 89.00% (1,942/2,182) |
| Known defect automatic recall | 96.77% (1,138/1,176) | 96.77% (1,138/1,176) | 96.77% (1,138/1,176) | 96.77% (1,138/1,176) |
| Other defect automatic recall | 33.70% (339/1,006) | 33.70% (339/1,006) | 33.70% (339/1,006) | 33.70% (339/1,006) |
| Provider-normal automatic FPR | 0.25% (4/1,572) | 0.25% (4/1,572) | 0.25% (4/1,572) | 0.25% (4/1,572) |
| ROI review-required rate | 59.41% (2,671/4,496) | 44.42% (1,997/4,496) | 47.55% (2,138/4,496) | 33.85% (1,522/4,496) |
| Image review-required rate | 50.03% (908/1,815) | 40.44% (734/1,815) | 44.74% (812/1,815) | 29.59% (537/1,815) |
| Automatic normal acceptance (ROIs) | 0.00% (0/4,496) | 14.99% (674/4,496) | 11.85% (533/4,496) | 25.56% (1,149/4,496) |
| Automatic normal acceptance (images) | 0.00% (0/1,815) | 9.59% (174/1,815) | 5.29% (96/1,815) | 20.44% (371/1,815) |
| Observed defects among accepted ROIs | N/A | 0.30% (2/674) | 0.38% (2/533) | 1.57% (18/1,149) |
| Observed defect-bearing images among accepted images | N/A | 0.00% (0/174) | 0.00% (0/96) | 0.81% (3/371) |

The false-normal fractions use accepted ROIs or images as denominators. P0 had zero observed false-normal acceptances and zero automatic normal acceptances, so both fractions are undefined. All 300 candidates with positive Policy image acceptance failed the zero-observed-false-normal criterion at ROI or image level. The middle setting accepted one known-defect ROI and one other-defect ROI, including with the geometry guard. At the loosest point, three accepted images contained annotated defects, including two with detector misses. The Selection cache was unavailable, so no candidate was frozen for confirmation and the release gate withheld P1. P0 remained the research policy. Verified Normal remains zero and the independent Tier A Final Test is outstanding. [P1 release-gate record](../results/fusion/p1-normal-replay.json)

### External original-image evaluation

SolDef_AI tests P0 localization and fusion on original images with partial, view-dependent annotations. None of the 66 annotated normal regions were localized, which limits interpretation of the observed provider-normal automatic FPR. [SolDef_AI aggregates](../results/external-evaluation/soldef.json)

| SolDef_AI scope or metric | Recorded result |
| --- | --- |
| Original images | 428 |
| Annotated-region localization | 12.38% (67/541) |
| Automatic defect recall | 2.82% (10/355) |
| Evidence interception | 11.83% (42/355) |
| Known defect automatic recall | 8.62% (10/116) |
| Other defect automatic recall | 0.00% (0/239) |
| Provider-normal automatic FPR | 0.00% (0/66) |
| Provider-normal regions localized | 0/66 |
| Original-image p50 / p95 (ms) | 118.83 / 231.08 |

### External supplied-crop evaluation

The supplied-crop studies bypass localization and report component performance at the recorded classifier and anomaly thresholds. Ülger uses a limited supplier taxonomy and deduplicated crops. PCBSPDefect uses binary labels for this evaluation. Products, imaging, labels, crop sizes and prevalence differ across datasets. The recorded latencies apply to each study's workload. [Ülger aggregates](../results/external-evaluation/ulger.json) · [PCBSPDefect aggregates](../results/external-evaluation/pcbspdefect.json)

| Supplied-crop dataset | Crops | Classifier defect recall | Classifier provider-normal FPR | PatchCore AUROC | PatchCore provider-normal alert rate | Crop p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ülger | 3,177 | 19.51% (95/487) | 0.74% (20/2,690) | 0.1592 | 100.00% (2,690/2,690) | 55.76 / 82.54 |
| PCBSPDefect | 3,519 | 38.80% (1,058/2,727) | 33.71% (267/792) | 0.4627 | 100.00% (792/792) | 56.77 / 60.73 |

## Runtime and provenance

The frozen P0 CUDA development benchmark used FP32 batch-one inference on an RTX A5000 across 32 images and 77 predicted ROIs. The stage timings are per image. [GPU stages, memory and timing](../results/benchmark/gpu-p0.json)

| GPU scope | p50 (ms) | p95 (ms) |
| --- | ---: | ---: |
| End-to-end | 116.98 | 267.97 |
| Detection | 14.55 | 15.17 |
| Classification | 9.25 | 23.16 |
| Anomaly | 89.87 | 225.60 |

The v0.2.0 CPU app measurements are two sequential requests on the same development image, with two ROIs each. Vultr ran on an isolated loopback port. GPU percentiles and CPU request times summarize distinct workloads and instrumentation. Production throughput was outside the benchmark scope. [Windows and Vultr submission benchmark](step17/benchmark.html)

| CPU environment | Inference 1 / 2 (s) | Submit to completion 1 / 2 (s) |
| --- | ---: | ---: |
| Windows 11 source install, Ryzen 7 4700U (8 logical CPUs) | 14.503 / 8.888 | 14.870 / 8.998 |
| Vultr Ubuntu 24.04, EPYC Rome (4 vCPUs) | 6.924 / 6.749 | 7.215 / 7.298 |

- Research Bundle ID `bf5e7287fb40d9dde5bb9e79e632f84a1009be50ad09469af6bb0cf94b2d747d`
- Portable P0 ID `88cc2baf462b17acc94a4d1d394c2317b107d18b12a2dcd21c194ab5a2c8a613`
- Flags `research_only=true`, `deployment_eligible=false`, `redistribution_verified=false`

[Recorded comparison and lineage](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/gpu-training-pilot.md) · [Licenses](licenses.md)

## Historical image and sensor study

The legacy Group Validation study recorded Faster R-CNN bbox mAP50 of 94.25% and mAP50:95 of 77.16%. With the same frozen detector FPN, image-only and sensor-concat classification reached 90.00% and 93.96% macro F1 on 2,208 Validation images. The archived Limited Internal Holdout report records 90.43% and 94.03% macro F1 on the same 1,472 Test images at fixed threshold 0.5. These are historical same-source results under the Limited Internal Holdout protocol. [Historical detector and classification experiments](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/final-report.md) · [Historical results figure](figures/final-results.svg) · [Test access and seal status](dataset-integrity.md)
