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

The study compared 19 scales or architectures across nine families, completed 12 Full Training or Expanded Fit runs, and evaluated 24 detector/classifier/anomaly combinations using four detectors, three classifiers and two anomaly models. Each task used its own matching cohort and metric. [Dataset roles and counts](data-access.md)

| Task | Stored Selection results |
| --- | --- |
| Supplied-ROI classification, macro F1 (2,203 regions) | ConvNeXt V2-Tiny 0.9689, EfficientNetV2-S 0.9682, EfficientNetV2-M 0.9589, partially fine-tuned DINOv3 ViT-L/16 0.9536 |
| Detection, mAP50:95 and misses (3,928 regions in 1,874 images) | RF-DETR Small 0.9188 and 109 misses, RF-DETR Large 512 0.9080 and 83 misses, Faster R-CNN ResNet50-FPN V2 69 misses, YOLO26s 218 misses |
| Anomaly detection, pooled AUROC/AP | Sharded PatchCore 0.9449/0.9477, Dinomaly Base 0.9228/0.9367, Dinomaly Small 0.9010/0.9203, EfficientAD Small 0.5639/0.6624 |

RF-DETR Large 512 localized 1,088/1,139 small regions with a shorter side below 128 pixels at confidence 0.25 and IoU 0.50. ConvNeXt captured 1,277/1,299 known defects at supplied ROIs and flagged 19/904 provider-normal regions. Selection considered ROI misses, known and other defect capture, provider-normal false positives and runtime together.

The task files contain 42 recorded Selection evaluations and their 42 completed Pilot, Full Training or Expanded Fit runs. Each evaluation retains its own cohort, class order, operating point, timing scope and metrics. The run histories retain the recorded epoch-level training and validation values. Candidate inventory, publisher access blockers and the reasons for advancing or dropping scales are in the pinned training record. [Detection](../results/detection/selection.json) · [Classification](../results/classification/selection.json) · [Anomaly detection](../results/anomaly/selection.json) · [Training and validation curves](../results/model-comparison/training-curves.svg) · [Candidate decisions](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/gpu-training-pilot.md#v2-step-73-nine-model-training)

Detector precision and recall refer to the annotated `inspection_region` target at the recorded confidence and matching IoU. Background completeness is unverified, so unmatched detections can include unlabeled regions. Classification metrics use supplied labeled ROIs. The pooled anomaly AUROC and AP combine known and other defects against provider normals, with both comparisons also available separately.

### Architecture D selection

The 24 combinations used four detectors, three classifiers and two anomaly models on the same 1,874 Selection images with 3,928 annotated regions. In raw D2, RF-DETR Large 512 with ConvNeXt V2-Tiny and Sharded PatchCore captured 1,658/2,297 annotated defects automatically and 1,959/2,297 including review with positive anomaly evidence. It flagged 33/1,631 provider-normal annotations automatically. This combination had the highest evidence capture in the matrix and advanced to Calibration. The YOLO26s, ConvNeXt and Dinomaly Base combination remained the low-latency alternative at p95 71.37 ms and 77.27% evidence capture. The matrix also retains the C and D1 policy variants, paired ROI diagnostics and synchronized 32-image runtime measurements. [Composition matrix](../results/fusion/selection.json) · [Recorded selection criteria and alternatives](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/gpu-training-pilot.md#step-8-detector-generated-roi-selection)

On the reserved Calibration cohort, detector Brier score moved from 0.03814 to 0.01762, classifier Brier from 0.04339 to 0.04011, and logistic-calibrated PatchCore Brier was 0.07559. On the same Selection regions as the raw candidate, P0 captured 1,569/2,297 defects automatically and 2,025/2,297 including review.

Calibration diagnostics describe the fit population of 1,857 images with 3,836 eligible annotations and 4,485 predicted ROIs before target filtering. The Policy cohort used 1,815 images and 4,496 predicted ROIs to compare 56 classifier and anomaly threshold pairs. [Calibration bins and fit parameters](../results/fusion/calibration.json) · [P0 operating points, ablations and error counts](../results/fusion/p0-policy.json)

## Policy cohort and external diagnostics

| Scope | Stored result |
| --- | --- |
| Internal Policy | Automatic defect 1,477/2,182 and evidence capture 1,942/2,182. Automatic known defects 1,138/1,176 with 1,118/1,176 correctly typed. Automatic other defects 339/1,006. Provider-normal automatic flags 4/1,572. ROI review 2,671/4,496. |
| SolDef_AI, 428 original images | ROI capture 67/541 and 0/66 annotated normal regions localized. Automatic defect 10/355, including known 10/116 and other 0/239. Evidence capture 42/355. |
| Ülger, 3,177 deduplicated supplied crops | Classifier defect capture 95/487 and provider-normal flags 20/2,690. PatchCore AUROC 0.1592 and alerts on 2,690/2,690 provider-normal crops. |
| PCBSPDefect, 3,519 supplied crops | Classifier defect capture 1,058/2,727 and provider-normal flags 267/792. PatchCore AUROC 0.4627 and alerts on 792/792 provider-normal crops. |

The external studies use different products, imaging and label scope. The original-image study tests localization and fusion, and the crop studies test individual models. The stored aggregates retain subgroup denominators, calibration diagnostics and uncertainty where recorded. [SolDef_AI](../results/external-evaluation/soldef.json) · [Ülger](../results/external-evaluation/ulger.json) · [PCBSPDefect](../results/external-evaluation/pcbspdefect.json)

The Step 21 P1 normal replay crossed six localization floors, six classifier defect ceilings and five anomaly ceilings, each with and without the geometry guard. The Selection cache was unavailable during that replay, so the 360 settings were evaluated as Policy diagnostics and external stress tests. Of the 300 settings that accepted at least one Policy image, none met the Policy criteria. The middle setting accepted 174/1,815 images and 674/4,496 predicted ROIs, including two annotated defect ROIs. The loosest accepted 371 images, including three defect-bearing images. The release gate withheld P1. [Full P1 grid, baseline and ablations](../results/fusion/p1-normal-replay.json) · [Replay protocol and limitations](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/gpu-training-pilot.md#v2-step-21-research-normal-decision-replay)

Verified Normal remains zero, annotation coverage limits whole-image normal decisions, and an independent Tier A Final Test is outstanding. External original-image localization and crop anomaly false alarms limit use outside the development domain.

## Runtime and provenance

The v0.2.0 isolated CPU app measured 6.924/6.749 s on Vultr and 14.503/8.888 s on the Windows source install for two sequential inferences on the same development image. The CUDA development benchmark on 32 images measured p50 116.98 ms and p95 267.97 ms on RTX A5000 FP32. These runs used different workloads and do not establish production throughput.

- Research Bundle ID `bf5e7287fb40d9dde5bb9e79e632f84a1009be50ad09469af6bb0cf94b2d747d`
- Portable P0 ID `88cc2baf462b17acc94a4d1d394c2317b107d18b12a2dcd21c194ab5a2c8a613`
- Flags `research_only=true`, `deployment_eligible=false`, `redistribution_verified=false`

[GPU stages, memory and timing](../results/benchmark/gpu-p0.json) · [Windows and Vultr submission benchmark](step17/benchmark.html) · [Recorded comparison and lineage](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/gpu-training-pilot.md) · [Licenses](licenses.md)

## Historical image and sensor study

The legacy Group Validation study recorded Faster R-CNN bbox mAP50 of 94.25% and mAP50:95 of 77.16%. With the same frozen detector FPN, image-only and sensor-concat classification reached 90.00% and 93.96% macro F1 on 2,208 Validation images. The archived Limited Internal Holdout report records 90.43% and 94.03% macro F1 on the same 1,472 Test images at fixed threshold 0.5. These are historical same-source results under the Limited Internal Holdout protocol. [Historical detector and classification experiments](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/final-report.md) · [Historical results figure](figures/final-results.svg) · [Test access and seal status](dataset-integrity.md)
