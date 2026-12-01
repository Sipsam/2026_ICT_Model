# GPU training pilots

## V2 Step 7.2 multi-model pilot

Step 7.2 used the existing PreparedDataset and Development Protocol on two RTX A5000 GPUs with one visible GPU per ICT process. The dataset identity is `c52466dac7f6ed7b08e1a355fc5b6001d973431d9f51c03246e81e8706bdeb96` and the protocol identity is `10c6c8c52b4f5c7c9faf6be2f621c5c3bed884f2321cfb674a448010cb5ba6ab`. The group assignment fingerprint is `dc98e517cfe0e70b7d16a1a7daa96679a9b76b7d22babc6008f4e4d7662c2666`. These are same-source Selection results. Supplier normal labels, incomplete background annotations and production-unit independence remain limitations. Verified Normal count was zero. Calibration, Policy and final Test were outside the experiment.

### Official asset decisions

The weight catalog and dry runs covered seven additional asset IDs, including the EfficientAD auxiliary data. See the registry for publisher sizes, exact revisions and digests. DINOv2 Small was acquired and verified against the full publisher SHA-256 `dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d` at 88,245,200 bytes. [Asset registry](../src/ict_pipeline/models/pretrained_assets.json) · [DINOv2 Small card](https://huggingface.co/timm/vit_small_patch14_reg4_dinov2.lvd142m)

| Candidate | Asset | Step 7.2 disposition |
| --- | --- | --- |
| Dinomaly Small | `dinomaly-small` | Apache-2.0 encoder. Verified, CUDA Smoke and PCB Pilot completed. |
| Faster R-CNN ResNet50-FPN V2 | `fasterrcnn-coco` | Conditional approval. TorchVision's code license and COCO's annotation terms do not establish a grant for this checkpoint. Acquisition and GPU run pending a use-rights determination. [TorchVision policy](https://raw.githubusercontent.com/pytorch/vision/v0.24.1/README.md) · [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) |
| YOLO26s | `yolo26-s` | Conditional approval. Applicable AGPL-3.0 or Enterprise path for the project remains unconfirmed. [Ultralytics licensing](https://www.ultralytics.com/license) |
| DINOv3 ViT-S/16 | `dinov3-small` | Download authorization and applicable DINOv3 agreement or authorized access pending. [Meta license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) · [Meta access FAQ](https://github.com/facebookresearch/dinov3/issues/108) |
| ConvNeXt V2-Tiny | `convnextv2-tiny` | Download authorization and CC BY-NC 4.0 eligibility for the intended research pending. [Weight card](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in1k) |
| EfficientAD Small | `efficientad-small`, `imagenette2` | Teacher and auxiliary-image rights pending. [Teacher terms discussion](https://github.com/open-edge-platform/anomalib/issues/3710) · [Imagenette](https://github.com/fastai/imagenette) |

### Verified Step 7.1 baselines

The ICT readers verified completed training contracts, checkpoint SHA-256, evaluation fingerprints, prediction SHA-256 and exact Selection coverage. Detection Selection has one prediction row per source image. The anomaly Selection splits 3,928 objects into 1,631 supplier normals, 1,299 known defects and 998 other defects.

| Candidate | Train / Selection | Train population fingerprint | Selection population fingerprint |
| --- | --- | --- | --- |
| EfficientNetV2-S | 4,096 / 2,203 objects | `140a0b8c36159c24ce673c3ef71dcdc569ac33c84be9a427201f7d0bb8b0abc4` | `d89954fa562a68805cece62b44eddafe6d4392f65540461a5cba0181ba12b484` |
| RF-DETR Small | 2,048 / 1,874 images | `a26550c838d7ff3c5a11d3b19296269e2ebce2de3f8c0899ae255626eb4f074c` | `23dd690cb807e1d7e1af888ae7ee0506175a0dc150c83f333954737fb6c04cf8` |
| PatchCore | 128 / 3,928 objects | `1fc804bab4d6c4b9282b26345e2c9962abc7a2d549218a2ada3741451a9c6415` | `6d62570a358b8cf4d15b43fc4e0e357a4f4612753fafd3debf36326158ac0811` |

EfficientNetV2-S reached macro F1 0.9325, balanced accuracy 0.9333, macro AP 0.9763, defect recall 0.9669, FNR 0.0331 and FPR 0.0431. Misalignment recall was 233/277, with 35 of the 43 false normals from this class. Short → misalignment occurred 8 times and the reverse 2 times. Missing ↔ tombstone occurred 7 times in each direction. The two-epoch, batch-8 BF16 Pilot took 102.9 s and peaked at 2,530 MiB of sampled VRAM.

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Normal | 0.9526 | 0.9569 | 0.9547 |
| Cold solder | 0.9672 | 0.9620 | 0.9646 |
| Misalignment | 0.8927 | 0.8412 | 0.8662 |
| Short | 0.8750 | 0.9154 | 0.8947 |
| Missing | 0.9578 | 0.9664 | 0.9621 |
| Tombstone | 0.9472 | 0.9580 | 0.9526 |

The confusion matrix uses that class order, with true labels in rows and predictions in columns.

```text
865    2   16    7   10    4
  3  177    1    2    1    0
 35    3  233    2    1    3
  2    1    8  119    0    0
  2    0    1    5  431    7
  1    0    2    1    7  251
```

RF-DETR Small reached mAP50 0.9510, mAP50:95 0.8434, localization recall 0.9460 and average recall 0.9399. At confidence 0.25 and IoU 0.50, recall by shorter original-image box side was 1,047/1,139 below 128 px, 2,069/2,147 from 128 up to 256 px and 600/642 at 256 px and above. The 212 misses included 61 with no candidate overlap and 150 with overlap below IoU 0.50. There were 45 duplicate detections. Single-image FP32 inference averaged 15.36 ms. The two-epoch, batch-4 BF16 mixed Pilot took 222.4 s and peaked at 3,250 MiB of sampled VRAM.

### Dinomaly Small and anomaly comparison

Dinomaly Small passed CUDA BF16 Smoke `bf7eaaab-01cf-414b-a358-9fa9c2284f51` with 32 Train objects and 32 per Selection cohort, four optimizer steps and a verified checkpoint reload. The Pilot used the 252 px Anomalib Small profile, a frozen DINOv2 encoder and a trained bottleneck and decoder, batch 8, accumulation 1, two workers and two epochs. StableAdamW used LR 0.002, weight decay 0.0001 and warm cosine scheduling with 100 warmup steps, final LR 0.0002 and 128 planned and completed steps. Loss was finite and decreased from 0.3912 to 0.1971. The measured Train phases processed roughly 140 objects/s. ICT run time was 52.6 s, device peak was 1,172 MiB, peak child RSS was 2.31 GiB and the last checkpoint was 317.1 MiB. Batch-1 FP32 inference averaged 8.86 ms.

| Anomaly candidate | Overall AUROC / AP | Known defects AUROC / AP | Other defects AUROC / AP | Normal / known / other median scores |
| --- | ---: | ---: | ---: | --- |
| PatchCore 128 | 0.8007 / 0.8204 | 0.8111 / 0.7281 | 0.7872 / 0.6678 | 24.81 / 26.88 / 27.03 |
| PatchCore 512 | 0.8565 / 0.8711 | 0.8612 / 0.7955 | 0.8504 / 0.7558 | 23.31 / 25.60 / 25.75 |
| PatchCore 1,024 | 0.8804 / 0.8871 | 0.8862 / 0.8194 | 0.8729 / 0.7795 | 22.64 / 25.12 / 25.21 |
| Dinomaly Small 512 | 0.8073 / 0.8403 | 0.8232 / 0.7631 | 0.7866 / 0.6966 | 0.2119 / 0.2530 / 0.2496 |

`ict compare --prepared` accepted the four anomaly evaluations under the common Selection population and metric protocol. At 512 objects both models used the exact same Train fingerprint `d58383644015a965c8e3c928978a8579ba2709027e7c0c648a3ddd2cacab9eaf`. PatchCore achieved higher AUROC and AP in this comparison. Input, initialization, fit strategy and precision differed. The 128- and 1,024-object PatchCore fits measure population scaling. The short Dinomaly schedule is a feasibility result and keeps the model in consideration.

The saved `error_review` records the highest-scoring normals and lowest-scoring known and other defects. Among the 20 ranked examples per category, PatchCore 512 and Dinomaly Small shared 5 high-scoring supplier normals, 5 low-scoring known defects and 4 low-scoring other defects. PatchCore 512 and 1,024 shared 15, 11 and 11 cases respectively. The private artifacts preserve object and source references for review. Ground truth was preserved.

| New PCB Pilot | Run ID | Independent Selection evaluation ID |
| --- | --- | --- |
| Dinomaly Small 512 | `55b8ed73-e20b-4977-b159-248d4e0e125e` | `a37d5519-7048-463d-9bfe-263b9f8b6c96` |
| PatchCore 512 | `1957f472-9263-4102-8bb7-015fc11eca2f` | `7752a42f-f285-451b-9b95-79554e06899f` |
| PatchCore 1,024 | `bc4e7add-0cf2-47c1-b3c6-929a277b72c5` | `03ba05bf-4ad4-40f4-a217-e4ac642c5bb0` |

### PatchCore fit scaling

All fits used input 224, FP32, batch 8, two workers, Wide ResNet-50-2 layers 2 and 3, a 1% coreset and nine neighbors. The 512-object Train fingerprint also matches Dinomaly Small exactly, including group membership. Evaluation used the same independent Selection invocation and the same 3,928 objects.

| Train normals | Embedding rows × dimensions | Bank rows | Feature / coreset seconds | Run seconds | Peak device MiB | Peak child RSS GiB | Checkpoint MiB | Selection AUROC / AP | FP32 latency ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 100,352 × 1,536 | 1,003 | unavailable | 21.5 | 1,930 | unavailable | 101.0 | 0.8007 / 0.8204 | 4.09 |
| 512 | 401,408 × 1,536 | 4,014 | 1.9 / 9.4 | 37.7 | 6,276 | 2.00 | 118.6 | 0.8565 / 0.8711 | 5.91 |
| 1,024 | 802,816 × 1,536 | 8,028 | 3.9 / 36.0 | 71.0 | 12,138 | 2.02 | 142.1 | 0.8804 / 0.8871 | 7.58 |

At 2,048 objects the retained plus stacked FP32 embeddings alone would require 18,816 MiB. Increasing from 512 to 1,024 raised the sampled peak by 5,862 MiB and coreset time by 26.6 s. A further 1,024 objects adds at least 9,408 MiB to the retained-plus-stacked tensor model. Adding that increment to the observed 1,024 peak gives about 21,546 MiB, above the 19,500 MiB experiment budget. The 2,048-object fit and uncapped fit are therefore pending. Anomalib 2.6.2 accumulates batch embeddings on the model device before stacking in this path. Extraction already uses batches. The current CUDA fit exposes no independent CPU embedding-store or streaming coreset option. [Anomalib PatchCore source](https://github.com/open-edge-platform/anomalib/blob/v2.6.2/src/anomalib/models/image/patchcore/torch_model.py)

### GPU batch checks

The EfficientNetV2-S diagnostics used identical 512-object Train and 2,203-object Selection memberships, 384 px, BF16, AdamW at 0.0001, weight decay 0.01, full tuning and one epoch. Training phase timings include batch loading and startup for that phase and have 0.1 s log resolution. The effective batch equals the microbatch for accumulation 1.

| Effective batch | Optimizer steps | Train samples/s | ICT run seconds | Sampled device MiB | Peak child RSS GiB | Independent macro F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 64 | 93.1 | 23.6 | 2,530 | 2.41 | 0.5958 |
| 16 | 32 | 106.7 | 21.7 | 4,622 | 2.41 | 0.5083 |
| 32 | 16 | 108.9 | 22.5 | 8,190 | 2.41 | 0.4140 |

Batch 32 added 3,568 MiB of peak device usage for about 2% higher training-phase throughput and a slower end-to-end run than batch 16. Batch 16 is the EfficientNetV2-S throughput option for a confirmation run. The lower macro F1 at larger batches coincided with fewer optimizer updates in the one-epoch diagnostic. Retain batch 8 as the quality starting point.

RF-DETR Small used the same 512 actual Train images at each batch, with full native Train exposure verified, and 128 images for checkpoint-time Selection. All arms used 512 px, BF16 mixed, AdamW at 0.0001, weight decay 0.0001, two workers and one epoch. The timed run includes setup, native validation and checkpoint writes. Train samples per ICT run second is an end-to-end throughput measure for these bounded checks.

| Effective batch | Optimizer steps | Train images per ICT run second | ICT run seconds | Sampled device MiB | Peak child RSS GiB | Independent mAP50:95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 128 | 16.8 | 30.6 | 3,250 | 3.27 | 0.7577 |
| 8 | 64 | 19.7 | 26.0 | 5,618 | 3.32 | 0.6948 |
| 16 | 32 | 20.6 | 24.9 | 10,376 | 3.45 | 0.5324 |

RF-DETR batch 8 improved end-to-end throughput by about 18% relative to batch 4. Batch 16 added 4,758 MiB for a further 4.5% throughput gain. The larger batches received fewer optimizer updates in the one-epoch diagnostic. The throughput option is batch 8. The validated quality starting point is batch 4.

GPU peaks are 250 ms device samples. Host peaks are the largest child RSS reported by the operating system. The host measure excludes concurrent summation across DataLoader workers. Measured batch diagnostic CPU time divided by launcher elapsed time averaged 1.36–1.60 cores. The normal ICT paths checked for finite loss and gradients. The diagnostics did not isolate DataLoader wait or expose numerical CUDA allocator peaks. The same classification and detection Train fingerprints held across each set of three diagnostics, and accumulation stayed at 1. Learning rates stayed fixed throughout.

All six diagnostics completed independent FP32 evaluation on the full family Selection. Both groups passed `ict compare --prepared`. These scores describe the bounded one-epoch resource experiments. The Step 7.1 quality baselines used substantially larger Train populations and two epochs.

| Batch diagnostic | Run ID | Independent Selection evaluation ID |
| --- | --- | --- |
| EfficientNetV2-S 8 | `6091eb77-d28b-4b5f-a413-be93d85c628a` | `e5c9dda2-62c9-4c14-842a-e950501b4eff` |
| EfficientNetV2-S 16 | `746fa3b4-84cb-4f1e-8ca9-e311bc598c54` | `7a584d75-6e32-4af0-a9b1-c2e75e8a4b9a` |
| EfficientNetV2-S 32 | `8bc18a8d-de3b-4516-8875-0c381f512e23` | `2da7e3ed-0b92-4a7b-9b84-07b7af994bad` |
| RF-DETR Small 4 | `d73ac93f-7f35-4ebc-a870-83bfa970353e` | `464196fe-8835-4c78-8bba-5b138f70011f` |
| RF-DETR Small 8 | `3fa588fc-e8ed-414b-af7b-ca6765d50df0` | `4136bc70-0d74-4fff-9281-4520600c5cf8` |
| RF-DETR Small 16 | `30f2ded7-fedd-40f1-81f2-f474af83cf86` | `662430b0-6ba2-4fc7-a435-150ee2ccfb55` |

### Step 7.3 starting profiles

The recommended budgets are provisional. Keep the existing protocol and pin the corresponding asset identity, Train exposure and Selection groups in each run. The full eligibility views contain 25,682 classification Train objects and 2,203 Selection objects, 22,267 detection Train images and 1,874 Selection images for `inspection_region`, and 19,019 eligible supplier normal anomaly Train objects with the 3,928-object anomaly Selection. Finalize the optimizer-step budgets and stopping rules before starting runs intended for formal model comparison.

| Candidate and asset | Input, tuning, batch × accumulation, precision and workers | Optimizer and starting budget | Selection checkpoint and storage planning |
| --- | --- | --- | --- |
| EfficientNetV2-S, `efficientnetv2-s` | 384 px, full, 8 × 1 BF16 and 2 workers. Confirm batch 16 if using it with the full exposure. | AdamW 0.0001, weight decay 0.01, cosine, 8 epochs maximum with patience 2. | Macro F1. About 233 MiB per checkpoint. Plan 1 GiB per run. At batch 8 this is about 3,211 steps per full epoch. |
| RF-DETR Small, `rf-detr-small` | 512 px, native transfer, 4 × 1 BF16 mixed and 2 workers. Confirm batch 8 with a controlled step budget. | AdamW 0.0001, weight decay 0.0001, cosine, 6 epochs maximum with patience 2. | mAP50:95. About 486 MiB per checkpoint. Plan 2 GiB per run for retained and transient checkpoints, plus the derived COCO manifest. Check actual native epoch exposure. |
| PatchCore, `patchcore-wrn50` | 224 px, fixed feature extractor, 8 × 1 FP32 and 2 workers. | One capped Fit on 1,024 supplier normals with a 1% coreset and nine neighbors. | Last bank, with AUROC and AP on Selection. About 142 MiB per checkpoint. Plan 0.5 GiB per run. Use the capped Pilot stage for this fit. |
| Dinomaly Small, `dinomaly-small` | 252 px, frozen encoder, 8 × 1 BF16 and 2 workers. | Start with the official StableAdamW parameters above, four full epochs and the native step schedule. Reconfirm time and step counts with the full Train population. | Fixed budget and last checkpoint. Record Selection AUROC and AP each epoch. About 317 MiB per checkpoint. Plan 1 GiB for the last checkpoint, replacement writes and evaluation. |

Access-gated candidates retain the checked-in profile templates. After approval, first measure DINOv3 at 256 px with frozen backbone, ConvNeXt V2 at 224 px with full tuning, both detectors at 512 px with their native transforms, and EfficientAD Small at 256 px with batch 1 and both verified assets. Use the common family Pilot populations, checkpoint metrics and two-epoch starting budgets. Full batch, precision, throughput, storage and stopping estimates for these candidates depend on their first Smoke and Pilot.

Step 7.3 can be prepared for the four measured models, including a capped PatchCore fit. A nine-candidate comparison needs the five blocked Pilots and predeclared model budgets. No Full Training was started in Step 7.2.

Focused Linux checks for weight staging, profile resolution, metrics and corrupt-prediction rejection passed 8/8. With a documentation-only diff, Python compilation, dependency checks and the unrelated CPU suite were outside the verification scope.

## Hardware-adaptive detector pilots

Run hardware checks in the Python environment that will execute the models. Use the local shell on Windows, Linux, WSL2 or macOS, an SSH session on a remote host, or a shell inside a provisioned container. Use paths visible there and mount input bundles and weight caches read-only where possible. The commands use existing packages, data, and weights. [Runtime guide](runtime.md)

## Check the execution host

```text
ict doctor --json
ict recommend --all --output outputs/pilots
ict recommend --model rt_detr --device cuda --image-size 640 --batch-size 2 --workers 0 --gradient-accumulation 4
```

`doctor` reports graphics inventory separately from PyTorch discovery and tensor execution. It reports host RAM, available RAM and free disk. For CUDA and ROCm, the current single-device adapters use the visible logical device 0, and the probe measures its total and free memory when the driver exposes those values. MPS uses shared system memory and can report PyTorch's recommended working-set limit. On Windows available RAM is physical memory reported by the OS. On Linux it uses `MemAvailable` and accounts for detectable cgroup v2 memory limits. On macOS it counts free and inactive pages where available.

`recommend` checks installed package versions, FP32 execution, the requested precision, and model-specific operators. It selects a probe-passing device by default and otherwise reports why the requested settings are blocked. All defaults are overridable. For the first pilot, FP32 isolates model and operator issues from mixed precision. FP16 and BF16 are offered only when the selected adapter exposes them and a small autocast forward and backward probe succeeds. An approved pilot tests actual detector execution, numerical stability, and throughput.

| Detector | Device paths in the adapter | Readiness checks beyond base tensor execution | Initial batch cap |
| --- | --- | --- | ---: |
| YOLO11n | CPU, CUDA, ROCm, MPS | FP32 NMS; FP16 only on CUDA or ROCm | 8 |
| Faster R-CNN MobileNetV3 | CPU, CUDA, ROCm | FP32 NMS and ROI Align backward; FP16 or native BF16 on CUDA or ROCm | 4 |
| RT-DETR R18 | CPU, CUDA, ROCm | Pinned Transformers and SciPy dependency metadata; FP16 or native BF16 on CUDA or ROCm | 4 |

The batch model uses fixed and per-image allowances, a 65% planning budget, and the configured resolution. It allows extra headroom for YOLO's larger native Validation batch and uses FP32 memory allowances across all precision modes. It recommends zero workers on CPU or MPS and at most two initially on an accelerator with enough host RAM and CPUs. Unknown free device memory starts at batch one. An estimate above 85% of measured available memory produces an actionable preflight failure. Real memory use also depends on image dimensions and decoding, proposal counts, optimizer state, and concurrent workloads. Resource reports identify measured free bytes separately from estimated requirements.

Faster R-CNN and RT-DETR support `--gradient-accumulation`. The nominal effective batch is `batch_size × gradient_accumulation`, with one step for a partial group at epoch end. This does not change activation memory per microbatch. Use the flag with an individual COCO model. YOLO keeps native warmup and accumulation, and its requested GPU worker count is an upper bound that the library may clamp. [Detector profiles](models.md)

## Prepare a bounded cohort

Use a reviewed group-aware bundle published with `ict integrity split --publish --export-detection`. A previously prepared real SMT smoke bundle also works. The parent must contain its sealed detection export and matching `manifest.csv`. [Dataset integrity and publication](dataset-integrity.md) · [Existing real SMT smoke bundle and official weight profiles](real-data-smoke-test.md)

```text
ict pilot prepare --bundle outputs/reviewed-split --out outputs/pilots/smt-01 --train-images 64 --val-images 32 --min-per-stratum 1 --seed 42
```

The limits are per split, up to 256 each, and the Train limit must be smaller than parent Train. The seeded sampler selects whole groups, first covering all five defect classes and background in each split and then filling within the budget. A multi-label image counts toward each of its represented classes. Whole-group selection can undershoot a limit. If the coverage heuristic cannot fit the requested groups, adjust the seed, limits or minimum. Only existing candidate images enter the pilot, with both parent and original assignments retained. The parent seal verification checks the integrity of all parent files, including any reserved Test bytes. Pilot selection, copying, model fitting and evaluation use only Train and Validation.

The destination must be fresh. Preparation copies the chosen YOLO and COCO data into a separate dataset, validates both formats, and seals the output. The result contains `cohort.json`, a membership `manifest.csv`, `detection/split_revision.json`, and validation reports. Preserve the parent revision and seed alongside the experiment.

## Preview, run and recover

Point the pilot at existing pretrained model YAML files and locally staged checkpoints. The weights manager checks path, architecture, library version, format and SHA-256. The pilot preserves the model profile's initialization, freezing and optimizer settings and resolves execution settings through the recommendation and any CLI overrides. All models use the cohort seed and the same image-size override. Default image size is 320, with a maximum of 1280. Batch size is capped at 32 and the Train count, and periodic checkpoints are disabled. The default is one epoch, with a hard maximum of three.

```text
ict pilot run --cohort outputs/pilots/smt-01 --config-dir profiles --all --device cpu --image-size 128 --batch-size 2 --dry-run
ict pilot run --cohort outputs/pilots/smt-01 --config-dir profiles --all --device cpu --image-size 128 --batch-size 2 --approve-train
```

Use `--model yolo`, `--model faster_rcnn` or `--model rt_detr` for an individual model. Review the preview's `checks_passed`, `issues`, `storage_ready`, scope, and checkpoint sources before authorizing training. The worker rechecks storage and pretrained files before running. Existing storage checks also protect private YOLO cache copies and atomic checkpoint writes by volume. The validated best checkpoint is evaluated on the same selected Validation cohort using shared COCO bbox AP and FP32 inference.

Each execution creates a fresh `attempts/<id>/`. The atomic `pilot.json` records status, options, scope, cohort provenance, and model results as they become available. For an interrupted model with a committed checkpoint, rerun with the same profile and epoch count, `--model`, `--resume-from <cohort>/attempts/<id>/training/<model>`, and fresh approval. Omitted adaptive options inherit the unfinished run's settings. The training runner verifies input, config, code, runtime and checkpoint fingerprints, then writes to a new attempt. To recover a failed Validation step after training completed, evaluate its completed checkpoint via `ict evaluate --split val` with the same dataset, device, image size and `--warmup 1`.

## Use the measurements

Use `ict training-data ablation --dry-run` for an offline comparison plan with pinned checkpoints and a shared Validation protocol. Pilot hardware findings can inform a detector's common base profile. Keep those settings fixed across that detector's ablation variants. [Controlled training experiments](training-optimization.md)

- The pilot summary includes preparation, adapter and Validation wall times, per-epoch training and native Validation metrics, and the shared Validation report path and metrics. Per-model `run.json` contains checkpoint hashes, transfer diagnostics, package versions, and code fingerprints.
- RAM is sampled process RSS at 100 ms intervals for the main process. CUDA and ROCm peaks describe the PyTorch allocator on the selected device. MPS allocation is sampled. Missing measurements are null or absent. Process reuse and other activity can affect measurements.
- Loader wait is host time blocked obtaining batches. Batch preparation is the adapter's timed host-side work and may overlap GPU transfers; Faster R-CNN's internal model transforms remain in model wall time. YOLO also reports loader setup, private input copy time, and generated cache bytes. Checkpoint logical sizes count each filename, even when best and last share storage.
- The next-settings record keeps the measured pilot settings or reduces the batch when the observed peak approaches the available budget. Recheck representative image sizes, box sizes, group coverage and longer-run throughput before increasing workload. Estimating production accuracy calls for a separately designed benchmark.

## Product model pilots

Use `ict multimodal train --dry-run` on the intended product execution host. It uses the existing operator and resource probes and checks the selected revision, frozen preprocessing, branch, and output volume. Start with a reviewed development cohort and a short fixed-epoch sensor MLP or RGB pilot after explicit approval. Compare the paired arms only after that pilot verifies finite losses, checkpoint publication, reload, and recovery on the target. Product CPU and accelerator checks here cover fixture contracts. Native fitting and accelerator performance remain pending. [Product runner and approval commands](multimodal-training.md)

## Verification

Run the lightweight suite before using the existing CPU backend fixtures. Real SMT training still requires explicit approval, and the real GPU acceptance case is an opt-in pilot on the selected target. Review free disk before running real backend cases. [Managed pytest artifacts and storage checks](artifact-management.md)

```text
python -m pytest -q -rs -m "not cpu_backend and not real_data_smoke"
python -m pytest -q -rs --ict-artifact-summary
```
