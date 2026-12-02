# GPU training pilots

## V2 Step 7.2 multi-model pilot

Step 7.2 used the existing PreparedDataset and Development Protocol on two RTX A5000 GPUs with one visible GPU per ICT process. The dataset identity is `c52466dac7f6ed7b08e1a355fc5b6001d973431d9f51c03246e81e8706bdeb96` and the protocol identity is `10c6c8c52b4f5c7c9faf6be2f621c5c3bed884f2321cfb674a448010cb5ba6ab`. The group assignment fingerprint is `dc98e517cfe0e70b7d16a1a7daa96679a9b76b7d22babc6008f4e4d7662c2666`. These are same-source Selection results. Supplier normal labels, incomplete background annotations and production-unit independence remain limitations. Verified Normal count was zero. Calibration, Policy and final Test were outside the experiment.

### Official asset decisions

Step 7.2 staged public assets for the approved internal research scope. The weight catalog retains the publisher terms, pins and current research review. Commercial deployment and redistribution eligibility remain open where indicated. [Asset registry](../src/ict_pipeline/models/pretrained_assets.json)

| Candidate | Asset | Step 7.2 disposition |
| --- | --- | --- |
| Dinomaly Small | `dinomaly-small` | Apache-2.0 DINOv2 encoder, previously verified against the publisher SHA-256 at 88,245,200 bytes. [DINOv2 Small card](https://huggingface.co/timm/vit_small_patch14_reg4_dinov2.lvd142m) |
| Faster R-CNN ResNet50-FPN V2 | `fasterrcnn-coco` | Public COCO_V1 checkpoint acquired. Matched TorchVision's `dd69338a` prefix and recorded full SHA-256. The checkpoint-specific commercial and redistribution terms remain unresolved. [TorchVision policy](https://raw.githubusercontent.com/pytorch/vision/v0.24.1/README.md) · [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) |
| YOLO26s | `yolo26-s` | Held at intake. Ultralytics' guidance explicitly includes internal R&D in its AGPL-3.0 project licensing or paid Enterprise requirement. ICT's public repository declares no project license and no Enterprise grant was established. [Ultralytics licensing](https://www.ultralytics.com/license) · [ICT licensing](licenses.md) |
| DINOv3 ViT-S/16 | `dinov3-small` | Held at intake. The catalog points to the public timm conversion under Meta's DINOv3 License. Meta's FAQ requires the licensee to accept the agreement before obtaining the models. Authorized acceptance for ICT was not established. [timm card](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) · [Meta license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) · [Meta access FAQ](https://github.com/facebookresearch/dinov3/issues/108) |
| ConvNeXt V2-Tiny | `convnextv2-tiny` | Verified publisher SHA-256 and used under CC BY-NC 4.0 for noncommercial research. [Weight card](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in1k) |
| EfficientAD Small | `efficientad-small`, `imagenette2` | Acquired the public Anomalib Teacher and fastai auxiliary archive. The CLI verified both archive pins and the extracted payloads. Only Imagenette Train was staged as an input. Teacher-specific and underlying-image rights remain unresolved. [Teacher terms discussion](https://github.com/open-edge-platform/anomalib/issues/3710) · [Imagenette](https://github.com/fastai/imagenette) |

The four new assets have immutable receipts in the Workspace. Faster R-CNN's locally computed SHA-256 was `dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf`. The EfficientAD Small Teacher payload SHA-256 was `a16ded54719674435576aee641152616a640dfc6dc2b83115dab6e226610ae7d` and the extracted Imagenette Train tree fingerprint was `aa644e8b845402292356fec8daeda6993db639e87fe22c4921f800b74a65548c`. The registry records the ConvNeXt and both auxiliary archive SHA-256 pins.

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

### Additional classification and detection Pilots

Both used two epochs, accumulation 1, two workers and native BF16 on one RTX A5000 per process. Faster R-CNN used a 512 px native transform and batch 4. ConvNeXt V2 used 224 px, full tuning and batch 8. Both passed official-weight preflight and a 32-member CUDA Smoke. The original classification and detection Train and Selection fingerprints above matched exactly. Independent evaluation reloaded each pinned best checkpoint with batch-1 FP32, and `ict compare --prepared` admitted both family comparisons.

| Classification | Macro F1 | Balanced accuracy | Macro AP | Defect recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| EfficientNetV2-S | 0.9325 | 0.9333 | 0.9763 | 0.9669 | 0.0431 |
| ConvNeXt V2-Tiny | 0.9334 | 0.9323 | 0.9743 | 0.9577 | 0.0265 |

ConvNeXt V2 had a macro F1 advantage of about 0.0009. It flagged 24/904 normals and missed 55/1,299 known defects versus 39 and 43 respectively for EfficientNetV2-S. ConvNeXt V2 recognized 230/277 misalignments and assigned 38 misalignments to normal. It predicted tombstone for 26/446 missing components, versus 7/446 with EfficientNetV2-S. Both classifiers remain candidates for the longer comparison.

| Detection | mAP50 | mAP50:95 | Localization recall | Average recall | Batch-1 FP32 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF-DETR Small | 0.9510 | 0.8434 | 0.9460 | 0.9399 | 15.36 ms |
| Faster R-CNN ResNet50-FPN V2 | 0.9615 | 0.7952 | 0.9763 | 0.8725 | 20.98 ms |

Faster R-CNN missed 93 of 3,928 annotated regions and produced 1,521 unmatched predictions at the shared 0.25 confidence and 0.50 IoU operating point. Its recall was 1,095/1,139 below 128 px, 2,116/2,147 from 128 up to 256 px and 624/642 at 256 px and above. Background annotation coverage remains unverified. RF-DETR led on mAP50:95 and average recall. Faster R-CNN led on mAP50 and localization recall at the fixed operating point.

### Dinomaly Small and anomaly comparison

Dinomaly Small passed CUDA BF16 Smoke `bf7eaaab-01cf-414b-a358-9fa9c2284f51` with 32 Train objects and 32 per Selection cohort, four optimizer steps and a verified checkpoint reload. The Pilot used the 252 px Anomalib Small profile, a frozen DINOv2 encoder and a trained bottleneck and decoder, batch 8, accumulation 1, two workers and two epochs. StableAdamW used LR 0.002, weight decay 0.0001 and warm cosine scheduling with 100 warmup steps, final LR 0.0002 and 128 planned and completed steps. Loss was finite and decreased from 0.3912 to 0.1971. The measured Train phases processed roughly 140 objects/s. ICT run time was 52.6 s, device peak was 1,172 MiB, peak child RSS was 2.31 GiB and the last checkpoint was 317.1 MiB. Batch-1 FP32 inference averaged 8.86 ms.

| Anomaly candidate | Overall AUROC / AP | Known defects AUROC / AP | Other defects AUROC / AP | Normal / known / other median scores |
| --- | ---: | ---: | ---: | --- |
| PatchCore 128 | 0.8007 / 0.8204 | 0.8111 / 0.7281 | 0.7872 / 0.6678 | 24.81 / 26.88 / 27.03 |
| PatchCore 512 | 0.8565 / 0.8711 | 0.8612 / 0.7955 | 0.8504 / 0.7558 | 23.31 / 25.60 / 25.75 |
| PatchCore 1,024 | 0.8804 / 0.8871 | 0.8862 / 0.8194 | 0.8729 / 0.7795 | 22.64 / 25.12 / 25.21 |
| Dinomaly Small 512 | 0.8073 / 0.8403 | 0.8232 / 0.7631 | 0.7866 / 0.6966 | 0.2119 / 0.2530 / 0.2496 |
| EfficientAD Small 512 | 0.5408 / 0.6399 | 0.5164 / 0.4619 | 0.5725 / 0.4985 | 0.6923 / 0.6687 / 0.6997 |

`ict compare --prepared` accepted all five anomaly evaluations under the common Selection population and metric protocol. At 512 objects PatchCore, Dinomaly and EfficientAD used the exact same Train fingerprint `d58383644015a965c8e3c928978a8579ba2709027e7c0c648a3ddd2cacab9eaf`. PatchCore led on both AUROC and AP at the common Train size. Input, initialization, fit strategy and precision differed. The 128- and 1,024-object PatchCore fits measure population scaling. The short Dinomaly and EfficientAD schedules are feasibility results.

EfficientAD used the official Small teacher at 256 px with batch 1, accumulation 1, FP32 and two workers for the PCB loader. Teacher channel statistics came from the 512 eligible Train objects. The student penalty drew 512 distinct Imagenette Train images per epoch. Native Adam used LR 0.0001 and weight decay 0.00001. StepLR decayed by 0.1 at step 972 of 1,024. Mean Train loss fell from 16.2055 to 12.6965. Known defect and supplier normal scores overlapped substantially after two epochs. At the common Train size PatchCore and Dinomaly both scored higher in all three cohort comparisons.

The saved `error_review` records the highest-scoring normals and lowest-scoring known and other defects. Among the 20 ranked examples per category, PatchCore 512 and Dinomaly Small shared 5 high-scoring supplier normals, 5 low-scoring known defects and 4 low-scoring other defects. PatchCore 512 and 1,024 shared 15, 11 and 11 cases respectively. The private artifacts preserve object and source references for review. Ground truth was preserved.

| New PCB Pilot | Run ID | Independent Selection evaluation ID |
| --- | --- | --- |
| Dinomaly Small 512 | `55b8ed73-e20b-4977-b159-248d4e0e125e` | `a37d5519-7048-463d-9bfe-263b9f8b6c96` |
| PatchCore 512 | `1957f472-9263-4102-8bb7-015fc11eca2f` | `7752a42f-f285-451b-9b95-79554e06899f` |
| PatchCore 1,024 | `bc4e7add-0cf2-47c1-b3c6-929a277b72c5` | `03ba05bf-4ad4-40f4-a217-e4ac642c5bb0` |

### Additional CUDA and artifact evidence

The training checkout was `a4cc3e3` with PyTorch 2.9.1+cu126. Each Smoke checkpoint reloaded on CUDA using its SHA-256 pin. The three Pilots exposed 1,024 optimizer steps each, with finite losses in both epochs. Independent Selection evaluations verified the training contract, matching populations, and the hashes of the selected checkpoint and prediction artifact.

| Candidate | CUDA Smoke run ID | PCB Pilot run ID | Independent Selection evaluation ID |
| --- | --- | --- | --- |
| ConvNeXt V2-Tiny | `61089db2-e2aa-4efc-b100-d19a6c94baa5` | `a31ff1dc-ae0d-4265-8470-fa352166dbd1` | `d18a7e29-efae-4f8f-bc4a-08b7fb69c71d` |
| Faster R-CNN ResNet50-FPN V2 | `096a8035-0743-492a-aeba-2236a96fbc5b` | `f9fedff8-f288-4660-8a84-8ff433558fc7` | `b0ab724c-a83c-43dd-b140-443172402a4d` |
| EfficientAD Small | `2acc6edc-82c2-4153-9ce3-97e0e00ef1c3` | `d30ca90b-e516-4f52-b83f-3e57ac7cbf37` | `c91cc53d-1f4b-479b-98ce-5626970a65d3` |

| Candidate | GPU | Smoke / Pilot peak MiB | ICT Pilot seconds | Peak child RSS GiB | Selected checkpoint MiB | Batch-1 FP32 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvNeXt V2-Tiny | 1 | 1,686 / 1,686 | 95.6 | 2.91 | 319.2 | 3.70 ms |
| Faster R-CNN ResNet50-FPN V2 | 0 | 2,760 / 2,884 | 264.9 | 2.31 | 330.4 | 20.98 ms |
| EfficientAD Small | 1 | 710 / 710 | 105.1 | 2.28 | 71.7 | 5.04 ms |

GPU peaks are sampled every 250 ms. Child RSS is the largest reported for one child and excludes a sum across concurrent loader workers. EfficientAD started on GPU 1 after ConvNeXt V2 released it. All Pilots stayed below the 19,500 MiB device budget. No larger batches were tested for these candidates.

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

The earlier Step 7.2 update passed eight focused Linux checks for weight staging, profile resolution, metrics and corrupt-prediction rejection. The additional Pilots reused those prior experiment artifacts. In this update, 52 Linux regression tests passed. The isolated classification DataLoader test timed out both on Linux at `a4cc3e3` and with the catalog changes, and passed on Windows. All four new asset receipts verified with the updated catalog. Compilation, dependency checks and local documentation links passed.

## V2 Step 7.3 nine-model training

Step 7.3 uses the Step 7.2 dataset and protocol pins. The full eligibility views contain 25,682 classification Train objects and 2,203 Selection objects, 22,267 detection Train images and 1,874 Selection images for `inspection_region`, and 19,019 eligible supplier-normal anomaly Train objects with 3,928 Selection objects. Calibration and Policy are isolated. Final Test is outside the experiment.

Each Run used one visible RTX A5000 with CUDA and the Linux PyTorch 2.9.1+cu126 environment. GPU peaks are sampled every 250 ms. Peak child RSS is the largest reported for one child. Independent evaluations use batch-1 FP32 and one warm-up call.

| Candidate and asset | Input, tuning, batch × accumulation, precision and workers | Optimizer and starting budget | Selection checkpoint and storage planning |
| --- | --- | --- | --- |
| EfficientNetV2-S, `efficientnetv2-s` | 384 px, full, 8 × 1 BF16 and 2 workers. | AdamW 0.0001, weight decay 0.01, cosine, 8 epochs maximum with patience 2. | Macro F1. About 233 MiB per checkpoint. Plan 1 GiB per run. At batch 8 this is about 3,211 steps per full epoch. |
| RF-DETR Small, `rf-detr-small` | 512 px, native transfer, 4 × 1 BF16 mixed and 2 workers. | AdamW 0.0001, weight decay 0.0001, cosine, 6 epochs maximum with patience 2. | mAP50:95. About 486 MiB per checkpoint. Plan 2 GiB per run for retained and transient checkpoints, plus the derived COCO manifest. |
| PatchCore, `patchcore-wrn50` | 224 px, fixed feature extractor, 8 × 1 FP32 and 2 workers. | Fit across all eligible Train normals. Use deterministic shards of up to 64 loader batches and a 1% native coreset per shard. | Merge coreset rows into a single bank with nine neighbors. Use the last bank for Selection AUROC and AP. |
| Dinomaly Small, `dinomaly-small` | 252 px, frozen encoder, 8 × 1 BF16 and 2 workers. | Start with the official StableAdamW parameters above, four full epochs and the native step schedule. Reconfirm time and step counts with the full Train population. | Fixed budget and last checkpoint. Record Selection AUROC and AP each epoch. About 317 MiB per checkpoint. Plan 1 GiB for the last checkpoint, replacement writes and evaluation. |
| ConvNeXt V2-Tiny, `convnextv2-tiny` | 224 px, full, 8 × 1 BF16 and 2 workers. | AdamW 0.0001, weight decay 0.01, cosine, up to 8 epochs with patience 2. About 3,211 steps per full epoch. | Macro F1 and per-class recall. About 319 MiB per checkpoint. Plan 2 GiB per run. |
| Faster R-CNN ResNet50-FPN V2, `fasterrcnn-coco` | 512 px, native transfer, 4 × 1 BF16 and 2 workers. | SGD 0.005, momentum 0.9, weight decay 0.0005, cosine, up to 6 epochs with patience 2. About 5,567 steps per full epoch. | mAP50:95. About 330 MiB per checkpoint. Plan 2 GiB per run. |
| EfficientAD Small, `efficientad-small` and `imagenette2` | 256 px, frozen Teacher, 1 × 1 FP32 and 2 PCB workers. | Native Adam and StepLR for two full epochs, 38,038 updates. Recompute teacher statistics from eligible Train normals. | Last checkpoint. Record Selection overall, known and other AUROC and AP. |
| YOLO26s, `yolo26-s` | 512 px with batch 4. Validate BF16 or FP32 on CUDA. | Two Pilot epochs on 2,048 Train images, then up to six full epochs after a successful Pilot and Selection evaluation. | mAP50:95. Preserve NMS-free inference and verify publisher SHA-256 before loading the native checkpoint. |
| DINOv3 ViT-S/16, `dinov3-small` | Start with the frozen-encoder Pilot. Validate BF16 and batch on CUDA. Use 224 or 384 px for Full Training, both divisible by 16. | Two Pilot epochs on 4,096 Train objects, then up to eight full epochs. Choose tuning from Selection, stability and resources. | Macro F1. Verify the publisher SHA-256, encoder transfer and six-class head. |

The [Full profiles](../configs/training/full/) for staged assets use the existing ICT weights and training CLI. The two pending candidates use their Pilot templates once publisher requirements are satisfied. YOLO26s needs an established AGPL-3.0 or Enterprise licensing basis for ICT. DINOv3 needs authorized Meta license acceptance and access confirmation. [Ultralytics research licensing](https://www.ultralytics.com/license) · [Meta access FAQ](https://github.com/facebookresearch/dinov3/issues/108)

PatchCore's optional sharding bounds the retained embedding rows and the per-shard projection and sampling workspace. Shard samples are moved to host memory until the banks are merged. This changes coreset selection to cover contiguous Train shards and rounds the sample count down within each shard. Prediction uses the same PatchCore bank and scorer. Unsharded profiles retain global sampling.

The selected batches and precisions reuse successful CUDA runs. EfficientNetV2-S and RF-DETR retain the batches used in their quality Pilots. In EfficientAD's Pilot, the student–teacher term fell from 15.074 to 11.736 and the autoencoder term fell from 1.121 to 0.918. The student–autoencoder term rose from 0.011 to 0.042. The low Selection AUROC coexisted with finite, falling total loss. The expanded run checks how scores change with the full Train cohort and a longer optimizer schedule while holding the 256 px input, teacher, auxiliary preprocessing and FP32 path fixed.

### Step 7.3 completion report

| Model | Official assets | CUDA Smoke | Pilot | Full Training or expanded Fit | Independent Full Selection |
| --- | --- | --- | --- | --- | --- |
| EfficientNetV2-S | Verified | Passed | Complete | Full complete | Complete |
| ConvNeXt V2-Tiny | Verified | Passed | Complete | Full complete | Complete |
| DINOv3 ViT-S/16 | Blocked on Meta acceptance and access | Pending | Pending | Blocked | Pending |
| RF-DETR Small | Verified | Passed | Complete | Full complete | Complete |
| Faster R-CNN ResNet50-FPN V2 | Verified | Passed | Complete | Full complete | Complete |
| YOLO26s | Blocked on licensing basis | Pending | Pending | Blocked | Pending |
| PatchCore | Verified | Passed, including sharded CUDA Smoke and reload | Complete | Expanded Fit complete | Complete |
| Dinomaly Small | Verified | Passed | Complete | Expanded training complete | Complete |
| EfficientAD Small | Teacher and Imagenette Train verified | Passed | Complete | Expanded training complete | Complete |

Both classifier evaluations used the same 2,203 Selection objects and the same raw FP32 metric protocol. ConvNeXt caught 1,277 of 1,299 defects and flagged 19 of 904 supplier normals. EfficientNet caught 1,275 defects and flagged 14 normals.

| Classification | Macro F1 | Defect recall | FNR | FPR | FP32 batch-1 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| EfficientNetV2-S | 0.9682 | 0.9815 | 0.0185 | 0.0155 | 7.05 ms |
| ConvNeXt V2-Tiny | 0.9689 | 0.9831 | 0.0169 | 0.0210 | 3.83 ms |

EfficientNetV2-S stopped at epoch 7 after 22,477 optimizer steps on 25,682 Train objects per epoch. Epoch 5 supplied the selected checkpoint. Full Training took 1,840.2 s and peaked at 2,626 MiB of sampled VRAM and 2.37 GiB peak child RSS. The run ID is `cae8e4a9-db75-4246-9cef-2fa9ce926de4` and the evaluation ID is `aa61ec5b-37ed-4a6f-a408-471dcf348429`.

ConvNeXt V2-Tiny ran eight epochs and 25,688 steps on the same Train population and selected epoch 8. Full Training took 1,851.5 s and peaked at 1,702 MiB of sampled VRAM and 2.67 GiB peak child RSS. The run ID is `c85effaa-3862-4aed-b001-c81c73bf4cad` and the evaluation ID is `c219f99b-6557-4c99-afd5-2aafb7c8e31f`.

The two `inspection_region` detectors each ran six epochs with 22,267 Train images and 5,567 optimizer steps per epoch. Their independent evaluations used the same 1,874 Selection images and 3,928 annotated regions. Misses use confidence 0.25 and IoU 0.50.

| Detection | mAP50:95 | Localization recall | Average recall | Missed regions | FP32 batch-1 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF-DETR Small | 0.9188 | 0.9723 | 0.9589 | 109 | 15.14 ms |
| Faster R-CNN ResNet50-FPN V2 | 0.8887 | 0.9824 | 0.9200 | 69 | 21.01 ms |

RF-DETR Full Training took 3,887.8 s and peaked at 3,250 MiB sampled VRAM and 3.77 GiB peak child RSS. The run ID is `b8597e53-14a2-4ea2-8553-07e56d734bcf` and the evaluation ID is `a84083f7-82d4-492b-80bc-1153448e9eeb`.

Faster R-CNN initially hit Pilot-only validation in `ict weights profile`. The successful run combined the verified asset metadata with the same uncapped settings. Full Training took 4,419.8 s and peaked at 2,696 MiB sampled VRAM and 2.33 GiB peak child RSS. The run ID is `106d1930-2dea-486c-b748-82dbe67a25df` and the evaluation ID is `44ffa6c9-db2c-4a3d-a1c2-e58234ae8f72`.

PatchCore's sharded CUDA Smoke processed 32 Train objects into 25,088 embedding rows and retained 250 rows from two shards. The reloaded checkpoint produced a finite CUDA prediction. The Smoke peaked at 664 MiB sampled VRAM. Its run ID is `d0a74bbe-f94f-42ba-ab7c-4300d4802230`.

The expanded PatchCore Fit processed 19,019 Train objects into 14,910,896 embedding rows and retained 149,091 rows from 38 shards. The tensor bank occupies 916,015,104 bytes. Fit and checkpoint-time Selection took 524.9 s, peaking at 6,184 MiB sampled VRAM and 3.46 GiB peak child RSS. Independent batch-1 FP32 predictor latency averaged 46.77 ms. The run ID is `5ba1a9cc-baba-45ed-a3dc-c99f03cda5dc` and the evaluation ID is `d8f694c2-8a06-42e7-b1f0-f7538654a5ad`.

The anomaly evaluations share 3,928 Selection objects with 1,631 supplier normals, 1,299 known defects and 998 other defects.

| Anomaly detection | Overall AUROC / AP | Known vs normal AUROC / AP | Other vs normal AUROC / AP |
| --- | ---: | ---: | ---: |
| PatchCore | 0.9449 / 0.9477 | 0.9477 / 0.9131 | 0.9413 / 0.8900 |
| Dinomaly Small | 0.9010 / 0.9203 | 0.9155 / 0.8848 | 0.8822 / 0.8250 |
| EfficientAD Small | 0.5639 / 0.6624 | 0.5210 / 0.4635 | 0.6196 / 0.5555 |

Dinomaly trained on 19,019 objects per epoch for four epochs and 9,512 optimizer steps. Training took 667.9 s and peaked at 1,244 MiB sampled VRAM and 2.32 GiB peak child RSS. Batch-1 FP32 predictor latency averaged 8.17 ms. The run ID is `81c204f7-e7d4-4ed7-abeb-945213d59153` and the evaluation ID is `c899322a-5829-47cc-9ec8-930fdcfd49c5`.

EfficientAD trained on 19,019 objects per epoch for two epochs and 38,038 optimizer steps. Each epoch drew 19,019 auxiliary samples from 9,469 distinct Imagenette Train images. Mean loss fell from 6.459 to 3.773 while the student–autoencoder term rose from 0.066 to 0.102. The known-defect AUROC remained near 0.5. Training took 1,575.3 s and peaked at 710 MiB sampled VRAM and 2.33 GiB peak child RSS. Batch-1 FP32 predictor latency averaged 4.98 ms. The run ID is `e21cdc40-ce0e-495b-9391-5f1d97bf4ce8` and the evaluation ID is `fa9b0d76-d30a-487c-bd44-645628b5747d`.

The Step 8 inventory covers all 27 candidate combinations. The Architecture D verifier accepted 12 raw research composition configs with a shared Train and Selection protocol and zero Calibration and Policy exposure. The two asset access blockers affect 15 combinations. Verified checkpoints, evaluation fingerprints, exact cohort matches, runtime records and composition receipts are retained in the private training Workspace.

**Passed** on Windows for 31 initial regression checks and five focused profile checks. **Passed** on Linux for 26 initial regression checks and five focused profile checks. Seven independent evaluation verifications, three family comparison contracts, 12 composition verifications, compilation, dependency checks and local documentation links passed. **Not run** for the YOLO26s and DINOv3 CUDA, Pilot and Full stages pending publisher requirements.

### Step 7.3 multi-scale comparison

The comparison covers 19 candidates across the nine model families. The previous seven Full Training or Expanded Fit runs above supply the existing-scale results. The comparison reuses the same PreparedDataset and Development Protocol pins. Train and Selection have their original roles. Calibration and Policy remain isolated, and Final Test remains closed.

Each Pilot ran two epochs. Classification retained 4,096 Train objects and 2,203 Selection objects. Detection retained 2,048 Train images and 1,874 Selection images for `inspection_region`. Anomaly retained 512 supplier-normal Train objects and all 3,928 Selection objects. Smoke used 32 Train inputs per run. It checked finite loss, optimizer steps and checkpoint publication on CUDA. Independent Selection used the published checkpoint SHA-256, one warmup and FP32 batch-1 prediction.

#### Candidate inventory

| Family | Candidate | Official asset | CUDA Smoke | Pilot and independent Selection | Full Training or expanded Fit and independent Selection |
| --- | --- | --- | --- | --- | --- |
| Classification | EfficientNetV2-S | Verified | Passed | Reused | Reused |
| Classification | EfficientNetV2-M | Verified | Passed | Complete | Complete |
| Classification | ConvNeXt V2-Tiny | Verified | Passed | Reused | Reused |
| Classification | ConvNeXt V2-Base | Verified | Passed | Complete | Not selected |
| Classification | DINOv3 ViT-S/16 | Meta access required | Not run | Not run | Not run |
| Classification | DINOv3 ViT-B/16 | Meta access required | Not run | Not run | Not run |
| Classification | DINOv3 ViT-L/16 | Meta access required | Not run | Not run | Not run |
| Detection | Faster R-CNN ResNet50-FPN V2 | Verified | Passed | Reused | Reused |
| Detection | RF-DETR Small | Verified | Passed | Reused | Reused |
| Detection | RF-DETR Medium | Verified | Passed at 512 and 576 px | Both resolutions complete | Not selected |
| Detection | RF-DETR Large | Verified | Passed at 512 and 704 px | Both resolutions complete | Complete at 512 px |
| Detection | YOLO26s | Licensing basis required | Not run | Not run | Not run |
| Detection | YOLO26m | Licensing basis required | Not run | Not run | Not run |
| Detection | YOLO26l | Licensing basis required | Not run | Not run | Not run |
| Anomaly | PatchCore Wide ResNet-50-2 | Verified | Passed | Reused | Sharded Fit reused |
| Anomaly | Dinomaly Small | Verified | Passed | Reused | Reused |
| Anomaly | Dinomaly Base | Verified | Passed in BF16 and FP32 | Complete | Complete in FP32 |
| Anomaly | EfficientAD Small | Verified | Passed | Reused | Reused |
| Anomaly | EfficientAD Medium | Verified | Passed | Complete | Not selected |

Meta's official ViT-S/B/L weight URLs each returned HTTP 401 without authorized access. The catalog retains the publisher license and the pinned timm conversion identities for the three sizes. YOLO26s/m/l have official release pins. The project's AGPL-3.0 or Enterprise licensing basis remains unresolved. No checkpoint was acquired or loaded for these six conditional candidates. [Meta DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) · [Ultralytics license](https://www.ultralytics.com/license)

#### Asset and initialization contracts

RF-DETR uses `RFDETRMedium` with native 576 px and `RFDETRLarge` with native 704 px under RF-DETR 1.12.1. The Large asset is `rf-detr-large-2026.pth`. For common-resolution training, ICT validates the checkpoint's native position grid and applies the backend's bicubic interpolation before the same strict tensor transfer. Both scales use a one-class inspection head with a separate no-object slot. The source COCO layers for class prediction are reset. The 512 px paths use newly trained models at that resolution. [Roboflow detection variants](https://rfdetr.roboflow.com/latest/learn/run/detection/)

The EfficientNetV2-M profile uses 384 px to hold the PCB scale constant against S. TorchVision's M weights specify a 480 px ImageNet reference. ConvNeXt V2-Base uses the timm ImageNet-1K model at 224 px, matching Tiny. Both CNNs replace the source head with six ICT classes, then tune the full model. Dinomaly Base retains the 252 px frozen register-token DINOv2 ViT-B/14 and trains the bottleneck and decoder. EfficientAD Medium retains 256 px, freezes the Medium teacher, trains the Medium student and autoencoder, and reuses the same verified Imagenette Train tree. The Medium teacher was staged from the existing publisher ZIP. The 384-channel teacher and 768-channel student use the official Medium PDN layout. [TorchVision EfficientNetV2-M](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_v2_m.html) · [timm ConvNeXt V2-Base](https://huggingface.co/timm/convnextv2_base.fcmae_ft_in1k) · [Anomalib EfficientAD release](https://github.com/open-edge-platform/anomalib/releases/tag/efficientad_pretrained_weights)

All experiments used independent single-GPU processes on Linux with PyTorch 2.9.1+cu126 and two RTX A5000 cards. The original seven result directories and checkpoint receipts were reused. PatchCore's expanded Fit retained 149,091 representatives from 38 shard-local coresets over 19,019 normals. Each shard selected representatives from its own embeddings before concatenation. A global coreset selects against the combined embedding population. The reported Fit is the sharded algorithm.

Verified payload SHA-256 values are recorded in the Workspace receipts. The repository catalog retains the full publisher pins and immutable asset identities. Parameter counts include the ICT head. Initialization validated 1,120 EfficientNet tensors, 380 ConvNeXt tensors, 175 Dinomaly encoder tensors and 12 EfficientAD teacher tensors. Each RF-DETR transfer retained 481 tensors, reset 28 classification tensors and supplied the backend's empty keypoint mask buffer. [Official asset catalog](../src/ict_pipeline/models/pretrained_assets.json)

| Candidate | Verified payload format | Local SHA-256 prefix | ICT parameters / trainable |
| --- | --- | --- | --- |
| EfficientNetV2-M | TorchVision state dict | `dc08266a3779` | 52,866,042 / 52,866,042 |
| ConvNeXt V2-Base | timm safetensors | `ec152f1e375e` | 87,698,950 / 87,698,950 |
| RF-DETR Medium 576 | Roboflow COCO state dict | `749ff6071828` | 33,367,236 / 33,367,236 |
| RF-DETR Large 704 | Roboflow 2026 COCO state dict | `0f4e20e19a99` | 33,612,996 / 33,612,996 |
| Dinomaly Base | timm safetensors | `c24ecfb4a1d8` | 147,118,080 / 61,390,848 |
| EfficientAD Medium | Anomalib ZIP teacher state dict | `f7356663c8e0` | 20,739,204 / 12,712,580 |

At 512 px, both RF-DETR Medium and Large have 33,262,788 ICT parameters and the same resolved architecture settings. The official initialization, including its learned weights and original position grid, still differs. The native profiles add position-grid parameters and have different input costs. The original 704 px Large run recorded the generic candidate filename in its summary field. Its pinned initialization origin, fingerprint and successful tensor transfer identify the 2026 release. The final adapter records that release filename in both the candidate field and initialization metadata.

#### Pilot Selection results

The Step 7.1 and 7.2 baseline reports were reused. The Train and Selection fingerprints match the corresponding new Pilots. Classification compares the raw six-class argmax. Detection uses confidence 0.25, IoU 0.50 and the same 1,139 small regions whose shorter original-image box side is below 128 px. Anomaly compares raw scores on the same 1,631 supplier normals, 1,299 known defects and 998 other defects. Latency is the mean FP32 batch-1 predictor call on the RTX A5000, including preprocessing and transfer.

| Classification Pilot | Macro F1 | Defect recall | FNR | Normal FPR | Misalignment recall | FP32 latency |
| --- | --- | --- | --- | --- | --- | --- |
| EfficientNetV2-S | 0.9325 | 0.9669 | 0.0331 | 0.0431 | 0.8412 | 7.15 ms |
| EfficientNetV2-M | 0.9399 | 0.9684 | 0.0316 | 0.0376 | 0.8448 | 9.47 ms |
| ConvNeXt V2-Tiny | 0.9334 | 0.9577 | 0.0423 | 0.0265 | 0.8303 | 3.70 ms |
| ConvNeXt V2-Base | 0.9244 | 0.9677 | 0.0323 | 0.0465 | 0.8123 | 7.32 ms |

| Detection Pilot | mAP50:95 | Localization recall | Missed regions | Small-region hits / total | FP32 latency |
| --- | --- | --- | --- | --- | --- |
| RF-DETR Small | 0.8434 | 0.9460 | 212 | 1047 / 1139 | 15.36 ms |
| RF-DETR Medium 576 | 0.8408 | 0.9463 | 211 | 1039 / 1139 | 17.63 ms |
| RF-DETR Medium 512 | 0.8468 | 0.9496 | 198 | 1053 / 1139 | 15.99 ms |
| RF-DETR Large 704 | 0.8452 | 0.9514 | 191 | 1055 / 1139 | 23.23 ms |
| RF-DETR Large 512 | 0.8501 | 0.9524 | 187 | 1061 / 1139 | 15.78 ms |

| Anomaly Pilot | Pooled AUROC / AP | Known vs normal AUROC / AP | Other vs normal AUROC / AP | FP32 latency |
| --- | --- | --- | --- | --- |
| Dinomaly Small | 0.8073 / 0.8403 | 0.8232 / 0.7631 | 0.7866 / 0.6966 | 8.86 ms |
| Dinomaly Base | 0.8212 / 0.8565 | 0.8391 / 0.7887 | 0.7979 / 0.7225 | 16.59 ms |
| EfficientAD Small | 0.5408 / 0.6399 | 0.5164 / 0.4619 | 0.5725 / 0.4985 | 5.04 ms |
| EfficientAD Medium | 0.5760 / 0.6688 | 0.5625 / 0.5066 | 0.5935 / 0.5178 | 10.09 ms |

Large at 512 px reduced misses by 25 compared with Small and detected 14 additional small regions. At native 704 px, Large reduced misses by 21 with about 51% higher latency than Small. A descriptive paired bootstrap over Selection groups (2,000 resamples, seed 42) gave overall recall-change intervals of +0.15 to +1.12 percentage points at 512 px and +0.08 to +1.00 at 704 px. Small-region intervals were 0.00 to +2.43 and -0.44 to +1.84 points, respectively. The nominal 512 px Medium gain was +0.36 points overall with an interval of -0.13 to +0.85 points. These are same-source single-seed comparisons. They include the upstream checkpoint differences.

#### CUDA and resource measurements

All eight Smoke and Pilot profiles completed their finite-loss and checkpoint gates. Smoke reloads used the recorded SHA-256 in the supported predictor. Independent Pilot evaluations reloaded the selected checkpoints on CUDA. Every Pilot held accumulation at 1. RSS is the peak for an individual child process and VRAM is the peak from 250 ms device samples. Train inputs/s divides Train inputs processed across completed epochs by ICT fit time, including Selection and checkpoint time. Artifact size is the selected full checkpoint, including its training state.

| Profile | Precision / effective batch | Smoke steps | Pilot steps | Peak GPU MiB Smoke / Pilot | Pilot RSS GiB | Pilot s | Train inputs/s | Checkpoint MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EfficientNetV2-M | BF16 / 8 | 4 | 1024 | 4182 / 4391 | 3.78 | 139.8 | 58.6 | 607.0 |
| ConvNeXt V2-Base | BF16 / 8 | 4 | 1024 | 3562 / 3562 | 4.15 | 125.0 | 65.5 | 1004.0 |
| RF-DETR Medium 576 | BF16 / 4 | 8 | 1024 | 3920 / 3920 | 3.72 | 245.2 | 16.7 | 509.9 |
| RF-DETR Medium 512 | BF16 / 4 | 8 | 1024 | 3530 / 3530 | 3.71 | 227.9 | 18.0 | 508.4 |
| RF-DETR Large 704 | BF16 / 4 | 8 | 1024 | 4560 / 4608 | 3.77 | 286.8 | 14.3 | 513.7 |
| RF-DETR Large 512 | BF16 / 4 | 8 | 1024 | 3530 / 3530 | 3.67 | 228.1 | 18.0 | 508.4 |
| Dinomaly Base | BF16 / 8 | 4 | 128 | 2800 / 2800 | 2.29 | 116.8 | 8.8 | 1264.0 |
| EfficientAD Medium | FP32 / 1 | 32 | 1024 | 1118 / 1325 | 2.30 | 172.6 | 5.9 | 176.2 |

| Profile | Smoke run | Pilot run | Independent Selection |
| --- | --- | --- | --- |
| EfficientNetV2-M | `cc537559-5593-499d-9405-6f6df09955d3` | `9c2dd34a-55c2-47bb-9e0d-acdc42e6de4d` | `d7ff256f-0c64-4676-af0c-cee8045bbc9c` |
| ConvNeXt V2-Base | `5c8d0326-19c9-4b18-b469-e4f6c090216a` | `0f7f8112-e6a6-43e4-b41a-f931f5c501df` | `0d666509-b70f-4ee8-90e5-ce5157978209` |
| RF-DETR Medium 576 | `56c94938-5719-4931-b688-e9d6d4336071` | `b29de693-1dd2-457e-934f-90228c4848d5` | `19571855-b9d7-467b-a67e-407e99459f8c` |
| RF-DETR Medium 512 | `f00c9f38-2d3b-4a52-b9d4-e0fe51446bb2` | `a68784bc-505f-4b2a-a152-c729f5af9a57` | `28c9867e-f78a-4c54-af84-c672b0f20e18` |
| RF-DETR Large 704 | `f629b11d-85cf-4579-a4e3-051634dfc880` | `190a1a59-5c9e-46e1-b994-c9a682f61166` | `00d7b0d8-ea22-4e52-8731-abe1ea0613c9` |
| RF-DETR Large 512 | `fbbe847c-164d-4c4a-a182-1aa99c1394b1` | `1a7c8b78-cc71-4ab3-beba-813d3bd7761c` | `691dd311-0271-4955-9b8a-da94cac9c44b` |
| Dinomaly Base | `63879af7-f455-4c7c-a216-592e921dd9a7` | `7105fe04-f0d7-4a2d-9fb5-b7b69743d60f` | `cd2f7fb1-9b24-47bc-bfe8-cfbb9e3531c6` |
| EfficientAD Medium | `7ef14500-1548-4d9d-be6d-83d67747b170` | `403c5a8e-7d4e-4697-9871-beb8315a901d` | `5438566a-e6f9-470d-a176-1cc09228861d` |

#### Full Training selection

EfficientNetV2-M advanced after macro F1 improved by 0.0074 and both defect FNR and normal FPR fell at the same 384 px and 1,024 Pilot optimizer steps. The Full profile uses all 25,682 eligible Train objects and four planned epochs at BF16 batch 8. The historical S Full checkpoint came from a longer training schedule.

Dinomaly Base advanced after pooled, known-defect and other-defect AUROC and AP all increased on the same 512 normals and 128 optimizer steps. The expanded Full profile uses 19,019 normals and four epochs. The BF16 Full attempt stopped during epoch 2 with a non-finite loss and retained a verified epoch-one checkpoint and the failure record. The FP32 retry began from the same official encoder after its own CUDA Smoke and pinned reload. Its precision differs from the historic Small run.

RF-DETR Large advanced at 512 px, where it had the lowest misses, best small-region recall and highest mAP of the detector Pilots. Large at 704 px offered a smaller improvement in misses at higher latency. The Full profile is a one-epoch full-data confirmation pass on all 22,267 eligible Train images at BF16 batch 4. The prior Small and Faster R-CNN runs used six epochs.

The Medium detector's modest 512 px gain and worse native-size AP gave priority to Large. ConvNeXt V2-Base reduced binary FNR relative to Tiny, with weaker macro F1 and misalignment recall and higher normal FPR and latency. EfficientAD Medium improved pooled AUROC/AP to 0.5760/0.6688 and roughly doubled latency. Both families retain their longer-run opportunity as open. Neither pilot justified a separate Full run in this comparison.

#### Additional Full Selection results

EfficientNetV2-M stopped after epoch 3 with 9,633 steps and selected epoch 1 by macro F1. On the same 2,203 Selection crops it scored macro F1 0.9589, defect recall 0.9792, FNR 0.0208, normal FPR 0.0265 and misalignment recall 248/277 (0.8953). The FP32 predictor averaged 9.52 ms. Existing Full S and Tiny have higher macro F1 and defect recall under their longer schedules and retain their Step 8 places. M's Full run and independent evaluation are `f464398b-9fc5-4b29-ab1b-ef652f036063` and `d7b20cdd-be81-46ba-b842-50928ba9d93d`.

RF-DETR Large completed 5,567 steps on the 512 px full-data pass. On the same 1,874 Selection images it scored mAP50:95 0.9080, localization recall 0.9789, 83 misses and 1,088/1,139 small-region hits. RF-DETR Small's six-epoch run had higher AP (0.9188) and 109 misses with 1,077 small-region hits. Faster R-CNN's six-epoch run had 69 misses and 1,096 small-region hits. Large averaged 15.96 ms, compared with 15.14 ms for Small and 21.01 ms for Faster R-CNN. The Large run and independent evaluation are `6c48ea9b-41e3-487a-8f34-2fa2b6325340` and `61b153c7-a02c-4c4d-8bcb-d7f5fad436bc`.

Dinomaly Base completed four FP32 epochs and 9,512 optimizer steps. The epoch-four checkpoint achieved pooled AUROC/AP 0.9228/0.9367, known-defect AUROC/AP 0.9333/0.9081 and other-defect AUROC/AP 0.9092/0.8558. It improved on the existing Dinomaly Small Full result of 0.9010/0.9203 pooled at the cost of roughly twice the batch-1 latency (16.70 ms versus 8.17 ms). Sharded PatchCore achieved 0.9449/0.9477 pooled at 46.77 ms. The FP32 Base Smoke is `234f56af-ae81-4a7e-965b-dd8924c52e7b`. The Full run and independent evaluation are `935d580e-8098-4751-af5f-8b6a61281bd5` and `8fb26c73-61a1-414f-aa16-3b3d07d69203`. The failed BF16 run is retained as `24d441f4-8424-42ac-9c7e-4e4c687e76b0`.

| Full run | Precision / effective batch | Epochs | Optimizer steps | Peak GPU MiB | Peak RSS GiB | ICT fit s | Train inputs/s | Checkpoint MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dinomaly Base | FP32 / 8 | 4 | 9,512 | 3,514 | 2.19 | 1777.8 | 42.8 | 1264.0 |
| EfficientNetV2-M | BF16 / 8 | 3 | 9,633 | 4,184 | 3.20 | 1072.7 | 71.8 | 607.0 |
| RF-DETR Large 512 | BF16 / 4 | 1 | 5,567 | 3,530 | 3.59 | 686.1 | 32.5 | 508.4 |

#### Step 8 composition candidates

- **RF-DETR Large 512 + EfficientNetV2-S + Sharded PatchCore** for the balance of region coverage, low classification normal FPR and the strongest pooled anomaly ranking.
- **RF-DETR Large 512 + ConvNeXt V2-Tiny + Sharded PatchCore** for higher defect recall and lower classifier latency. The ConvNeXt weights retain the noncommercial research condition.
- **RF-DETR Large 512 + EfficientNetV2-S + Dinomaly Base** for lower anomaly latency with a smaller AUROC/AP trade-off than Dinomaly Small.
- **Faster R-CNN ResNet50-FPN V2 + ConvNeXt V2-Tiny + Sharded PatchCore** as the previously verified higher-localization-recall alternative. The existing RF-DETR Small composition remains the higher-AP reference.

The composition verifier accepted all three new pinned bindings and their common Train and Selection provenance. These are research candidates for composed evaluation. The table metrics describe the separate model evaluations. The detection, classifier and anomaly metrics each retain their own contract.

#### Verification and source control

**Passed** on Windows and Linux for 31 focused checks each. The broader Windows CPU checks recorded 44 passed and two deselected. Compilation, dependency checks, asset receipts, checkpoint reloads, eight Pilot Selection evaluations, three additional Full Selection evaluations and their family comparisons passed. The seven previous Full checkpoints and evaluation artifacts verified with the current registry. Three new Step 8 composition bindings verified. The full fits share the exact Train and Selection cohort fingerprints with their previous family counterparts.

**Failed and recovered** for the first RF-DETR Medium 512 px initialization, which exposed the original source-grid mismatch, and for the Dinomaly Base BF16 Full attempt. The corrected 512 px transfer and the new FP32 Full run passed their own CUDA and Selection checks. **Not run** for the six publisher-blocked candidates, Full runs for the three unselected scales, Calibration, Policy and Final Test.

The model-scale implementation was committed and pushed as `e3a62b7` on `refactor/image-only-v2`. The initial Dinomaly Base and RF-DETR Medium 576 px runs used the existing supported adapters. Run-level code fingerprints distinguish the successive source snapshots used during the comparison. The report and 512 px Large Full profile follow in a docs and configuration commit. Only tracked source, profiles, tests and documentation were included in the Git changes.

### Step 7.3 YOLO26 and DINOv3 follow-up

The follow-up used the same Step 7.3 PreparedDataset and Development Protocol pins, Train membership and Selection scoring. YOLO26 used the three pinned Ultralytics v8.4.0 release checkpoints. DINOv3 used the three pinned timm safetensors conversions of the LVD-1689M encoders. All six payloads matched the catalog SHA-256 before loading. The YOLO26 release files retain both training heads while their runtime end-to-end inference flags are off. ICT validates the declared architecture and the complete source tensor layout, then enables the one-to-one head in the model it builds. The adapter drops native candidates with nonpositive box area before mapping them back to image coordinates.

CUDA Smoke used 32 Train inputs, finite losses, optimizer steps and a pinned checkpoint reload. A fixed 32-input Overfit run required the best loss of its last three epochs to be at least 20% below its first-epoch loss. Pilots used seed 42, two epochs, BF16, two workers and accumulation 1. YOLO26 used 512 px, batch 4 and the same 2,048 Train images and 1,874 Selection images as the other detection Pilots. DINOv3 used 224 px, batch 8 and the same 4,096 Train crops and 2,203 Selection crops as the other classification Pilots. The best frozen DINOv3 variant also ran a partial-tuning Pilot with its last four blocks trainable at a backbone LR of 0.00005 and head LR of 0.001.

| Classification Pilot | Macro F1 | Defect recall | Normal FPR | Misalignment recall | FP32 latency | Selection evaluation ID |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| DINOv3 ViT-S/16 frozen | 0.8627 | 0.9484 | 0.1128 | 0.7942 | 4.01 ms | `da0afeec-a094-412a-9b73-902d8d727356` |
| DINOv3 ViT-B/16 frozen | 0.8825 | 0.9615 | 0.0896 | 0.8267 | 6.55 ms | `0ae5e5e9-e97c-4d21-8c05-3e38e0ea6b66` |
| DINOv3 ViT-L/16 frozen | 0.9032 | 0.9584 | 0.0708 | 0.8051 | 16.21 ms | `bfb28618-9c4b-4e06-b809-270f526e7f7a` |
| DINOv3 ViT-L/16 partial | 0.9391 | 0.9692 | 0.0332 | 0.8773 | 16.26 ms | `43a15276-febe-4659-9e64-e0c5669a608c` |

Partial tuning gained 3.59 points in macro F1 over the frozen Large encoder. Its Pilot macro F1 was 0.0007 below EfficientNetV2-M. It had higher misalignment recall (0.8773 vs. 0.8448) and higher latency (16.26 vs. 9.47 ms).

| Detection Pilot | mAP50:95 | Localization recall | Missed regions | Small-region hits | FP32 latency | Selection evaluation ID |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| YOLO26s | 0.5224 | 0.6767 | 1,270 | 759 / 1,139 | 8.33 ms | `a2c22f16-4fbd-428a-b42b-f974ea3e10a6` |
| YOLO26m | 0.2541 | 0.3898 | 2,397 | 505 / 1,139 | 8.59 ms | `3705ca11-bf79-4e07-bff8-d6ce23cc75e4` |
| YOLO26l | 0.2685 | 0.4084 | 2,324 | 503 / 1,139 | 11.22 ms | `8ada7d29-a110-4c39-839f-add80ef92b07` |

YOLO26l's first 12-epoch Overfit reduced Train loss from 24.5300 to 21.1600. A fresh 24-epoch run on the same 32 Train images reached 14.6507 and cleared the original 20% gate. Its two-epoch Pilot retained the same settings and Train population as s and m. YOLO26s led within its family. The strongest common-resolution detection Pilot remained RF-DETR Large at mAP50:95 0.8501 with 1,061 small-region hits.

#### Follow-up Full Selection

DINOv3 ViT-L/16 used the partial-tuning profile on all 25,682 Train crops. It stopped after three epochs and 9,633 optimizer steps under patience 2. The epoch-one checkpoint completed independent Selection on all 2,203 crops. ICT fit took 557.4 s with 2,595 MiB peak sampled VRAM.

| Classification Full | Macro F1 | Defect recall | Normal FPR | Misalignment recall | FP32 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| DINOv3 ViT-L/16 partial | 0.9536 | 0.9831 | 0.0310 | 0.9025 | 16.22 ms |
| EfficientNetV2-S | 0.9682 | 0.9815 | 0.0155 | 0.9206 | 7.05 ms |
| ConvNeXt V2-Tiny | 0.9689 | 0.9831 | 0.0210 | 0.9314 | 3.83 ms |

DINOv3 and ConvNeXt V2-Tiny both detected 1,277 of 1,299 known defects. DINOv3 flagged 28 of 904 supplier normals compared with 19 for Tiny. Tiny retained the highest macro F1. The DINOv3 Full run ID is `6bb39343-9473-44dc-a816-6bfce87e0148` and its evaluation ID is `b1bad682-d0b6-473f-b0ba-f7e29295f985`. The selected checkpoint SHA-256 is `009d42a60bd5080e1d3dabcae854f56b971d3e5ac3fcbcbf1eabd70e53e26990`.

YOLO26s completed six epochs and 33,402 optimizer steps on all 22,267 Train images. ICT fit took 2,832.7 s with 1,378 MiB peak sampled VRAM. The epoch-six checkpoint completed independent Selection on 1,874 images containing 3,928 annotated regions.

| Detection Full | mAP50:95 | Localization recall | Missed regions | Small-region hits | FP32 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO26s | 0.8533 | 0.9445 | 218 | 1,045 / 1,139 | 7.53 ms |
| RF-DETR Small | 0.9188 | 0.9723 | 109 | 1,077 / 1,139 | 15.14 ms |
| RF-DETR Large 512 | 0.9080 | 0.9789 | 83 | 1,088 / 1,139 | 15.96 ms |
| Faster R-CNN ResNet50-FPN V2 | 0.8887 | 0.9824 | 69 | 1,096 / 1,139 | 21.01 ms |

YOLO26s cut the mean predictor latency to about half that of RF-DETR Small and missed twice as many annotated regions. RF-DETR Small retained the highest AP, and Faster R-CNN retained the highest localization recall. The YOLO26s Full run ID is `ec9314f0-b6ac-46af-a6e1-3bb199425e18` and its evaluation ID is `16388034-667f-4581-bde5-847253fd9af3`. The selected checkpoint SHA-256 is `79e724ad06bdcf66e1a12028e84896a26f78705eb5b47bd67fc745be3558192d`. The run and evaluation artifacts are under `outputs/step73-yolo-dino.yaeKe3/` on the training Workspace.

Independent Selection uses FP32 batch 1 and one warmup. Detection localization and small-region counts use confidence 0.25, IoU 0.50 and a shorter original-image box side below 128 px for small regions. These are same-source, single-seed development measurements. Calibration, Policy and Final Test are outside this follow-up.

#### Follow-up verification

**Passed** for 35 Windows PreparedDataset detection, classification and evaluation checks, 13 Linux prepared detection checks, and 10 Linux prepared evaluation checks. The six assets and all Smoke checkpoint reloads verified on the CUDA host. The independent Pilot and Full artifacts passed verification and the family comparisons matched the historical Train and Selection fingerprints.

**Failed** for the Linux CPU classification worker fixture, which timed out and passed on Windows. Two legacy pretrained tests also failed on the existing backend versions. The same two failures reproduced on the original Linux source because those legacy adapters pin older Ultralytics and Transformers versions.

### Step 8 detector-generated ROI Selection

The four detectors, three classifiers and two anomaly models formed 24 D2 compositions from the 19 architecture/scale experiments. The 12 completed Full or Expanded-fit checkpoints and historical Selection artifacts passed validation. Nine of those checkpoints formed the primary matrix. EfficientNetV2-M, Dinomaly Small and EfficientAD Small remained supplemental references. The Selection population comprised 1,874 images in 1,855 development groups and 3,928 annotated regions, including 1,299 known defects, 998 other defects and 1,631 supplier normals. The study retained its original shared Dataset, Development Protocol and group-assignment pins. The frozen protocol fingerprint is `52b640cd500fb276e8804ec2ba682f8d181c3ab9e29c7962812dee700a65e276`. Selection fingerprint is `13a7bc565ea136e9cc9b31d46b1f11272d7410f11dd0feb95888c712c54a2da8`.

| Detector | mAP50:95 | Predicted ROIs | Missed | Duplicates | Unknown-background predictions | Known localized | Other localized | Small localized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF-DETR Small | 0.9188 | 4,131 | 109 | 48 | 264 | 1,257/1,299 | 964/998 | 1,077/1,139 |
| RF-DETR Large 512 | 0.9080 | 4,585 | 83 | 190 | 550 | 1,267/1,299 | 968/998 | 1,088/1,139 |
| Faster R-CNN V2 | 0.8887 | 4,364 | 69 | 16 | 489 | 1,271/1,299 | 973/998 | 1,096/1,139 |
| YOLO26s | 0.8533 | 4,062 | 218 | 95 | 257 | 1,233/1,299 | 894/998 | 1,045/1,139 |

The 24 cache artifacts contain 7,496 original-image captures and 85,710 downstream predictions for 17,142 detector-dependent ROIs. Selection reread and validated all 24 artifacts. No captured image or ROI failed. RF-DETR reached its native top-300 cap at confidence 0.001. An independently fingerprinted runtime amendment records when that cap can affect the score-0.25 ROI set. Matching, thresholds, populations and collected predictions retained their original identities.

The table reports Selection diagnostic rates. Automatic recall counts localized annotated defects with a fused defective decision. Blocked recall also counts a review with positive anomaly evidence. The FPR denominator is supplier-normal annotations. Review uses the processed ROI denominator. Time comes from actual FP32 batch-one inspection of the same 32 images, with three warmups and CUDA synchronization. RSS includes the study process and its loaded evaluation data.

| D2 composition | Auto recall | Blocked recall | Normal FPR | Review | Correct known type | p50 / p95 (ms) | Images/s | Reserved VRAM / RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF Small + ConvNeXt Tiny + PatchCore | 0.7153 | 0.8437 | 0.0178 | 0.5534 | 1213 | 117.59 / 169.92 | 8.07 | 2144 / 5116 |
| RF Small + ConvNeXt Tiny + Dinomaly Base | 0.7153 | 0.8241 | 0.0178 | 0.5534 | 1213 | 55.84 / 77.53 | 17.12 | 2152 / 5861 |
| RF Small + EfficientNet S + PatchCore | 0.717 | 0.8372 | 0.0184 | 0.5529 | 1212 | 123.52 / 177.48 | 7.7 | 2172 / 7021 |
| RF Small + EfficientNet S + Dinomaly Base | 0.717 | 0.8167 | 0.0184 | 0.5529 | 1212 | 63.11 / 87.34 | 15.14 | 2178 / 5884 |
| RF Small + DINOv3 Large + PatchCore | 0.7296 | 0.8428 | 0.0356 | 0.535 | 1198 | 141.07 / 205.48 | 6.72 | 3926 / 7442 |
| RF Small + DINOv3 Large + Dinomaly Base | 0.7296 | 0.8189 | 0.0356 | 0.535 | 1198 | 81.55 / 115.83 | 11.62 | 3926 / 6813 |
| RF Large 512 + ConvNeXt Tiny + PatchCore | 0.7218 | 0.8529 | 0.0202 | 0.5453 | 1225 | 116.93 / 269.82 | 7.28 | 3926 / 7265 |
| RF Large 512 + ConvNeXt Tiny + Dinomaly Base | 0.7218 | 0.8293 | 0.0202 | 0.5453 | 1225 | 56.79 / 117.98 | 15.42 | 3926 / 6230 |
| RF Large 512 + EfficientNet S + PatchCore | 0.7262 | 0.8494 | 0.0184 | 0.5405 | 1228 | 124.42 / 286.77 | 6.85 | 3926 / 7258 |
| RF Large 512 + EfficientNet S + Dinomaly Base | 0.7262 | 0.8224 | 0.0184 | 0.5405 | 1228 | 64.2 / 137.52 | 13.56 | 3926 / 6168 |
| RF Large 512 + DINOv3 Large + PatchCore | 0.7375 | 0.8502 | 0.0337 | 0.5234 | 1212 | 143.16 / 332.73 | 5.93 | 3926 / 7468 |
| RF Large 512 + DINOv3 Large + Dinomaly Base | 0.7375 | 0.8232 | 0.0337 | 0.5234 | 1212 | 82.35 / 183.98 | 10.41 | 3926 / 7072 |
| Faster R-CNN + ConvNeXt Tiny + PatchCore | 0.7214 | 0.835 | 0.0196 | 0.5497 | 1225 | 125.4 / 228.14 | 6.91 | 3926 / 6622 |
| Faster R-CNN + ConvNeXt Tiny + Dinomaly Base | 0.7214 | 0.8246 | 0.0196 | 0.5497 | 1225 | 64.84 / 106.28 | 13.84 | 3926 / 5604 |
| Faster R-CNN + EfficientNet S + PatchCore | 0.7275 | 0.8333 | 0.019 | 0.5481 | 1225 | 133.21 / 242.25 | 6.52 | 3926 / 6625 |
| Faster R-CNN + EfficientNet S + Dinomaly Base | 0.7275 | 0.8185 | 0.019 | 0.5481 | 1225 | 71.22 / 120.05 | 12.44 | 3926 / 5571 |
| Faster R-CNN + DINOv3 Large + PatchCore | 0.7397 | 0.8376 | 0.0368 | 0.5264 | 1211 | 151.9 / 280.2 | 5.7 | 3926 / 7100 |
| Faster R-CNN + DINOv3 Large + Dinomaly Base | 0.7397 | 0.8224 | 0.0368 | 0.5264 | 1211 | 90.15 / 158.02 | 9.72 | 3926 / 6450 |
| YOLO26s + ConvNeXt Tiny + PatchCore | 0.6861 | 0.7936 | 0.0172 | 0.5633 | 1192 | 110.89 / 162.18 | 8.88 | 3926 / 6734 |
| YOLO26s + ConvNeXt Tiny + Dinomaly Base | 0.6861 | 0.7727 | 0.0172 | 0.5633 | 1192 | 50.81 / 71.37 | 19.37 | 3926 / 5797 |
| YOLO26s + EfficientNet S + PatchCore | 0.6826 | 0.7941 | 0.0153 | 0.5684 | 1192 | 116.77 / 171.5 | 8.43 | 3926 / 6734 |
| YOLO26s + EfficientNet S + Dinomaly Base | 0.6826 | 0.7688 | 0.0153 | 0.5684 | 1192 | 58.11 / 82.9 | 16.93 | 3926 / 5885 |
| YOLO26s + DINOv3 Large + PatchCore | 0.7027 | 0.7954 | 0.0319 | 0.5426 | 1177 | 136.81 / 202.01 | 7.2 | 3926 / 6734 |
| YOLO26s + DINOv3 Large + Dinomaly Base | 0.7027 | 0.7697 | 0.0319 | 0.5426 | 1177 | 76.06 / 110.05 | 12.92 | 3926 / 6711 |

RF-DETR Large 512 with ConvNeXt V2-Tiny and Sharded PatchCore had the highest evidence-blocked recall. It reached 1,658 automatic decisions and 1,959 evidenced blocks among the 2,297 annotated defects. Against Architecture C on the same ROI set, PatchCore recovered 301 additional defects for review, including 296 other defects. It added evidence flags to 72 supplier-normal regions, with 33 automatic false defects in both C and D2. D1 blocked 70.00% by anomaly evidence. The full D2 automatic recall was 72.18%, with 62 detector-caused misses and 22 wrong known types among automatic known-defect detections. Error counts overlap. Of 1,206 images with annotated defects, 992 received an automatic defective result. Image specificity is undefined because complete normal image condition is unverified.

On 2,153 paired objects for the primary detector and classifier, macro F1 moved from 0.9707 on GT crops to 0.9679 on predicted ROIs. On 3,840 paired anomaly objects, Sharded PatchCore AUROC moved from 0.9499 to 0.9507, with predicted ROI AP 0.9554. Dinomaly Base gave 0.9275 AUROC and 0.9395 AP on the same predicted ROI cohort. The case-level matching, per-class confusion, anomaly score shifts and error summaries are in the Selection report. YOLO26s with ConvNeXt V2-Tiny and Dinomaly Base was the low-latency Selection alternative at p95 71.37 ms and 19.37 images/s, with 77.27% evidence-blocked recall. Faster R-CNN with DINOv3 Large had the highest automatic recall at 73.97%. Only the primary composition advanced to Calibration.

#### Predicted ROI calibration

The reserved Calibration role contained 1,857 images, 1,838 groups and 3,836 eligible annotations. The detector generated 4,485 ROIs at the fixed ROI floor. Calibration used the same original-coordinate ROI extraction as Selection. For detector calibration, unambiguous matches were positives and overlaps already assigned to another prediction were eligible duplicate negatives. Unknown background was excluded. Downstream scores used only unambiguous matched targets. Classifier targets also required the existing six-class policy.

| Model and fit | Eligible / excluded ROIs | NLL before → after | Brier before → after | ECE before → after |
| --- | ---: | ---: | ---: | ---: |
| RF-DETR Large logistic, 3,741 positives and 161 duplicates | 3,902 / 583 | 0.14957 → 0.05357 | 0.03814 → 0.01762 | 0.09383 → 0.00405 |
| ConvNeXt V2-Tiny, temperature 1.63757 | 2,105 / 2,380 | 0.12186 → 0.09219 | 0.04339 → 0.04011 | 0.01897 → 0.00609 |
| Sharded PatchCore logistic, 1,510 supplier normals and 2,231 defects | 3,741 / 744 | Undefined → 0.25756 | Undefined → 0.07559 | Undefined → 0.02834 |

The classifier row reports multiclass Brier and top-label ECE. Its binary Brier improved from 0.01017 to 0.00979 and its binary ECE from 0.00921 to 0.00703. PatchCore raw scores have no probability interpretation. Its probabilities describe the annotated calibration population and normal label policy. All calibration diagnostics use the fit population. Reliability bins and exact fitted parameters are retained in the calibration artifacts.

#### Research operating policy

The separate Policy role contained 1,815 images, 1,799 groups, 3,754 annotations and 4,496 predicted ROIs. The search evaluated 56 pairs of calibrated classifier and anomaly thresholds. The three research points constrain the supplier-normal evidence flag rate and rank feasible pairs by evidence-blocked recall and correctly typed automatic detections, with deterministic tie breaks. All three were feasible. Their rates describe the Policy fit population.

| Research point | Classifier / anomaly threshold | Auto recall | Blocked recall | Supplier-normal auto FPR | Supplier-normal evidence flags | ROI review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recall-prioritized | 0.50 / 0.40672 | 70.81% | 94.59% | 0.89% | 19.97% | 56.09% |
| Balanced | 0.90 / 0.74337 | 67.69% | 89.00% | 0.25% | 9.92% | 59.41% |
| Lower supplier-normal evidence cap | 0.99 / 0.92031 | 54.54% | 79.56% | 0.06% | 4.90% | 69.24% |

The lower evidence cap is recorded as `review_minimized` in the search artifact. It reduces evidence flags on supplier normals. Total review remains higher at this point because uncertain objects still require review when coverage is unverified.

At the balanced point, known-defect automatic recall was 96.77%, other-defect automatic recall was 33.70% and other-defect evidence-blocked recall was 78.43%. Automatic decision coverage was 40.59% of processed ROIs, and research normal candidates accounted for 35.03%. Classification alone blocked 67.69% of annotated defects. Anomaly-only evidence blocked 80.75% through review, and the fused rule blocked 89.00%. Tightening the raw detection gate to 0.50 cut evidence-blocked recall to 80.93% for 8.46% flagged supplier-normal annotations. The balanced policy retains a 0.25 raw ROI floor and its 0.19430 calibrated localization threshold. The detector score describes conditional annotation alignment.

The balanced policy produced 907 defective images and 908 reviews. It automatically marked 885 of the 1,151 annotated-defect images as defective. Production auto-normal remained unavailable and no Policy image was marked automatic normal. This study preserves the existing limits on supplier normal verification, annotation completeness, production-group independence and external generalization. Formal Internal and External Test remained closed.

#### Research bundle and runtime

The balanced policy is attached to bundle `bf5e7287fb40d9dde5bb9e79e632f84a1009be50ad09469af6bb0cf94b2d747d` under Workspace `outputs/bundles/<bundle-id>/bundle.json`. Its checkpoint SHA-256 pins are RF-DETR Large `9bf90bdcf57daf4c2baa814545afec1285841956c79515d6b907c8d6da46765e`, ConvNeXt `2c613b46d52326f90f21960b73bb7d1b64fb5565ddf8d78a6a3745e450d915cf`, and Sharded PatchCore `d9c1c65f390fa0ba20a2303e992af7862b127a0c30a7c30405c94e23812c264f`. The manifest pins the three calibration and policy artifacts and retains the model license metadata. The bundle is research-only.

The loaded balanced bundle processed the same 32 Selection benchmark images and 77 ROIs with zero execution failures. FP32 batch-one total p50 was 116.98 ms and p95 was 267.97 ms, for 7.29 images/s. Verified bundle loading took 51.67 s and three warmups took 0.48 s. Mean detection, classification and anomaly times per image were 14.58 ms, 11.01 ms and 107.90 ms. The remaining 3.61 ms combined input decoding, crop extraction, calibration, fusion and aggregation. Peak torch-allocated VRAM was 2.05 GiB, peak reserved was 2.77 GiB, sampled device occupancy was 3.03 GiB and sampled host RSS was 4.69 GiB. Referenced model artifacts totaled 1.75 GiB.

**Passed** for actual PCB bundle export, verification, loading, two CLI inspections and loopback HTTP health, readiness, model listing, single prediction and batch prediction. The shared image and ROI decisions, boxes, scores and reasons agreed within a numerical tolerance of (10^{-6}). The two sample results were defective with two ROIs and review required with one ROI. The verifier rejected a substituted RF-DETR Small checkpoint and an altered ROI context margin. Windows and Linux focused regressions each passed 29 tests. Compilation and dependency checks passed. No model training or official Test execution was part of Step 8.

The verified outputs are in Workspace `outputs/step8-development/study/`. The protocol, prediction caches, matching, runtime, Selection, operating points, calibrations, policies and final manifest reference are separately fingerprinted. The [CLI instructions](models.md#v2-end-to-end-composition-evaluation) use the same entry points for reproducing the study.

### Step 8.1 inspection error and policy diagnostics

#### Study contract

Step 8.1 reuses the RF-DETR Large 512, ConvNeXt V2-Tiny and Sharded PatchCore caches and all three Predicted ROI calibrations. Budget search uses Policy. Selection only replays the resulting thresholds and the existing Selection diagnostic. Both roles had prior development exposure. The calibration fit population, dataset identity, protocol identity and group assignment retain their Step 8 values. Official Internal and External Test stayed closed.

Run the offline diagnostic on the original cache runtime. It reconstructs cohort and cache keys, verifies the pins for the 24 compositions, reproduces the three stored Policy points and reports aggregate counts in a fresh output directory. The replay uses the shared inspection decision and image aggregation rules for the baselines. It simulates unknown-type promotion locally for research.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/inspection_policy_diagnostics.py \
  --workspace <workspace> --candidates outputs/step8-development/candidates.json \
  --study outputs/step8-development/study --output outputs/step8.1-development/replay \
  --device cuda:0
```

The study uses the following denominators.

- **Automatic defect recall** counts matched annotations with a `defective` decision over all eligible defect annotations, including detector misses. A supported Known-type prediction on an Other Defect contributes a binary hit and a typing error. Correct Known type recall uses all eligible Known Defect annotations.
- **Evidence interception** counts matched automatic defects and anomaly-evidence reviews over the same annotations. A conservative review without positive evidence stays outside this numerator. The legacy `missed_defect_regions` count includes every annotation without an automatic hit. Detector misses count only annotations without an assigned ROI. The legacy `classifier_false_normal` counts classifier signals, and a normal argmax can still become anomaly review. Actual false normal means an eligible defect annotation or annotated-defect image received `normal`; these units are reported separately.
- **Supplier-normal automatic FPR** divides automatic defect decisions assigned to supplier-normal annotations by all eligible supplier-normal annotations, including localization misses. Supplier-normal annotation review uses that same denominator. Overlapping duplicates and unknown-background predictions can change image outcomes outside the assigned-annotation FPR numerator.
- **ROI review and coverage** use all evaluated prediction events at the ROI floor, with duplicates and unknown-background events included. Coverage counts automatic decisions. With unverified coverage, every automatic decision in this study is `defective`. Failure as a final ROI state is distinct from a model-stage failure because known evidence can survive a partial failure. Image review and coverage use all original images, including ones with zero ROIs.
- **Research normal candidate** means a completed ROI with trusted classifier-normal evidence and anomaly score below review threshold. The legacy coverage numerator counts assigned candidates only and divides by all prediction events. The replay also reports the consistent all-ROI numerator and the assigned-only rate. Legacy artifacts retain their original semantics. Evidence gaps and research normal candidates carry no observed shipping outcome.

The sweep uses the calibrated anomaly score domain and fixes the classifier and lower anomaly thresholds to P0. P2 promotes complete anomaly reviews above a strictly higher threshold, with an unknown type. P3 adds a classifier normal probability ceiling of 0.98. P4 keeps every classifier-normal versus anomaly conflict in review. All three preserve existing typed decisions and use no raw-score averages. The exact Policy FPR budgets are 0.25%, 0.50%, 1.00% and 2.00%. Each attainable higher threshold is considered, including tied scores as a block and disabled promotion. Within each family the rank is binary hits, fewer supplier-normal false defects, fewer unassigned promotions and then higher threshold.

Before replay, the freeze criteria required a positive lower bound for paired group-bootstrap gain on both roles at P0's exact Policy FPR, with no added supplier-normal automatic false defects, loss of typed hits or evidence interception, or increase in ROI review on either role. The original 10% Policy supplier-normal evidence cap also applies. The bootstrap uses 2,000 paired group resamples and conditions on the fitted thresholds. It excludes threshold-search uncertainty.

#### Failure decomposition

Selection contains 1,874 images, 1,855 groups, 4,585 ROI events and 3,928 annotations. Policy contains 1,815 images, 1,799 groups, 4,496 ROI events and 3,754 annotations. Calibration retains 1,857 images, 1,838 groups and 3,836 annotations. The 24 Selection compositions, their physical prediction cache rows, matching, runtime records, and the linked Calibration and Policy caches were verified. All three stored operating points and the selected raw Selection result reproduced their exact cohort counts.

| Exclusive annotation outcome | Raw Selection Known | Raw Selection Other | P0 Policy Known | P0 Policy Other |
| --- | ---: | ---: | ---: | ---: |
| Detector miss | 32 | 30 | 14 | 41 |
| Correct automatic Known type | 1,225 | 0 | 1,118 | 0 |
| Automatic binary hit with typing error or unsupported Known type | 22 | 411 | 20 | 339 |
| Anomaly review with classifier-normal conflict | 5 | 296 | 6 | 398 |
| Other anomaly-assisted review | 0 | 0 | 9 | 52 |
| Conservative review after normal argmax | 15 | 261 | 7 | 171 |
| Conservative review after below-threshold Known argmax | 0 | 0 | 2 | 5 |
| Failed ROI state, automatic unknown type, or actual normal | 0 | 0 | 0 | 0 |
| **Eligible annotations** | **1,299** | **998** | **1,176** | **1,006** |

Selection assigned 1,267 Known and 968 Other annotations, including 2 and 3 ambiguous assignments. Policy assigned 1,162 Known and 965 Other, including 3 and 4 ambiguous assignments. Ambiguity overlaps the decision categories. Invalid crops and required model-stage failures were zero in both replays. Policy had 23 Known and 217 Other annotations without positive evidence, including the 55 detector misses. The seven Known and 171 Other research-normal candidates remained conservatively in review. Automatic correct type recall was 1,118/1,176 in Policy, with 20/1,176 wrong Known types (20/1,138 among automatic Known hits). All 339 Policy Other automatic hits received a Known type under the six-class contract. This is the Other research cohort defined by the label policy, with no claim of unseen-defect validation.

ConvNeXt's GT ROI binary Known recall on Selection was 1,277/1,299. The paired GT and predicted crops each had 1,245/1,265 Known binary recall, with 2,153 paired Known or normal crops in total. The raw integrated system, with all annotation misses included and ambiguous assignments kept, had 1,247/1,299 Known automatic hits and 411/998 Other hits. It therefore reached 1,658/2,297 (72.18%) automatic recall and 1,959/2,297 (85.29%) interception on the broader cohort. The 587 Other annotations without an automatic hit account for most of the 639 misses in the automatic-recall metric. At the calibrated P0 thresholds the same Selection cohort returned 1,569/2,297 automatic hits and 2,025/2,297 intercepted. The classifier threshold suppressed 89 raw Selection automatic hits across the two defect cohorts, and the calibrated anomaly review threshold recaptured evidence for some misses in automatic coverage.

In Policy, 68 matched defects had a non-normal argmax below P0's classifier threshold. Of these, 61 went to anomaly review and seven had conservative review. Of the 582 matched defects with a normal argmax, 404 had anomaly-driven conflict review and 178 lacked positive evidence. Known-type evidence survived negative anomaly scores. The region detector contributes localization, and the matched replay counted its 55 misses. Classifier-only interception was 1,477/2,182, anomaly-only interception through review was 1,762/2,182, and fusion reached 1,942/2,182. PatchCore added 465 evidence interceptions in Policy without changing the four automatic supplier-normal false defects. On raw Selection it added 301 interceptions, 296 of them Other, and flagged 72 additional supplier-normal annotations for review. The stricter 0.50 raw ROI gate dropped Policy interception to 1,766/2,182 while reducing supplier-normal evidence flags from 156 to 133. This is a gate counterfactual, without recalibration or a new detector contract.

#### Existing operating points on Policy

| Point | Classifier / anomaly review threshold | Known auto | Other auto | Overall auto | Interception | Supplier-normal auto / evidence / review |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| P0 balanced | 0.90 / 0.7433697291566431 | 1,138/1,176 | 339/1,006 | 1,477/2,182 | 1,942/2,182 | 4 / 156 / 1,555 of 1,572 |
| P1 recall first | 0.50 / 0.40672258009807627 | 1,149/1,176 | 396/1,006 | 1,545/2,182 | 2,064/2,182 | 14 / 314 / 1,545 of 1,572 |
| Evidence suppression | 0.99 / 0.9203092415868804 | 1,051/1,176 | 139/1,006 | 1,190/2,182 | 1,736/2,182 | 1 / 77 / 1,558 of 1,572 |

| Point | ROI review / automatic of 4,496 | Normal candidates assigned / all ROIs | Image review / automatic of 1,815 | Actual normal ROIs / images |
| --- | ---: | ---: | ---: | ---: |
| P0 | 2,671 / 1,825 | 1,575 / 1,692 | 908 / 907 | 0 / 0 |
| P1 | 2,522 / 1,974 | 1,308 / 1,363 | 856 / 959 | 0 / 0 |
| Evidence suppression | 3,113 / 1,383 | 1,787 / 1,970 | 1,065 / 750 | 0 / 0 |

Assigned-only normal-candidate coverage uses 3,686 assigned ROIs, while all-ROI coverage uses 4,496. P0 gives 1,575/3,686 (42.73%) among assigned ROIs, 1,692/4,496 (37.63%) across all ROI events, and the legacy value of 1,575/4,496 (35.03%). The image-level research-normal candidate count for P0 is 555/1,815. P0 marked 885/1,151 annotated-defect images automatically defective. The supplier-normal annotation FPR uses 1,572 throughout. Image specificity is undefined because complete image-normal condition is unverified.

The Step 8 search evaluated 56 threshold pairs. At each of the 20%, 10% and 5% supplier-normal evidence caps it required positive automatic and intercepted recall, maximizing interception, then correctly typed automatic hits, then minimizing supplier-normal evidence flags and added anomaly reviews, then preferring higher thresholds. The 10% cap defined the middle research profile preferred for the bundle. P1 lowers the classifier threshold, adding 68 matched automatic hits and converting 149 ROI reviews into automatic defects. Its lower anomaly threshold adds interception through review, with 314 supplier-normal evidence flags versus 156 at P0. It serves higher-sensitivity research. The 5% point is useful for studying evidence suppression, with 77 flags and the most conservative reviews. The recorded name `review_minimized` refers to the evidence cap. Production costs and an acceptance FPR remained unspecified.

#### Unknown-type candidates and exact FPR budgets

| Policy FPR ceiling | Maximum false count | Best binary hits among P0–P4 and suppression | Known / Other hits | Correct Known type | Intercepted | Unknown type ROIs | Supplier-normal auto / review | ROI review / auto |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25% | 3 | Suppression, 1,190/2,182 (54.54%) | 1,051 / 139 | 1,037 | 1,736 | 0 | 1 / 1,558 | 3,113 / 1,383 |
| 0.50% | 7 | P2, 1,535/2,182 (70.35%) | 1,138 / 397 | 1,118 | 1,942 | 130 | 7 / 1,552 | 2,541 / 1,955 |
| 1.00% | 15 | P2 and P3 tie, 1,600/2,182 (73.33%); P2 shown | 1,140 / 460 | 1,118 | 1,942 | 285 | 15 / 1,544 | 2,386 / 2,110 |
| 2.00% | 31 | P3, 1,680/2,182 (76.99%) | 1,146 / 534 | 1,118 | 1,942 | 440 | 31 / 1,528 | 2,231 / 2,265 |

Known and correct type rates use 1,176, Other rates use 1,006, interception uses 2,182, supplier-normal rates use 1,572, and ROI rates use 4,496. The FPR step is 1/1,572, about 0.064 percentage points. P0's 4/1,572 is 0.25445% and exceeds the exact 0.25% ceiling, making P0–P4 infeasible at that budget. Suppression qualifies. The best 1% Policy candidates both returned 20/1,631 (1.23%) on Selection. The 2% Policy winner returned 38/1,631 (2.33%) on Selection. These are maxima within the specified sweep, with no inference about a broader policy space or production FPR.

| Family at P0's exact Policy FPR | Automatic anomaly threshold | Policy automatic hits, Known / Other | Policy additional unknown ROIs, assigned / unassigned | Policy paired recall Δ, 95% interval | Selection automatic hit gain / supplier-normal false defects |
| --- | ---: | ---: | ---: | ---: | ---: |
| P0 | Disabled | 1,138 / 339 | 0 / 0 | Reference | 0 / 12 |
| P2 | 0.9987920009736632 | 1,138 / 390 | 51 / 60 | +1.69 to +3.05 pp | +33 / 14 |
| P3 | 0.998661372278832 | 1,138 / 374 | 35 / 45 | +1.09 to +2.20 pp | +30 / 13 |
| P4 | 0.9983825531231723 | 1,138 / 350 | 11 / 9 | +0.23 to +0.83 pp | +9 / 13 |

All three kept Policy FPR at 4/1,572, evidence interception at 1,942/2,182, and correctly typed hits at 1,118. P2 raised Policy automatic recall from 67.69% to 70.03% and changed review from 2,671 to 2,560 and automatic coverage from 1,825 to 1,936 of 4,496 ROI events. P2 changed image review from 908 to 856 of 1,815. The gain consists entirely of previously intercepted defects, together with extra automatic verdicts on unassigned ROIs. No new Known type was assigned by promotion. Selection used the corresponding thresholds fitted on Policy and FPR rose from 12/1,631 to 14/1,631 for P2 or 13/1,631 for P3 and P4. All three miss the preset freeze criterion. P0 remains the Step 9 candidate.

#### Duplicate ROIs and runtime

RF-DETR Large produced 190 duplicate Selection events by annotation matching, versus 48 for RF-DETR Small, 16 for Faster R-CNN V2, and 95 for YOLO26s. The 190 accounted for 4.14% of Selection ROI events and added 190 calls each to ConvNeXt and PatchCore. Three overlapped multiple annotations at IoU ≥ 0.50. Under calibrated P0, 20 disagreed with at least one assigned ROI in state or type, 65 gave automatic defect evidence and 125 gave review, including 119 anomaly-backed reviews. Four overlapped a supplier-normal annotation, with zero automatic duplicate defects overlapping only supplier-normal annotations. The raw diagnostic had two such events. Removing all 190 in an annotation-aware counterfactual changed two P0 images with defect annotations from defective to review. It preserved assigned annotation hits by construction. The raw diagnostic had six such image changes. Policy had 182 duplicates, 20 disagreements, 129 anomaly-backed reviews and no image state changes from their removal. This is a retrospective sensitivity analysis. A deployed overlap rule could suppress adjacent objects or true high-overlap detections. The detector and ROI extraction contracts remain frozen.

Duplicate Selection calls contributed 0.80 s classifier and 9.16 s anomaly predictor time in the synchronized cache capture, about 5.31 ms of predictor time per Selection image averaged over the role. These timings are not a prospective latency saving. The existing 32-image P0 benchmark gave p50 116.98 ms, p95 267.97 ms and 7.29 images/s. Its 137.10 ms mean comprised 14.58 ms detector, 11.01 ms classification, 107.90 ms anomaly and 3.61 ms combined decode, ROI extraction, calibration, fusion and aggregation. Torch peak allocation and reserve were 2.05 and 2.77 GiB. About 79% of mean wall time was in anomaly calls. This timing includes synchronization and does not isolate launch costs, transfers, feature extraction, memory-bank search or heatmap construction. The installed PatchCore implementation already chunks large query embeddings against the full bank. Any future bank tiling or ROI batching needs measured score and decision equivalence, including threshold boundaries and nearest-neighbor ties. A normal classification result cannot justify skipping PatchCore given the 404 Policy annotated-defect reviews with conflicting normal and anomaly evidence.

#### Step 9 freeze and verification

Use the exact existing manifest `outputs/bundles/bf5e7287fb40d9dde5bb9e79e632f84a1009be50ad09469af6bb0cf94b2d747d/bundle.json`. Its three checkpoint pins are recorded in the Step 8 section above. The raw capture floor is 0.001, ROI gate 0.25, calibrated localization threshold 0.19429536184157603, ROI cap 100, clip boundary and zero context margin. The classifier threshold is 0.90 on calibrated `1 - P(normal)` with non-normal argmax; the anomaly review threshold is 0.7433697291566431. Automatic anomaly-only defects are disabled. Known classification evidence wins over negative or missing anomaly evidence; anomaly-only, missing coverage and conflicting evidence retain the established review and failure behavior. Coverage, accepted domains and production auto-normal remain unsupported for this manifest.

| Binding | Calibration artifact SHA-256 | Policy artifact SHA-256 |
| --- | --- | --- |
| RF-DETR Large | `24fee4593427c4721ec41d1a7cbad0cc53a0a64a7a5645c501d1e21a595a8206` | `62cd76e5decf3ede00b432253baa9ecab74e0a9ac82e6c6fb5a1a54dd15023d7` |
| ConvNeXt V2-Tiny | `16e79ce32f6eb65d2a63d7d57e887d96794d6de973d6a5b37bd7f20389cf5316` | `afd1911f951f1df786d5e901a6a71fe08e153828864acad53a99fc5788290702` |
| Sharded PatchCore | `884aaf30f9e46caae32f35f562da27f626248e447df056f2d77a407ca3f18f69` | `08903d13a275ae6ff9f5dec61c44ec7fd259f92cd8585b56fdc5be2025f93bb4` |

The Workspace report `outputs/step8.1-development/replay/diagnostics.json` is pinned by `3aff78a4b85582809e237e2717f327ee6120ac31dc0adfb6e04cd272de7a51ec`. Its diagnostic protocol pin is `36d225d87648f2a62f6f22e1662f12fbf363ee508c07133f892a29e316bb9aed`. The existing PreparedDataset `c52466dac7f6ed7b08e1a355fc5b6001d973431d9f51c03246e81e8706bdeb96`, Development Protocol `10c6c8c52b4f5c7c9faf6be2f621c5c3bed884f2321cfb674a448010cb5ba6ab`, and group-assignment fingerprint `dc98e517cfe0e70b7d16a1a7daa96679a9b76b7d22babc6008f4e4d7662c2666` remain pinned through the source study. The low-latency Selection alternative remains YOLO26s, ConvNeXt V2-Tiny and Dinomaly at the earlier Selection verification level.

**Passed** on Linux for `ict bundle verify` and `ict evaluation verify --against`, which rechecked the full set of derived bindings. The bundle ran on two of the same PCB images used in Step 8, with `ict inspect` and `ict serve` confirming the defective result with two ROIs and the review result with one ROI. Loopback `GET /health`, `GET /ready`, `GET /v1/models`, and single and batch prediction returned the expected contract. CLI and HTTP agreed on image and ROI decisions, types, boxes, scores and reasons within 10⁻⁶. The receipt is `outputs/step8.1-development/api.C7xl8u9E/integration.json`. The existing bundle and API schema are the Step 9 reference.

**Passed** on Windows and Linux for 24 existing composition, visual inspection and API regression tests and two new synthetic replay tests per host. Compilation, dependency checks and Git whitespace checks passed. A new bundle export and a repeat 32-image benchmark were unnecessary because the operating policy and runtime engine remain identical. Model training, full prediction recapture and official Test were outside this execution.

P0 remains `research_only=true` and `deployment_eligible=false`. The candidate is frozen for Step 9. Independent evaluation still requires approved access and confirmed evaluation isolation. Future threshold or model changes require a fresh independent evaluation. Verified Normal remains zero, background completeness and product or imaging-session independence are unverified, and external generalization remains open.

## V2 Step 9 external generalization

Step 9 evaluated the frozen P0 research system on external optical PCB data. The [Step 7.2 pilots](#v2-step-72-multi-model-pilot), [Step 7.3 architecture and scale study](#v2-step-73-nine-model-training), and Step 8 and 8.1 sections above contain the candidate and selection records. The program screened 19 architecture/scale candidates, completed or expanded 12 fits, and compared 24 detector/classifier/anomaly compositions on a shared development protocol. RF-DETR Large 512, ConvNeXt V2-Tiny, and sharded PatchCore were selected for annotated-region coverage, retained correct known-type evidence, and anomaly-assisted review. P0 retained the 0.001 native capture floor, 0.25 raw ROI gate, 0.19429536184157603 localization threshold, 0.90 classifier threshold, 0.7433697291566431 anomaly review threshold, and the existing conservative normal rules.

The Linux verification of bundle `bf5e7287fb40d9dde5bb9e79e632f84a1009be50ad09469af6bb0cf94b2d747d` checked the checkpoint, preprocessing, capture, calibration, policy, engine-code, and exposure bindings against the pinned manifest. The bundle JSON file SHA-256 is `bcb9b220e1b40280e3471b9db75156b30c0e4d5688af64cdfac8c07609c2565c`. Fusion identity is `f43a60cecadcd6803d28977b6bf58a2e02f8dc2614d84b53cad600b71edce05b` and profile identity is `7750cdbf7e1bcddf77f535373b39fb7e271ed35904d5c2569f9ec60ce52d5a1e`. The detector, classifier, and PatchCore checkpoint SHA-256 values are respectively `9bf90bdcf57daf4c2baa814545afec1285841956c79515d6b907c8d6da46765e`, `2c613b46d52326f90f21960b73bb7d1b64fb5565ddf8d78a6a3745e450d915cf`, and `d9c1c65f390fa0ba20a2303e992af7862b127a0c30a7c30405c94e23812c264f`. The existing calibration, policy, dataset and group assignment identities are listed under Step 8.1. Detector-generated crops retain clipped boxes, zero added margin, a minimum side of one pixel and a maximum of 100 processed ROIs per image. RF-DETR native capture uses sigmoid query/class top-k with a cap of 300. PatchCore retains its existing encoder, layers, 1% coreset, nine neighbors and 64-batch sharding configuration.

### Source discovery and acquisition

Before acquisition, the Windows project and the Linux project/Workspace inventory had no identified reserved independent cohort, company-supplied annotated lot, or existing external PCB evaluation data. The legacy external benchmark documents an unlabeled starter template and synthetic smoke results. Protected historical Test data and receipts governing access were outside the Step 9 input scope. [Legacy benchmark](detector-external-diagnosis.md) · [Historical Test protocols](dataset-integrity.md)

| Source and release | Evidence and scope | Decision |
| --- | --- | --- |
| [SolDef_AI](https://www.mdpi.com/2504-4494/8/3/117), [author deposit](https://www.kaggle.com/datasets/mauriziocalabrese/soldef-ai-pcb-dataset-for-defect-detection), Kaggle v1, March 2024 | Original optical SMT resistor and capacitor images. The paper describes six PCBs, top, 45-degree and axonometric acquisition, and inspection polygons on an annotated subset. The archive provides 428 LabelMe pairs with exact links to 2560 × 1440 originals, including 228 top and 200 angled observations. The author deposit lists GPL-3.0. | Acquired. Tier A candidate supports an annotated-region and original-image diagnostic. Whole-image annotation completeness and verified-normal status are unavailable. |
| [Ülger et al.](https://ieeexplore.ieee.org/document/10129988), [official repository](https://github.com/furkanulger/solder-joint-dataset), 2023, commit `2fddbaf6105f442faf760ba78a8f951d2e22ca97` | Public author-released research benchmark of cropped PCB passive SMD and IC joints. Class folders, supplier normal labels, no boxes, masks, splits, board IDs or session IDs in the archive. The release contains 3,389 images, one fewer insufficient-solder crop than the README count. No separate dataset license found. | Acquired. Tier B applies the component predictors to supplied crops for local research. |
| [PCBSPDefect v1.0](https://zenodo.org/records/23307359), 21 September 2023, [paper](https://doi.org/10.1002/aisy.202300364) | DIP backside/frontside and flat-flex pins, camera and ring light at three brightness levels, supplier class folders and paired binary solder-region masks, CC BY 4.0. The release contains repeated nested Train subsets, Validation and Test. Test crop resolutions are 280 × 280, 140 × 370 and 141 × 370. | Acquired. Tier C uses the supplier Test JPGs as a binary crop domain diagnostic. Solder-region masks have a different target from defect masks. |
| [PCB-SAID](https://ieeexplore.ieee.org/document/11375470), 2025 | 175 original RGB images and expert component boxes/polygons with 66 fine-grained classes. Publisher describes research access by request. Download size, exact release, completeness and terms could not be verified from a directly accessible archive. | Deferred pending the authors' access process. |
| [ParsaVictor PCB Solder & Assembly Defect Detection](https://huggingface.co/datasets/ParsaVictor/pcb-solder-defect-detection), revision `219ff5062b63bd7de745a1669a3d336243695440` | Mixed-origin YOLO defect boxes with normal availability and full inspection-region coverage unverified. Source review is needed to resolve third-party rights and development overlap. | Deferred. Defect boxes have a different target from the frozen inspection-region detector. |
| [VisA](https://github.com/amazon-science/spot-diff), 22 September 2022 | 10,821 images over 12 categories, four PCB categories, image labels, masks, supplier splits and CC BY 4.0. The official archive is 1,929,840,640 bytes. | Tier C alternative. PCBSPDefect supplied the chosen electronics crop stress test. |
| [DeepPCB](https://github.com/tangsanli5201/DeepPCB) and [DsPCBSD+](https://www.nature.com/articles/s41597-024-03656-8) | DeepPCB contains 1,500 aligned template/test bare-board pairs with defect boxes. DsPCBSD+ contains 10,259 bare-board AOI images with nine types of circuit/surface defects. | Tier C alternatives with a different physical target and no direct SMT type mapping. |

| Acquired archive | Download bytes | Regular files / virtual uncompressed bytes | Local SHA-256 |
| --- | ---: | ---: | --- |
| SolDef_AI | 1,178,779,597 | 2,545 / 1,243,915,457 | `4712db2e90f2b1541f40d61cfe5d170fd7ec3b6759a0804561b657563d41c7d0` |
| Ülger | 19,694,928 | 3,390 / 19,742,986 | `db25a453f06574147a719cce0277cf96721705e27d02dbd3763e73fe4fca75d5` |
| PCBSPDefect | 93,256,438 | 20,010 / 93,625,359 | `1e135795835f04deccb0bc5fc1dd071c7fc944963e2cd5b76c6deff399c0de98` |

The archives are stored under `data/external/step9/source/` and used in place. SolDef_AI matched the supplier CRC32C `34hm9w==` and every ZIP member CRC. PCBSPDefect matched the supplier MD5 `e03643fdd3e467911b6994892f7412d6`. Ülger is pinned to the publisher's Git tree commit and the downloaded archive SHA-256. The frozen Workspace protocols retain source URLs, checksums, entry identities and eligibility; the archive reader checks traversal, portable collisions, special files and encryption before using members.

### Independence, labeling and access

The bundle verifies all three component Train and Selection exposures and the matched Calibration and Policy groups under the shared AI Hub 71900 v1.1 protocol. No auxiliary dataset was declared. The source ledger distinguishes the external university/lab releases from AI Hub. The comparison used 85,398 unique recorded SHA-256 values across the development parent images and crops. Development-wide decoded and dHash/thumbnail signatures were unavailable as a retained set. The protocols record the scope of the exact-file check and the unknown cross-source decoded, near-duplicate, product and capture-session overlap. Near-duplicate candidates inside each external source are grouped for resampling using dHash distance ≤4 and thumbnail MAE ≤3; these groups express similarity. No identity is inferred across unrelated source identifiers. RF-DETR uses official COCO weights and a DINOv2 backbone. ConvNeXt V2 initialization and the PatchCore encoder reference ImageNet-1k. The public initialization descriptions do not give exhaustive file-level exposure evidence for these external releases. [RF-DETR](https://rfdetr.roboflow.com/latest/learn/how-it-works/) · [ConvNeXt V2](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in1k) · [PatchCore encoder](https://huggingface.co/timm/wide_resnet50_2.tv2_in1k)

Ülger mapped `shifted_component` to `misalignment`, solder shorts to `short`, excessive and insufficient solder to Other Defect, and the supplier normal folder to supplier-normal crops. Of 3,389 entries, 212 redundant RGB duplicates were excluded, leaving 3,177. The audit found 214 file-identical pairs, the same 214 pairs after RGB decode, three near pairs, and zero cross-development byte hits. The retained labels were 2,690 normal, 101 misalignment, 192 short, 46 excessive and 148 insufficient. PCBSPDefect mapped `good` to supplier-normal crops and all other supplier labels to binary positive only. Pin bridges and missing solder retain their source meaning. All 3,519 supplier test JPGs were retained, with 2,727 defect and 792 supplier normal, zero byte or decoded duplicate pairs, 11 within-source near pairs, and zero cross-development byte hits. The audit used 334 supplier filename capture tokens to keep correlated exposures together. Neither source verifies normality beyond the supplied crop.

The SolDef_AI original-image diagnostic uses the same bundle and class-agnostic one-to-one matching at IoU ≥0.50. Top-view placement `no_good` maps to misalignment, and top `good` contributes localization truth only. The angled joint polygons map `exc_solder` and `poor_solder` to Other Defect, and eligible `good` to supplier-normal joint. Angled good polygons intersecting a spike bounding rectangle count as unknown for condition metrics. Spike polygons describe the defect extent and contribute image-positive truth. The joint and placement rectangles are separately stratified by view for interpretation. All model inputs are archive originals. Ground-truth records enter only the metric and visualization passes. Unmatched predictions have unknown background truth, and whole-image normal specificity, verified-normal FPR, mAP and physical micro-defect localization are undefined under this contract.

The protocols were frozen before model inference. Each run uses an external-diagnostic access receipt under `outputs/evaluation/external-access/<protocol-id>/access.json`. Formal independent Final Test access remained closed.

The SolDef_AI archive contains 1,636 original JPG entries, 428 identical labeled copies, 428 LabelMe JSON files and 53 TXT entries. The evaluated 428 originals comprised 228 V1, 115 V2 and 85 V2.1 images across six supplier board identifiers. The population included 116 placement defects, 239 other joint defects, 66 supplier-normal joint polygons, 120 unknown-condition polygons including eight angled good polygons that intersected spikes, and 130 spike polygons. All 428 passed the source and eligibility checks. There were zero development file matches and zero within-source exact, decoded, or near pairs. Across the three external sources, there were zero exact RGB matches. Board labels and capture dates from the supplier allow within-release comparisons, while cross-release product and capture-session correspondence remains unknown.

### Crop transfer results

| Metric | Ülger, Tier B | PCBSPDefect, Tier C |
| --- | ---: | ---: |
| Classifier threshold defect recall / FNR | 95/487 (19.51%) / 392/487 (80.49%) | 1,058/2,727 (38.80%) / 1,669/2,727 (61.20%) |
| Classifier threshold supplier-normal FPR | 20/2,690 (0.74%) | 267/792 (33.71%) |
| Classifier argmax defect recall / supplier-normal FPR | 201/487 / 297/2,690 | 1,878/2,727 / 581/792 |
| Known / Other classifier threshold recall | 80/293 / 15/194 | Undefined |
| Correct Known type / incorrect automatic type | 69/293 / 26 of 95 threshold hits, including 15 Other Defects | Undefined |
| PatchCore threshold defect recall / supplier-normal flag rate | 487/487 / 2,690/2,690 | 2,727/2,727 / 792/792 |
| PatchCore raw AUROC / AP (positives vs supplier normals) | 0.1592 / 0.0882 (487 vs 2,690) | 0.4627 / 0.7670 (2,727 vs 792) |
| Known and Other raw AUROC / AP | 0.1662 / 0.0559 (293 vs 2,690) and 0.1486 / 0.0373 (194 vs 2,690) | Undefined |
| Inference failures | 0/3,177 in each component | 0/3,519 in each component |

Ülger's three eligible target classes gave macro F1 0.6157 and balanced accuracy 0.5788 with all six output classes retained. Argmax recall was 2,393/2,690 for normal, 75/101 for misalignment, and 20/192 for short. Precision was 2,393/2,542, 75/100 and 20/23 respectively within that mapped truth subset. Short was predicted normal in 131/192 cases. At the frozen threshold, anomaly-only evidence flagged 179/194 other defects and every supplier-normal crop had anomaly evidence. The crop diagnostic bypassed localization and fusion, so these flag counts measure component behavior on supplied crops.

The 500-replicate percentile intervals use 3,174 similarity clusters for Ülger and 334 capture-linked clusters for PCBSPDefect. Classifier threshold recall was 16.33–23.22% and 34.47–43.41%, and supplier-normal FPR was 0.45–1.12% and 25.09–42.49% respectively. Raw anomaly AUROC intervals were 0.143–0.177 and 0.416–0.508. PCBSPDefect defect prevalence was 77.49%, which is the no-skill AP reference for that cohort. Cluster intervals describe observed sampling variation, with unknown coverage for future boards or sessions.

Ülger shortest-side bins below 32, 32–63, 64–127, and at least 128 px contained 1,940, 1,003, 216 and 18 crops. Classifier threshold defect recall was 1/32, 10/231, 75/207 and 9/17. The crop sizes reflect image framing. The 17 positives in the largest bin give limited evidence, and defect type frequencies can differ by size. The 3,519 PCBSPDefect crops all had shortest side ≥128 px.

| PCBSPDefect cohort | Classifier threshold recall across light1 / light2 / light3 | Supplier-normal flag FPR across light1 / light2 / light3 |
| --- | --- | --- |
| DIP backside | 188/392, 309/392, 334/392 | 28/90, 77/90, 84/90 |
| DIP frontside | 11/166, 24/166, 42/166 | 9/82, 29/82, 37/82 |
| Front flat-flex pins | 13/351, 39/351, 98/351 | 0/92, 0/92, 3/92 |

PatchCore flagged every crop in each illumination and component stratum. On Ülger the median raw response was 28.10 for supplier normals, 25.94 for Known, and 25.66 for Other Defects. PCBSPDefect medians were 26.98 for supplier normals and 26.85 for positives. The scores show a saturated operating point on both crop domains. The region experiment below checks transfer when the frozen detector supplies the crop.

| Crop probability transfer | Ülger NLL / Brier / ECE | PCBSPDefect NLL / Brier / ECE |
| --- | --- | --- |
| ConvNeXt binary raw | 0.5744 / 0.1537 / 0.1750 | 1.2353 / 0.3168 / 0.2985 |
| ConvNeXt binary frozen temperature | 0.5554 / 0.1786 / 0.2370 | 0.8368 / 0.2687 / 0.2363 |
| PatchCore frozen logistic | 9.7481 / 0.8462 / 0.8462 | 2.1388 / 0.2250 / 0.2248 |

Each binary score summary covers the complete retained dataset. The Ülger multiclass temperature evaluation covered 2,983 mapped normal/known crops. NLL changed from 0.6818 to 0.6721, multiclass Brier from 0.2733 to 0.3066, and top-label ECE from 0.0661 to 0.1465. The reliability tables use ten equal-width probability bins. Raw PatchCore distances were used for ranking and summarized separately from calibrated probabilities.

Crop latency p50/p95 was 55.76/82.54 ms and 56.77/60.73 ms for Ülger and PCBSPDefect. Throughput was 16.79 and 16.96 crops/s with sequential FP32 inference on one RTX A5000 per process. Peak GPU allocation/reserve was 1.92/1.96 GiB in both runs, and process peak RSS was about 3.10 GiB. Model loading took 5.11 s and 4.63 s, excluding bundle verification. The latency covered decode and two component calls, with anomaly p50 of 48.09 and 48.77 ms. The initial synthetic warm-up took around 1.48 and 1.70 s and two subsequent warm-ups took about 51–72 ms.

The saved examples include Ülger misalignment called `missing` at binary defect scores 0.901 and 0.918, correct misalignment at 0.987 and 0.985, and supplier-normal crops at anomaly scores 0.999994 and 0.9999997. PCBSPDefect includes a supplier-normal crop called `tombstone` with a calibrated defect score of 0.943 and an anomaly score of 0.99984. The Workspace examples include projected raw-response heatmaps and recorded scores with a reference to the supplier crop. The maps describe model response. Dataset scope prevented evaluation of patch-based defect masks.

### SolDef_AI original-image results

The full frozen Architecture D engine processed all 428 original images at 2560 × 1440. It processed 633 detector-generated ROIs, with median 1, p95 3 and maximum 6 per image. Results below use the eligible annotated object as the denominator at region level, including all misses. Whole-image counts use the original engine decisions with coverage, quality and domain safeguards in their frozen state.

| Level and metric | Result |
| --- | ---: |
| Annotated inspection-region localization at raw gate 0.25 / calibrated operating point | 67/541 (12.38%) at both, 474 misses |
| Known / Other localization | 42/116 / 0/239 |
| Region automatic defect recall | 10/355 (2.82%) |
| Known / Other automatic recall | 10/116 (8.62%) / 0/239 |
| Region evidence interception | 42/355 (11.83%) |
| Correct Known type / incorrect type | 4/116 (3.45%) / 6 of 10 matched automatic defect decisions |
| Detector misses / matched defects without automatic decision | 313 / 32 |
| Anomaly-assisted reviews / defects without matched positive evidence | 32 / 313 |
| Supplier-normal joint automatic FPR | 0/66, with 0/66 normal regions localized |
| ROI review / automatic coverage | 286/633 (45.18%) / 347/633 (54.82%) |
| Annotated-defect image automatic recall | 215/311 (69.13%); 10 of the 215 had automatic evidence assigned to an eligible defect region |
| All images automatic defective / review required | 285/428 / 143/428 |
| Image automatic coverage | 285/428 (66.59%) |
| Annotated-defect images with no positive evidence anywhere | 0/311 |
| Actual normal / research normal candidates | 0/428 / 0/428 |
| Failed image decisions / incomplete execution | 0/428 / 43/428 |

The 633 ROI events included 67 one-to-one matches, eight duplicates and 558 unmatched predictions. Among the unmatched predictions, 332 carried an automatic defect decision. 70 of the 117 images without a labeled defect were classified defective. Background and whole-image normal truth are incomplete, so these counts have unknown false-positive status. Forty-three images retained decisions with incomplete execution due to 49 rejected candidate boxes. No image reached the terminal `inference_failed` state. The normal-region FPR measures matched automatic decisions over the annotated cohort and has limited diagnostic meaning with zero matched normals.

| Original view | Images | Localized / regions | Automatic defects / eligible defects | Evidence interception | Median best ROI IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 top placement | 228 | 67/228 | 10/116 | 42/116 | 0.466 |
| V2 angled joint | 115 | 0/171 | 0/127 | 0/127 | 0.130 |
| V2.1 angled joint | 85 | 0/142 | 0/112 | 0/112 | 0.132 |

Localization by supplier board was 13/137, 14/94, 5/30, 14/40, 12/40 and 9/200 across the six identifiers. By component it was 6/55 for C0805, 5/38 for R0603, 17/346 for R0805 and 39/102 for R1206. The three filename capture dates partition these images into 67/228, 0/161 and 0/152 localizations. View, capture date, component composition and annotation geometry co-vary. The smaller angled joint annotation versus the top component-with-pads annotation, perspective, and source imaging all contribute competing explanations. The quantified error is low overlap with the annotated target. Every missed eligible defect had at least one candidate overlapping its box below the matching threshold. This supports a location or extent mismatch without identifying its specific cause.

The shortest region side was below 128 px for one region, between 128 and 255 px for 22, and at least 256 px for 518. Localization was 0/1, 0/22 and 67/518. Automatic defect recall was 0/1, 0/21 and 10/333. Evidence interception was 0/1, 0/21 and 42/333. The bins measure inspection-region geometry. The 130 spike polygons had a median area of 58,164 px² and had image-positive eligibility only. No physical defect size or small-defect segmentation sensitivity was inferred.

The 95% percentile interval from 500 board-cluster bootstrap replicates was 7.31–23.36% for localization, 1.81–4.18% for automatic defect recall, 6.07–23.31% for interception and 52.07–84.95% for the image automatic recall. Six clusters constrain the precision and scope. All bootstrap replicates with relevant support returned zero angled localizations and zero matched normal defects, so those degenerate intervals cannot establish future sensitivity or specificity.

### Calibration and failure analysis

The original-image localization score was assessed on 67 unambiguous matches and eight duplicate negatives out of 633 processed ROIs. Raw NLL/Brier/ECE of 0.3699/0.1224/0.1897 changed to 0.2301/0.0818/0.0573 with the frozen logistic calibration. The retained development calibration, on 3,902 events from the reserved development role, had corresponding post-fit values of 0.0536/0.0176/0.0041. Coverage and distributions differ. External localization ECE is conditional on the 75 eligible predictions.

Matched-ROI classification and anomaly probability coverage was 42/421 eligible binary-labeled regions, all top-view misalignment positives. Classification argmax predicted normal for 24/42, missing for 10/42 and misalignment for 8/42. At its fixed threshold it supplied 10 defect decisions, with four correct types. Its binary NLL/Brier/ECE changed from 1.5309/0.4225/0.5170 raw to 0.9490/0.3275/0.4693 calibrated. Multiclass NLL/Brier/top-label ECE changed from 3.8883/1.3716/0.6743 to 2.5649/1.1973/0.5773 on that positive-only class slice. PatchCore flagged 42/42 matched positives. The high scores on this one-class sample have no associated normal-separation AUROC/AP. The matched anomaly probability record is positive-only. Its small probability errors have limited meaning given the saturation on normal crops elsewhere. During development, the 2,105-event classifier calibration fit gave binary NLL/Brier/ECE of 0.0428/0.0098/0.0070, and the 3,741-event PatchCore calibration fit gave 0.2576/0.0756/0.0283. The corresponding raw development PatchCore AUROC/AP was 0.9575/0.9637. All probability summaries use fixed bins and existing artifacts.

Eight original-image examples include two correctly typed top-view placements, two misplaced or low-overlap ROIs, two matched `missing` predictions on a misalignment target, and two runs with rejected boxes but a retained image decision. They show supplier annotation boxes, predicted ROIs, class and anomaly confidence, fusion rule and ROI-projected heatmaps. A missed placement example returned two anomaly-backed ROIs without an assigned target. Another missed placement still produced an image-level defective decision from a different ROI. The two correct samples scored 0.974 and 0.980 on calibrated classifier defect probability. The matched wrong types show that some top-view misalignments resemble missing evidence to the classifier. PatchCore evidence converted every localized defect without an automatic decision into review, while providing no evidence tied to missed annotations. The same frozen review threshold was saturated on supplier-normal crop inputs. These observations describe model behavior and the localization bottleneck. Heatmaps show anomaly response across the crop.

### Runtime and development comparison

Original-image p50/p95 latency was 118.83/231.08 ms. Per-image p50/p95 synchronized model time was 37.96/42.36 ms for detection, 11.18/28.27 ms for classification and 48.74/141.14 ms for anomaly. Model loading took 8.48 s excluding verification, and the three synthetic warm-ups took 262.43, 16.52 and 15.05 ms. The model loop represented 6.80 images/s from the sum of timed image calls including archive decode, with 4.96 images/s over the 86.24 s diagnostic loop including bounded example rendering. Peak allocated and reserved GPU memory were 2.05 and 2.18 GiB. Process peak host RSS was 3.35 GiB. The server used Python 3.11.18, PyTorch 2.9.1+cu126 and TorchVision 0.24.1+cu126 on an RTX A5000. The Step 8.1 development reference was 116.98/267.97 ms, 7.29 images/s and 2.05/2.77 GiB. Image sizes, ROI counts and instrumentation differ. PatchCore still used the largest mean predictor time per image at 70.58 ms, about 48% of the 147.00 ms mean in this diagnostic. The earlier benchmark attributed about 79% of total mean time to anomaly calls.

The frozen P0 Policy population yielded 1,477/2,182 automatic defect hits, 1,942/2,182 interceptions, 1,138/1,176 Known automatic hits, 339/1,006 Other automatic hits, 1,118/1,176 correct Known types, 4/1,572 supplier-normal flags and 2,671/4,496 ROI reviews. SolDef_AI minus P0 Policy differences were −64.87, −77.17, −88.15, −33.70, −91.62 and −14.23 percentage points for automatic recall, interception, Known recall, Other recall, correct typing and ROI review respectively. These are observed differences between cohorts under the same frozen operating policy. The original annotation geometry, defect families, matching opportunity and case distribution differ. The separate RF-DETR Large Selection reference localized 3,845/3,928 (97.89%) versus 67/541 (12.38%) in this diagnostic. The raw Selection 1,658/2,297 automatic hits and 1,959/2,297 interceptions remain a distinct development reference. Comparing FPR across populations is especially limited by the 0/66 external normal-region coverage. No pooled external accuracy or estimated factory escape rate was computed.

### Artifact verification and research status

Each run records its frozen population in `data/external/step9/<source>/protocol.json`. Acquisition timestamps, source URLs, file sizes, checksums, and the archive-in-place handling are in `data/external/step9/source/acquisitions.json`. Reports, predictions and bounded visualization examples are under `outputs/evaluation/step9-<source>/`.

| Source | Frozen protocol identity | Predictions SHA-256 | UTC diagnostic access |
| --- | --- | --- | --- |
| Ülger | `a9cfd93a5fcac32ac7b15d51042446c4a031c034d3b38bf1c36e266b0d146848` | `695a4376b96cf38b52a196439f532a4f724f50ebdcc62311513e3d38f51f4611` | 2026-12-01 18:30:00–18:33:12 |
| PCBSPDefect | `375b04254c407db53f108b498b57e4c0c65b737928fd8e29007002269b6e515c` | `2787fcc489f15a27f77e789ebe3e4336a7be2b30a1d56e5102c405de29bc9639` | 2026-12-01 18:30:00–18:33:30 |
| SolDef_AI | `9c597edf147ac75f1634667e135e3816909fc82f5c4f7b0cc05d7f33ee0aef01` | `72fb01e135e809751e5df59a6eb80661b14738f65590ca258a4e584fcc3217fd` | 2026-12-01 18:39:05–18:40:32 |

Use `verify` on completed runs. It rechecks the access receipt, report and prediction hashes and recomputes metrics from the original frozen population and saved predictions.

The original SolDef_AI result written by the frozen evaluator used JSON boolean values for some counts in the one-region size bin. The published CLI serializes those counts as integers. The original predictions, report, receipt and matching metric values were preserved. The fingerprinted evaluator used for that run is retained as `outputs/step9-code/frozen/external_region_metrics.py`. Verification of the saved results required no new inference.

```bash
ict --workspace "$workspace" evaluation external-crops verify data/external/step9/ulger/protocol.json \
  --expected-id a9cfd93a5fcac32ac7b15d51042446c4a031c034d3b38bf1c36e266b0d146848 \
  --output outputs/evaluation/step9-ulger
```

`ict evaluation external-crops prepare --corpus ulger|pcbspdefect --archive <workspace-zip> --output <new-folder>` and `ict evaluation external-regions prepare --archive <workspace-zip> --output <new-folder>` freeze the respective contracts. The `run` commands take the same arguments as `verify` and use `ICT_DEVICE=cuda:0` and `ICT_PRECISION=fp32` with a visible GPU. Each frozen protocol identity can acquire one execution receipt. The source adapters check release pins and avoid passing labels to the model.

Step 9 exercised actual SMT original-image inspection and labeled component-level transfer. The independent Tier A Final Test criterion remains open given the partial annotation scope, normal-coverage gaps, unverified product and session correspondence, and unavailable cross-source image signature comparison. The frozen bundle remains `research_only=true` and `deployment_eligible=false`. The Step 9 results can inform a research follow-up. Production validation requires independent board lots and acquisition sessions, complete inspection-region ground truth, verified whole-image normal coverage, customer defect acceptance criteria, operational limits on misses and escalation, review workflow validation, and commercial and security checks. A future development version should study view-specific localization and anomaly score transfer on its designated development data, then reserve a fresh external evaluation cohort.

**Passed** on Windows and Linux for 41 focused external adapter, prepared/composition evaluation, inspection and API regression tests on each platform. The seven focused adapter tests also passed on both platforms after the count serialization fix. Python compilation, `pip check`, staged whitespace and local documentation link checks passed. All three CUDA diagnostic prediction artifacts matched their completion receipts and reproduced their metrics. **Not run** for protected Historical Test, independent Final Test, production acceptance, and the unrelated full CPU training suite.

## V2 Step 10 research delivery

The frozen P0 composition is RF-DETR Large at 512 px, ConvNeXt V2-Tiny and Sharded PatchCore. The common Development Protocol supported 19 Architecture/Scale Pilot candidates across nine model families, 12 Full Training or Expanded Fit runs and 24 End-to-End compositions. [Candidate inventory](#candidate-inventory) ? [Composition evaluation](#step-8-detector-generated-roi-selection)

| Internal Selection comparison | Observed results |
| --- | --- |
| Classification | Macro F1 was 0.9689 for ConvNeXt V2-Tiny, 0.9682 for EfficientNetV2-S and 0.9536 for partially tuned DINOv3 ViT-L/16. Tiny detected 1,277/1,299 known defects and flagged 19/904 supplier normals on supplied ROIs. |
| Detection | RF-DETR Small led mAP50:95 at 0.9188. Large scored 0.9080, localized 3,845/3,928 regions and hit 1,088/1,139 small regions. Faster R-CNN V2 missed 69 regions, Large missed 83 and YOLO26s missed 218 at the documented cutoff. |
| Anomaly | PatchCore pooled AUROC/AP was 0.9449/0.9477. Dinomaly Base reached 0.9228/0.9367, Dinomaly Small 0.9010/0.9203 and EfficientAD Small 0.5639/0.6624. |
| Predicted ROI | Raw Selection recovered 1,658/2,297 automatic hits and 1,959/2,297 evidence interceptions. P0 on the same Selection role yielded 1,569 and 2,025 respectively. |
| Calibration | On the reserved development calibration sample, RF-DETR localization Brier score moved from 0.03814 to 0.01762 and ConvNeXt Brier score from 0.04339 to 0.04011. PatchCore logistic calibration had Brier 0.07559. |
| P0 Policy | 1,477/2,182 automatic hits and 1,942/2,182 evidence interceptions. Known automatic hits were 1,138/1,176, correct Known type was 1,118/1,176, and Other automatic hits were 339/1,006 with Known class assignment. There were 55 detector-caused defect misses and 4/1,572 supplier-normal automatic flags. |
| Runtime | The recorded 32-image CUDA benchmark measured median 116.98 ms and p95 267.97 ms for synchronous FP32 batch-one inspection. PatchCore dominated mean component time at 107.90 ms per image. |

The captured detector score floor is 0.001, the raw ROI gate is 0.25, and the calibrated localization threshold is 0.19429536184157603. Classification uses 0.90 on calibrated defect evidence with non-normal argmax. The anomaly review cutoff is 0.7433697291566431. Anomaly-only evidence requires review. The bundle, policy, calibration, matching, fusion and model artifacts retain their existing IDs. [P0 bindings and error decomposition](#step-81-inspection-error-and-policy-diagnostics)

| External diagnostic | Population | Stored outcome |
| --- | --- | --- |
| SolDef_AI | 428 original images with partial annotated-region coverage | Localization 67/541. Automatic defect recall 10/355. Evidence interception 42/355. Known automatic recall 10/116 and Other 0/239. |
| ?lger | 3,177 deduplicated labeled crops | Classifier defect recall 95/487. Supplier-normal FPR 20/2,690. PatchCore AUROC 0.1592, with 2,690/2,690 supplier normals flagged. |
| PCBSPDefect | 3,519 binary-labeled crops from the supplier split | Classifier defect recall 1,058/2,727. Supplier-normal FPR 267/792. PatchCore AUROC 0.4627, with 792/792 supplier normals flagged. |

The two crop studies assessed component predictors on supplied crops. SolDef_AI tested original-image localization and fusion against partial, view-dependent annotation geometry. PCBSPDefect is binary-only, and ?lger uses a limited supplier taxonomy. Supplier normals have no verified production-normal implication. The Step 9 access receipts, sealed reports and saved predictions retain their recorded identities. [External contracts and fingerprints](#v2-step-9-external-generalization)

Verified Normal remains zero. Board and imaging-session independence, complete inspection-region and background labels, customer acceptance requirements, and production auto-normal remain unverified. The independent Tier A Final Test prerequisite is outstanding. Research bundle `bf5e7287fb40d9dde5bb9e79e632f84a1009be50ad09469af6bb0cf94b2d747d` remains `research_only=true` and `deployment_eligible=false`.

A subsequent research version can study broader product and view coverage, multi-session imaging, verified normals, complete region labels and an expanded defect taxonomy. Candidate experiments include product-conditioned inspection, domain-specific anomaly memory banks, domain adaptation, multi-domain fine-tuning, stress tests for illumination and magnification, external calibration, independent production validation and human review workflow validation. Any evaluation cohort reused for model development loses independence for the resulting model. Reserve a fresh independent population for its final validation.

### Delivery changes

The current CLI uses `data` for image-only acquisition, audit and preparation, `weights` for official assets, `train` for PreparedDataset fitting and `evaluate`, `compare` and `evaluation` for the research protocol. The inspection boundary uses `inspect`, `export`, `bundle` and `serve`. Explicit stages and verified reuse are documented in the [user guide](inspection-interface.md). Local batch inspection loads one composition and returns ordered image records.

Removed surfaces include the legacy setup wizard, pipeline controller and runtime job wrapper, old detector training and evaluation flags, sensor classification CLI, hardware pilot and report wrappers, streaming, persistence and dashboard API. The old MLflow extra and unused Docker job directory were removed. V2 profiles, packaged compatibility resources and the official asset catalog are retained. The source tree went from 224 to 165 tracked files, including 214 to 159 Python files. The test tree went from 57 to 40 tracked files, and the package extras went from 14 to 13.

The shared image loading, predictor, Workspace, artifact and Test custody code remains where the pinned engine or historical contracts depend on it. Existing research records and the original reproduction paths are documented in the [historical index](README.md#historical-research). The Step 10 engine fingerprint matched the original P0 manifest. No successor bundle was required.

### Step 10 verification

- **Passed** for a clean Windows wheel build, core and optional API/image installs, root and 17 command help paths, OpenAPI generation, dependency checks, compilation and Markdown links. The code-only wheel contains 169 files.
- **Passed** for the existing PreparedDataset and Development Protocol, a pinned RF-DETR Full training dry run, the three staged P0 initialization assets, all 12 selected checkpoint byte and metadata contracts, the sealed 24-composition Selection record, and the six Predicted ROI calibration and policy bindings. The three external completion receipts matched the recorded predictions and reproduced their metrics.
- **Passed** on Linux CUDA for P0 manifest verification, CLI single and batch inspection, and loopback API startup, health, readiness, model metadata, single and batch predictions, request IDs, input and upload guards, and OpenAPI. CLI and HTTP matched both prior PCB development samples in decisions, boxes, types, scores and reasons within 10??. One sample was defective with two ROIs and one required review with one ROI.
- **Passed** on Windows for 31 focused CLI, inspection and external adapter regressions and seven final CLI and acquisition interface checks. A broader Windows run recorded 336 passed and two symlink-related skips. Its group finalization and Faster R-CNN allocation failures passed on isolated retry. The isolated PatchCore development test also passed after whole-suite runs encountered native PyTorch access violations. A native PatchCore access violation reproduced at Step 9.
- **Passed** for 374 Linux cases in the CPU-selected broad suite. **Failed** for two historical checkpoint resume cases on each host with incompatible legacy library pins. Two historical Windows sensor embedding exact-equality cases also failed at Step 9. The Linux DataLoader worker test timed out in both revisions. The default-visible CUDA fixture also had the same CPU versus CUDA PatchCore numerical mismatch on Step 9. These outcomes bound the regression claim.
- **Not run** for protected Historical Test, independent Final Test, production acceptance, new model training, or external diagnostic inference. The baseline and candidate checks used synthetic fixtures and stored artifacts, with limited actual CUDA inspection on prior development samples.

## Hardware-adaptive detector pilots

The remaining sections document historical V1 commands and measurements. Use the [pinned Step 9 checkout](https://github.com/Sipsam/2026_ICT_Model/tree/1da6bf6e9674e2185f6f9166a2db72175a86caa4) to reproduce them.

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

## V2 Step 21 research normal decision replay

The Step 21 grid did not qualify a P1 operating policy. Policy development
replay found annotated defect ROIs accepted by every candidate with nonzero
image acceptance. The public research MVP still uses P0.
There is no new policy or Portable Bundle identity.

### Protocol and lineage

Selection was designated for threshold search and Policy for development
validation, using fixed memberships and the existing predicted-ROI caches and
calibrations. The Windows selection backup held the Selection receipts, but
the three RF-DETR Large 512, ConvNeXt V2-Tiny and Sharded PatchCore prediction
files were absent. The Linux research host required additional Tailscale
authentication. Replay proceeded as a Policy diagnostic with selection
withheld. Protected historical and independent Final Test data stayed closed.
The reported web inspection and external diagnostics were excluded from
threshold ranking.

The replay verifies Portable Bundle
`88cc2baf462b17acc94a4d1d394c2317b107d18b12a2dcd21c194ab5a2c8a613`,
its receipt for source Research Bundle
`bf5e7287fb40d9dde5bb9e79e632f84a1009be50ad09469af6bb0cf94b2d747d`,
and the calibration, policy, checkpoint, dataset and role bindings. PreparedDataset
`c52466dac7f6ed7b08e1a355fc5b6001d973431d9f51c03246e81e8706bdeb96` and
Development Protocol
`10c6c8c52b4f5c7c9faf6be2f621c5c3bed884f2321cfb674a448010cb5ba6ab`
are the existing Step 8 inputs. The local P0 ZIP SHA-256 matched
`7bd09665bafe0bf4b274f9c56f1b6ff6ceca25724516ae77b9a7e32b3cc1752d`.

| Policy cache | Prediction rows | Artifact fingerprint |
| --- | ---: | --- |
| Detector | 1,815 | `f2633d7ccb2764b69d3459f74aecfd876f1fda4ad6ba2eaa2a71eb55a71ce217` |
| Classifier | 4,496 | `1b6818b2777dc445d6ab762ced6dff31151ab9d71d581b9dc8f0d506649d67ed` |
| Anomaly | 4,496 | `a05fb6a5d0ff3e5c5ecb7c446213bedf729e0c723411e1fb9d15def4bc871292` |

Require a P0 missing-evidence review, three valid calibrated scores,
positive P0 localization evidence, a normal class prediction, low anomaly
evidence, and absence of defect evidence, conflicts and failures. Unknown
image quality and domain can be carried through as unknown. An image
qualifies only if its P0 result is review-required, its execution is complete
and every retained ROI qualifies. The geometry variant also rejects crops
touching the frame and ROIs flagged by the existing overlap rule (IoU ≥ 0.90).
Ground-truth matching uses the existing one-to-one association at IoU ≥ 0.50
only for metrics. The P0 capture floor remains 0.001 and the ROI floor 0.25.

Compare inclusive localization floors 0.19429536184157603, 0.50, 0.70,
0.80, 0.90 and 0.95, calibrated classification defect ceilings 0.005,
0.01, 0.02, 0.05, 0.10 and 0.20, and calibrated anomaly ceilings 0.01,
0.02, 0.05, 0.10 and 0.20. This yields 180 threshold combinations per
family. Eligibility requires preservation of P0 automatic defects, known
and anomaly evidence, and failure behavior. Each role must show positive
image coverage and zero observed false normals at the annotated ROI and
image levels. Rank eligible Selection configurations by image acceptance
then accepted supplier-normal matched ROIs. Break ties using the geometry
guard, higher localization floor, lower anomaly ceiling and lower classifier
ceiling. Freeze a single Selection candidate for Policy replay. Observed
false-normal original images in the external stress test would also block
release.

The localization score is logistic-calibrated match evidence. It is distinct
from detector confidence and measures one predicted region. The calibrated
classifier defect score is 1 minus the temperature-scaled normal class
score. The UI class scores show the raw softmax. The anomaly evidence is a
logistic transform of a PatchCore score, with calibration tied to the
development cohort and predicted-crop contract. In Policy, localization
had a median of 0.999985 and an interquartile range of 0.998480 to 0.999992.
The smallest calibrated classifier defect score was 0.00556, so the 0.005
ceiling allowed zero regions. The anomaly evidence median was 0.87698 with
an interquartile range of 0.17876 to 0.98699. The original PatchCore
score has model-specific units. No score estimates complete image coverage.

### Policy development results

There were 4,496 predicted ROIs and 1,815 images, including 1,151 images
with at least one annotated defect. ROI truth denominators are 1,572
supplier-normal, 1,176 Known and 1,006 Other annotations, including misses.
The normal counts below denote counterfactual research acceptance.

| Candidate (location, classification, anomaly) | Predicted normal ROIs | Supplier-normal accepted | Known false normal | Other false normal | Normal images | Defect-bearing normal images | ROI / image reviews |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P0 | 0 | 0 | 0 | 0 | 0 | 0 | 2,671 / 908 |
| 0.95, 0.005, 0.01 | 0 | 0 | 0 | 0 | 0 | 0 | 2,671 / 908 |
| 0.80, 0.02, 0.05 | 674 | 671 | 1 | 1 | 174 | 0 | 1,997 / 734 |
| 0.80, 0.02, 0.05 with geometry guard | 533 | 531 | 1 | 1 | 96 | 0 | 2,138 / 812 |
| 0.95, 0.05, 0.05 | 687 | 684 | 1 | 1 | 179 | 0 | 1,984 / 729 |
| P0 localization floor, 0.20, 0.20 | 1,149 | 1,112 | 1 | 17 | 371 | 3 | 1,522 / 537 |
| P0 localization floor, 0.20, 0.20 with geometry guard | 809 | 795 | 1 | 12 | 200 | 2 | 1,862 / 708 |

At the middle point, automatic normal coverage would be 15.0% of predicted
ROIs, 42.7% of supplier-normal annotations and 9.6% of images. Image review
would fall by 19.2% (174/908). The false-normal rates are 1/1,176 (0.085%)
Known and 1/1,006 (0.099%) Other. Observed annotated defects account for
2/674 (0.30%) accepted ROIs. The 0/174 observed false-normal images has
an illustrative one-sided 95% binomial upper bound of 1.71% under independent
sampling. Group dependence, partial annotations and prior development
exposure limit interpretation of that bound.

At the loosest point, 3/1,151 (0.26%) annotated-defect images qualified,
or 3/371 (0.81%) among accepted images. Two of the three contained a missed
defect annotation. In all, 7 accepted images at this point contained a missed
annotation and 19 accepted ROIs had unknown background truth. The middle
point still had four accepted images containing missed annotations and
141 accepted border-touching ROIs. The geometry variant removed accepted
border crops while retaining both annotated false-normal defects at that
point. Across Policy there were 14/1,176 Known and 41/1,006 Other detector
misses. Low anomaly evidence and a normal classification were both present
on each accepted defect ROI. Matched targets with uncertain annotation
coverage and unmatched predictions prevent claims of normal precision.

Automatic defects remain 1,825 predicted ROIs and 907 images. Automatic
defect recall is 1,477/2,182 annotated defects (67.69%) and matched evidence
interception is 1,942/2,182 (89.00%). The supplier-normal automatic-defect
FPR is 4/1,572 (0.25%). There are 964 anomaly reviews and 830 conflicts.
1,115/1,151 defect-bearing images had automatic-defect or unknown-anomaly
evidence somewhere in the image, and 1,102/1,151 had evidence associated
with a matched defect annotation. There were zero failed, partial and
zero-retained-ROI images in this Policy cache. Synthetic checks exercise
those paths.

Lowering the middle-point localization floor back to P0 preserved 674 ROI
and 174 image acceptances. Removing the additional classifier ceiling while
retaining the P0 classifier evidence gate increased those counts to 691 and
180. Removing the additional anomaly ceiling while retaining the P0
anomaly review gate yielded 1,475 ROIs and 474 images, including 117
annotated defect ROIs and 23 defect-bearing images. None of the 300 grid
settings with nonzero image acceptance met the predeclared Policy criteria.

### Windows CPU spot checks

Three approved development originals exercised the verified Portable P0
bundle with four intra-op threads and one inter-op thread. The existing
defective reference retained two `cold_solder` objects and a complete
`defective` image result. A development image with Other Defect annotations
also returned complete `defective`, with six predicted ROIs classified as
`missing`. This model type does not establish the annotated defect type.
The supplier-normal image produced one ROI with raw and calibrated
localization of 0.97177 and 0.99999, calibrated classifier defect evidence
of 0.00955, and raw and calibrated anomaly scores of 18.71945 and
0.01700. P0 returned `review_required` with a complete execution, a
normal-candidate flag, and unknown coverage, quality and domain. The
middle-point replay would accept that ROI without the geometry guard.
Its crop touches the image boundary and the geometry variant would keep
it in review. Both defective results retain their known-defect signals
in the replay. The same saved model evidence feeds both decisions.
The three measured inference times were 59.77 s, 404.10 s and 12.89 s on
the shared local host. The measurements are spot checks with concurrent
verification work.

### External stress test and decision

The replay checked the three Step 9 prediction files and frozen label
protocols against their pinned identities and prediction hashes. SolDef_AI
had zero accepted images across the grid, with 428 original images, 311
images with annotated defect evidence, and 43 incomplete executions. Only 42/311 defect
images had evidence associated with a matched defect annotation. It localized
67/541 eligible annotated regions and missed 74/116 Known,
239/239 Other and 66/66 supplier-normal regions. Its severe localization
gap and the development cases with missed defects show why localized normal
evidence alone cannot establish whole-image coverage. The Ülger cache has
3,177 scored crops out of 3,389 protocol entries. PCBSPDefect has 3,519 of
3,519 scored crops. Neither crop diagnostic passed the paired component
cutoffs anywhere in the grid. These diagnostics use supplier labels and
reference crop geometry. They provide no PCB-wide normal rate.

P1 operating-policy activation is withheld. P0 retains its
`research_only=true`, `deployment_eligible=false` and
`redistribution_verified=false` qualifications. Verified Normal population
remains zero. Coverage, quality qualification, external generalization and
the independent Tier A Final Test requirement remain unresolved.

Replay against the preserved Workspace to generate the full aggregate matrix
and rates. Use a fresh private report path. The report for this replay has
SHA-256 `d08ce2e49017be804946686be97501ccb89ba140b9fd4593ac97abfc5593dd09`.

```powershell
$env:PYTHONPATH = 'src'
python scripts/research_normal_diagnostics.py --workspace D:/ICT_Workspace --output PATH_TO_NEW_REPORT.json
```
