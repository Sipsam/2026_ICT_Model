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
