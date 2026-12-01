# ICT model families and historical detector initialization

## Architecture D candidates

The V2 baseline combines region detection, ROI classification, and ROI anomaly detection. The shared registry serves three adapters for each Architecture D model family, plus the historical YOLO11, Faster R-CNN MobileNetV3-FPN and RT-DETR R18 paths. [Prepared Dataset and views](data-access.md#architecture-d-prepared-dataset), [Object Detection training](#v2-object-detection-training), [ROI classification training](#v2-roi-classification-training), [Anomaly Detection training](#v2-anomaly-detection-training)

### Candidate IDs, weights and terms

Review date: 2026-11-25. The eligibility columns describe upstream terms for the indicated assets. Project data permission, package notices and approval of the intended use still apply. **Conditional** requires the stated terms or permissions to be checked. **Unverified** means an asset-specific grant was not found. **Blocked** applies to the indicated deployment under the current license. A deployment-eligible upstream asset still requires runtime and product validation.

| Family and architecture | Backend ID, scale and official weight | Code and weight terms | Research | Enterprise deployment |
| --- | --- | --- | --- | --- |
| Detection · Faster R-CNN ResNet50-FPN V2 | TorchVision `torchvision.models.detection.fasterrcnn_resnet50_fpn_v2`, ResNet-50, `FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1` | BSD-3-Clause code. TorchVision flags possible separate model or training-data terms. The builder publishes the checkpoint without a separate asset license grant in its API page. [Model](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html) · [Code license](https://github.com/pytorch/vision/blob/main/LICENSE) · [Weights terms note](https://github.com/pytorch/vision/blob/main/docs/source/models.rst) | Conditional for the named weights | Unverified for the weights and their redistribution |
| Detection · YOLO26 | Ultralytics `YOLO`, `yolo26n/s/m/l/x.yaml` and matching `yolo26n/s/m/l/x.pt` detect variants, Pilot s and m | Vendor applies AGPL-3.0 to code and models. Enterprise is the vendor's route for closed commercial integration without AGPL obligations. [Model](https://docs.ultralytics.com/models/yolo26/) · [Vendor license](https://www.ultralytics.com/license) | Conditional on AGPL compliance | Conditional on AGPL compliance or Enterprise terms |
| Detection · RF-DETR | `rfdetr.RFDETRSmall` / `RFDETRMedium`, `rf-detr-small.pth` / `rf-detr-medium.pth` COCO checkpoints. Nano and Large also exist in the Apache detection line. | Apache-2.0 for package and selected weights. The publisher lists Atto/Femto/Pico and XLarge/2XLarge under its separate Platform Model License via the plus package. [Release](https://github.com/roboflow/rf-detr/releases/tag/1.12.1) · [Models and licenses](https://rfdetr.roboflow.com/latest/faq/) | Research eligible | Deployment eligible for the selected Apache assets |
| Classification · DINOv3 ViT-S/16 | timm `vit_small_patch16_dinov3.lvd1689m`, encoder with 16-pixel patches and LVD-1689M weights. Meta Hub ID `dinov3_vits16`, model card `facebook/dinov3-vits16-pretrain-lvd1689m`. | timm code Apache-2.0. Meta code and encoder weights use the DINOv3 License, including for the timm conversion. Meta's card gates access on account information and acceptance. The license includes research attribution, downstream agreement and restricted-use terms. [Meta model card](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) · [timm model card](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) · [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) | Conditional on access and license | Conditional on authorized acceptance, permitted use and distribution terms |
| Classification · ConvNeXt V2-Tiny | timm `convnextv2_tiny.fcmae_ft_in1k`, Tiny, FCMAE and ImageNet-1K fine-tuned weights | timm code Apache-2.0, Meta upstream code MIT. Selected weights CC BY-NC 4.0. [timm code](https://github.com/huggingface/pytorch-image-models) · [Meta repository](https://github.com/facebookresearch/ConvNeXt-V2) · [Weight card](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in1k) | Conditional on noncommercial purpose and attribution | Blocked for commercial use of these weights absent separate rights |
| Classification · EfficientNetV2-S | TorchVision `torchvision.models.efficientnet_v2_s`, S, `EfficientNet_V2_S_Weights.IMAGENET1K_V1` | BSD-3-Clause code. Separate checkpoint and training-data terms may apply. [Model and transforms](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_v2_s.html) · [Weights terms note](https://github.com/pytorch/vision/blob/main/docs/source/models.rst) | Conditional for the named weights | Unverified for the weights and their redistribution |
| Anomaly · PatchCore | `anomalib.models.Patchcore`, Wide ResNet-50-2 with `layer2`, `layer3`. Explicit encoder weight candidate `wide_resnet50_2.tv2_in1k`. ICT fits a PCB memory bank. | Anomalib and timm code Apache-2.0. The timm encoder card declares BSD-3-Clause and traces to TorchVision. Verify upstream asset terms for the intended redistribution. [Pinned PatchCore reference](https://anomalib.readthedocs.io/en/lib-v2.7.1/markdown/guides/reference/models/image/patchcore.html) · [Encoder card](https://huggingface.co/timm/wide_resnet50_2.tv2_in1k) | Research eligible under the encoder card terms | Conditional on exact encoder and downstream asset review |
| Anomaly · EfficientAD | `anomalib.models.EfficientAd`, `model_size="small"` / `"medium"` in 2.6.2. The pinned API expects `pretrained_teacher_small.pth` / `pretrained_teacher_medium.pth`. | Anomalib code Apache-2.0. The published teacher grant and the auxiliary image terms require separate review. [Pinned API](https://anomalib.readthedocs.io/en/lib-v2.6.2/markdown/guides/reference/models/image/efficient_ad.html) · [Teacher release](https://github.com/open-edge-platform/anomalib/releases/tag/efficientad_pretrained_weights) · [License clarification](https://github.com/open-edge-platform/anomalib/issues/3710) | Unverified for published teacher and auxiliary data | Unverified for published teacher and auxiliary data |
| Anomaly · Dinomaly | `anomalib.models.Dinomaly`, default `encoder_name="vit_base_patch14_reg4_dinov2"`, encoder weight `vit_base_patch14_reg4_dinov2.lvd142m`. DINOv2 small and large variants are also supported with their corresponding feature layers. | Anomalib and timm code Apache-2.0. Selected DINOv2 register encoder card declares Apache-2.0. [Pinned Dinomaly reference](https://anomalib.readthedocs.io/en/lib-v2.7.1/markdown/guides/reference/models/image/dinomaly.html) · [Encoder card](https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m) | Research eligible | Deployment eligible under the selected encoder's published terms |

### Stable versions and runtime compatibility

The table records release metadata, including ranges used by package resolvers. Keep Python 3.11. A common documented starting pair is PyTorch **2.14.1** with TorchVision **0.29.1**. PyTorch **2.15.0** and TorchVision **0.29.2** were also stable at review time. TorchVision 0.29 uses the ABI introduced in PyTorch 2.14. Use the same CPU or CUDA build channel for the pair and validate the selected wheels and driver on the target. The official Windows CPU and Linux CUDA wheels establish platform availability for the framework. They do not establish backend-level operator, training or export compatibility. [PyTorch wheels](https://pytorch.org/get-started/previous-versions/) · [TorchVision 0.29.2](https://github.com/pytorch/vision/releases/tag/v0.29.2)

| Backend and verified stable release | Published requirements relevant to Python 3.11 | Windows CPU and Linux CUDA |
| --- | --- | --- |
| TorchVision 0.29.2 | Python >=3.10 except 3.14.1 in metadata, paired Torch >=2.14. | CPU and CUDA framework wheels. Validate detection operators including NMS and RoIAlign. [Metadata](https://pypi.org/project/torchvision/0.29.2/) |
| Ultralytics 8.4.218 | Python >=3.8, Torch >=1.8 excluding 2.4.0 on Windows, TorchVision >=0.9, NumPy, OpenCV and Ultralytics runtime dependencies. The package minima cover multiple architectures and do not qualify YOLO26 on every combination. | CPU and CUDA device selection via PyTorch. Validate both inference paths on the pinned build. [Release](https://github.com/ultralytics/ultralytics/releases/tag/v8.4.218) · [Metadata](https://pypi.org/project/ultralytics/8.4.218/) |
| RF-DETR 1.12.1 | Python >=3.10, Torch >=2.2, TorchVision >=0.17, Transformers >=5.1,<6 and Supervision >=0.29. The train extra adds Lightning >=2.6,<3 excluding 2.6.2/2.6.3, TorchMetrics detection, COCO dependencies and a pinned `torch-hungarian` prerelease dependency. | Documents CPU and CUDA train/infer. Validate Windows native dependencies and matching backend. Optional CUDA accelerators have separate requirements. Its Transformers range conflicts with the legacy RT-DETR extra's 4.57.6 pin. [Metadata](https://pypi.org/project/rfdetr/1.12.1/) · [Training API](https://rfdetr.roboflow.com/latest/learn/train/training-parameters/) |
| timm 1.0.31 | Python >=3.10, Torch and TorchVision without package-level version floors, Hugging Face Hub and safetensors. | PyTorch CPU and CUDA paths. Validate encoder operators, precision and ROI cost. [Metadata](https://pypi.org/project/timm/1.0.31/) |
| Anomalib 2.7.1 | Python >=3.10, Torch >=2.10 and TorchVision >=0.25 for CPU / cu126 / cu130 extras. timm, Lightning >=2.6 excluding 2.6.2/2.6.3, TorchMetrics >=1.8.2 and other image dependencies. | CPU and numbered CUDA extras include Windows/Linux markers. Resolve optional codec wheels and system dependencies on the actual target. [Metadata](https://pypi.org/project/anomalib/2.7.1/) · [Pinned model reference](https://anomalib.readthedocs.io/en/lib-v2.7.1/markdown/guides/reference/models/image/) |

The Step 3.2 CPU environment uses the verified versions in the training section below. Keep the legacy YOLO11 and RT-DETR extras in a separate environment. Their Ultralytics 8.3.228 and Transformers 4.57.6 pins conflict with the Step 3.2 versions.

### Upstream adapter behavior

- **Faster R-CNN** takes image tensors and box/label dicts in training mode and emits loss terms. Eval returns boxes, labels and scores. In the checked V2 builder both weight arguments default to None. Supplying backbone weights independently of the detector can trigger an ImageNet checkpoint download. TorchVision's ordinary RPN and ROI matching use unmatched regions as background. The standard Faster R-CNN API does not provide a general partial-label loss mask. [Published model](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html) · [Tagged implementation](https://github.com/pytorch/vision/blob/v0.29.2/torchvision/models/detection/faster_rcnn.py)
- **YOLO26** uses `YOLO(...).train(...)` and `.predict(...)`. Named checkpoint shortcuts can fetch assets. In the reviewed release, prediction and validation use the one-to-many head with NMS by default, and `nms=False` selects the one-to-one NMS-free path. Export can either leave NMS external or embed it where supported. Standard YOLO txt labels carry class and box coordinates. A partial-label loss policy remains unverified. [Release config](https://github.com/ultralytics/ultralytics/blob/v8.4.218/ultralytics/cfg/default.yaml) · [Inference modes](https://docs.ultralytics.com/guides/end2end-detection) · [Dataset format](https://docs.ultralytics.com/datasets/detect/)
- **RF-DETR** provides `.train(...)` and `.predict(...)` and accepts a local checkpoint path. Published checkpoint names can trigger caching and download. For a separate backbone initialization, record its exact asset and terms. An Apache RF-DETR checkpoint does not settle terms for arbitrary encoder assets. COCO crowd rows can affect evaluation, and the documented loader drops them from train targets. This evidence does not establish a partial-label training loss mask. [Checkpoint and caching FAQ](https://rfdetr.roboflow.com/latest/faq/) · [Crowd handling](https://rfdetr.roboflow.com/latest/reference/training/)
- **DINOv3 and ConvNeXt V2** use `timm.create_model`, model-specific data config and PyTorch train/eval. DINOv3 supplies features for a new six-class head. Compare frozen, partially tuned and fully tuned regimes on Development data. ConvNeXt V2-Tiny supplies a starting checkpoint, with ConvNeXt V1 or another verified backbone as a contingency if weights cannot be cleared. timm `pretrained=True` can fetch upstream assets. [DINOv3 configuration](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/blob/main/config.json) · [ConvNeXt V2 configuration](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in1k)
- **EfficientNetV2-S** uses a TorchVision classifier and a replacement head. The published reference weights resize and center crop to 384 with bilinear interpolation and ImageNet normalization. The weights option can fetch the checkpoint. Verify ROI geometry and throughput before fixing ICT transforms. [Weights and transforms](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_v2_s.html)
- **Anomalib** exposes `Engine.fit` and `Engine.predict`. PatchCore fits via normal feature extraction and coreset memory-bank construction. Its default pretrained encoder can fetch weights. Dinomaly fits feature reconstruction against a frozen DINOv2 encoder and initializes timm with pretrained weights. EfficientAD's fit path can download a teacher archive and Imagenette when local assets are absent. Its reference trains with batch size 1 and needs normal training images plus the auxiliary ImageNet penalty corpus. Stage reviewed local assets before running these paths and block unapproved network downloads. Anomalib's Apache-2.0 code grant is separate from encoder, teacher and auxiliary corpus terms. [Anomalib source license](https://github.com/open-edge-platform/anomalib/blob/main/LICENSE) · [Engine example and model APIs](https://anomalib.readthedocs.io/en/lib-v2.7.1/markdown/guides/reference/models/image/) · [EfficientAD teacher setup](https://github.com/open-edge-platform/anomalib/blob/main/src/anomalib/models/image/efficient_ad/lightning_model.py)

Step 3.3 covers anomaly adapters and fit artifacts for the memory bank or learned model. The shared registry, device selection, Workspace, configuration, offline weight verification and atomic artifact writes are available to both steps. Historical detector checkpoints use their original model IDs and class order.

## V2 Object Detection training

### Step 7.0 official assets and Pilot profiles

The [machine-readable asset catalog](../src/ict_pipeline/models/pretrained_assets.json) pins the publisher URL, revision, filename, exact download bytes and publisher fingerprint. `ict weights list` reports expected paths and receipt presence locally. A fresh Workspace has no staged assets. The selected defaults total **3,088,636,452 bytes** including EfficientAD's auxiliary archive. Including YOLO26 m, RF-DETR Medium and Dinomaly Small, the complete catalog totals **3,626,130,275 bytes**. Reserve additional space for extracted Train images, temporary verified copies and Run checkpoints.

| ICT model | Asset IDs and exact files | Download bytes and publisher fingerprint | Access and use |
| --- | --- | --- | --- |
| `fasterrcnn_resnet50_fpn_v2` | `fasterrcnn-coco`, `fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth`, COCO_V1 | 175,221,657. SHA-256 prefix `dd69338a` | Public source. Conditional research. Commercial use and redistribution require weight and COCO terms review. [TorchVision weights policy](https://github.com/pytorch/vision/tree/v0.24.1#pre-trained-model-license) |
| `yolo26` | `yolo26-s` and `yolo26-m`, `yolo26s.pt` and `yolo26m.pt`, release v8.4.0 | 20,422,725 / 44,255,705. Full SHA-256 in GitHub release metadata | Public source. Research and redistribution conditional on applicable AGPL-3.0 or Enterprise terms. Proprietary deployment requires confirmed rights. [Release](https://github.com/ultralytics/assets/releases/tag/v8.4.0) · [Publisher terms](https://www.ultralytics.com/license) |
| `rf_detr` | `rf-detr-small` and `rf-detr-medium`, publisher URL basename `checkpoint_best_regular.pth`, backend local names `rf-detr-small.pth` and `rf-detr-medium.pth` | 386,045,550 / 404,992,918. MD5 in the pinned backend | Public standard COCO checkpoints with embedded DINOv2 encoder. Apache-2.0 permits research, commercial use and redistribution under its conditions. Review the whole product's third-party terms separately. [Pinned weight registry](https://github.com/roboflow/rf-detr/blob/1.12.1/src/rfdetr/assets/model_weights.py) · [RF-DETR licensing](https://rfdetr.roboflow.com/latest/faq/) |
| `dinov3_vits16` | `dinov3-small`, timm `vit_small_patch16_dinov3.lvd1689m/model.safetensors` | 86,362,376. Full Hub SHA-256 | Hub metadata for this timm conversion is public. Meta's original distribution requires authorized acceptance. Use and commercial eligibility are conditional on the DINOv3 License, including publication attribution and redistribution with the agreement. [timm card](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) · [Meta license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) · [Meta access FAQ](https://github.com/facebookresearch/dinov3/issues/108) |
| `convnextv2_tiny` | `convnextv2-tiny`, timm `convnextv2_tiny.fcmae_ft_in1k/model.safetensors` | 114,561,694. Full Hub SHA-256 | Public source. Noncommercial research and sharing under CC BY-NC 4.0 conditions. Commercial deployment needs separate rights. [Weight card](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in1k) |
| `efficientnetv2_s` | `efficientnetv2-s`, `efficientnet_v2_s-dd5fe13b.pth`, IMAGENET1K_V1 | 86,721,253. SHA-256 prefix `dd5fe13b` | Public source. Conditional research. Weight and ImageNet terms review for commercial use and redistribution. [TorchVision weights policy](https://github.com/pytorch/vision/tree/v0.24.1#pre-trained-model-license) |
| `patchcore` | `patchcore-wrn50`, timm `wide_resnet50_2.tv2_in1k/model.safetensors` | 275,835,296. Full Hub SHA-256 | Public source. Hub declares BSD-3-Clause for this conversion. Research conditional on applicable terms. TorchVision upstream and training-data terms remain under review for enterprise use and redistribution. [Weight card](https://huggingface.co/timm/wide_resnet50_2.tv2_in1k) |
| `efficientad` | `efficientad-small`, `efficientad_pretrained_weights.zip` → `efficientad_pretrained_weights/pretrained_teacher_small.pth`. `imagenette2`, `imagenette2.tgz` → `imagenette2/train` | 39,960,466 + 1,557,161,267. Full archive SHA-256 pins in Anomalib 2.6.2 | Public endpoints. Research, commercial use and redistribution are unverified for the teacher grant and auxiliary image rights. [Teacher release](https://github.com/open-edge-platform/anomalib/releases/tag/efficientad_pretrained_weights) · [Pinned asset declarations](https://github.com/open-edge-platform/anomalib/blob/v2.6.2/src/anomalib/models/image/efficient_ad/lightning_model.py) · [Imagenette](https://github.com/fastai/imagenette) |
| `dinomaly` | `dinomaly-base` and `dinomaly-small`, timm `vit_base_patch14_reg4_dinov2.lvd142m/model.safetensors` and `vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors` | 346,344,168 / 88,245,200. Full Hub SHA-256 | Public Apache-2.0 encoder conversions. Research, commercial use and redistribution subject to license conditions and product-level review. [Base weights](https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m) · [Small weights](https://huggingface.co/timm/vit_small_patch14_reg4_dinov2.lvd142m) |

Backend code licenses remain separate. TorchVision uses BSD-3-Clause, timm and Anomalib use Apache-2.0, and Ultralytics and the RF-DETR standard line have the terms above. The original ConvNeXt V2 code uses MIT, and the original Meta DINOv3 code and weights share the DINOv3 License. The Anomalib code grant does not establish terms for the EfficientAD teacher or the auxiliary images. The current draft supports internal annotation-level PCB research.

#### Staging and preview

```bash
ict --workspace "$WORKSPACE" weights list
ict --workspace "$WORKSPACE" weights fetch rf-detr-small --dry-run
# Run the next line when publisher terms and the approved research scope permit acquisition.
ict --workspace "$WORKSPACE" weights fetch rf-detr-small --approve-download
ict --workspace "$WORKSPACE" weights verify rf-detr-small
ict --workspace "$WORKSPACE" weights profile rf-detr-small configs/training/rf_detr.yaml > rf-detr.local.yaml
ict --workspace "$WORKSPACE" --config "$CORE" train --model rf_detr --dataset "$DRAFT" \
  --expected-id "$DATASET_ID" --protocol-id "$PROTOCOL_ID" --profile rf-detr.local.yaml --stage pilot --dry-run
```

Each asset occupies one Workspace directory under `weights/ict-v2/` with the original payload and a verification receipt. Fetch stages bytes in a temporary directory, checks the publisher size and fingerprint, calculates local SHA-256 and publishes the directory after verification. Fetch reuses a verified asset and rejects mismatched existing content. Catalog research review notes appear in `weights list` and download previews. The receipts retain the exact publisher pins and license metadata independently of those notes. EfficientAD extracts the single teacher member and the separate Imagenette Train directory, retaining each official archive. Profiles pin the teacher bytes and the auxiliary tree separately. The profile command emits YAML with paths relative to its destination directory when both paths share a volume. Set `--profile-dir` when redirecting to a different directory. In Windows PowerShell write the YAML with `Set-Content -Encoding utf8`. The tracked templates and staged assets can be reused across runs. Profile generation binds the actual target backend version and expects dependencies to be installed. [Step 7.2 asset decisions](gpu-training-pilot.md#official-asset-decisions)

Run the command sequence with each model's template under [configs/training](../configs/training/). Use `rf_detr_medium.yaml` and `rf_detr_large.yaml` for the official 576- and 704-pixel profiles in RF-DETR 1.12.1. The 512-pixel comparison sets `image_size: 512` after resolving the pinned asset. YOLO26 s, m and l share the 640-pixel template and retain the existing license requirement. The Dinomaly template starts at Base and also accepts Small via the selected asset. Classification uses the same 4,096-object cap with frozen DINOv3 and full CNN tuning. Detectors use the same 2,048-image cap and default to `inspection_region`. The draft's `defect_aware` task remains available. PatchCore starts with 128 normal crops, layer2/layer3 features and a 1% coreset in one fit. EfficientAD and Dinomaly start with up to 512 normal crops and two epochs. The gradient profiles use two epochs as an adjustable resource Pilot starting point. Models with configurable augmentation start with augmentation disabled. Batch, workers, accumulation, and precision come from core ResourceSettings. Start with one sample per batch, FP32, and single-GPU execution. Update after measuring representative inputs. EfficientAD requires batch size 1. PatchCore requires FP32 and accumulation 1.

The dry run uses the fit setup against the pinned draft and protocol, including the selected population, dependencies, device, checkpoint compatibility and model construction. It reports the resolved contract, parameters and usable output-volume space, and cleans up temporary working files. It exits before data export, optimizer steps, inference, feature extraction and checkpoint publication. A successful Dry-run establishes setup compatibility for the specified files and device. Substituting `--approve-train` requires separate authorization for that Pilot. Evaluate its selected checkpoint independently with the pinned Selection role using the commands below.

For an uncapped template, pass `ict weights profile <asset> <template> --stage full` and use `ict train --stage full` with the resolved profile. The [Step 7.3 full templates](../configs/training/full/) keep the full Train and Selection populations.

#### Pretrained transfer boundaries

- Faster R-CNN V2 validates the 91-slot COCO tensor layout and replaces both the ROI classifier and box predictor for the ICT task. YOLO26 validates the registered COCO scale and retains the backbone and regression tensors while resetting both end-to-end classification towers. Native YOLO26 pickle deserialization requires an explicit trusted flag **and** the publisher's full SHA-256 for the selected scale. Flat local tensor fixtures use tensor-only loading.
- RF-DETR validates the 91-slot architecture with the encoder download disabled. ICT reads the native `.pth` model state with the pinned backend's restricted decoder. Detection-only checkpoints published before keypoint support may omit the empty `_kp_active_mask` buffer. ICT records the omission and keeps the configured default while requiring the learned tensors to match the configured architecture. At a custom Medium or Large resolution, ICT checks the native positional grid and uses RF-DETR's bicubic resizer before strict transfer. Class prediction layers in the decoder and encoder proposals start fresh. The encoder, projection and box regression state come from the detector checkpoint. Scratch construction and checkpoint inference use `pretrain_weights=None` and `load_encoder_weights=False`.
- DINOv3 loads the pinned timm encoder before replacing its head. ConvNeXt V2 Tiny and Base and EfficientNetV2 S and M validate their source ImageNet-1K state, then initialize a six-class ICT head. Only DINOv3 supports explicit partial block tuning. A frozen profile trains the new head and holds the frozen modules in evaluation mode.
- PatchCore's frozen encoder produces the memory bank. Dinomaly reconstructs features against a frozen DINOv2 encoder and trains its reconstruction path. EfficientAD freezes the official teacher of the same scale as the student, initializes the student and autoencoder for ICT, and estimates teacher channel statistics using Train only after actual training is authorized. The separate Imagenette Train assets support the student penalty. Neither teacher statistic fitting nor memory-bank construction runs in preflight.
- Windows synthetic tensor checks exercise the initialization contracts. The actual publisher file layouts, in particular RF-DETR's native envelope and YOLO26's end-to-end release artifact, require one intake preflight per approved scale. Strict loading rejects unexpected, incompatible or missing required tensors and leaves the next step blocked on mismatch. Previously published inference checkpoints retain their format. Resume recognizes known pre-scale code fingerprints when the complete remaining contract matches and records the execution code.

#### Research population gate

Keep the draft and the existing Development Protocol pinned so that Train and Selection membership and group boundaries stay fixed. The caps deterministically select within protected roles and do not require full groups to be consumed. Compare only runs with audited matching exposure. Record per-class and cohort coverage before Pilot and review high-overlap annotations via the prepared view, representative supplier-normal crops (including images with defects nearby), and possible missing inspection boxes. Use these reviews to interpret classifier confusions on small or multiple defects, localization misses and apparent background false positives, and false alarms or drift in anomaly maps. The draft has zero Verified Normal objects, uncertain detection annotation completeness, class imbalance, supplier-split near-duplicate candidates, and unverified board/session independence. Production release needs separately verified normal examples, independently grouped production data and an approved external evaluation with documented annotation coverage. Keep Calibration and Policy out of checkpoint selection.

| ICT model ID | Backend and scale selection | Input geometry |
| --- | --- | --- |
| `fasterrcnn_resnet50_fpn_v2` | TorchVision `fasterrcnn_resnet50_fpn_v2`, scale `resnet50_fpn_v2` | Native aspect-ratio resize up to `image_size` and padding on the right and bottom to a multiple of 32. |
| `yolo26` | Ultralytics detection YAML `yolo26{scale}.yaml`, scales `n`, `s`, `m`, `l`, `x`. CPU training verified for `n`. | Square letterbox using a multiple of 32. Native one-to-one head returns NMS-free boxes at prediction. |
| `rf_detr` | RF-DETR Lightning `RFDETRNano`, `RFDETRSmall`, `RFDETRMedium`, and `RFDETRLarge` configs. CPU training verified for `Nano`. The Large variant uses `rf-detr-large-2026.pth`. | Square bilinear resize. The patch size times the number of windows requires a multiple of 32 for these scales. |

`inspection_region` learns one foreground class over all valid inspection regions, including missing-component pads. `defect_aware` uses zero-based `normal, cold_solder, misalignment, short, missing, tombstone, other_defect`. TorchVision offsets foreground labels by one and reserves zero for Background. YOLO uses the canonical indices directly. RF-DETR's COCO files use one-based category IDs, which the native Roboflow loader maps to the canonical order. ICT filters RF-DETR's final no-object slot before native inference top-k selection.

Both tasks use the PreparedDataset research roles. ICT excludes images containing pending annotations and requires at least one valid target per image. The View keeps valid boxes and original paired-category provenance even for excluded images. Ordinary TorchVision proposal/ROI matching treats unmatched proposals as background. YOLO's assigners learn negatives from unmatched candidates and its label format has no ignore-region field. RF-DETR uses matching and no-object supervision for unmatched queries. Although its COCO loader can remove crowd boxes from the targets, that does not establish a loss mask for their regions. All three may learn background from unannotated locations. Supplier normals and unverified backgrounds therefore support annotation-level research only. [Prepared Dataset](data-access.md#architecture-d-prepared-dataset)

TorchVision loads original RGB and validated xyxy targets directly. YOLO prepares normalized center-x, center-y, width and height labels in memory with the native Dataset and decodes original images read-only, bypassing file repair, image caching and Ultralytics' optional HEIF installer. RF-DETR writes two COCO annotations files under Workspace `data/derived/ict-detection/`. Relative references point to source images. The cache key includes PreparedDataset identity, task, class order, roles, cohort fingerprints and export contract. Reuse verifies the exported contents. These adapters preserve the source roles and create zero derived image copies.

The Windows CPU environment uses Python 3.11.9, PyTorch 2.9.1+cpu, TorchVision 0.24.1+cpu, timm 1.0.26, Ultralytics 8.4.218, RF-DETR 1.12.1, Transformers 5.24.1 and PyTorch Lightning 2.6.6. Select the matched CPU wheels before installing the training extras. The Linux CUDA and multi-scale measurements are recorded in the [Step 7.3 report](gpu-training-pilot.md#step-73-multi-scale-comparison). [PyTorch wheels](https://pytorch.org/get-started/previous-versions/), [Ultralytics package](https://pypi.org/project/ultralytics/8.4.218/), [RF-DETR package](https://pypi.org/project/rfdetr/1.12.1/)

```powershell
python -m pip install -e ".[train-classification,train-yolo26,train-rf-detr]"
python -m pip check
```

For CPU Smoke, put `device: cpu`, `precision: fp32`, `batch_size: 1` and `workers: 0` under `resources` in Core YAML `core.local.yaml`. Create a small synthetic draft with `ict data prepare-objects` and get its exact ID from `ict data inspect-views`. Save the following profile as `detection.local.yaml`. Use about 512 to 768 pixels as exploratory Pilot candidates, subject to the backend and resource checks.

```yaml
task: inspection_region
scale: n
image_size: 64
epochs: 2
select_by: map50_95
```

```powershell
ict --workspace D:/ICT_Workspace --config core.local.yaml train --model yolo26 --dataset data/interim/synthetic-object-draft --expected-id <prepared-dataset-id> --profile detection.local.yaml --stage smoke --approve-train
```

Substitute the synthetic Workspace and draft paths for your run. Use `scale: Nano` for `rf_detr` and omit `scale` for Faster R-CNN. Smoke caps each role at eight images by default. Overfit and Pilot require an explicit `train_limit`. Full uses all eligible research images. Profile options include LR, weight decay, compatible optimizer and scheduler, warmup, early stopping, seed, score threshold and checkpoint retention. Faster R-CNN defaults to SGD and RF-DETR uses native AdamW with an independent encoder LR. YOLO uses native SGD and nominal batch-size accumulation. Augmentation is disabled across the baseline, including RF-DETR scale jitter. Use `--dry-run` to see the selected profile without training.

All builds start without external weights by default. Supply a verified local COCO checkpoint through the existing `checkpoint` profile fields and SHA-256 pin to enable pretrained initialization. The Step 7.0 asset table lists the supported official layouts and scales. Ultralytics code and models are offered under AGPL-3.0 or Enterprise terms. The selected RF-DETR scales are from the Apache-2.0 line. ICT records all runs as research with deployment eligibility unverified. [TorchVision weights terms](https://github.com/pytorch/vision/blob/main/docs/source/models.rst), [Ultralytics licensing](https://www.ultralytics.com/license), [RF-DETR model licenses](https://rfdetr.roboflow.com/latest/faq/)

`run.json` is the run record. It stores resolved backend settings, runtime and cohort fingerprints, history, native metrics where available and SHA-256 checkpoint receipts. ICT selects by its 100-detections-per-image-and-class AP50:95 or class-agnostic annotated-region recall at configured confidence and IoU 0.5. Ties retain the earliest epoch. Backend metrics are recorded separately with their own selection settings and detection caps. Unannotated regions may count as false positives. Outputs include per-class AP and recall, missed annotated regions and supported Validation loss. RF-DETR additionally reports native mAR.

To exercise Resume, plan at least two epochs and add `--stop-after-epoch 1` to the first command. Repeat it with `--stage resume --resume-from <source-run-directory>` and the identical profile but omit the stop flag. A new run verifies and copies the predecessor receipts, preserving the source run. Faster R-CNN restores model, optimizer, scheduler and scaler and reseeds each epoch. YOLO restores base and EMA weights, optimizer, scaler and learning-rate and loss schedule progress. YOLO Resume requires `gradient_accumulation: 1`. RF-DETR restores Lightning model, optimizer, scheduler and loop state through a tensor-only checkpoint. YOLO and RF-DETR do not restore RNG state.

```powershell
ict --workspace D:/ICT_Workspace --config core.local.yaml detect <original-image-path> --run <run-directory> --request-id example --expected-sha256 <best-checkpoint-sha256>
```

For the backend integration, call `ict_pipeline.models.detection.prediction.load_predictor(run_directory, expected_sha256=...)`. Call the returned predictor with an original RGB Pillow image and a request ID. The output includes raw scores, canonical class IDs and names, original-image xyxy, and the resized size, padded size and left/top padding. An empty result remains an empty detection list. Treat raw scores as model scores. CPU validation uses synthetic panels and establishes training and artifact behavior only.

## V2 ROI classification training

| ICT model ID | Backend model ID | Strategies | Reference preprocessing |
| --- | --- | --- | --- |
| `dinov3_vits16` | timm `vit_small_patch16_dinov3.lvd1689m` | `frozen`, `partial`, `full`. Partial selects zero-based `train_blocks` from 0 through 11. | 256 reference crop, bicubic, class-token pooling. ICT resolution must be divisible by 16. |
| `dinov3_vitb16`, `dinov3_vitl16` | timm `vit_base_patch16_dinov3.lvd1689m`, `vit_large_patch16_dinov3.lvd1689m` | `frozen`, `partial`, `full`. Partial block indices are checked against the installed backbone. Publisher access and acceptance requirements apply. | Bicubic, class-token pooling. ICT resolution must be divisible by 16. |
| `convnextv2_tiny` | timm `convnextv2_tiny.fcmae_ft_in1k` | `frozen`, `full` | 224 reference crop, bicubic, 0.875 crop ratio. |
| `convnextv2_base` | timm `convnextv2_base.fcmae_ft_in1k` | `frozen`, `full` | 224 reference crop, bicubic, 0.875 crop ratio. |
| `efficientnetv2_s` | TorchVision `efficientnet_v2_s` | `frozen`, `full` | `EfficientNet_V2_S_Weights.IMAGENET1K_V1` resizes and center crops at 384 using bilinear interpolation. |
| `efficientnetv2_m` | TorchVision `efficientnet_v2_m` | `frozen`, `full` | `EfficientNet_V2_M_Weights.IMAGENET1K_V1` specifies a 480 px reference crop. The comparative ICT profile uses 384 px. |

All adapters require an input size of at least 32 pixels. EfficientNetV2 full tuning at 32 pixels requires at least two samples in every training batch for BatchNorm. ICT uses each backend's reference RGB normalization and interpolation, scales the longer ROI side to `image_size`, and pads around the centered crop using the rounded RGB normalization mean. Validation and prediction share this transform. Horizontal flip is available only during Train and defaults to zero to preserve inspection orientation. Frozen modules use eval mode, including their buffers and stochastic layers. Partial tuning activates only the selected DINOv3 blocks and the six-class head. Use `backbone_lr` to set a separate LR for trainable backbone parameters.

The PreparedDataset supplies the class order `normal, cold_solder, misalignment, short, missing, tombstone`. The View maps eligible supplier paired normal objects to `normal`, preserves targets and source provenance, and maps `missing_component` to `missing`. Ignored and review rows are excluded. Train membership and Validation membership come from the draft, with source image and group isolation checked. The draft supports annotation-level internal research. Production independence is unverified and supplier normal annotations give limited defect coverage. [PreparedDataset](data-access.md#architecture-d-prepared-dataset)

Use the existing Python 3.11 environment. The Step 3.1 Windows CPU validation used Python 3.11.9, PyTorch 2.9.1+cpu, TorchVision 0.24.1+cpu and timm 1.0.26. Run these commands with that environment activated. For a CUDA deployment select a matched build and verify the runtime on that target. CUDA and AMP executions remain unverified in Step 3.1. [Official PyTorch wheels](https://pytorch.org/get-started/previous-versions/), [TorchVision compatibility](https://pypi.org/project/torchvision/), [timm 1.0.26](https://pypi.org/project/timm/1.0.26/)

```powershell
python -m pip install torch==2.9.1+cpu torchvision==0.24.1+cpu --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
python -m pip install -e ".[train-classification]"
python -m pip check
```

Put resource settings in a Core YAML such as `core.local.yaml`.

```yaml
resources:
  device: cpu
  precision: fp32
  batch_size: 3
  gradient_accumulation: 2
  workers: 0
```

The same core config accepts `auto`, `cuda` and `cuda:N` as device selectors. `precision: auto` uses FP32. The resource time budget stops execution with the previous epoch checkpoint, if one exists. The memory budget checks CUDA peak reserved memory or process RSS where a CPU probe is available, so use a separate OS resource limit for a hard ceiling.

Start with a small synthetic PreparedDataset created by the existing `ict data prepare-objects` workflow. Use `ict data inspect-views` to get its exact `prepared_dataset_id`. For a Smoke, place the following profile in `roi.local.yaml`.

```yaml
image_size: 64
strategy: frozen
initialization: scratch
epochs: 1
lr: 0.001
weight_decay: 0.01
optimizer: AdamW
scheduler: cosine
select_by: macro_f1
checkpoint_policy: best_last
```

```text
ict --workspace <workspace> data inspect-views --draft data/interim/roi-fixture
ict --workspace <workspace> --config core.local.yaml train --model convnextv2_tiny --dataset data/interim/roi-fixture --expected-id <prepared_dataset_id> --profile roi.local.yaml --stage smoke --dry-run
ict --workspace <workspace> --config core.local.yaml train --model convnextv2_tiny --dataset data/interim/roi-fixture --expected-id <prepared_dataset_id> --profile roi.local.yaml --stage smoke --approve-train
```

Smoke uses up to 12 Train objects by default. For `--stage overfit`, set a small `train_limit` and several planned `epochs` to check that Train loss decreases. A Pilot also requires an explicit Train limit. Full uses the complete Train role. Every stage uses the full Validation role of the supplied draft. The profile controls epoch warmup, early stopping patience, checkpoint selection and regularization. `class_weight: inverse_frequency` fits weights on the selected Train cohort. Validation uses unweighted Cross Entropy. Gradient accumulation divides summed gradients by the effective sample weight of each window, including short final windows.

The default `macro_f1` uses classes with Validation support and records how many contributed. Undefined rates are stored as null. Other selection options are `accuracy` and `loss`. An exact tie keeps the earlier checkpoint. Known defect recall, FNR and FPR derive from the six-class argmax decision. These are training diagnostics on a research split.

Scratch builds use `pretrained=False` or `weights=None`. For approved offline initialization, set `initialization: pretrained` and provide a `checkpoint` with `source`, `origin`, `revision`, full `sha256`, `architecture` (the backend model ID above), `library_version`, `license` and `format` (`state_dict` or `safetensors`). A relative source is resolved from the profile directory. The flat tensors must match the backend-native encoder for DINOv3 or the original ImageNet-1K classifier for either CNN. ICT verifies a private copy and replaces the classification head after loading. The accepted license labels are `DINOv3 License`, `CC BY-NC 4.0` and `Provider terms review required`, respectively. DINOv3 access requires authorized acceptance. The selected ConvNeXt weights permit noncommercial use subject to attribution and terms. Review the TorchVision weights and training-data terms separately for deployment. Official checkpoint transfer, pretrained feature quality and enterprise deployment are unverified. [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), [ConvNeXt V2 weight card](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in1k), [TorchVision weight terms](https://github.com/pytorch/vision/blob/main/docs/source/models.rst)

The command prints the Workspace run path, defaulting to `runs/training/<run-id>`. Read `run.json` for status, contracts, parameter counts, epoch history, Validation metrics and verified `best` and `last` checkpoint records. The records point to immutable epoch files and can share a file when the last epoch is also best. `checkpoint_policy: all_epochs` retains intermediate epochs within each run. `--stop-after-epoch N` commits that epoch, marks the run interrupted and preserves the original schedule for resumption.

```text
ict --workspace <workspace> --config core.local.yaml train --model convnextv2_tiny --dataset data/interim/roi-fixture --expected-id <prepared_dataset_id> --profile roi.local.yaml --stage overfit --stop-after-epoch 2 --approve-train
ict --workspace <workspace> --config core.local.yaml train --model convnextv2_tiny --dataset data/interim/roi-fixture --expected-id <prepared_dataset_id> --profile roi.local.yaml --stage resume --resume-from runs/training/<run-id> --approve-train
```

For the above Resume example, use an Overfit profile with `train_limit` set and `epochs` greater than two. Resume writes a new run and verifies the old run's checkpoint size and SHA-256 before tensor-only deserialization. It restores model, optimizer, scheduler, AMP scaler and PyTorch RNG state and carries forward the epoch history, best metric and early stopping state. Keep the model, dataset identity, Train and Validation cohorts, profile, epoch horizon, code and runtime unchanged. The time and memory budgets, output directory, and requested epoch stop can change. Use a new experiment for different training settings.

`ict_pipeline.models.roi.prediction.load_predictor(run_path, checkpoint="best", expected_sha256=pin)` verifies the checkpoint from a trusted completed run. The returned predictor takes a Pillow RGB crop and an ROI ID via `predict(image, roi_id)`. It returns the model and class order with raw logits and uncalibrated Softmax scores. Step 3.1 exercised synthetic CPU training, checkpoint reload and epoch-boundary Resume, and read a limited sample from the actual PreparedDataset for input preprocessing. It deferred actual AI Hub training, model comparison and calibration.

## V2 independent evaluation and calibration

`ict evaluate` evaluates one completed Architecture D Run when given a PreparedDataset ID and an independently retained checkpoint SHA-256. The training record retains its own Validation statistics. Each evaluation computes metrics separately from per-sample predictions and writes a new UUID attempt. The existing COCO evaluation remains available through the legacy options.

### Run an evaluation

The following PowerShell examples use Workspace-relative paths and existing artifacts. Use a local core YAML with `resources.device: cpu` for CPU execution. V2 evaluation uses the predictor's FP32 single-sample path and records the effective device, precision, input dimensions and timings. Model load, optional warm-up and timed predictor calls are measured separately.

```powershell
ict --workspace $Workspace --config $Core evaluation population --dataset $Draft --expected-id $DatasetId --task classification
ict --workspace $Workspace --config $Core evaluate --run $Run --dataset $Draft --expected-id $DatasetId --artifact-sha256 $CheckpointSha --role research-validation
ict --workspace $Workspace --config $Core evaluate --run $Run --dataset $Draft --expected-id $DatasetId --artifact-sha256 $CheckpointSha --role research-validation --reuse $Evaluation
ict --workspace $Workspace evaluation inspect $Evaluation
ict --workspace $Workspace evaluation verify $Evaluation
ict --workspace $Workspace compare $EvaluationA $EvaluationB $EvaluationC
```

Select `inspection_region`, `defect_aware`, or `anomaly` with `evaluation population --task` to inspect other views. Evaluation takes its task and preprocessing from the Run. Checkpoint defaults to `best` for classification and detection and `last` for anomaly. Use `evaluate --profile <yaml>` to override `score_floor: 0.001`, `confidence: 0.25`, `match_iou: 0.5`, `anomaly_threshold: null`, `error_limit: 20`, `warmup: 0`, `bootstrap_replicates: 0` and `bootstrap_seed: 42`. Confidence and IoU apply to detection fixed-point metrics. `score_floor` is the detector capture floor and an AP input. Bootstrap is optional and resamples whole prepared groups for classification accuracy, detection localization recall or pooled anomaly AUROC. The `evaluation` extra declares NumPy, SciPy and scikit-learn, which are already present in the verified V2 environment.

### Roles and reuse

Prepare the shared Development Protocol with `evaluation population` before training. The command derives an identity from the pinned PreparedDataset and the existing `sha256-group-mod-3-v1` assignment. This deterministic policy has no configurable seed. Draft Train remains Train. Every Research Validation group is assigned once to Selection, Calibration, or Policy, with its linked images, boxes and crops following the same role across all three families. Supplier split and recorded duplicate evidence stay in the PreparedDataset. Keep `development_protocol.identity` with the experiment configuration and use the same value for each model.

```powershell
$Population = ict --workspace $Workspace --config $Core evaluation population --dataset $Draft --expected-id $DatasetId --min-support 1 | ConvertFrom-Json
$ProtocolId = $Population.development_protocol.identity
ict --workspace $Workspace --config $Core train --model efficientnetv2_s --dataset $Draft --expected-id $DatasetId --protocol-id $ProtocolId --profile $ClassifierProfile --stage smoke --approve-train
ict --workspace $Workspace --config $Core train --model fasterrcnn_resnet50_fpn_v2 --dataset $Draft --expected-id $DatasetId --protocol-id $ProtocolId --profile $DetectorProfile --stage smoke --approve-train
ict --workspace $Workspace --config $Core train --model patchcore --dataset $Draft --expected-id $DatasetId --protocol-id $ProtocolId --profile $AnomalyProfile --stage smoke --approve-train
ict --workspace $Workspace --config $Core evaluate --run $Run --dataset $Draft --expected-id $DatasetId --artifact-sha256 $CheckpointSha --role selection
```

Use the corresponding profiles and core resources for each adapter. Inspect `tasks.<task>.development_support` for all four tasks before a shared experiment. With `--task`, read `development_support` directly. `--min-support` checks each target class for classification and detection, the eligible supplier-normal fit cohort for anomaly Train, and each supported anomaly evaluation cohort in the three evaluation roles. Choose experiment-specific minima before training. Counts are measured before stage limits. The report includes detection exclusions for mixed pending and review-only images, and anomaly normal fit exclusions for conflicting boxes. Verified Normal remains unavailable.

With `--protocol-id`, the actual loader populations use eligible Train and Selection, with any profile limits applied after role filtering. Classification weights and sampling originate in Train. Detection uses the same bounded sources in TorchVision, native YOLO, and RF-DETR COCO. COCO reuse keys include the protocol and the actual cohort. RF-DETR also records the distinct Train members it sampled each epoch. Anomaly uses eligible Train normals for model fit and gradient training. PatchCore still publishes a complete memory bank in a single fit. EfficientAD records its pinned auxiliary source and per-epoch sampled exposure. A pinned run rejects auxiliary files with exact PreparedDataset image or crop bytes. Record auxiliary source independence separately.

`run.json` records the protocol, eligibility policy, and actual loader input counts and fingerprints in `contract.development`. Resume uses the original `--protocol-id` and requires the same dataset, profile, eligibility and actual Train and Selection populations. A changed protocol or population requires a fresh Run. Existing research-only workflows can omit the pin and continue using their original Research Validation paths.

ICT verifies the Run's protocol and reconstructs its actual Selection membership from its cohort fingerprints. `--role selection` evaluates the full eligible reserved Selection role and reports overlap with checkpoint selection, which can be smaller for bounded training. `research-validation` evaluates the complete eligible research view. Calibration and Policy isolate the Run's selection exposure by source group. Legacy runs that used all Research Validation groups have no remaining eligible Calibration or Policy population in that view and fail. Compare models on matching protocol and population fingerprints. Keep Training, Selection, Calibration and Policy provenance for every constituent Run before combining models in Step 5.

For the AI Hub object draft `c52466dac7f6ed7b08e1a355fc5b6001d973431d9f51c03246e81e8706bdeb96`, the research protocol identity is `10c6c8c52b4f5c7c9faf6be2f621c5c3bed884f2321cfb674a448010cb5ba6ab`. The four role populations retain all 373 recorded near-duplicate links, including 82 supplier-split crossing pairs across 73 groups.

| Role | All images / groups | Classification objects / images / groups | Detection boxes / images / groups | Anomaly eligible objects / images / groups |
| --- | ---: | ---: | ---: | ---: |
| Train | 22,282 / 21,976 | 25,682 / 13,106 / 12,930 | 46,044 / 22,267 / 21,963 | 19,019 / 9,631 / 9,487 |
| Selection | 1,875 / 1,856 | 2,203 / 1,112 / 1,102 | 3,928 / 1,874 / 1,855 | 3,928 / 1,874 / 1,855 |
| Calibration | 1,857 / 1,838 | 2,161 / 1,095 / 1,083 | 3,836 / 1,857 / 1,838 | 3,836 / 1,857 / 1,838 |
| Policy | 1,816 / 1,800 | 2,056 / 1,057 / 1,048 | 3,754 / 1,815 / 1,799 | 3,754 / 1,815 / 1,799 |

| Support | Train | Selection | Calibration | Policy |
| --- | ---: | ---: | ---: | ---: |
| Classification normal | 10,680 | 904 | 886 | 880 |
| Cold solder, both views | 2,342 | 184 | 207 | 194 |
| Classification misalignment | 3,096 | 277 | 273 | 224 |
| Short, both views | 1,541 | 130 | 145 | 110 |
| Missing, both views | 4,999 | 446 | 403 | 401 |
| Tombstone, both views | 3,024 | 262 | 247 | 247 |
| Defect-aware normal | 19,017 | 1,631 | 1,533 | 1,572 |
| Defect-aware misalignment | 3,092 | 277 | 273 | 224 |
| Defect-aware other defect | 12,029 | 998 | 1,028 | 1,006 |
| Anomaly supplier normal candidates | 19,019 | 1,631 | 1,533 | 1,572 |
| Anomaly known defect candidates | 15,002 | 1,299 | 1,275 | 1,176 |
| Anomaly other defect candidates | 12,029 | 998 | 1,028 | 1,006 |
| Anomaly pending review | 43 | 3 | 0 | 2 |

Both detection tasks have the same eligible box count. Inspection Region maps every eligible box to its single target class. The mixed-pending exclusion removes one Train image and six valid boxes, and review-only exclusion removes 14 Train images and one each from Selection and Policy. The anomaly fit population consists of the 19,019 supplier-normal Train candidates. There were zero conflicting Train normals at the existing overlap cutoff and zero Verified Normal candidates in all roles. These counts establish annotation-level feasibility. Production board and session independence remain unverified, and earlier development access still applies.

The report records group and population fingerprints, checkpoint selection overlap and exclusions, supplier counts, class and cohort counts, dimensions, and bounded error review references. The role labels record activity within ICT. Earlier human access and other research activity outside the supplied Run remain historical exposure. There is no production-independence evidence. This workflow does not accept Train, Internal Test, External Development or External Test as evaluation roles. Official Test access follows the separate [dataset integrity protocol](dataset-integrity.md).

Prediction reuse requires an identical checkpoint, Run contract, dataset, role, population and input metadata, preprocessing, backend code and versions, capture settings, and effective inference environment. The capture score floor must match. Native NMS or candidate cap changes invalidate reuse through the backend contract or code identity. An operating cutoff, matching IoU or bootstrap setting can be recomputed from the same capture. Fresh prediction verifies consumed image or crop hashes. Reuse verifies the saved prediction snapshot and its membership. Detection stores original-image pixel-edge XYXY boxes and transform metadata. Classification stores ordered raw logits, softmax scores and the argmax. Anomaly stores object/cohort, raw score, ROI and map geometry. Maps are computed by the predictor and this evaluation retains geometry only.

### Metrics and comparison

| Task | Metrics and interpretation |
| --- | --- |
| Classification | Six-class closed-set confusion matrix, Accuracy, Balanced Accuracy, Macro and Weighted F1, per-class support and PRF, OVR AUROC and AP, and macro AP. Binary recall, specificity, FPR and FNR collapse the six-way argmax. Binary AUROC and AP rank objects by `1 - softmax(normal)`. Other defects are outside this closed set. |
| Detection | Class-aware 101-point AP at IoU 0.50 and 0.50–0.95 in 0.05 steps, per-class AP and recall, and class-averaged AR over those ten IoUs. Class-agnostic matching gives localization recall and missed annotated regions at the fixed operating point. Score-ordered greedy matching consumes each GT once. A later same-class candidate that overlaps an already matched GT is counted as a duplicate when it has no remaining match. Cap is 100 predictions per image/class for class-aware metrics and 100 per image for localization, after native backend filtering. Mixed pending images follow the training exclusion policy. Background verification is unavailable and unannotated regions can count as false positives. |
| Anomaly | Object AUROC, AP and score quantiles for supplier-normal research Validation, known defect and other defect. Pooled, known-vs-normal and other-vs-normal are separate. A configured raw threshold adds normal FPR, known/other recall, FNR and the binary confusion matrix. PatchCore uses nearest-neighbor distance scoring, EfficientAD uses a raw combined-map maximum, and Dinomaly uses the top portion of the smoothed reconstruction-error map. Higher values indicate greater anomaly for each model. These scores have no shared range. Supplier normal has no verified-normal evidence. The other-defect cohort represents development exposure. Pixel metrics require pixel annotation. |

Undefined results are represented by JSON `null`. Ranking metrics need positive and negative targets. Classwise averages use supported or defined classes as recorded. Model comparison requires the same family, dataset, task/target order, role, population, metric definitions, and operating settings. Preprocessing and timing are reported for each candidate. Comparison produces no ranking across families or model selection decision.

### Fit calibration and select a policy

```powershell
ict --workspace $Workspace --config $Core evaluate --run $Run --dataset $Draft --expected-id $DatasetId --artifact-sha256 $CheckpointSha --role calibration
ict --workspace $Workspace --config $Core evaluate --run $Run --dataset $Draft --expected-id $DatasetId --artifact-sha256 $CheckpointSha --role policy
ict --workspace $Workspace evaluation calibrate $CalibrationEvaluation --method temperature --diagnostic $PolicyEvaluation
ict --workspace $Workspace evaluation verify $Calibration --against $PolicyEvaluation
ict --workspace $Workspace evaluation policy $PolicyEvaluation --requirements $Requirements --calibration $Calibration
ict --workspace $Workspace evaluation verify $Policy --against $PolicyEvaluation
```

For classification, `temperature` fits one positive scalar by multiclass NLL and preserves the logit argmax. Diagnostics include multiclass NLL, multiclass Brier (sum across classes), top-label ECE and binary NLL, Brier and ECE for the aggregated defect score. For detection, `raw` and `logistic` evaluate retained box correctness. A positive is a unique same-class annotation match at the configured IoU. Missed GT are outside this calibration population. The target is conditional on the retained detections and partial annotations. For anomaly, use `raw`, supervised `logistic`, or `normal-quantile`. The quantile is the empirical fraction of Calibration supplier-normal scores at or below the score. Its output is a percentile. Supervised logistic probability refers to the development labels, including the defect cohorts recorded in the artifact. Raw anomaly scores receive ranking diagnostics. ECE uses equal-width bins (default 10), weighted by observation count. Fit metrics are in-sample. Optional diagnostics use a compatible disjoint development role.

Policy requirements can specify `min_defect_recall`, `max_normal_fpr`, `max_fnr`, `min_localization_recall`, `target_review_rate`, or a `cost` with nonnegative `false_positive`, `false_negative`, `review`, and `missed_region` weights. Supply at least one requirement. Policy can use the raw score contract without `--calibration`. Classification thresholds the summed defect score, and anomaly thresholds its selected score transform. Detection uses per-box scores and measures annotated-region recall. Review is counted per image. Defect-aware binary policy uses whether the image has an annotated defect and any qualifying non-normal prediction. These image targets inherit the annotation gaps. Thresholds use inclusive comparisons and support an explicit empty decision. Feasible candidates minimize configured cost, distance to the target review rate, review rate, then prefer the highest threshold. Unsatisfied constraints publish `infeasible` and no selected threshold. Search metrics are in-sample on Policy.

Step 5 consumers can verify the prediction contract, load calibration against the expected model and score contract, apply its stored parameters, and load policy against that contract and the calibration fingerprint. These are per-model research artifacts. See [artifact management](artifact-management.md#prepared-evaluation-artifacts). The reference verification uses the existing Windows Python 3.11 / PyTorch 2.9.1 CPU V2 environment and synthetic runs. The isolated role, calibration, and threshold calculations do not establish real PCB or GPU performance.

## Historical detector initialization and fine-tuning

The legacy CLI examples in this section apply to the Step 9 checkout. Current training uses a pinned PreparedDataset and a V2 model ID. [Historical source](https://github.com/Sipsam/2026_ICT_Model/tree/1da6bf6e9674e2185f6f9166a2db72175a86caa4)

Omitting `initialization` uses `scratch`. The packaged profiles specify that mode explicitly. To fine-tune, put a checkpoint from a provider you trust in a local cache outside the dataset and pipeline runs directories. Stage the file only after approval for any large download, and obtain its full SHA-256 from trusted publisher metadata or an independently verified copy. ICT reads the file from disk and performs no checkpoint downloads.

The optional `optimization` section selects deterministic SMT augmentation and a reproducible Train-only sampling policy on all three detectors. Use `optimization: {}` as the controlled ablation baseline. The configuration, cohort fingerprint, and source annotation provenance are recorded with the run. Changing the policy requires a fresh run. [SMT profiles, previews, and ablations](training-optimization.md)

## Supported checkpoint layouts

| Model YAML | Architecture | Published checkpoint | Format | Class-dependent tensors initialized for SMT |
| --- | --- | --- | --- | --- |
| `yolo.yaml` | `yolo11n.yaml` | Ultralytics `yolo11n.pt` from the YOLO11 release, 5.6 MB. Use `library_version: "8.3.228"`. [Release](https://github.com/ultralytics/assets/releases/tag/v8.3.0) | `ultralytics_pickle` with `trusted_pickle: true`. Trusted flat tensor exports also work. | The classification tower is reset for five classes. Compatible box regression and backbone weights are transferred. |
| `faster_rcnn.yaml` | `fasterrcnn_mobilenet_v3_large_320_fpn` | TorchVision `FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1`, listed as 74.2 MB. Use the exact TorchVision build version on the target. [TorchVision model and weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn.html) | `state_dict`, read with `torch.load(weights_only=True)`. | Both ROI prediction layers are reset for five classes plus background. The MobileNet body, FPN, proposals and ROI box features are transferred. |
| `rt_detr.yaml` | `rt-detr-resnet18` | Peking University `PekingU/rtdetr_r18vd`, 80.9 MB. Use `library_version: "4.57.6"`. [Model card](https://huggingface.co/PekingU/rtdetr_r18vd) | `safetensors` | Encoder and decoder class projections and the denoising class embedding are reset. Compatible backbone, encoder, decoder and box tensors are transferred. |

The supported source label counts default to 80 for YOLO and RT-DETR, and 91 including background for Faster R-CNN. For trusted checkpoints with the same architecture and a different label count, set `checkpoint.source_classes`. This changes the expected source tensor shapes. The target class order always comes from the SMT label policy.

The Faster R-CNN pretrained profile uses the official FrozenBatchNorm backbone layout. It applies TorchVision's legacy FPN and RPN key renames before strict tensor validation and records the applied renames in `run.json`. The RT-DETR pretrained profile uses three decoder layers and the official R18 encoder expansion of 0.5. Historical scratch profiles retain their original BatchNorm and RT-DETR encoder expansion of 1.0. These differences matter when interpreting a scratch-versus-pretrained comparison.

The [real-data smoke guide](real-data-smoke-test.md) records the exact official files and full digests used by the bounded SMT experiment. `python -m ict_pipeline.smoke` generates all three pinned profiles. The experiment freezes each backbone and records transfer diagnostics and training loss in `run.json`.

## Example RT-DETR profile

Copy the packaged profile to `profiles/rt_detr.yaml` and update it as shown. The hash below is the published file digest for the pinned model revision.

```yaml
epochs: 1
batch_size: 2
image_size: 64
device: cpu
initialization: pretrained
checkpoint:
  source: weights/rtdetr-r18vd/model.safetensors
  origin: https://huggingface.co/PekingU/rtdetr_r18vd
  revision: ac77a11ff0170a41b771c03264987f8ce2b0d753
  sha256: fe87a5a30f5daf298d10794c7682a63b6107986f97d6a770ba948d89e4340093
  license: Apache-2.0
  architecture: rt-detr-resnet18
  library_version: "4.57.6"
  format: safetensors
freeze_backbone: true
fine_tuning:
  optimizer: AdamW
  lr: 0.0001
  weight_decay: 0.0001
  momentum: 0.9
```

For Faster R-CNN, use `revision: COCO_V1` and the official checkpoint from the TorchVision weights enum. For YOLO, use `revision: v8.3.0` and set `trusted_pickle: true` only for a file whose publisher and digest you trust. Supply `origin`, the full SHA-256, the checkpoint's applicable license terms and the architecture and library version from the table.

`checkpoint.source` is an absolute local path or a path relative to its model YAML directory. `origin` is a public HTTPS URL or publisher identifier and is recorded as provenance. `library_version` pins the version of the consuming library. `revision` identifies the artifact release or commit. Every fresh initialization checks the requested architecture, library version, file digest, tensor names, shapes, and dtype compatibility before transfer. A native YOLO `.pt` can execute pickle code on load. The digest establishes byte identity and the trust decision belongs to the operator. Prefer safetensors or a flat tensor-only state dictionary obtained from a trusted publisher. The optional `pretrained-safetensors` extra provides the reader when it is absent from the backend environment.

`freeze_backbone` defaults to `false`. When enabled, YOLO freezes the YAML backbone layers and their batch-normalization statistics, Faster R-CNN freezes the MobileNet body, and RT-DETR freezes the ResNet body. FPN layers, transformer components outside the backbone, and heads can still train. Fine-tuning optimizer and LR overrides fall back to the model profile's `optimizer` and `lr`. Optional decay and momentum fall back to backend defaults. `momentum` controls SGD momentum or Adam/AdamW's first beta. YOLO SGD requires positive momentum and retains native Nesterov, warmup, accumulation and decay scaling.

Model YAML supports `workers` (default 0). Ultralytics forces zero workers on CPU and MPS and may cap requested workers on GPU. Set `gradient_accumulation` for Faster R-CNN or RT-DETR to the number of microbatches per optimizer step (default 1). COCO adapters weight microbatch losses by image count and step on a partial group at epoch end. YOLO uses its native accumulation schedule. Changing workers or accumulation requires a new training run. [Hardware recommendations and pilot workflow](gpu-training-pilot.md)

## Preview, run, and resume

```text
ict train --model rt_detr --config-dir profiles --dataset path/to/fixture/detection --dry-run
ict train --model rt_detr --config-dir profiles --dataset path/to/fixture/detection --approve-train
ict run --run-id fixture-transfer --model rt_detr --config-dir profiles --evaluation-image-size 64 --dry-run
ict run --run-id fixture-transfer --model rt_detr --config-dir profiles --evaluation-image-size 64 --approve-detection-train
ict runtime --workspace path/to/jobs preflight transfer --workflow train --model rt_detr --config-dir profiles --dataset path/to/fixture/detection
```

For Docker, put the cache under the profile directory and use a relative checkpoint path so both files are visible in the read-only profile mount. For SSH, stage the profile directory and cache on the target and use the target's paths. The runtime executor overrides the training device from its own `--device` option. Its run command uses `--approve-train` and supports an explicit prior model directory through `--model-run`.

`run.json` records `initialization_mode`, `pretrained_weights`, and `weight_transfer`. The latter includes source omissions and unexpected keys, incompatible keys, restored tied aliases, and the SMT tensors that were reset. The runner binds training to the initialization settings, verified file, code, runtime, and selected dataset and split revision. Keep the pinned file and YAML available for cache reuse and resume. Resume restores an ICT epoch checkpoint after verifying compatibility, retaining the original transfer diagnostics. Evaluation reconstructs the trained architecture from the saved configuration and reads the run's own checkpoint. It uses the same Train/Validation provenance, five classes, and shared COCO evaluation protocol for both initialization modes.

## Licensing

- Ultralytics publishes its YOLO models under AGPL-3.0 by default. Review source-disclosure obligations and the Enterprise terms before integrating or distributing a proprietary deployment or its fine-tuned weights. [Ultralytics model and Enterprise licensing](https://www.ultralytics.com/license)
- TorchVision's code uses BSD-3-Clause. TorchVision cautions that pretrained weights may have additional terms arising from the training data. Review the publisher's weight and COCO terms and record the applicable terms before use or redistribution. [TorchVision license](https://github.com/pytorch/vision/blob/main/LICENSE) · [TorchVision pretrained model terms](https://github.com/pytorch/vision#pre-trained-model-license) · [COCO terms](https://cocodataset.org/#termsofuse)
- Peking University's RT-DETR model card lists Apache-2.0. Retain applicable notices and license terms when redistributing, and review the training data terms for the intended use. [Checkpoint model card](https://huggingface.co/PekingU/rtdetr_r18vd) · [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

AI Hub usage conditions also apply when training on SMT data. [Project licensing and data permissions](licenses.md)

## Multimodal product models

The Python architecture accepts frozen sensor windows and image embeddings
for view-level binary or five-class multi-label defect presence. A separate
checkpoint format binds the architecture to the Train-fitted preprocessing
state. Existing detector predictions can accompany the product result in
their original coordinates. The optional Faster R-CNN adapter pools an FPN
level from a caller-supplied detector. YOLO and RT-DETR provide detection
evidence through their existing evaluation interfaces. The final FPN
Image-only and Sensor Concat training, checkpoint selection and same-source
holdout results are documented in the research report. Calibration remains
outside that evaluation. [Architecture and model interfaces](multimodal-architecture.md) · [Final research report](final-report.md)

## V2 Anomaly Detection training

Install the `train-anomaly` extra in the existing V2 environment with the existing Torch CPU or CUDA build. Anomalib 2.6.2 supports the PyTorch 2.9.1 and TorchVision 0.24.1 pairing. Anomalib 2.7.1 raises the documented CPU requirement to PyTorch 2.10 and TorchVision 0.25. The three adapters were exercised on Windows with Python 3.11.9, Torch 2.9.1+cpu, TorchVision 0.24.1+cpu, timm 1.0.26, Lightning 2.6.6, and scikit-learn 1.9.1. ICT uses the base Anomalib dependencies and the APIs in the pinned release. [Anomalib 2.6.2 package](https://pypi.org/project/anomalib/2.6.2/) · [Anomalib 2.7.1 package](https://pypi.org/project/anomalib/2.7.1/)

```powershell
.venv/Scripts/python -m pip install -e ".[train-anomaly]"
ict --workspace <workspace> data inspect-views --draft <draft-relative-to-workspace>
ict --workspace <workspace> --config <core.yaml> train --model patchcore --dataset <draft> --expected-id <id> --profile <profile.yaml> --runs-dir runs/anomaly --stage smoke --approve-train
ict --workspace <workspace> --config <core.yaml> anomaly <rgb-crop.png> --run <published-run> --roi-id <roi-id> --expected-sha256 <artifact-sha256>
```

Use a synthetic PreparedDataset for a functional smoke. For example, a PatchCore profile with a small spatial grid and coreset is:

```yaml
normal_cohort: supplier_normal_research_training
image_size: 64
feature_layers: [layer2, layer3]
coreset_ratio: 0.25
neighbors: 3
seed: 42
```

The shared core profile defines `resources.device`, `precision`, `batch_size`, `workers`, `gradient_accumulation`, and optional memory and time budgets. PatchCore requires FP32 and accumulation 1. EfficientAD requires batch size 1. Training resolves the device using existing ICT resource checks. Gradient training uses the official optimizer and scheduler classes, steps the scheduler after each optimizer step and saves the effective settings. Windows CPU uses FP32. Explicit CUDA and CUDA mixed precision have no Step 3.3 execution evidence.

| Registry ID | Official backend | Default input | Fit or training | Published model state |
| --- | --- | --- | --- | --- |
| `patchcore` | `anomalib.models.Patchcore` | 224 × 224 RGB, ImageNet normalization | Wide ResNet-50-2 `layer2` and `layer3`, normal embeddings, k-center coreset, nearest neighbors. Coreset ratio defaults to 0.1 and neighbors to 9. | Feature encoder and fitted memory bank. The run records embedding dimension, candidate rows, bank size and bytes. Completed fit reloads for prediction. Interrupted partial fits restart from Train. |
| `efficientad` | `anomalib.models.EfficientAd` | 256 × 256 RGB in [0,1], internal normalization | Small or medium PDN teacher, student and autoencoder. Teacher channel statistics come from Train. The three official losses include the independent auxiliary-image penalty. Adam and StepLR are configured by the backend. | Teacher, student, autoencoder, Train channel statistics and epoch training state. Maps are emitted with the backend quantile normalization disabled. |
| `dinomaly` | `anomalib.models.Dinomaly` | 252 × 252 RGB, ImageNet normalization, side divisible by patch size 14 | Registered DINOv2 ViT-B/14 or ViT-S/14, blocks 2–9, official bottleneck and 8-layer decoder, reconstruction loss with step-dependent hard mining, StableAdamW and warm cosine schedule. | Frozen DINOv2 encoder, bottleneck and decoder, plus epoch training state. The verified encoder is staged in a private timm `local-dir` bundle during construction. |

ROI preprocessing uses a direct bilinear resize, with padding `[0, 0, 0, 0]`, and retains the original and model dimensions. The resize can change aspect ratio and preserves the entire crop. Prediction returns a raw score and a raw map with its own dimensions, which can differ from the input grid. PatchCore uses the official nearest-neighbor score and map. EfficientAD takes a maximum over its combined student–teacher and autoencoder map. Dinomaly scores the top 1% of its smoothed reconstruction-error map and returns the backend's separate unsmoothed map. Python callers use `ict_pipeline.models.anomaly.prediction.load_predictor`, then `predict(rgb_image, roi_id)` and `map_in_original_roi()`. The affine metadata maps ROI pixel-edge coordinates to the input grid and back. Map values are model-specific scores. Anomaly maps have no pixel-level defect mask contract. Research Validation reports pooled, known-vs-normal and other-vs-normal AUROC and AUPR (average precision), counts, and raw score quantiles per cohort. A comparison missing either class is recorded as undefined. Independent evaluation, calibration and operating policy are documented in [V2 independent evaluation and calibration](#v2-independent-evaluation-and-calibration).

Smoke defaults to four Train samples and four samples per Validation cohort. Set `train_limit` explicitly for Pilot and omit both limits for Full. Only Smoke accepts random PatchCore and Dinomaly encoders. EfficientAD requires both a local teacher checkpoint and a local auxiliary ImageFolder in all stages. No backend asset is fetched at runtime. Local assets can be named relative to the YAML profile. A weight SHA-256 is the digest of the checkpoint file. The auxiliary SHA-256 is the directory fingerprint returned by the existing `ict_pipeline.workspace.fingerprint_path(Path(...))` API for the exact ImageFolder root. Supply the digest of the already staged assets and the applicable provenance and license. The auxiliary loader consumes the existing directory structure and ignores ImageFolder class IDs.

```yaml
normal_cohort: supplier_normal_research_training
scale: small
epochs: 2
checkpoint:
  source: <local-teacher.pth>
  origin: <source-identifier>
  revision: <pinned-release>
  sha256: <file-sha256>
  license: <reviewed-license>
  architecture: pretrained_teacher_small
  library_version: '2.6.2'
  format: state_dict
auxiliary:
  source: <local-imagenette-imagefolder>
  sha256: <directory-fingerprint>
  provenance: <reviewed-corpus-and-revision>
  license: <reviewed-data-terms>
```

For a local PatchCore or Dinomaly initialization, use the exact timm name as `checkpoint.architecture`, `library_version: '1.0.26'`, and `format: safetensors` for the published timm safetensors. PatchCore expects the whole timm backbone state. Dinomaly uses the register-token DINOv2 encoder. Anomalib's code license is Apache-2.0. The PatchCore encoder card lists BSD-3-Clause, with redistribution conditional on review of the exact encoder and upstream assets. The Dinomaly implementation here comes from Anomalib and the selected DINOv2 register weight cards separately list Apache-2.0. The published EfficientAD teacher and auxiliary data terms remain unverified for deployment. PCB model deployment also depends on the applicable PCB data terms and downstream review. [Anomalib license](https://github.com/open-edge-platform/anomalib/blob/v2.6.2/LICENSE) · [PatchCore encoder card](https://huggingface.co/timm/wide_resnet50_2.tv2_in1k) · [DINOv2 encoder card](https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m) · [Teacher license discussion](https://github.com/open-edge-platform/anomalib/issues/3710) · [Imagenette source](https://github.com/fastai/imagenette)

Pretrained evaluation requires approval to acquire the exact local assets. PatchCore's `model.safetensors` is 275,835,296 bytes. The same filename for Dinomaly Base and Small is 346,344,168 and 88,245,200 bytes, respectively. EfficientAD requires the `efficientad_pretrained_weights.zip` archive (39,960,466 bytes) and an approved auxiliary corpus. The upstream example uses `imagenette2.tgz` (1,557,161,267 bytes). Pin the extracted teacher file and the auxiliary ImageFolder separately. [PatchCore files](https://huggingface.co/timm/wide_resnet50_2.tv2_in1k/tree/main) · [DINOv2 Base files](https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m/tree/main) · [DINOv2 Small files](https://huggingface.co/timm/vit_small_patch14_reg4_dinov2.lvd142m/tree/main) · [Teacher archive](https://github.com/open-edge-platform/anomalib/releases/tag/efficientad_pretrained_weights) · [Auxiliary download definition](https://github.com/open-edge-platform/anomalib/blob/v2.6.2/src/anomalib/models/image/efficient_ad/lightning_model.py)

The shared RunStore publishes `run.json` and the `last` tensor-only artifact atomically and records SHA-256, dataset and cohort identities, resolved configuration, raw metrics, and research eligibility. EfficientAD and Dinomaly store model, optimizer, scheduler, scaler and optimizer step. The Train sampler and auxiliary iteration restart from an epoch-derived seed. To interrupt at a planned boundary, pass `--stop-after-epoch N`. Then use the same profile, planned horizon, dataset and runtime with `--stage resume --resume-from <prior-run>`. Resume creates a new run and verifies the previous artifact SHA-256 and immutable contract. Incomplete batches are repeated from the latest published epoch. PatchCore has no gradient Resume. At 224 pixels, the 19,019 normal crops would yield about 92 GB of FP32 embeddings before coreset temporaries and nearest-neighbor buffers. Use a bounded Pilot to measure this cost before considering a Full fit.

The Windows CPU tests used official model code with a randomly initialized PatchCore encoder, a synthetic EfficientAD teacher tensor fixture and synthetic auxiliary images, and a randomly initialized DINOv2 Small encoder for Dinomaly. They check fit or optimizer training, raw outputs, checkpoint reload and both gradient epoch resumes. The real PreparedDataset was opened read-only for cohort and sampled input checks. Those checks establish data and execution contracts. Actual PCB performance, published teacher or encoder training states, Verified Normal fit, CUDA, production thresholds and predicted-ROI heatmap composition remain unverified.

## V2 integrated visual inspection

`ict inspect IMAGE --visual-config CONFIG` runs Architecture D2 on one original image. It loads one registered model from each family, verifies the selected local checkpoints against independent SHA-256 pins, and reuses the predictors across ROIs. The Python entry points are `VisualInspector.load` and `VisualInspector.inspect` in `ict_pipeline.inspection.visual`. They also support repeated sequential images and bounded encoded JPEG or PNG input. Use the existing core YAML or `ICT_DEVICE` to select the runtime. Integrated prediction uses FP32, batch size one, and zero workers. The Windows CPU fixture uses Python 3.11.9, PyTorch 2.9.1+cpu, TorchVision 0.24.1+cpu, timm 1.0.26, and Anomalib 2.6.2.

```yaml
schema_version: 1
draft: data/interim/<prepared-draft>
dataset_identity: "<prepared-dataset-sha256>"
detector:
  run: runs/<detector-run-uuid>
  sha256: "<detector-best-checkpoint-sha256>"
  task: inspection_region
classifier:
  run: runs/<classifier-run-uuid>
  sha256: "<classifier-best-checkpoint-sha256>"
anomaly:
  run: runs/<anomaly-run-uuid>
  sha256: "<anomaly-last-checkpoint-sha256>"
fusion:
  detection_raw_floor: 0.001
  max_rois: 20
```

```text
ict --workspace <workspace> --config <cpu-core.yaml> inspect board.png --visual-config visual.yaml --request-id board-42
ict --workspace <workspace> --config <cpu-core.yaml> inspect board.png --visual-config visual.yaml --request-id board-42 --visual-output outputs/visual --visualize
```

Run, draft, and derived artifact references are Workspace-relative. The image and visual config may also be explicit absolute paths. Detection supports `inspection_region` and `defect_aware`. Detection and classification default to `best`, and anomaly uses `last`. Set `checkpoint` explicitly to pick a published checkpoint. The example leaves the decision thresholds absent and returns review when there is insufficient evidence. Research thresholds can be set with `detection_defect_raw_threshold`, `classification_defect_raw_threshold` (on 1 − P(normal)), and `anomaly_raw_threshold`, with a nonempty `threshold_source`. Each model can use a pinned policy or an explicit raw threshold.

JPEG and PNG inputs have byte and pixel limits. The pipeline rejects damaged images, animation, transparency, and EXIF orientations that would change the pixel coordinate system. Detector candidates are already in source pixel coordinates. Boxes are processed by descending raw score with native order breaking ties. `box_boundary` selects clip or reject, `minimum_roi_side` checks the clipped box before context, and `context_margin_pixels` defaults to zero. The record keeps original and validated boxes, integer pixel-edge bounds, the source dimensions, and a stable ROI ID bound to the request, image bytes, detector checkpoint and crop. Overlapping ROIs carry references to earlier high-overlap candidates. Both ROI predictors receive the same RGB crop and apply their own preprocessing.

For derived scores, pin `development_protocol_identity` and add `calibration` or `policy` under each model with `reference` and `sha256` (the JSON `artifact_fingerprint`). Verification reconstructs Train and Selection membership and checks each fit population against their system-wide union. It also checks source evaluation rows, roles, score and preprocessing contracts, policy feasibility, and cross-model Calibration versus Policy overlap. Legacy Validation-exposed runs can run as raw research diagnostics. Auxiliary source membership and draw fingerprints are recorded when available. Cross-source group independence remains unverified for auxiliary data, so derived artifacts require a composition without that unresolved exposure.

Classification and anomaly artifacts fitted on supplied ground-truth crops remain diagnostic in visual inspection. `allow_supplied_roi_diagnostics: true` permits reporting their mapped scores and diagnostic signals. Fusion uses verified predicted-ROI bindings. Detection logistic scores are conditional on the retained candidate and its matching target. The anomaly empirical normal quantile is stored separately from logistic probability. Raw methods preserve the native score.

Each object lists detector evidence, classification logits and class scores, anomaly response, model failures and the applied decision rule. Valid known-defect evidence produces a defect candidate even when the anomaly score is low. Different known types, or a detector defect with an accepted classifier-normal signal, retain both signals and default to review. `conflict: defective` retains a defect decision for conflicts with known evidence. Detector `other_defect` and an anomaly above threshold without a supported type require review. The latter has no verified unseen-defect label. Missing evidence can never close a normal decision. The image decision preserves defective objects when other ROIs fail and separately records incomplete execution. Missing detections, candidate limits, and unknown coverage are visible in JSON. Exit status 1 indicates failed or incomplete execution. A complete research review can exit 0.

`profile.min_width` and `min_height` optionally constrain input geometry. `accepted_domains` compares with the caller’s `--domain` declaration. `expected_regions`, `coverage_iou`, and `coverage_reference` allow explicit source-coordinate expectations with distinct localization matches. The available research evidence cannot qualify an image for production auto-normal. An explicit `eligibility: deployment` is rejected until deployment evidence is supported. A research normal candidate is reported separately when the raw research thresholds support it.

The [verified bundle and REST API](rest-api.md#v2-visual-inspection-api) reuse this engine. The service loads one predictor per family at startup and serializes inspection requests.

## V2 end-to-end composition evaluation

`ict evaluation compose` compares checkpoint combinations on original Selection images. The candidate YAML pins the PreparedDataset, Development Protocol, group assignment and historical Selection reports. Each candidate value uses `reference` for the Workspace-relative evaluation report and `sha256` for its artifact fingerprint. The source run and checkpoint pins are also verified.

```yaml
draft: data/interim/<prepared-draft>
dataset_identity: "<dataset-sha256>"
development_protocol_identity: "<protocol-sha256>"
group_assignment_fingerprint: "<group-assignment-sha256>"
detectors:
  detector-a: {reference: "outputs/<detector-evaluation>/evaluation.json", sha256: "<report-sha256>"}
classifiers:
  classifier-a: {reference: "outputs/<classifier-evaluation>/evaluation.json", sha256: "<report-sha256>"}
anomalies:
  anomaly-a: {reference: "outputs/<anomaly-evaluation>/evaluation.json", sha256: "<report-sha256>"}
```

```text
ict --workspace <workspace> evaluation compose <candidates.yaml> --output-dir outputs/<study> --stage freeze
ict --workspace <workspace> evaluation compose <candidates.yaml> --output-dir outputs/<study> --stage collect --detector detector-a --device cuda:0
ict --workspace <workspace> evaluation compose <candidates.yaml> --output-dir outputs/<study> --stage select --device cuda:0
ict --workspace <workspace> evaluation compose <candidates.yaml> --output-dir outputs/<study> --stage fit --device cuda:0
```

Run `collect` once per detector. The same detector predictions and predicted crops serve every classifier and anomaly comparison for that detector. Each completed cache records one row per input, including explicit failures, and persists run, score, geometry, role and runtime identity. Rerunning a compatible collection reads the completed artifact. Run Selection and fitting with the same predictor runtime settings used for collection.

When a runtime-only engine correction is needed before the first benchmark, `--stage amend-runtime` seals the old and new engine fingerprints. Dataset, role assignment, model pins, capture, ROI and matching contracts must still match. The selection report links the amendment alongside the original protocol.

The frozen research protocol captures native detector responses at 0.001 and processes ROIs at 0.25. Localization uses confidence-ordered, class-agnostic one-to-one matching at IoU 0.50. Missed annotations remain in the recall denominator. Duplicate matches and predictions on unknown background are reported separately. Ambiguous matches are kept in annotated region denominators and excluded from paired score comparison and fitting. Anomaly evidence without a supported defect type triggers review. Automatic known-defect recall and recall including an evidence-triggered review are reported separately.

Selection compares A (GT ROI classification), B (localization), C (detection and classification), D1 (detection and anomaly), and D2 (all three). The paired comparison uses the same annotated object to compare GT and predicted crops. D2 uses actual batch-one inspection latency on a fixed 32-image Selection sample. The shortlist is sealed before Calibration and Policy predictions are collected. Calibration uses temperature scaling for the classifier and conditional logistic scores for the detector and anomaly model when supported. Policy searches documented research operating points on its own role. Models, ROI settings, matching and score contracts are verified when reopening the linked artifacts.

`fit` writes a reusable `visual-config.json` and exports the selected research bundle when the balanced point is feasible. `ict evaluation verify <calibration-or-policy.json> --against <visual-config.json>` verifies the derived artifact against its pinned configuration. Verified normal labels, complete background annotation, product and acquisition independence, external generalization and Final Test remain outside the study evidence.
