# AI Hub SMT data access

Use your AI Hub account to request access to dataset **71900** and wait for approval. Follow AI Hub's API guide to issue a key for shell downloads. The dataset page lists eligibility and release history. This pipeline's packaged selection expects JPG images, JSON labels, and XLSX sensors for its selected Train and Validation folders. Verify the file keys and archive layout against your approved release. [Dataset 71900](https://www.aihub.or.kr/aihubdata/data/view.do?aihubDataSe=data&currMenu=115&dataSetSn=71900&topMenu=100) · [AI Hub shell and API guide](https://www.aihub.or.kr/devsport/apishell/list.do)

Put `AIHUB_API_KEY` in the process environment or copy `.env.example` to the untracked workspace `.env` and fill in the value locally. Keep it out of command arguments, YAML, shell history, dataset paths, Git, and files you share. Environment values override `.env` values. Use the [AI Hub data use policy](https://www.aihub.or.kr/intrcn/guid/usagepolicy.do) and [licensing notes](licenses.md) to check sharing permissions for source data, derived datasets, and published results.

## V2 image-only revisions

### Reproduce the AI Hub 71900 v1.1 object draft

Set `ICT_WORKSPACE` to an independent local directory, or pass `ict --workspace <path>` before `data`. Run from the repository so the checked-in profiles resolve. Use the project's existing Python environment with the preprocessing dependencies. For a new transfer, obtain dataset 71900 approval and an API key from AI Hub. Supply `AIHUB_API_KEY` in the process environment or the repository's ignored `.env`. The image-only command can use native curl on Windows, WSL if configured or native curl on Linux. [AI Hub API guide](https://www.aihub.or.kr/devsport/apishell/list.do)

First run the two download commands without `--approve-download` to preview the selection or verify local TARs. Add the flag only for an approved transfer. The checked-in profile specifies supplier split, each official file key and path, byte size, and SHA-256 from the validated v1.1 ZIPs. The CLI checks the live key/path/size catalog before a new transfer and rejects mismatches. The bytes must match the profile even if AI Hub returns an archive under the same name. [Official file catalog](https://www.aihub.or.kr/aihubdata/data/aJaxS3FileList.do?dataSetSn=71900&dataPckageSn=)

```text
ict data --selection configs/data/aihub-71900-v1.1-selection.json download --split train --approve-download
ict data --selection configs/data/aihub-71900-v1.1-selection.json download --split validation --approve-download
ict data --selection configs/data/aihub-71900-v1.1-selection.json extract --split train
ict data --selection configs/data/aihub-71900-v1.1-selection.json extract --split validation
ict data audit --policy configs/data/aihub-71900-v1.1-policy.json --audit-cache data/interim/aihub-71900-v1.1-audit-cache
ict data prepare-objects --policy configs/data/aihub-71900-v1.1-policy.json --audit-cache data/interim/aihub-71900-v1.1-audit-cache --out data/interim/aihub-71900-v1.1-full-object-draft
```

The image profile selects only images and JSON in the main soldering process. It preserves the TARs, individual ZIPs and original supplier folder names under `data/raw/aihub-71900/1.1/`. `training-main` and `validation-main` each own an `original/` tree and a provenance record. The policy reads both trees jointly for duplicate detection while retaining supplier split identity. Archive extraction checks ZIP CRC, ZIP and TAR fingerprints, paths and free space. A repeated download verifies the ordered ZIP contents in the local TAR against the pinned SHA-256 values without contacting AI Hub. Repeated extraction verifies the preserved ZIPs and saved tree fingerprint. Legacy extractions are verified by comparing extracted files with the pinned ZIP members. A preserved conflicting TAR or tree produces an error so it can be investigated.

To resume after interruption, rerun the same command. Incomplete transfers have unique `.partial` names and are retried from the beginning. Extraction and draft output are staged outside their final directories, and an interrupted stage is ignored by later invocations. A valid completed draft is verified in place by the last command above, without decoding or re-encoding crops or writing a new revision. It checks selected source bytes, the manifest, linked image assignments and every crop SHA-256. JSON output reports `reused`, `draft_reused`, `audit_cache_reused`, `crops_reused`, or `crops_created` as applicable. Archive progress goes to stderr.

To change the Seed, target mapping or duplicate policy, edit a local policy copy and use a fresh output directory. Pass the previous draft via `--reuse-crops` to verify and retain compatible RGB crops:

```text
ict data prepare-objects --policy configs/local/object-policy.json --audit-cache data/interim/aihub-71900-v1.1-audit-cache --out data/interim/aihub-71900-v1.1-alternate-draft --reuse-crops data/interim/aihub-71900-v1.1-full-object-draft
```

The audit cache is a local, fingerprinted artifact. Reuse requires matching selected source hashes, adapter and Pillow versions, schema, and audit policy. Seed changes preserve audit reuse when there is only one image allocation role. Changes to source bytes, mapping or duplicate settings trigger a fresh audit. Crop reuse separately requires a matching crop contract, object identity, source image hash, integer bounds, and crop bytes. An object JSONL row with `crop_root` resolves its `crop` relative to that original Workspace-relative draft directory. Rows without `crop_root` resolve paths relative to their own draft. Keep referenced drafts for as long as their crops are in use. A changed label or split can therefore produce a new Manifest using existing crop bytes. Crops with changed source image bytes or bounds are created anew. Malformed or altered cache and crop artifacts fail verification.

The earlier acquisition diagnostics used temporary code for provider metadata checks and TAR/ZIP handling, followed by the formal audit and object commands. The reproduction flow above covers those required steps in the existing CLI. The split remains a research draft. The current repository does not assign an official Test role.

### General image policies

`ict data audit` and `ict data prepare` read image and annotation files in an existing, approved release under `data/raw/<source>/<version>/`. They accept the common top-level `--workspace` and `--config` options. Put the dataset policy in a separate local JSON file and pass it with `--policy`. A source may set `path` to a Workspace-relative subdirectory of its declared release directory. Record the release reference and permitted use in `origin` and `usage`.

The following policy is for a synthetic release with one requested role. Choose the proportions and seed for each approved cohort explicitly. The fractions below are for demonstration.

```json
{
  "schema_version": 1,
  "label_policy_version": "synthetic-v1",
  "sources": [{
    "source_id": "aihub-71900",
    "source_version": "synthetic",
    "origin": "Local synthetic image fixtures",
    "usage": "Local implementation verification",
    "role": "internal"
  }],
  "seed": 42,
  "internal_fractions": {"train": 1.0}
}
```

```powershell
ict --workspace D:/ict-workspace data audit --policy configs/local/synthetic-policy.json
ict --workspace D:/ict-workspace data prepare --policy configs/local/synthetic-policy.json --dry-run
ict --workspace D:/ict-workspace data prepare --policy configs/local/synthetic-policy.json
```

The audit JSON lists source identities, sample IDs, mappings, review evidence hashes, exclusions, exact and near-duplicate evidence, and sample and component distributions by role. A prepare dry run computes the proposed revision ID without creating the destination. Resolve publication blockers before preparing. These commands write JSON to stdout, diagnostics to stderr, and use exit codes `0` for success, `1` for data or publication failures, `2` for invalid configuration, and `130` for interruptions.

### Source mapping and reviews

- The adapter reads immediate English image and annotation folders such as `train_images_soldering_defect_cold_solder` and the numbered Korean folders for all 12 main soldering types in the v1.1 release. Point the policy at one layout. The audit flags unrecognized image or label folders and conflicting aliases for the same folder. The adapter pairs JPG, JPEG or PNG with JSON by supplier split, state, category folder and case-insensitive stem. JSON must refer to the matched filename and actual dimensions. Annotations use `category_id`, `image_id` and optional pixel `[x, y, width, height]`. Boxes are converted to clipped pixel `[x1, y1, x2, y2]` with the historical 0.01-pixel edge tolerance. Multiframe images and non-identity EXIF orientation are excluded with an audit reason. A coordinate convention for rotated or mirrored images requires source evidence. Supplier split is preserved independently of V2 assignment.
- The initial ordered classes are `cold_solder`, `misalignment`, `short`, `missing_component` and `tombstone` (categories 23, 24, 25, 27 and 30). The historical candidate policy treats categories 1–16 as normal objects and remaining categories 17–32 as other defects. Confirm all mappings against the approved release. A policy can override `classes`, `defect_categories`, `normal_categories` and `other_categories` together. Categories outside those sets are flagged and excluded.
- A mapped defect supplies a positive under the declared policy. For image-level truth, `present` means confirmed under the source policy or review, `absent` requires explicit evidence, and remaining classes are `unknown`. Other defects use `true`, `false`, or `null`. A positive class or other defect gives `any_defect=true`. All classes absent and explicit `other_defect=false` give `any_defect=false`. Remaining cases give `null`. Empty or normal-object annotations alone preserve Unknown. Source positives and reviewer-verified truth have separate statuses. Structural audit and label review are separate checks.
- Add `sample_reviews` keyed by the audit's stable `sample_id`. Each decision records `image_sha256`, `annotation_evidence_sha256` (null if missing) and a `reason`. A reviewed correction can set `targets` with an explicit state for every class in `classes` and an `other_defect` value, replace `groups`, or declare `bbox_scope`. Use `status` of `unlabeled`, `held`, or `excluded` to remove official targets and role eligibility. A reviewed normal image has all classes absent, other defect false, and an empty box list. Use `bbox_scope: "complete"` only when the review establishes exhaustive box coverage. Source boxes start as partial, and scope `none` empties the canonical box list. Image reviews bind to the image/label fields without sensor values, while the raw annotation SHA-256 still identifies the original JSON.

### Grouping and publication

- The adapter reads optional `inspection_view`, `product_id`, `board_id` and `session_id` from the single `images` record. A review can supply canonical `product`, `board` and `session` IDs. Board and session IDs must be stable within the declared `group_namespace`, which defaults to the source ID across releases. Use a shared namespace and consistent IDs when releases share physical acquisition groups. Product is retained for distribution and downstream evaluation. Missing board or session evidence leaves a sample unassigned.
- Internal fractions may request `train`, `selection`, `calibration`, `policy` and `internal_test`. The middle three are separate group-level roles within Internal Validation. Source roles `external_development` and `external_test` fix the assignment of eligible external records. Role assignment requires at least one known target and both grouping fields. A partial class review can meet this condition with a null image-level target. Exact image hashes are checked across all declared sources. Near matches use the legacy image signature and thumbnail distance with configurable `near_hamming` and `near_mae` limits. Record `duplicate_reviews` using the pair's two `images` hashes, a `decision` of `same` or `distinct`, and a `reason`. Confirmed duplicates, common boards and common sessions form transitive components. An unresolved near match that could connect different roles or a component with conflicting source roles blocks publication.
- A successful publication creates `data/prepared/<revision_id>/manifest.jsonl`, `audit.json` and `revision.json`. The manifest contains versioned records for decodable images, their source-relative references and hashes, labels, box scope, group and duplicate identities, and split/role. Unreadable images and unmatched files remain traceable in the audit. The revision records artifact SHA-256 values, source fingerprints, ordered classes, policy and review decisions, audit summary, allocator, seed and runtime versions. Source bytes are checked again before the staged directory is published. The revision uses references to raw images and permissions follow the source. Keep the raw release and policy local, and use a new revision when any input or policy changes.

The v1.1 main-soldering Validation files were checked against the provider's category table and image and label layout. Where a JSON file supplies a category table, the adapter checks unique IDs, the official names for known IDs and membership of all referenced IDs. Whole-image negative coverage and stable board/session IDs still require evidence. Review duplicate findings and independent per-class group counts before fixing cohort proportions. Final Test access control and evaluation are handled in later steps.

### Component crop research draft

To audit or prepare supplier splits stored separately within one release, declare their explicit release-relative paths in the source's `input_directories` list. Original split names and paths remain in every record. Cross-split duplicate matching runs over all selected directories together.

`ict data prepare-objects --policy <source-policy.json> --out data/interim/<fresh-draft>` prepares an image-isolated development draft. Use the approved source policy without image-level review overrides. The command uses the policy's source declarations, duplicate evidence and seed, and accepts `--validation-fraction` (default 0.2). It groups all objects from an image, exact duplicates, near-duplicate candidates and verified image groups before allocation. Filename date is optional sensitivity-analysis metadata.

The draft contains `objects.jsonl`, lossless RGB crops, and `draft.json`. Each readable annotation has an object identity derived from its source image ID and zero-based annotation index, source references and hashes, category, disposition, original pixel `xyxy` and integer crop bounds, group and draft split. Integer crop bounds floor the left/top and ceil the right/bottom, using exclusive right/bottom. Five paired normal/defect IDs supply `binary_target` and `family_target`. Filter `disposition=target` for training inputs. Valid other-family objects are retained as `ignored` with their observed object state and no training targets. Invalid individual annotations are `review` rows without crops or targets. Failed image or JSON reads remain in source audit counts. Filename state, image labels and sensor values play no part in object targets. The draft is for research and is stored under `data/interim/`.

## Reuse existing files in the legacy pipeline

- **Extracted data**. Use `ict setup --non-interactive --dataset-source skip --data-path data/extracted` and `ict run` to read the tree in place. The English layout uses immediate child folders such as `train_images_soldering_defect_cold_solder` and `validation_annotations_soldering_defect_cold_solder`, with a matching stem across JPG, JSON, and XLSX. For an already downloaded legacy archive set, prefer the extractor to produce this layout in a new directory. The legacy path migration script previews renames by default.
- **Raw archives**. Place approved local ZIPs in `data/raw` and run `ict data status`, `ict data verify`, and then `ict data extract`. Pick a new extraction destination via `ict data --data-path "path/to/new-extraction" extract` if the default already contains other files. For ingestion inside a resumable run, write a profile with `dataset_source: aihub` and `data_path: data/extracted`, then use `ict run --config profile.yaml --run-id smt`. Complete local archives or verified download checkpoints are reusable without a key, network, or transfer approval.
- **Processed detections**. Reuse the directory containing `yolo/` and `coco/` with `ict train --dataset` and `ict evaluate --dataset`. To reuse a pipeline conversion, run `ict resume --run-id <id>` with the same profile. The runner verifies the saved artifacts and prints the conversion path. A run's published archive snapshot is its source for extraction. Start a new run or use `--force` to reselect raw archives after replacing or adding archives.

## Acquire missing archives

```text
ict setup --non-interactive --dataset-source aihub --data-path data/extracted
ict data download
```

The download preview lists missing splits, storage caps, and the raw destination. Review free space on both the archive and artifact filesystems. Extraction and preprocessing need additional space for their own copies. After approving the transfer, use `ict run --run-id smt --approve-download` to acquire and prepare the data, or `ict data download --approve-download` followed by `ict data extract`. Linux, WSL2, and macOS use curl. The Windows downloader needs an existing WSL distribution with curl. `ICT_WSL_DISTRIBUTION` selects a distribution when needed.


## Architecture D Prepared Dataset

Use the existing object research draft directly. The command resolves the Workspace from the usual CLI option or core settings. It opens the draft read-only and prints aggregate counts by research role and supplier split.

```text
ict --workspace <workspace> data inspect-views --draft data/interim/aihub-71900-v1.1-full-object-draft --sample 12
```

Record the returned `prepared_dataset_id` and use `--expected-id <id>` to require the same draft identity on a later run. The identity commits to the view schema, manifest digest, recorded source fingerprints, crop contract, preparation metadata and group evidence. Older drafts used fixed policy defaults and have no stored metadata digest. The command reports that distinction. All source and crop references are checked for existence, Workspace containment and links. Prior-draft crops are matched against their owning manifest. `--sample` verifies bytes and checks source box geometry on selected images. By default the command hashes the object manifests and checks references. Image and crop bytes can be checked independently of the dataset identity. Discrepancies require investigation before the data is consumed.

The model-facing API is `ict_pipeline.data.prepared_dataset.PreparedDataset`. Construct it once per run with the Workspace, draft directory and optional expected identity. Pass the same instance to consumers using `detection_view(split, mode)`, `classification_view(split)`, and `anomaly_view(cohort)`. Each emitted target carries its original `ObjectSample`, including paired category, source paths and hashes, annotation index, crop reference, group and role. `overlapping_annotations(image_id)` exposes the original rows and their IoU so that high-overlap annotations can be reviewed.

| View | Input and target | Eligibility |
| --- | --- | --- |
| Detection | Original RGB image path, audited dimensions, source `xywh`, validated original-image `xyxy`, source annotation ID where available and its zero-based index. The region view uses `inspection_region`. The defect-aware view uses the six classification classes and `other_defect`. Indices are zero based at the view boundary. | All valid objects, including other families and missing-component inspection locations. Pending annotations stay attached to their image when valid siblings exist. Images with only pending rows supply no detection input. Background coverage is unverified for every image. Adapter training needs an explicit research policy for unannotated regions. |
| Classification | Original RGB crop reference. Class order is `normal`, `cold_solder`, `misalignment`, `short`, `missing`, `tombstone`. The source family name `missing_component` is retained and mapped to the view class `missing`. | Representative paired categories only. One row per source annotation, including conflicting or overlapping candidates. Supplier normal labels are research labels. |
| Anomaly | Original RGB crop reference, plus pending-review rows with no usable crop. Global anomaly modeling is the initial fit scope. | Supplier-labeled normal rows enter research Train or normal research Validation. Known and other defect candidates enter evaluation within research Validation. Train-role defects are counted separately as candidates. Verified normal, unseen and out-of-domain cohorts are empty for this draft because the necessary evidence is absent. |

The draft's research Train/Validation roles apply to all views. Exact matches and recorded near-duplicate candidates stay together, including linked components across supplier splits. Product, board and session independence remain unverified. Supplier Validation has been used for development. Future formal Train, Selection, Calibration, Policy, External Development, Internal Test and External Test roles require a separate approved review and partition. A system-level unseen study must isolate every source image and linked group containing the withheld defect from all fit stages, including detector localization. Record exposure in Selection, Calibration and Policy independently of the classifier's label list and the anomaly model's normal-only fit.

The Step 3.3 adapters consume the existing anomaly view and load the original RGB PNG crops on demand. Select `normal_cohort: supplier_normal_research_training` explicitly for supplier-label research. The default `verified_normal_training` requires existing verification evidence and fails on the current draft. Pending review rows are excluded. The adapter excludes a normal Train annotation when a defect annotation on the same source image overlaps it at IoU ≥ 0.8. The original annotation relationship is retained. Train and evaluation roles are checked for shared source images and groups before applying any sample limits. [Anomaly model profiles and run contract](models.md#v2-anomaly-detection-training)

Step 5 inference localizes regions in the original image, crops each predicted ROI, and passes it to classification and anomaly detection. Track resize, padding, ROI and heatmap transforms back to the original coordinates. Raw detector scores, class logits and anomaly scores have separate meanings. Calibration and rule-based fusion precede object and image aggregation for the CLI and REST API. Missing coverage, low quality, unfamiliar domains and execution failures can require review or yield an inference failure. Available boxes describe inspection regions, including empty pads. Anomaly maps describe score patterns. Pixel-level segmentation metrics require independently labeled masks.

Evaluate supplied-ROI and predicted-ROI paths separately. Compare classification with supplied ROIs, detection alone, detection plus classification, detection plus anomaly detection and the full Architecture D stack. Measure localization recall and AP, class-level recall and macro F1, anomaly recall by cohort and normal false positive rate. At system level track automatic-normal escape, coverage, review and failure rates, calibration, and latency and memory. Use Development data for selection and fit, and keep final Test independent. [Stable model candidates and adapter boundaries](models.md#architecture-d-candidates)
