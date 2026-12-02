# ICT Model user guide

## Run the research workflow

Select each stage explicitly through the CLI. Run shared config and profile examples from the repository root. Pass `--workspace` and optional `--config` before the command. The Core YAML contains `workspace` and `resources`. The CLI uses a configured Workspace or the current directory. Dataset policies, training profiles, external diagnostic configs and visual configs have separate schemas and path rules. [Installation and core settings](runtime.md)

| Stage | Command and artifact reuse |
| --- | --- |
| Environment | `ict doctor` with `--device cpu` or the approved CUDA device |
| Acquire and extract | `ict data --selection FILE download --split train` previews transfers. `--approve-download` permits a transfer. `extract --split train` verifies and reuses existing content. Repeat with the supplier `validation` split when needed. |
| Audit and prepare | `ict data audit --policy FILE`, `data prepare --policy FILE --dry-run` and `data prepare-objects --policy FILE --out data/interim/NAME`. When building a fresh draft, `--reuse-crops DRAFT` permits reuse from a verified prior draft. |
| Reuse a PreparedDataset | `ict data inspect-views --draft DRAFT --expected-id ID --sample 2`. The command verifies manifest identity and hashes the requested sample pairs. `ict evaluation population --dataset DRAFT --expected-id ID` resolves the Development Protocol and role counts. |
| Prepare assets | `ict weights list`, `weights verify ID`, and `weights profile ID TEMPLATE`. For missing approved assets, use `weights fetch ID --dry-run` before authorizing the transfer. |
| Train | `ict train --model MODEL --dataset DRAFT --expected-id ID --profile PROFILE --protocol-id PROTOCOL --stage smoke --dry-run` checks readiness. An actual fit requires `--approve-train`. Use a compatible completed run directly for evaluation. Use `--stage resume --resume-from RUN` for a compatible unfinished incremental run. PatchCore fits are atomic and must restart after interruption. |
| Evaluate and compare | `ict evaluate --run RUN --dataset DRAFT --expected-id ID --artifact-sha256 SHA --role selection`. Use `--reuse REPORT` when the capture contract matches. Use `ict compare REPORT_A REPORT_B` for compatible reports. |
| Compose, calibrate, set a policy | `ict evaluation compose` evaluates named roles and reuses prediction caches. `evaluation calibrate` fits on Calibration and `evaluation policy` chooses settings on Policy. `evaluation inspect` and `evaluation verify` read existing artifacts and check bindings. |
| Publish or reuse | `ict export --visual-config FILE` publishes a fresh reference manifest after checking the artifacts. For a published bundle, use `ict bundle verify` and `bundle info`; keep the supplied ID. |
| Inspect or serve | `ict inspect` uses a bundle or a visual config. `ict serve` loads a single verified bundle and binds to loopback by default. |
| External diagnostics | `ict evaluation external-crops verify` and `evaluation external-regions verify` check existing reports and saved predictions. `prepare` and `run` require separately approved data and experiment scope. |

Use paths under the Workspace for draft, run and output references. Keep run outputs, reports, and bundles separate from raw data and published inputs. A failed validation exits nonzero. Read stderr, correct the failing input and rerun that stage. Keep failed and published artifacts in place, then use the relevant resume option or a fresh destination. The staged workflow has no default download, fit or Test execution. Historical Test access follows its recorded gate and custody requirements. [Data procedures](data-access.md) ? [Model profiles and evaluation](models.md) ? [Historical Test protocols](dataset-integrity.md)

`ict detect` and `ict anomaly` run isolated detector or crop diagnostics. `ict integrity` exposes historical data and release protections. `ict clean` previews managed pytest sessions and accepts exact-target deletion with explicit confirmation.

## Inspect and visualize an image

For installed P0, run `ict --workspace PATH inspect IMAGE` or
`ict --workspace PATH serve`. Install and resolve the default under that same
Workspace before starting. To select a custom portable model, provide its
Workspace-relative `portable.json` reference and independently pinned ID.
[Portable installation](artifact-management.md#install-and-run-offline)

For explicit Research Bundle execution, use the Research Workspace with its
pinned PreparedDataset, original source references, selected runs, and linked
Calibration and Policy artifacts. Preserve the Workspace artifact tree and
hashes when changing hosts.

```powershell
$Workspace = 'path/to/ict-workspace'
$Id = 'bf5e7287fb40d9dde5bb9e79e632f84a1009be50ad09469af6bb0cf94b2d747d'
$Bundle = "outputs/bundles/$Id/bundle.json"

ict --workspace $Workspace bundle verify $Bundle --expected-bundle-id $Id
ict --workspace $Workspace bundle info $Bundle --expected-bundle-id $Id
ict --workspace $Workspace inspect image.jpg --bundle $Bundle --expected-bundle-id $Id --request-id inspection-001
ict --workspace $Workspace inspect first.jpg second.png --bundle $Bundle --expected-bundle-id $Id
ict --workspace $Workspace inspect image.jpg --bundle $Bundle --expected-bundle-id $Id --visual-output outputs/visual --visualize
ict --workspace $Workspace serve --bundle $Bundle --expected-bundle-id $Id
```

The single-image command writes one JSON inspection record to stdout. Multiple image arguments load one engine and return `{"schema_version":1,"items":[...]}` in input order. Each item gets its own generated request ID. The command exits with status 1 if any item has incomplete or failed execution. Review and defect decisions with complete execution return status 0. Save stdout separately from diagnostic messages on stderr.

Publication creates a fresh directory for each image under the explicit output root and writes `inspection.json`. With `--visualize`, it also writes `boxes.png`, available ROI maps and an image heatmap. The merged map's `valid_mask` identifies evaluated pixels. Heatmaps are model responses for research review. Check `state`, `execution`, `objects`, `reasons` and `failures` together. P0 keeps anomaly-only evidence in `review_required`. [Result fields and meanings](rest-api.md#evidence-and-decisions) ? [Troubleshooting](troubleshooting.md)

## P0 normal classification and image review

A normal classification expresses the class with the highest raw score on
one retained ROI. A research normal candidate indicates that all retained
ROIs predict normal below the P0 classifier defect threshold and have
anomaly evidence below the P0 review threshold, with no recorded failures
or detector defect signal. Candidate status and AI judgment are separate
fields.

The default P0 profile supplies no expected-region reference, quality
size qualification, or accepted domain list. Inside the ROI decision,
`quality_unknown` and `domain_unknown` count as missing evidence and
produce `missing_evidence` when no stronger rule applies. At image level,
the aggregator adds `coverage_unknown`, `quality_unknown`, `domain_unknown`
and, when an ROI needs review, `object_review_required`. The classifier's
normal prediction cannot satisfy these profile checks. In the default
Portable P0 path, normal is unreachable. The general engine can reach it
with supported coverage, quality and domain, complete required evidence,
and normal results for all retained regions. Automatic defects still take
precedence, and anomaly-only evidence remains in review.

Image detail presents the AI judgment, research candidate and human final
judgment separately. Its Korean explanations describe missing evidence and
keep the original reason codes available. The cyan outline highlights the
selected ROI and the white dashed outline shows its crop. Human review and
display, dashboard and export judgment rules retain their existing data
contracts. See the [Step 21 candidate replay](gpu-training-pilot.md#v2-step-21-research-normal-decision-replay).
