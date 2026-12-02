# ICT Model documentation

The current v0.2.0 application uses the frozen image-only P0 Portable Bundle.
The following guides identify the current contracts and the research evidence
behind them. Start with the [project README](../README.md).

| Purpose | Guide and status |
| --- | --- |
| Getting started | [Windows CPU installation](step17/installation.md) is the current setup, bootstrap and launch guide. |
| Application architecture | [Application design](application-design.md) covers the integrated backend, frontend and milestone history. |
| User workflows | [Dashboard and inspection workflows](inspection-dashboard.md#step-15-application-workflows) covers inspection, human review, imports and export. [CLI inspection](inspection-interface.md) covers the model workflow. |
| API reference | [Model API](rest-api.md#v2-visual-inspection-api) and [application API](rest-api.md#v2-application-api-design) define the current routes. |
| Authentication and security | [Authentication and permissions](authentication.md) defines accounts, session security, roles and audit attribution. |
| Database | [Application schema](inspection-database.md#v2-application-schema) covers the current SQLite model and migration history. |
| Model architecture | [V2 model registry and profiles](models.md#architecture-d-candidates) describes the image-only candidates and training contracts. |
| Dataset and evaluation | [Data and PreparedDataset](data-access.md), [independent evaluation](models.md#v2-independent-evaluation-and-calibration), and [composition selection](models.md#v2-end-to-end-composition-evaluation) document research inputs and evaluation. [Test protocols](dataset-integrity.md) records access and seal status for the experiments it governs. |
| Artifact management | [Portable export and distribution](artifact-management.md#v2-portable-inference-bundle-design) owns bundle packaging, download and verification. [Licenses](licenses.md) records usage and redistribution evidence. |
| Runtime and deployment | [Runtime](runtime.md) covers development, CPU/CUDA and integrated serving. [Linux deployment](linux-mvp-deployment.md) covers the pinned HTTPS PoC. [Troubleshooting](troubleshooting.md) covers diagnostics. |
| Verification and acceptance | [v0.2.0 Task 2 acceptance](requirement-acceptance.md) records scope, checks and limits. [Research delivery](gpu-training-pilot.md#v2-step-10-research-delivery) and [external diagnostics](gpu-training-pilot.md#v2-step-9-external-generalization) record frozen measurements. |
| Demonstration | [Step 23 walkthrough](step23-demo.md), [Step 24 recording and editing](demo-video-automation.md), [benchmark source](step17/benchmark.html) and [manual source](step17/manual.html) support the v0.2.0 demonstration. |
| Scripts | [Script entry points](../scripts/README.md) maps preparation, research, packaging, deployment, demo and verification paths. |

## Historical research

Use an isolated checkout and its recorded environment to reproduce historical
commands. The [pinned Step 9 revision](https://github.com/Sipsam/2026_ICT_Model/tree/1da6bf6e9674e2185f6f9166a2db72175a86caa4)
documents the earlier CLI, sensor runtime and API. The current `ict integrity`
commands retain the historical release gate, Limited Internal Holdout and
finalization contracts.

- Sensor and multimodal experiments: [architecture](multimodal-architecture.md),
  [data](multimodal-data.md), [training](multimodal-training.md),
  [inference](multimodal-inference.md), [analysis](multimodal-analysis.md) and
  [input streaming](input-streaming.md).
- Detector, classifier and optimization studies: [final report](final-report.md),
  [group retraining](group-retraining.md), [pretraining readiness](pretraining-readiness.md),
  [training optimization](training-optimization.md) and
  [detector external diagnosis](detector-external-diagnosis.md).
- Earlier checks: [real-data smoke](real-data-smoke-test.md),
  [integration demo](inspection-e2e.md), [integration audit](integration-audit.md),
  [dashboard reference](inspection-dashboard.md#historical-dashboard-reference)
  and [dataset maintenance](maintenance-audit.md).
- Windows v0.1.0 delivery: [Step 17 acceptance record](step17/requirement-acceptance.md)
  and [v0.1.0 tagged sources](https://github.com/Sipsam/2026_ICT_Model/tree/v0.1.0/docs/step17).
  The packaging paths under `docs/step17/` also carry current v0.2.0 installation
  and report sources as identified above.
- [Step 21 normal-policy replay](gpu-training-pilot.md#v2-step-21-research-normal-decision-replay)
  records the candidate grid and the decision to retain P0.
