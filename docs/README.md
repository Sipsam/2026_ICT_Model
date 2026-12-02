# ICT Model documentation

| Task | Guide |
| --- | --- |
| Deploy the integrated application to an Ubuntu server with HTTPS | [Linux MVP deployment](linux-mvp-deployment.md) |
| Create the first administrator, approve accounts, and use authenticated review | [Authentication and permissions](authentication.md) |
| Install the Windows CPU PoC from the repository or application ZIP | [Windows CPU installation](step17/installation.md) |
| Review Task 2 acceptance and prepare a demonstration | [v0.2.0 requirement acceptance](requirement-acceptance.md) · [Demo](step23-demo.md) · [Benchmark source](step17/benchmark.html) · [PoC manual source](step17/manual.html) |
| Reproduce the recorded v0.2.0 product demonstration | [Korean demo video automation](demo-video-automation.md) |
| Review historical Windows delivery evidence | [Step 17 acceptance](step17/requirement-acceptance.md) · [Step 17 report sources](https://github.com/Sipsam/2026_ICT_Model/tree/v0.1.0/docs/step17) |
| Install, select a CPU or CUDA device, set workspace roots | [Runtime](runtime.md) ? [Local application](runtime.md#step-13-local-application-runtime) |
| Run the CLI workflow, inspect images and visualize results | [User guide](inspection-interface.md) |
| Acquire, audit or reuse prepared image data | [Data and PreparedDataset](data-access.md) |
| Choose a model family, verify weights, run training | [V2 model registry and profiles](models.md#architecture-d-candidates) |
| Compare runs, evaluate compositions, calibrate and select policy | [Independent evaluation](models.md#v2-independent-evaluation-and-calibration) ? [Composition evaluation](models.md#v2-end-to-end-composition-evaluation) |
| Verify a bundle and use the model or integrated API | [Bundle and REST API](rest-api.md#v2-visual-inspection-api) |
| Review the Task 2 requirements, unified architecture, install plan and milestones | [Step 11 application design](application-design.md) |
| Run the local inspection backend and frontend | [Integrated runtime](runtime.md#step-16-integrated-web-runtime) · [Vite development](runtime.md#step-14-frontend-runtime) · [Step 15 workflows](inspection-dashboard.md#step-15-application-workflows) · [Browser tests](runtime.md#step-15-browser-workflows) · [Application API](rest-api.md#v2-application-api-design) · [Database](inspection-database.md#v2-application-schema) |
| Package the selected models for offline inference | [Portable Inference Bundle export and distribution](artifact-management.md#v2-portable-inference-bundle-design) |
| Review performance and external generalization | [Research delivery](gpu-training-pilot.md#v2-step-10-research-delivery) ? [Step 9 diagnostics](gpu-training-pilot.md#v2-step-9-external-generalization) |
| Diagnose installation, Workspace or inference failures | [Troubleshooting](troubleshooting.md) ? [Licenses](licenses.md) |

## Historical research

The original CLI, runtime executor, sensor fusion, inspection history and dashboard are documented at the pinned Step 9 revision. For historical reproduction, use a separate checkout and environment with the corresponding historical artifact and access contracts. The current `ict integrity` commands retain the historical release gate, Limited Internal Holdout and finalization contracts. [Step 9 source and documentation](https://github.com/Sipsam/2026_ICT_Model/tree/1da6bf6e9674e2185f6f9166a2db72175a86caa4)

- [Historical final report](final-report.md) and [Test access protocols](dataset-integrity.md)
- [Historical group retraining](group-retraining.md) and [multimodal analysis](multimodal-analysis.md)
- [Historical integration demonstration](inspection-e2e.md), [dashboard](inspection-dashboard.md#historical-dashboard-reference) and [dataset maintenance](maintenance-audit.md)
