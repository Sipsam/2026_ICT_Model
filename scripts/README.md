# Script entry points

Run the `ict` CLI for current inspection, training and evaluation workflows.
See the [CLI guide](../docs/inspection-interface.md) and
[model registry](../docs/models.md) for entry points and artifact contracts.

| Purpose | Entry points |
| --- | --- |
| Dataset preparation and validation | [Build manifest](build_manifest.py), [convert detection](convert_detection.py), [migrate dataset paths](migrate_dataset_paths.py), [validate dataset](validate_dataset.py), [validate detection](validate_detection.py), [visualize issues](visualize_issues.py) and [download helper](download_data.sh). See [data access](../docs/data-access.md) for scope and provenance. |
| Model research and evaluation | [Inspection policy diagnostics](inspection_policy_diagnostics.py), [Step 21 normal-policy replay](research_normal_diagnostics.py) and [historical results plot](plot_final_results.py). Use the [recorded research protocol](../docs/gpu-training-pilot.md) for reproduction. |
| Windows installation and packaging | [setup.bat](../setup.bat) and [start.bat](../start.bat) call the PowerShell launchers and [application preparation](prepare_application.py). [Application packaging](package_application.py) consumes the stamped frontend and the [Step 17 document layout](../docs/step17/). |
| Linux deployment | [Systemd and Caddy configuration](../deploy/linux/) and the [deployment guide](../docs/linux-mvp-deployment.md) use a pinned staged release. |
| Demo recording and editing | [Synthetic records](prepare_demo_records.py) and [Step 24 automation](demo_video/) for isolated launch, Playwright recording, chapter editing, narration and verification. See the [demo guide](../docs/demo-video-automation.md). |
| Verification | [Python tests](../tests/), [frontend checks](../docs/runtime.md#step-14-frontend-runtime) and [demo media verification](demo_video/verify.py) exercise the respective contracts. |
