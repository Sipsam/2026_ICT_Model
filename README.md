# ICT Model V2

Application v0.2.0 brings the Windows CPU package and Linux HTTPS deployment
onto the same approval-based account and inspection workflow. The P0 model
remains on Portable Bundle v1.0.0. [Task 2 acceptance](docs/requirement-acceptance.md)

ICT Model V2 inspects PCB solder joints from original RGB images. The visual engine detects inspection regions, classifies each crop, measures anomaly evidence, and applies a frozen decision policy. The `ict` CLI covers data preparation, model assets, training, evaluation, inspection and serving. The same FastAPI process also serves the optional local application for inspection history, review, spreadsheet import, reporting and export.

**Research status.** The frozen P0 bundle combines RF-DETR Large 512, ConvNeXt V2-Tiny and Sharded PatchCore. External diagnostics found weak generalization. Verified Normal count is zero and independent Tier A Final Test is outstanding. The bundle reports `research_only=true`, `deployment_eligible=false`, and `redistribution_verified=false`.

## Windows CPU quick start

Install Python **3.11.9 x64** with the Windows Python Launcher. For a source
checkout, install **Node.js 24.22.1+ within 24.x** and **npm 11.19.1+ within
11.x**. Allow at least 4 GB for the model archive and its extraction, plus space
for the Python and npm dependencies, SQLite and uploads. Setup installs pinned
packages into `.ict-venv` in the checkout.

```powershell
git clone https://github.com/Sipsam/2026_ICT_Model.git
cd 2026_ICT_Model
.\setup.bat
.\.ict-venv\Scripts\ict.exe app auth bootstrap-admin --app-root "$env:LOCALAPPDATA\ICT\PoC\application" --username ict-admin --display-name "ICT Administrator"
.\start.bat
```

Setup verifies and reuses an installed bundle, or checks the pinned ZIP in
`dist/`, then tries the versioned GitHub asset with Google Drive fallback
for provider availability failures. Setup also builds the frontend and runs
the SQLite migration. Bootstrap the first administrator with a hidden password, then sign in at the browser login screen. Use the same AppRoot in setup and bootstrap. [Account guide](docs/authentication.md)

Prebuilt delivery ZIPs include the frontend and application
wheel. Use the same scripts from the extracted directory. The ZIP requires
Python and setup still needs to obtain external dependencies. An existing
verified model or a local model ZIP can be used instead of downloading the model.
[GitHub Releases model asset](https://github.com/Sipsam/2026_ICT_Model/releases/tag/portable-model-bundle-v1.0.0)
· [Google Drive model copy](https://drive.google.com/file/d/1z_Lz9q4qxJdMl5jOqSLtJPbffKMxSsQT/view?usp=sharing)

```powershell
.\setup.bat -LocalArchive 'D:/Downloads/ict-model-p0-v1.0.0.zip'
.\setup.bat -Provider drive
.\start.bat -Port 8010 -NoBrowser
```

The first command is the local ZIP alternative. The second selects Drive
when acquisition is needed. The launcher starts one FastAPI server and opens
**http://127.0.0.1:8000/** after model readiness by default. Model initialization
can take several minutes on CPU. Use Ctrl+C in the launcher window to stop
the server. If the port is occupied, close your running instance or pass an
unused port. `/health` and `/ready` expose basic readiness. Sign in to view model and application details. Database and images are stored under
`%LOCALAPPDATA%\ICT\PoC\application` by default, alongside the separate
`models` workspace under `PoC`. Use `-AppRoot` and `-ModelWorkspace` at setup
to choose other locations. [Installation and troubleshooting](docs/step17/installation.md)

Use **설정** to register a product and a process. Submit single or batch
inspection images, or map and import CSV/XLSX inspection records. Review
the original image and detected regions, save final judgments, filter the
dashboard and history, and download CSV/XLSX results. [Application workflows](docs/inspection-dashboard.md#step-15-application-workflows)

## Development

For CLI and API development use a separate virtual environment. Start the
local API with an explicit external database root and use Vite's proxy during
frontend development. An unadorned `ict serve` still starts the model API.

```powershell
python -m pip install -e '.[app,test,test-api]'
ict --help
ict doctor
```

- [Install and configure the runtime](docs/runtime.md)
- [Run individual workflow stages and reuse existing artifacts](docs/inspection-interface.md)
- [Integrate with the application backend](docs/rest-api.md)
- [Task 2 full-stack application design and roadmap](docs/application-design.md)
- [Read the research results and limitations](docs/gpu-training-pilot.md#v2-step-10-research-delivery)
- [Review the Task 2 acceptance evidence](docs/step17/requirement-acceptance.md)
- [Browse the documentation](docs/README.md)
