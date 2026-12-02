# ICT Model V2

ICT Model V2 inspects PCB solder joints from original RGB images. The visual engine detects inspection regions, classifies each crop, measures anomaly evidence, and applies a frozen decision policy. The `ict` CLI covers data preparation, model assets, training, evaluation, inspection and serving. The same FastAPI process also serves the optional local application for inspection history, review, spreadsheet import, reporting and export.

**Research status.** The frozen P0 bundle combines RF-DETR Large 512, ConvNeXt V2-Tiny and Sharded PatchCore. External diagnostics found weak generalization. Verified Normal count is zero and independent Tier A Final Test is outstanding. The bundle reports `research_only=true` and `deployment_eligible=false`.

## Quick start

Use Python 3.11 or newer for the CLI. The documented model environment uses Python 3.11 and platform-specific PyTorch wheels. Core installation provides diagnostics and command help.

```text
python -m pip install .
ict --help
ict doctor
```

For model execution, install a [validated model runtime](docs/runtime.md#step-12-portable-inference-runtime)
and obtain the pinned P0 ZIP through an approved channel. Put the installation
in a dedicated Workspace. It needs only the bundle and the images submitted
for inspection.

```powershell
$Workspace = 'D:/ICT_Inspection'
ict --workspace $Workspace bundle install dist/ict-model-p0-v1.0.0.zip
ict --workspace $Workspace bundle resolve-default
ict --workspace $Workspace inspect 'D:/inspection-inputs/pcb.jpg'
ict --workspace $Workspace serve
```

The wheel includes the P0 distribution pin. A clone and model runtime still
require separate access to the ZIP. GitHub Releases and Google Drive provider
links are currently unset. [Portable export and installation](docs/artifact-management.md#v2-portable-inference-bundle-design)

## Local inspection application

Install the application dependencies into the configured P0 environment and use
a separate data directory on the local disk.

```powershell
python -m pip install -e '.[app]'
python -m pip check
$AppRoot = 'D:/ICT_AppData'
ict app db upgrade --app-root $AppRoot
ict app db status --app-root $AppRoot
ict --workspace $Workspace serve --app-root $AppRoot
```

Open `http://127.0.0.1:8000/docs` to use the API. `/ready` reports model
readiness and `/api/v1/system` reports application and model status. The
database and managed images persist across restarts. [Application API](docs/rest-api.md#v2-application-api-design)

With the backend running, start the React inspection application in a second terminal
using Node.js 24.22.1 and npm 11.19.1.

```powershell
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open **http://127.0.0.1:5173**. Use Settings to register a product and process,
then submit images or map and import CSV/XLSX inspection records. Review stored
results, filter the dashboard and history, and download CSV/XLSX exports.
Step 16 integrates the static build with FastAPI. [Application workflows](docs/inspection-dashboard.md#step-15-application-workflows) · [Frontend runtime and checks](docs/runtime.md#step-15-browser-workflows)

- [Install and configure the runtime](docs/runtime.md)
- [Run individual workflow stages and reuse existing artifacts](docs/inspection-interface.md)
- [Integrate with the application backend](docs/rest-api.md)
- [Task 2 full-stack application design and roadmap](docs/application-design.md)
- [Read the research results and limitations](docs/gpu-training-pilot.md#v2-step-10-research-delivery)
- [Browse the documentation](docs/README.md)
