# Installation and runtime

For the Linux HTTPS deployment, see [Linux MVP deployment](linux-mvp-deployment.md).

For the current Windows CPU application, start with the [v0.2.0 setup and launcher](step17/installation.md).
The development commands below use the source checkout. Step-numbered acceptance
measurements and browser fixtures record the environment used at each milestone.

## Step 12 Portable Inference Runtime

Install the release's exact portable profile from the distribution manifest.
The reference Windows CPU environment uses Python 3.11.9 x64, FP32, PyTorch
`2.9.1+cpu` and TorchVision `0.24.1+cpu`. In a fresh Windows environment,
install the CPU wheels first and then the model and API dependencies.

```powershell
py -3.11 -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
$Release = Get-Content -Raw src/ict_pipeline/inspection/default-bundle.json | ConvertFrom-Json
$Profile = $Release.runtime_profiles | Where-Object { $_.system -eq 'Windows' -and $_.device -eq 'cpu' }
$Pins = $Profile.libraries.PSObject.Properties | ForEach-Object { "$($_.Name)==$($_.Value)" }
python -m pip install -c configs/training/v2-constraints.txt -e '.[api,train-rf-detr,train-classification,train-anomaly]' @Pins
python -m pip check
ict bundle runtime-profile --device cpu
```

Use the exact Python patch and versions listed in the manifest. The probe
checks PyTorch and TorchVision build identities and executes NMS and ROI Align
on the selected device. A probe passing establishes operator availability.
The corresponding profile must also appear in the pinned bundle for portable
predictor startup. Start with one image at a time, FP32, no workers and gradient
accumulation 1. An archive and extraction each need about 1.89 GB before
filesystem overhead. Keep enough memory for the three predictors, including the
PatchCore bank and its nearest-neighbor working tensors.

The Linux CPU profile uses Python 3.11.18 x86_64 and the `2.9.1+cu126` /
`0.24.1+cu126` wheel pair, with execution explicitly on CPU. Set
`ICT_DEVICE=cpu` on a host where automatic device selection would choose an
unlisted GPU. The CUDA profile is pending verification because the reference
server reported an NVML initialization failure and zero visible CUDA devices.
Install the cu126 wheel pair for the Linux CPU profile using the corresponding
PyTorch index, then use the Linux entry's exact libraries from the release pin.

The Linux CPU release check measured 9.0 s to verify and initialize the
bundle, 2.44 s and 1.16 s for the two development images, and 3.40 GB peak
RSS with four threads. Runtime costs vary with host, image and ROI count.

The Windows CPU check installed the ZIP in a separate Workspace, reached
HTTP readiness in 36.7 s, and completed both development images through
CLI and loopback API with identical inspection evidence. Linux CPU also
produced exact Research/Portable semantic agreement on those images.
The portable processes used isolated weight-cache paths and a Python audit
guard for network and Research Workspace access.

`unsupported_portable_runtime` means the device or package profile differs,
or native operators failed. Check the selected Python, exact wheel pair,
package versions and CUDA visibility with the probe and `ict doctor`. Research
Bundle loaders continue to require the source run's exact backend versions.
[Portable install and verification](artifact-management.md#install-and-run-offline)

## Step 13 local application runtime

Start from the verified Windows CPU runtime above and add the database and
spreadsheet dependencies in the same project virtual environment. The
reference run used SQLAlchemy 2.0.58, Alembic 1.20.1, openpyxl 3.1.5,
defusedxml 0.7.1 and tzdata 2026.6. The `app` extra includes the `api` extra.

```powershell
python -m pip install -e '.[app]'
python -m pip check
$env:ICT_DEVICE = 'cpu'
$ModelWorkspace = 'D:/ICT_Inspection'
$AppRoot = 'D:/ICT_AppData'
ict app config --app-root $AppRoot
ict app db upgrade --app-root $AppRoot
ict app db status --app-root $AppRoot
ict app auth bootstrap-admin --app-root $AppRoot --username ict-admin --display-name 'ICT Administrator'
ict --workspace $ModelWorkspace serve --app-root $AppRoot
```

Use the existing verified Portable installation as the model Workspace. The
application data root must be an absolute path on a separate directory outside
the source checkout and model Workspace. The SQLite database lives in
`db/inspection.sqlite3`, originals in `images/` and staged uploads in
`staging/`, relative to the application root. One process owns the application
root. The integrated server binds to loopback and applies the shared
peer, Host and Origin checks. With a current DB revision, existing history,
reviews, imports and exports remain available if model initialization fails.

The integrated API uses the signed-in account for actor attribution. Set
`ICT_APP_TIMEZONE` to change the default `Asia/Seoul` date filters and reporting. Set `ICT_APP_PAGE_SIZE` (1?100),
`ICT_APP_IMPORT_BYTES` (1 KiB?10 MiB), `ICT_APP_IMPORT_ROWS` (1?10,000),
`ICT_APP_IMPORT_TIMEOUT_SECONDS` or `ICT_APP_EXPORT_ROWS` (1?50,000) in the
server process environment to adjust defaults within those limits. Existing
`serve` request size, dimension and batch options govern both image endpoints.
[Application API](rest-api.md#v2-application-api-design) ? [Database](inspection-database.md#step-13-migration-and-storage-checks)

### Windows CPU acceptance

The Step 13 loopback check used one development PCB image and the existing
Windows CPU P0 installation. The machine result was `defective` with
`complete` execution and two ROIs. Both HTTP routes returned equal evidence
after excluding elapsed time. An operator review kept the original AI
evidence intact. The filtered history and both exports yielded one row.
On restart, the submission, review and image were still available. The test
observed one predictor initialization per process. The first run selected
installed P0 by default and the restart used its explicit manifest and pin.
This is a workflow check on development data. GPU execution remains pending.

## Step 14 frontend runtime

Node.js **24.22.1** and npm **11.19.1** are the verified Windows versions.
`package.json` requires Node 24.22.1 through the 24.x line and npm 11.19.1
through the 11.x line. `frontend/.npmrc` enforces these ranges. Direct versions
are pinned in `frontend/package.json` and the complete npm tree in
`frontend/package-lock.json`. The stack uses React 19, TypeScript 5.9, Vite 8
with React plugin 6, Tailwind 4 with its Vite plugin, local shadcn-style Radix
primitives and Lucide. React Router 7, TanStack Query 5 and Table 8, React Hook
Form 7 with resolvers 5, Zod 4, and Recharts 3 with matching React Is supply the
application layer.

Start the Step 13 FastAPI application with an upgraded application DB in a
separate terminal. Then run these commands from the repository root.

```powershell
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open `http://127.0.0.1:5173`. The dev server proxies `/api`, `/v1`,
`/health`, `/ready`, and `/openapi.json` to `127.0.0.1:8000` by default.
Set `ICT_FRONTEND_BACKEND_PORT` before starting Vite for a different loopback
port. Vite accepts its exact loopback Origin and translates it to the upstream
origin after checking it. Requests that change state require the Vite Origin.
Backend peer, Host and Origin checks remain enabled.

```powershell
npm --prefix frontend ls --all
npm --prefix frontend run typecheck
npm --prefix frontend run lint
npm --prefix frontend test
$env:ICT_FRONTEND_PYTHON = (Resolve-Path .venv/Scripts/python.exe).Path
npm --prefix frontend run api:check
$env:ICT_BROWSER_CHANNEL = 'msedge'
npm --prefix frontend run test:browser
npm --prefix frontend run build
```

For the browser suite, use installed Edge as shown or install Chromium with
`npm --prefix frontend exec -- playwright install chromium` and leave
`ICT_BROWSER_CHANNEL` unset. Playwright starts Vite and writes ignored output
to `frontend/test-results`. For the live case, use a dedicated upgraded DB
and verified bundle, set `ICT_FRONTEND_LIVE=1` and match the backend port.
The live test expects empty inspection history and makes no inference request.
The default browser suite uses explicitly synthetic fixtures, including the
EXIF orientation 6 JPEG, a 120 × 60 RGB image with red and blue halves.

The OpenAPI generator instantiates the integrated app without starting it.
Use `api:generate` when the Python contract changes and review both generated
files. The typed client uses the checked OpenAPI paths, validates successful
JSON bodies and media types, and uses a pinned catalog of public error text.
Submission status is restorable from the route or session ID. See the
[inspection dashboard](inspection-dashboard.md#step-14-frontend-foundation).

The build emits `frontend/dist/index.html`, hashed assets and a Vite manifest.
It uses base `/`, same-origin API paths and system fonts. [Serve the build from FastAPI](#step-16-integrated-web-runtime).

## Step 15 browser workflows

Run the normal frontend checks above. For live browser tests with a temporary
SQLite database and deterministic synthetic predictors, start the fixture in
a separate terminal from the repository root.

```powershell
.venv/Scripts/python.exe frontend/tests/live-fixture.py serve 8016
```

```powershell
$env:ICT_FRONTEND_BACKEND_PORT = '8016'
$env:ICT_FRONTEND_PYTHON = (Resolve-Path .venv/Scripts/python.exe).Path
$env:ICT_BROWSER_CHANNEL = 'msedge'
$env:ICT_FRONTEND_WORKFLOW = 'synthetic'
npm --prefix frontend run test:browser -- --output test-results/step15-synthetic
```

Restart the synthetic fixture for a clean database. The workflow opens the
actual API through Vite and parses downloaded CSV and XLSX files with Python
and openpyxl. The default browser smoke suite uses routed fixtures.

For the Windows CPU workflow, start the installed Portable Bundle against
a fresh application root outside the repository. Supply both the explicit
Workspace-relative Portable manifest and the expected bundle ID to `ict serve`.
Use the actual loopback port as `ICT_FRONTEND_BACKEND_PORT`. Set
`ICT_FRONTEND_WORKFLOW=cpu`, `ICT_FRONTEND_LIVE=1` and
`ICT_CPU_IMAGE` to the path of an approved development PCB image. Run
`npm --prefix frontend run test:browser -- --grep 'live FastAPI with|browser image inspection' --output test-results/step15-cpu`.
The image workflow creates one stored inspection and a marked workflow-test
review in the isolated root. Keep local test screenshots and exports under
the ignored `frontend/test-results` directory.

The Step 15 Windows CPU run used the existing pinned P0 Portable Bundle and
one development PCB image. Bundle startup took 72.57 seconds. The saved
result was `defective` with `complete` execution and two original-image
regions. The API recorded 27.495 seconds of inference. A marked human review
created revision 1, and the before/after AI evidence matched. Filtered CSV
and XLSX each contained the same image inspection and the updated human
judgment. The initial test timed out on the later dashboard read. A read-only
browser recheck against the same isolated database passed, including the
dashboard, agreement, ROI thumbnail, analytics and model metadata. To repeat
only the read checks against that workflow database, set `ICT_CPU_READS=1`
and select the test named `Windows CPU stored inspection`.

## Step 16 integrated web runtime

Use the [pinned Windows CPU runtime](#step-12-portable-inference-runtime)
and an existing verified Portable installation. The application extra supplies
the database and spreadsheet runtime. Run from the checkout to build React
and resolve the absolute build directory.

```powershell
.venv/Scripts/Activate.ps1
python -m pip install -e '.[app]'
$env:ICT_DEVICE = 'cpu'
$ModelWorkspace = 'D:/ICT_Inspection'
$AppRoot = 'D:/ICT_AppData'
npm --prefix frontend ci
npm --prefix frontend run build
$FrontendDist = (Resolve-Path frontend/dist).Path
ict app db upgrade --app-root $AppRoot
ict --workspace $ModelWorkspace serve --app-root $AppRoot --frontend-dist $FrontendDist
```

Open `http://127.0.0.1:8000/`. Use `/ready` for the model and the system
panel for application status. The three launch modes share the same runtime.

| Mode | Command after setting the paths above |
| --- | --- |
| Model API | `ict --workspace $ModelWorkspace serve` |
| Application API | `ict --workspace $ModelWorkspace serve --app-root $AppRoot` |
| Integrated web | `ict --workspace $ModelWorkspace serve --app-root $AppRoot --frontend-dist $FrontendDist` |

The default resolves the installed P0 Portable Bundle. For an explicit
verified Portable or Research Bundle, append `--bundle` with its
Workspace-relative manifest and `--expected-bundle-id` with its pinned ID.
Absolute Workspace, application and build roots work from a different
working directory. Keep those roots separate and keep the build fixed for
the lifetime of the process. A requested build that fails validation stops
startup before predictor initialization.

The checked build was 1,339,932 bytes across 17 files, including 14 hashed
JavaScript files, one hashed CSS file, `index.html`, and
`.vite/manifest.json`. Retain the whole build tree. Node and npm are build-time
tools. FastAPI serves the generated files directly at runtime. Python 3.11,
the pinned backend/model runtime, the verified
model Workspace, and the upgraded application root are required to serve it.
A single Uvicorn process uses one loopback port and one predictor set.
Inference occupies one shared worker slot while API reads and polling use
the existing FastAPI/SQLite paths. See [path and cache policy](rest-api.md#integrated-static-serving).

The Step 16 Windows CPU browser run used the installed pinned P0 bundle
and one existing development PCB image. Model startup took 101.11 seconds
on the run with an inspection. The API recorded 22.882 seconds of inference,
`defective` with `complete` execution, and two original-image ROIs. The
workstation returned HTTP 200 for the five probes below during and just
after inference. Timings are local client wall-clock measurements in milliseconds.

| Endpoint | During inference | Immediately after |
| --- | ---: | ---: |
| `/health` | 43 | 87 |
| `/ready` | 48 | 87 |
| `/api/v1/system` | 50 | 372 |
| `/api/v1/inspection-submissions/{id}` | 127 | 379 |
| `/api/v1/dashboard` | 112 | 376 |

The browser recovered the submission after refresh, displayed the original
image with both ROIs, and saved a workflow-test human review at revision 1.
The AI evidence was identical before and after review and both filtered export
formats contained the reviewed inspection. Restarting with an explicit
Portable manifest and ID took 82.46 seconds and preserved the inspection
details, evidence and review history. This run used development data for
local workflow verification. The P0 bundle remains research-only with
deployment eligibility and redistribution verification both false.

To run the production-build browser suite with a temporary SQLite database
and deterministic predictors, launch the fixture in one terminal and run
the browser suite in another. Playwright uses the existing FastAPI listener.

```powershell
.venv/Scripts/python.exe frontend/tests/live-fixture.py serve 8016 --frontend-dist (Resolve-Path frontend/dist).Path
```

```powershell
$env:ICT_FRONTEND_INTEGRATED_PORT = '8016'
$env:ICT_FRONTEND_PYTHON = (Resolve-Path .venv/Scripts/python.exe).Path
$env:ICT_BROWSER_CHANNEL = 'msedge'
$env:ICT_FRONTEND_WORKFLOW = 'synthetic'
$env:ICT_FRONTEND_LIVE = '1'
npm --prefix frontend run test:browser -- --output test-results/step16-synthetic
```

For development, remove `ICT_FRONTEND_INTEGRATED_PORT` from the browser
test environment and run Vite with `npm --prefix frontend run dev`.
`ICT_FRONTEND_BACKEND_PORT` selects its loopback API target, default 8000.
The proxy validates the development Host and Origin and rewrites trusted
origins for the backend. The built UI uses relative API paths.

This server is scoped to a single user on loopback. Remote deployment
requires a separate authentication and TLS design and validation.
Setup automation, standalone packaging and launch, model
download verification, the final benchmark report, and the PoC operations
manual remain Step 17 work.

## V2 Step 7.0 CPU and Linux CUDA setup

Use Python 3.11 in a fresh environment on a provisioned Linux host. Select the wheel index after checking the actual architecture, distribution, NVIDIA driver and wheel support. PyTorch 2.9.1 publishes `cpu`, `cu126`, `cu128` and `cu130` with TorchVision 0.24.1. NVIDIA lists minor-version compatibility floors for CUDA 12.x and 13.x. Check the exact toolkit release and device requirements with the administrator. A driver family or the maximum CUDA version displayed by `nvidia-smi` alone cannot establish wheel and operator compatibility. [PyTorch wheels](https://pytorch.org/get-started/previous-versions/#v291) · [NVIDIA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)

```bash
cat /etc/os-release
uname -m
python3.11 --version
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv
df -h "$WORKSPACE"
python3.11 -m venv .venv
source .venv/bin/activate
read -r -p 'Confirmed PyTorch wheel tag (cu126, cu128, cu130 or cpu): ' ICT_WHEEL_TAG
case "$ICT_WHEEL_TAG" in cu126|cu128|cu130|cpu) ;; *) exit 2 ;; esac
python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url "https://download.pytorch.org/whl/$ICT_WHEEL_TAG"
python -m pip install -c configs/training/v2-constraints.txt \
  -e '.[preprocess,train-classification,train-yolo26,train-rf-detr,train-anomaly,evaluation,pretrained-safetensors]'
python -m pip check
ict --workspace "$WORKSPACE" doctor --device cuda:0 --json
ict --workspace "$WORKSPACE" doctor --device cuda:1 --json
ict --workspace "$WORKSPACE" weights list
ict --workspace "$WORKSPACE" evaluation population --dataset "$DRAFT" --expected-id "$DATASET_ID" --min-support 1
```

For CPU validation select `cpu` in the wheel step and use `doctor --device cpu`. Windows uses `.venv\Scripts\Activate.ps1`. The validated existing environment uses Python 3.11.9, Torch 2.9.1+cpu and TorchVision 0.24.1+cpu, timm 1.0.26, Ultralytics 8.4.218, RF-DETR 1.12.1, Transformers 5.24.1, Lightning and PyTorch Lightning 2.6.6, Anomalib 2.6.2 and safetensors 0.8.0. The V2 constraints record selected transitive versions and leave platform-specific wheel selection to the PyTorch install step. Review RF-DETR's `train` extra, including native wheel availability for `torch-hungarian`, on the actual target. [RF-DETR package metadata](https://pypi.org/project/rfdetr/1.12.1/) · [Anomalib package metadata](https://pypi.org/project/anomalib/2.6.2/)

The `ict-pipeline` package registers the `ict` console script. Core installs support help and diagnostics. Use `.[preprocess]` for image preparation, `test,test-api` for synthetic regression, `evaluation` for standalone numerical metrics and calibration, and `api` with the required model extras for serving. The API extra includes the numerical dependencies used when loading and applying calibration. For P0 use `.[api,train-rf-detr,train-classification,train-anomaly,pretrained-safetensors]` with the V2 constraints and the target's compatible PyTorch build. The Faster R-CNN V2 profile uses `train-faster-rcnn`; YOLO26 uses `train-yolo26`. Historical model readers use the legacy `train-yolo` or `train-rt-detr` environments because their dependency pins differ.

Use a local core YAML with one visible GPU per run, or pass an explicit local index in each process. This example starts conservatively.

```yaml
resources:
  device: cuda:0
  precision: fp32
  batch_size: 1
  gradient_accumulation: 1
  workers: 0
```

For an independently isolated job, set `CUDA_VISIBLE_DEVICES=1` before launching ICT and keep `device: cuda:0` because the visible index is remapped. With both devices visible, use separate core files with `cuda:0` and `cuda:1` and separate run roots. `auto` selects device 0 when supported and falls back to CPU. It does not select a GPU based on free memory. `precision: auto` resolves to FP32 for PreparedDataset training. Check FP16 or native BF16 on the selected device before enabling it. YOLO26 uses FP32 or native BF16 to avoid the upstream FP16 download probe, and PatchCore uses FP32. Existing memory budgets bound execution where supported. The reference dual RTX A5000 server is one execution target.

Stage and verify the approved assets and run the model-specific [Pilot preflight](models.md#staging-and-preview). Confirm source images and RGB crops are visible, and make the separate output volume writable. During an authorized Pilot, retain the ICT contract, progress log and checkpoint records. Use `/usr/bin/time -v` for process RSS and wall time and sample the selected GPU with `nvidia-smi` for device name and memory. Record PyTorch peak allocated/reserved VRAM if available from the run, along with batch and resolution, effective precision, timed Train and Selection counts per epoch or fit, derived throughput and checkpoint bytes. Distinguish sampled GPU usage from allocator peaks. Use measured throughput to set the next horizon. The research log records subsequent Linux CUDA pilot and inspection measurements. [CUDA measurements](gpu-training-pilot.md)

## Build or install a wheel

From a source checkout, run `python -m pip wheel --no-deps --wheel-dir dist .` to build the code-only wheel. Install v0.2.0 with `python -m pip install dist/ict_pipeline-0.2.0-py3-none-any.whl`. The wheel contains the console script, package defaults and official asset catalog. Provision models and the Workspace separately. Use the release's V2 constraints when setting up a model environment from source.

## Core settings and execution

Keep the Core YAML outside Git when it contains a machine-specific workspace or resource setting. Pass `--workspace PATH --config FILE` before the V2 command, or set `ICT_WORKSPACE`, `ICT_DEVICE` and `ICT_PRECISION` in the process environment. Explicit CLI workspace overrides the environment and Core YAML. Paths in the Core file are resolved from the command's working directory. ICT creates writable stage destinations on demand. Data source paths, training and evaluation profiles, and Bundle references are separate inputs.

Run the same CLI inside the provisioned environment on each host. Start with `ict doctor`, `python -m pip check` and a prepared-data or Bundle verification. The historical Docker and SSH job wrapper and setup wizard are available in the pinned historical checkout. [Historical runtime manual](https://github.com/Sipsam/2026_ICT_Model/tree/1da6bf6e9674e2185f6f9166a2db72175a86caa4/docs/runtime.md)
