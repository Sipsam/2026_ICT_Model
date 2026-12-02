# ICT Model V2

ICT supports PCB solder-joint inspection for the Task 2 electronic-component
inspection project. The v0.2.0 application combines a Windows CPU package
and a Linux HTTPS proof of concept with the same account, inspection and
review workflow. [Task 2 acceptance](docs/requirement-acceptance.md)

The image-only P0 engine uses RF-DETR Large 512 to locate regions, ConvNeXt
V2-Tiny to classify crops, and Sharded PatchCore to provide anomaly evidence.
A frozen policy combines their outputs. The five representative defect types
are cold solder, misalignment, short, missing component and tombstone.

Operators submit single or batch images and can also map and import CSV/XLSX
inspection records. Reviewers inspect the original image and region evidence
and record a final judgment separately from the original AI result. The app
offers inspection history, dashboard and analytics filters, and CSV/XLSX
exports. Accounts require administrator approval. Admin, reviewer, operator
and viewer roles govern inspection, import, review, export and administration.
[Application workflows](docs/inspection-dashboard.md#step-15-application-workflows) ·
[Account permissions](docs/authentication.md#permission-inventory)

## Windows CPU quick start

Install Python **3.11.9 x64** with the Windows Python Launcher. Source
installation also requires Node.js **24.22.1+ within 24.x** and npm
**11.19.1+ within 11.x**. A prepared application ZIP includes the frontend
and wheel. The v0.2.0 application release is a GitHub Draft. Its source is
pinned by the `v0.2.0` tag.

```powershell
git clone https://github.com/Sipsam/2026_ICT_Model.git
cd 2026_ICT_Model
.\setup.bat
.\.ict-venv\Scripts\ict.exe app auth bootstrap-admin --app-root "$env:LOCALAPPDATA\ICT\PoC\application" --username ict-admin --display-name "ICT Administrator"
.\start.bat
```

Setup installs pinned dependencies, verifies the model and migrates SQLite.
Use the same AppRoot for setup and bootstrap. Enter a new password at the
hidden prompt, then sign in at **http://127.0.0.1:8000/** after the CPU
model reaches readiness. Database and uploaded images live in the AppRoot,
alongside a separate model Workspace under `%LOCALAPPDATA%\ICT\PoC` by
default. The installation guide covers custom paths, the supplied ZIP,
alternate ports and troubleshooting. [Windows installation](docs/step17/installation.md)

## Model download and deployment

Setup reuses a verified Portable Bundle or checks a local ZIP. For remote
acquisition it uses the versioned GitHub asset with Google Drive fallback for
provider availability failures. Both providers carry the same pinned archive.
Setup verifies the archive size, SHA-256 and Portable Bundle ID. Allow about
4 GB for the archive and extraction, plus space for dependencies and data.
[GitHub model ZIP](https://github.com/Sipsam/2026_ICT_Model/releases/download/portable-model-bundle-v1.0.0/ict-model-p0-v1.0.0.zip) ·
[Google Drive model ZIP](https://drive.google.com/file/d/1z_Lz9q4qxJdMl5jOqSLtJPbffKMxSsQT/view?usp=sharing) ·
[Artifact verification](docs/artifact-management.md#install-and-run-offline)

The existing Linux proof of concept is served at **https://ict-bisang.kro.kr/**.
The deployment guide records the pinned application source and operating
procedure. [Linux HTTPS deployment](docs/linux-mvp-deployment.md)

## Development and research

Use `main` for development. The `ict` CLI covers data preparation, model
assets, training, evaluation, inference and serving. The model-only API
runs with `ict serve`. The integrated application uses an explicit AppRoot
and hosts the frontend and both API namespaces. [Runtime and frontend development](docs/runtime.md) ·
[REST API](docs/rest-api.md) · [Documentation index](docs/README.md)

P0 is a research bundle with `research_only=true`, `deployment_eligible=false`
and `redistribution_verified=false`. External diagnostics found weak
generalization. Verified Normal count is zero and independent Tier A Final
Test is outstanding. [Research results](docs/gpu-training-pilot.md#v2-step-10-research-delivery) ·
[Step 21 normal policy replay](docs/gpu-training-pilot.md#v2-step-21-research-normal-decision-replay)
