# ICT Model V2

ICT is a PCB SMT solder-joint inspection MVP for Task 2. The v0.2.0 application supports single and batch image inspection, CSV/XLSX import, human review, searchable history, analytics and filtered exports. The [public HTTPS application](https://ict-bisang.kro.kr/) requires an approved account for inspection data.

The React frontend and FastAPI run together with SQLite and an image store. P0 uses RF-DETR Large 512 to locate regions, ConvNeXt V2-Tiny to classify crops, and Sharded PatchCore to score anomalies. It recognizes cold solder, misalignment, short, missing component and tombstone. Reviewers can use the original image and ROI evidence to record a final judgment separately from the AI result. [Architecture and roles](docs/application-design.md)

## Run on Windows

Install Python 3.11.9 x64 with the Windows Python Launcher. For a source build, also install Node.js 24.22.1+ within 24.x and npm 11.19.1+ within 11.x. The supplied v0.2.0 Windows ZIP already includes the frontend and wheel. Its source is pinned by the `v0.2.0` tag.

Run these commands from the extracted ZIP or repository root. Bootstrap prompts for a password of at least 15 characters. Use the same AppRoot for setup and bootstrap if you choose a custom path.

```powershell
.\setup.bat
.\.ict-venv\Scripts\ict.exe app auth bootstrap-admin --app-root "$env:LOCALAPPDATA\ICT\PoC\application" --username ict-admin --display-name "ICT Administrator"
.\start.bat
```

Open **http://127.0.0.1:8000/** after the model is ready. Administrators approve registrations and assign roles. Operators submit inspections and import records, reviewers record judgments and export results, and viewers have read access.

Setup reuses a verified P0 installation or verifies the ZIP from the pinned GitHub release, with a Google Drive fallback for provider availability failures. [Windows installation and model delivery](docs/step17/installation.md) · [Linux HTTPS deployment](docs/linux-mvp-deployment.md)

## Evaluation

On the internal development Selection cohort, RF-DETR Large 512 located 3,845/3,928 regions, including 1,088/1,139 small regions. On the separate Policy cohort, P0 automatically flagged 1,477/2,182 labeled defects and captured evidence for 1,942/2,182, including review cases. On external SolDef_AI images, automatic capture fell to 10/355 defects.

P0 requires review for ordinary images with normal-looking evidence when coverage, quality or domain is unknown. Verified Normal count is zero and independent Tier A Final Test is outstanding. The bundle is research-only and production eligibility and redistribution verification remain false. [Model policy and comparison results](docs/models.md) · [Task 2 acceptance](docs/requirement-acceptance.md)

[User guide](docs/inspection-interface.md) · [REST API](docs/rest-api.md) · [Documentation index](docs/README.md)
