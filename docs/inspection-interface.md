# ICT user guide

## Browser workflow

1. Open the [local application](step17/installation.md) or [public service](https://ict-bisang.kro.kr/). Sign in or register and wait for administrator approval. The [role matrix](application-design.md#permission-inventory) lists permissions.
2. An administrator registers the product and process. Open inspection management, select both, choose the images and submit. The submission view tracks completion and links to each result.
3. Open a result to inspect the original image, region outlines, crop and scores. For uncertain images, review the reasons and model limitations. A reviewer can record a final judgment and revise it later. The result keeps prior reviews and original AI evidence.
4. Open data import to select a CSV or XLSX, choose the sheet and timezone, map product, timestamp, process, judgment and defect fields, then preview row errors and duplicates. Commit an eligible preview to add records with external provenance.
5. Filter the dashboard, analytics and inspection history by product, process, date or judgment. Reviewers and administrators can download the filtered data in CSV or XLSX.

[Printable manual](step17/manual.html) · [P0 evidence and decision rules](models.md#inspection-policy)

## CLI

Set the Workspace with `ict --workspace <absolute-path>` before the command. Run `ict --help` or any subcommand's help for its current options.

For an installed P0 bundle, run `ict --workspace <path> bundle resolve-default` to verify it and `ict --workspace <path> inspect image.jpg` for a JSON inspection result. Add `--visual-output outputs/visual --visualize` to write the result and available overlays. Use `ict --workspace <path> serve` for the loopback model API, or supply the absolute `--app-root` and `--frontend-dist` for the full app. See the [REST API](rest-api.md).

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

## Troubleshooting

Use `ict doctor --device cpu` for runtime checks. Check `/ready` for startup and the signed-in system view for model and DB status. If the server cannot bind, choose another port. For local install and migration errors see the [Windows setup guide](step17/installation.md#오류-확인).
