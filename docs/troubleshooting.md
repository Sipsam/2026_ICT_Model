# Troubleshoot ICT Model V2

| Symptom | Check |
| --- | --- |
| CLI missing | Activate the intended Python environment, reinstall the package locally and confirm `ict --version`. |
| Optional backend unavailable | Run `python -m pip check` and `ict doctor --device cpu` or the intended CUDA device. Confirm the matching model extras and platform-specific PyTorch wheel. [Runtime setup](runtime.md) |
| Dataset or asset pin mismatch | Check the Workspace and exact supplier release, profile, receipt and expected ID. Verify the PreparedDataset with `data inspect-views` and each staged asset with `weights verify`. |
| `bundle_engine_incompatible` or artifact verification failure | Confirm source revision and the manifest ID, then verify all Workspace references and selected checkpoints. Keep the original manifest and use its compatible engine. |
| Service is healthy but unready | Read `/ready` and local server diagnostics. Check Bundle verification, dependencies, available memory and device selection. |
| Upload rejected | Check multipart field names, headers, file formats, image dimensions, batch count and body length. For HTTP 429, respect `Retry-After`. [HTTP errors and limits](rest-api.md#errors-and-operating-limits) |
| `review_required` or `inference_failed` | Retain the response ID, bundle ID, reasons, failures and per-object evidence for review. Check input quality and supported imaging conditions. |
