# ICT Model V2

ICT Model V2 inspects PCB solder joints from original RGB images. The visual engine detects inspection regions, classifies each crop, measures anomaly evidence, and applies a frozen decision policy. The `ict` CLI covers data preparation, model assets, training, evaluation, inspection and serving. A separate application backend can submit images over HTTP.

**Research status.** The frozen P0 bundle combines RF-DETR Large 512, ConvNeXt V2-Tiny and Sharded PatchCore. External diagnostics found weak generalization. Verified Normal count is zero and independent Tier A Final Test is outstanding. The bundle reports `research_only=true` and `deployment_eligible=false`.

## Quick start

Use Python 3.11 or newer for the CLI. The documented model environment uses Python 3.11 and platform-specific PyTorch wheels. Core installation provides diagnostics and command help.

```text
python -m pip install .
ict --help
ict doctor
```

For model execution or serving, install the matching extras and point ICT at an existing Workspace. Use an independently supplied manifest ID to verify the referenced model and policy artifacts before inspection.

```powershell
$Workspace = 'path/to/ict-workspace'
$Id = 'bf5e7287fb40d9dde5bb9e79e632f84a1009be50ad09469af6bb0cf94b2d747d'
$Bundle = "outputs/bundles/$Id/bundle.json"
ict --workspace $Workspace bundle verify $Bundle --expected-bundle-id $Id
ict --workspace $Workspace inspect image.jpg --bundle $Bundle --expected-bundle-id $Id
```

The wheel contains code and the asset catalog. The reference Bundle requires the separately provisioned Workspace and compatible model backends.

- [Install and configure the runtime](docs/runtime.md)
- [Run individual workflow stages and reuse existing artifacts](docs/inspection-interface.md)
- [Integrate with the application backend](docs/rest-api.md)
- [Task 2 full-stack application design and roadmap](docs/application-design.md)
- [Read the research results and limitations](docs/gpu-training-pilot.md#v2-step-10-research-delivery)
- [Browse the documentation](docs/README.md)
