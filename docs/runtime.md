# Pipeline runtimes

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

Use `.[preprocess]` for lightweight data work, and add `test` for local fixture validation. Install `api` for optional serving and the required model extras for the served artifacts. Use a separate environment for legacy `train-yolo` and `train-rt-detr` because their Ultralytics and Transformers pins differ. The V2 model groups do not require the legacy pins.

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

Stage and verify the approved assets and run the model-specific [Pilot preflight](models.md#staging-and-preview). Confirm source images and RGB crops are visible, and make the separate output volume writable. During an authorized Pilot, retain the ICT contract, progress log and checkpoint records. Use `/usr/bin/time -v` for process RSS and wall time and sample the selected GPU with `nvidia-smi` for device name and memory. Record PyTorch peak allocated/reserved VRAM if available from the run, along with batch and resolution, effective precision, timed Train and Selection counts per epoch or fit, derived throughput and checkpoint bytes. Distinguish sampled GPU usage from allocator peaks. Use measured throughput to set the next horizon. Linux drivers, CUDA execution and actual PCB Pilot timing remain unverified for Step 7.0.

## Existing runtime executors

`ict runtime` runs the same preprocessing stages and model adapters on each target. It accepts existing inputs. It writes job state, structured progress, run metadata, and artifacts below the selected job workspace. Create the workspace first and keep the job directory separate from input data.

| Target | Executor | Scope |
| --- | --- | --- |
| Windows, Linux, macOS, WSL2 | `local` | Native Python environment. On WSL2, enter the distribution and use paths and dependencies visible there. |
| Local Docker Engine or Docker Desktop | `docker` | Linux containers with host bind mounts. The project image handles CPU preprocessing. A provisioned image can run supported model workflows on CPU or NVIDIA CUDA. |
| SSH-accessible Linux server | `ssh` | Detached jobs with server-side state and existing data. Supports CPU and explicit device checks for the installed backend. |
| Jupyter or Colab | Python notebook entry point | Foreground preprocessing in the current kernel with separately provisioned storage and dependencies. |

Each workflow has a different input contract.

- `preprocess` uses the extracted SMT data and runs `audit`, `manifest`, `convert`, and `validate_detection`. It uses CPU and retains the original Train and Validation assignments.
- `train` uses the generated detection directory and requires `--model` and `--approve-train`. Optionally provide a `--config-dir` containing the model YAML. `--device` explicitly overrides the device from that file. `--model-run` can continue a trusted compatible training attempt in a new job.
- `evaluate` uses the generated detection directory and a trusted completed `--model-run`. The runtime workflow evaluates the best checkpoint on Validation. Run the existing `ict evaluate` command on the target for independent Test, multiple model runs, custom protocols, or evaluation resumption.

`preflight` checks paths, required dependencies, storage availability, and the requested device before work starts. For model workflows it checks that PyTorch completes an operation on the requested device. Select `--device cpu` explicitly when CPU model execution is intended. Initial setup files may describe the preferred mode. Choose the executor explicitly via `ict runtime`; the ordinary `ict run` remains the native stage runner.

Training preflight reports available RAM, the requested PyTorch device's probe results and memory where available, model-specific precision and operator checks, and storage readiness. It validates the selected profile's image size, batch size, workers, and gradient accumulation. Run `ict recommend` and `ict pilot` in the target Python environment, such as an SSH session or a provisioned container with the split bundle and weight cache visible. These commands run in the foreground on that target. Continue to use the existing `ict runtime` executors for submitted jobs. A successful preflight verifies small probe operations. An approved pilot is needed to test actual model execution. [Hardware recommendations and pilot workflow](gpu-training-pilot.md)

For the complete detection DAG, use the [end-to-end commands](../README.md#run-end-to-end-detection) inside the target's installed environment. In a container, use a writable workspace for `runs/` and mount extracted inputs read-only. On a remote host, enter a provisioned session and use server-side dataset and YAML paths. The `ict runtime` Docker and SSH job interfaces support the individual workflows listed above.

## Local and WSL2

Use the same commands in PowerShell or a POSIX shell, adapting the paths to the current environment.

```text
mkdir runtime-jobs
ict runtime --workspace runtime-jobs preflight prep --dataset data/extracted
ict runtime --workspace runtime-jobs run prep --dataset data/extracted
ict runtime --workspace runtime-jobs status prep
ict runtime --workspace runtime-jobs logs prep
```

The final job status includes `results` as paths relative to the job directory. For preprocessing, use the `detection` directory listed there as the input for training and evaluation. When using a different executor for subsequent steps, pass the path visible to that executor. Use an installed WSL2 distribution and run the local workflow inside it. On Windows the runtime accepts native Windows paths and the Docker adapter converts them at the mount boundary.

## Docker

With Docker already provisioned and after approving the base image and package downloads, build the CPU image from the repository root.

```text
docker build --tag ict-pipeline:cpu .
ict runtime --executor docker --workspace runtime-jobs preflight prep-container --dataset data/extracted
ict runtime --executor docker --workspace runtime-jobs run prep-container --dataset data/extracted
```

The adapter runs with networking disabled, automatic proxy injection blocked, and implicit image pulls disabled. Inputs are read-only mounts. The current job directory is the writable mount. Bind-mount sources must be available to the local daemon and on a filesystem that supports the runner's file locks and atomic renames. Use a single input tree without nested mounts. While a container is running, use `status` or `logs --watch` from another terminal with the same executor, image, and workspace options. [Docker bind mounts](https://docs.docker.com/engine/storage/bind-mounts/) · [Docker run options](https://docs.docker.com/reference/cli/docker/container/run/) · [Docker client proxies](https://docs.docker.com/engine/cli/proxy/)

For an approved GPU image build, first provision a compatible base image with Python, PyTorch, TorchVision, and the selected model dependencies. Check the device, driver, supported PyTorch build, and GPU visibility on the host before installing torch or CUDA packages. The project's Dockerfile accepts that base via `--build-arg ICT_BASE=<provisioned-image>` and installs the ICT CLI and preprocessing dependencies. Tag that build separately and use `--image <gpu-image> --executor docker` with a training or evaluation workflow and `--device cuda`. Run `preflight` before an approved short training attempt. [Docker GPU access](https://docs.docker.com/engine/containers/gpu/) · [PyTorch installation selector](https://docs.pytorch.org/get-started/locally/) · [NVIDIA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)

## Linux over SSH

Provision the matching ICT package and dependencies on the target first. Create a writable jobs directory on the server and identify the existing dataset path. Use a trusted OpenSSH config alias with a verified host key in `known_hosts`, a login user, and an agent or configured `IdentityFile`. The CLI also accepts `REMOTE_HOST` and `REMOTE_USER` through the environment or local `.env`. Private keys stay with OpenSSH on the client. Use `--remote-python` to name the server-side virtual environment interpreter. The examples assume an alias called `ict-gpu` and an interpreter already on its default SSH PATH. [OpenSSH configuration](https://man.openbsd.org/ssh_config.5)

```text
ict runtime --executor ssh --ssh-host ict-gpu --workspace /srv/ict-jobs preflight prep --dataset /srv/smt-extracted
ict runtime --executor ssh --ssh-host ict-gpu --workspace /srv/ict-jobs run prep --dataset /srv/smt-extracted
ict runtime --executor ssh --ssh-host ict-gpu --workspace /srv/ict-jobs status prep
ict runtime --executor ssh --ssh-host ict-gpu --workspace /srv/ict-jobs logs prep --watch
ict runtime --executor ssh --ssh-host ict-gpu --workspace /srv/ict-jobs sync prep --output prep-results.json
```

Keep the workspace and job ID to reconnect after a client or network interruption. A repeated identical submission checks the existing job. `logs` returns a byte cursor in `next` that can be supplied to `--after`. A server reboot or worker exit before final publication is shown as `interrupted`. Use `resume prep` with the same executor and workspace to rerun preprocessing against the saved request and reuse verified stage artifacts. Continue training by submitting a new job with the previous trusted model directory and the original compatible settings. Server policy must allow background processes to survive a logout. Use the site's approved scheduler or session manager manually on hosts that require one.

`sync` exports a bounded JSON snapshot to a new local file. It includes job state and available stage summaries, training metrics and checkpoint metadata, or evaluation reports. Dataset files, weights, and complete run directories stay on the target. Transfer those separately using the site's approved storage or SSH tooling. Treat a snapshot as a report, since artifact path references still belong to the target's workspace.

### Manual SSH and GPU acceptance check

1. With an approved test account, configure the host alias and verify the host fingerprint out of band. On the server, use `ict doctor --json` and the GPU vendor's inventory tool to check the accelerator, architecture, and driver. Compare with the PyTorch build requirements before approving any runtime installation.
2. Run the SSH preprocessing example with a tiny extracted fixture. Interrupt the client after submission and reconnect with the same job ID. Confirm completion, the job's Validation artifact, and a synced snapshot. With a disposable worker interrupted on the server, verify that `resume` reuses completed stages.
3. Run `preflight` with `--workflow train --model yolo --device cuda` on the tiny generated dataset. Check that the driver, CUDA build, and requested device are reported and that `ready` is true. Use a one-epoch model YAML and a fresh job ID for a separately approved `run --approve-train`. Inspect job events and the completed checkpoint metadata. Repeat the relevant checks with `--executor docker --image <gpu-image>` if using Docker.
4. Request CUDA on a CPU environment and verify a failed preflight before any model work begins. Test with CPU by selecting `--device cpu` and its compatible dependencies.

Run the CPU fixture suite locally and record results with the [manual platform checklist](platforms.md). Docker and SSH command tests use mocks. A Linux-only test exercises the detached worker in a local process. Docker daemon behavior, SSH network and host policy, CUDA, ROCm, MPS, and hosted notebook behavior require checks on their target environments.

## Notebook or Colab

Provision the ICT package and set up the data and workspace in the notebook environment first. Choose persistent storage for outputs you need after kernel shutdown.

```python
from pathlib import Path

from ict_pipeline.runtime.notebook import preprocess

state = preprocess(Path("data/extracted"), Path("runtime-jobs"), "prep-notebook", on_event=print)
print(state["results"])
```

The notebook function uses the local stage runner. Hosted kernels have their own lifetime and storage rules. [Colab runtime FAQ](https://research.google.com/colaboratory/faq.html)

## Python interfaces and artifacts

Use `Executor.execute(WorkerRequest(...))` with `LocalExecutor`, `ContainerExecutor`, or `RemoteExecutor`. `JobRequest` describes the workflow and the inputs visible to the selected target. `run` executes in the foreground locally or in Docker and submits a detached job over SSH. The target keeps versioned `job.json` and append-only `job-events.jsonl`. The existing pipeline, training, and evaluation artifacts remain under the job directory in their usual `runs` and `outputs` layouts.
