"""Run the existing fit setup in disposable storage and stop before training."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from ..data.model import DataError
from ..disk import volume_at
from ..pipeline.store import RunStore
from ..training_storage import guard_training_write
from .contracts import TrainingError
from .registry import failure_message


# Step 6 model files changed by the initialization and preflight work. Accept
# both Git LF and Windows CRLF paths while keeping every other field pinned.
STEP6_CODE = {
    "models/anomaly/training.py": ("e0799ae6c99f9964dc0f37c3d13ff6293d712a1b19a5a10c691140da157b196b",
                                   "9c397c76da03bff10ad41d8313c1b4351d9dd2dbff05b7a00a0fc4b29e084496"),
    "models/detection/config.py": ("7c53833655329ee7d104745bd683fe382f71ef9aa6d67ded26f89d31111c8be8",
                                    "47f165a075577c4502399642f6f4037896089dc6bed774f486441872886b84d3"),
    "models/detection/faster_rcnn.py": ("1f4bbc2f5ed3ea1125a56772ab8c67486a50bbfacda757799f6884f60e06deb2",
                                         "be0a6859a5056f9783c4a8fd7bb154beb1d2d45a92f4f51c605faac84a01507f"),
    "models/detection/rf_detr.py": ("5d593c6ccb51246bf19a6d6d7aae3ef18b063cb3a9aafa49818ebdba4b59e8e5",
                                     "d7f2d4fe2d7841d3390490640b742bddde6d46642075f261a22a201adaa442df"),
    "models/detection/training.py": ("8496a30183b17b7811b2f50eeca2691f6d44835a5fa44cef3a526426dd18a4b5",
                                      "6ad9ee7d7da4b21e49d549073340de9e2b56f6beba8babcc863264e9954da554"),
    "models/detection/yolo26.py": ("91484c3522367bedfab0cd63514d840b60d6e0f0881bcd17221eab96f49b4a61",
                                    "535fc77923e2ae51ea80e8a7f09e50cafa6c6eb46abf94eab86b04d2ccfa4e28"),
    "models/roi/adapter.py": ("ece5b39688bdde3a9ecdb1dd7c21e0cbf7bf43c96da5c0bcbb714106787db2bc",
                              "0f407a1a1aa73f658b5954a0055c1ca15281630d2713c41e561be19ebb2f7c04"),
    "models/roi/training.py": ("8de2b3409665791bd17b42a31ba11a3d31f3b85e5ae05bc347e694fdad578b5c",
                                "3197187f80905c05241e01c19454c2e624b9e97b7089b926abf645d5d27dcd11"),
}


def step6_resume_candidate(current: dict, saved: dict) -> dict:
    code = current["code"].copy()
    pinned = saved["code"]
    for path, fingerprints in STEP6_CODE.items():
        if path in code and pinned.get(path) in fingerprints:
            code[path] = pinned[path]
    for added in ("models/detection/initialization.py", "models/readiness.py"):
        if added in code and added not in pinned:
            code.pop(added)
    # Callers compare the complete candidate and record the executing code.
    return {**current, "code": code}


def inspect_training(request, fit, backend) -> dict:
    metadata = {"checkpoint_format": backend.checkpoint_format, "checkpoints": {}, "history": []}
    guard_training_write(request.runs)
    volume = volume_at(request.runs)
    try:
        with TemporaryDirectory(prefix="ict-preflight-") as directory:
            store = RunStore(Path(directory), "preflight", request.credentials)
            store.directory.mkdir()
            status = fit(request, store, metadata, lambda *_: None, monotonic(), dry_run=True)
    except (DataError, TrainingError) as exc:
        raise TrainingError(request.credentials.redact_text(str(exc))) from None
    except Exception as exc:
        raise TrainingError(failure_message(exc, backend)) from None
    return {
        "status": status, "contract": metadata["contract"], "parameters": metadata["parameters"],
        "weight_transfer": metadata.get("weight_transfer"), "class_support": metadata.get("class_support"),
        "run_volume_free_bytes": volume.free_bytes,
    }
