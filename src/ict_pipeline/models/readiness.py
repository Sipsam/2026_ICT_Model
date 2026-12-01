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


# Prior model files changed by pretrained setup or CUDA startup. Accept
# both Git LF and Windows CRLF paths while keeping every other field pinned.
STEP6_CODE = {
    "models/anomaly/adapter.py": ("c180a9a4dbf79247561aad588a8fa1e2eed5f8a2aae56bc94053ce18179c5584",
                                 "f0d989bb23a030966e52329339c9ba1e122782f5f2f50130dc0fe48a3818f11e"),
    "models/anomaly/training.py": ("e0799ae6c99f9964dc0f37c3d13ff6293d712a1b19a5a10c691140da157b196b",
                                   "9c397c76da03bff10ad41d8313c1b4351d9dd2dbff05b7a00a0fc4b29e084496",
                                   "7d6f6d5d48b5cbecce97821c1e8be5634c7f54f8e56b5898e49d9a7eafbffe48",
                                   "77506dc4fd119eeaff731a3552eb49b7ca2be41d52b5cce5c6d0525d4f9c9a31"),
    "models/detection/config.py": ("7c53833655329ee7d104745bd683fe382f71ef9aa6d67ded26f89d31111c8be8",
                                    "47f165a075577c4502399642f6f4037896089dc6bed774f486441872886b84d3"),
    "models/detection/faster_rcnn.py": ("1f4bbc2f5ed3ea1125a56772ab8c67486a50bbfacda757799f6884f60e06deb2",
                                         "be0a6859a5056f9783c4a8fd7bb154beb1d2d45a92f4f51c605faac84a01507f"),
    "models/detection/rf_detr.py": ("5d593c6ccb51246bf19a6d6d7aae3ef18b063cb3a9aafa49818ebdba4b59e8e5",
                                     "d7f2d4fe2d7841d3390490640b742bddde6d46642075f261a22a201adaa442df",
                                     "8f8328074fba2e38c0d128c407b434cca7ffb5b22437e07dadf221a3dc42d507",
                                     "15b57554e0eb2dcc8da6cc403d83ec1b9c886c2ab2f6209d2b9190e96913b91e"),
    "models/detection/initialization.py": ("f73b860cffd0d8568be91647a8be878ebf5cb0764620c094fe1b9b71094151b9",
                                           "36a23794b7d2c6b6fd58fc90294d31e7fa473ce4492d4770d12dea19c3aedb55"),
    "models/detection/training.py": ("8496a30183b17b7811b2f50eeca2691f6d44835a5fa44cef3a526426dd18a4b5",
                                      "6ad9ee7d7da4b21e49d549073340de9e2b56f6beba8babcc863264e9954da554",
                                      "307b088301fb6926d78653f181fd2f35dea4851348c3c2ed2eeaac8a97cfec64",
                                      "5ab3153c54ddba6fca533070b522e8f5748bac8d02d2bc214ace76865053c281"),
    "models/detection/yolo26.py": ("91484c3522367bedfab0cd63514d840b60d6e0f0881bcd17221eab96f49b4a61",
                                    "535fc77923e2ae51ea80e8a7f09e50cafa6c6eb46abf94eab86b04d2ccfa4e28"),
    "models/roi/adapter.py": ("ece5b39688bdde3a9ecdb1dd7c21e0cbf7bf43c96da5c0bcbb714106787db2bc",
                              "0f407a1a1aa73f658b5954a0055c1ca15281630d2713c41e561be19ebb2f7c04"),
    "models/roi/training.py": ("8de2b3409665791bd17b42a31ba11a3d31f3b85e5ae05bc347e694fdad578b5c",
                                "3197187f80905c05241e01c19454c2e624b9e97b7089b926abf645d5d27dcd11",
                                "98fde0191937c52ba2058ced61d83219aebafa329aad0048cedba5a84c68401a",
                                "3cfdcb63aaf08cb6cabfdea9f5e9429b2950b103474d04a31a0ffb00a95a6c2e"),
    "models/readiness.py": ("1b2f271e0aa8b931751994800da7e85cfd0ef9f73c6aad08a20585f211b889c6",
                            "459883f11a06ca46caa05916a3a5ccf61a789aeb497b11bca406833cc70f8757"),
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
