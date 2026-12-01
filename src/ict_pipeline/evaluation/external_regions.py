"""SolDef_AI original-image diagnostic with the unchanged research inspector."""

import json
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from ..data.prepared_dataset import PreparedDataset
from ..data.preprocessing.console import fresh_output
from ..inspection.bundle import verify_bundle
from ..inspection.visual import VisualInspector
from ..inspection.visual_geometry import roi_contract
from ..workspace import atomic_write_json, digest_json
from .composition import MATCHING
from .contracts import EvaluationError
from .external_crops import BUNDLE, BUNDLE_ID, Crop, _archive_members, _code, _hash_file, _population, _protocol
from .external_region_metrics import inspect_matches, summarize
from .prepared import _code_files, sha256

SOLDEF_SHA = "4712db2e90f2b1541f40d61cfe5d170fd7ec3b6759a0804561b657563d41c7d0"
SOLDEF_URL = ("https://www.kaggle.com/api/v1/datasets/download/"
              "mauriziocalabrese/soldef-ai-pcb-dataset-for-defect-detection")
JOINT = {"good": "normal", "exc_solder": "other_defect", "poor_solder": "other_defect", "spike": "spike"}
PLACEMENT = {"good": "unknown", "no_good": "misalignment"}


def _region_code():
    return {**_code(), **_code_files(("evaluation/external_regions.py", "evaluation/external_region_metrics.py"))}


def annotation(document, view: str) -> tuple[list[dict], list[int]]:
    mapping = PLACEMENT if view == "V1" else JOINT
    size = [document["imageWidth"], document["imageHeight"]]
    targets = []
    for shape in document["shapes"]:
        label = shape["label"]
        points = shape["points"]
        if (shape["shape_type"] != "polygon" or len(points) < 3 or label not in mapping
                or not all(0 <= x <= size[0] and 0 <= y <= size[1] for x, y in points)):
            raise EvaluationError("SolDef_AI annotation is outside the frozen label or polygon contract.")
        xs, ys = zip(*points, strict=True)
        box = [min(xs), min(ys), max(xs), max(ys)]
        if not (box[2] > box[0] and box[3] > box[1]):
            raise EvaluationError("SolDef_AI annotation has a degenerate bounding rectangle.")
        area = abs(sum(x * ny - nx * y for (x, y), (nx, ny) in
                       zip(points, points[1:] + points[:1], strict=True))) / 2
        targets.append({"box": box, "polygon_area_px2": area, "source_label": label, "target": mapping[label]})
    for normal in (row for row in targets if row["target"] == "normal"):
        x0, y0, x1, y1 = normal["box"]
        if any(x0 < b[2] and b[0] < x1 and y0 < b[3] and b[1] < y1 for b in
               (row["box"] for row in targets if row["target"] == "spike")):
            normal["target"] = "unknown"
    if not targets:
        raise EvaluationError("SolDef_AI labeled image has no polygons.")
    return targets, size


def _soldef_rows(archive, names):
    raw = defaultdict(list)
    for name in names:
        if name.startswith("SolDef_AI/Dataset/") and name.endswith(".jpg"):
            raw[Path(name).name].append(name)
    crops, sidecar = [], {}
    for name in names:
        if not name.startswith("SolDef_AI/Labeled/") or not name.endswith(".json"):
            continue
        image_name = Path(name).with_suffix(".jpg").name
        image = f"SolDef_AI/Labeled/{image_name}"
        annotation_bytes = archive.read(name)
        document = json.loads(annotation_bytes)
        image_bytes = archive.read(image)
        original = [member for member in raw[image_name] if archive.read(member) == image_bytes]
        if len(original) != 1 or document["imagePath"] != image_name:
            raise EvaluationError("Cannot reconcile the labeled image with one byte-identical source original.")
        board, component, view, *setup = original[0].split("/")[2:-1]
        if view not in ("V1", "V2", "V2.1"):
            raise EvaluationError("SolDef_AI annotated view is outside the frozen geometry contract.")
        targets, size = annotation(document, view)
        crops.append(Crop(original[0], view, "original_image", "annotated", board))
        sidecar[original[0]] = {
            "annotation": name, "annotation_sha256": sha256(annotation_bytes), "annotation_size": size,
            "capture_date": image_name.split("_")[1], "board": board, "component": component, "setup": setup,
            "targets": targets,
        }
    if len(crops) != 428:
        raise EvaluationError("SolDef_AI labeled source population differs from the pinned release.")
    return crops, sidecar


def prepare(workspace, archive_ref, output_ref, progress):
    source_path = workspace.path(archive_ref)
    destination = workspace.path(output_ref, writable=True)
    if _hash_file(source_path) != SOLDEF_SHA:
        raise EvaluationError("SolDef_AI release archive fingerprint differs.")
    manifest, _ = verify_bundle(workspace, BUNDLE, BUNDLE_ID)
    dataset = PreparedDataset(workspace, manifest.config.draft, expected_identity=manifest.config.dataset_identity)
    with ZipFile(source_path) as archive:
        names, size = _archive_members(archive)
        crops, annotations = _soldef_rows(archive, names)
        rows, audit = _population(archive, crops, dataset.pixel_fingerprints(), progress)
    for row in rows:
        row.update(annotations[row["member"]])
        if row.get("size") != row["annotation_size"]:
            raise EvaluationError("SolDef_AI polygon and original image dimensions disagree.")
        # Annotation payloads belong to individual originals even when decoded
        # pixels collide. Preserve both decisions in the protocol.
        if row.get("exclusion") == "redundant_decoded_duplicate":
            original = next(item for item in rows if item.get("rgb_sha256") == row["rgb_sha256"])
            if annotations[original["member"]]["targets"] != row["targets"]:
                raise EvaluationError("Identical originals carry contradictory region annotations.")
    if not audit["eligible"] or _hash_file(source_path) != SOLDEF_SHA:
        raise EvaluationError("Empty SolDef_AI population or release changed during preparation.")
    protocol = {
        "version": 1, "role": "external_diagnostic", "bundle_id": BUNDLE_ID, "code": _region_code(),
        "development_dataset": dataset.identity, "development_protocol": manifest.config.development_protocol_identity,
        "source": {"id": "soldef", "version": "1", "tier": "A candidate; partial annotations",
                   "sha256": SOLDEF_SHA, "reference": archive_ref, "url": SOLDEF_URL, "license": "GPL-3.0",
                   "archive_files": len(names), "bytes": source_path.stat().st_size, "unpacked_bytes": size,
                   "file_manifest": digest_json(names)},
        "population": rows, "independence": audit, "input": "original_rgb_image",
        "roi": roi_contract(manifest.config.fusion), "detector": manifest.components["detection"]["score_contract"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "rules": {
            "evaluation_population": "all 428 supplier-labeled originals; unlabeled files outside metric scope",
            "mapping_by_view": {"V1": PLACEMENT, "V2": JOINT, "V2.1": JOINT},
            "unknown_normal": "V1 good records placement only; angled good with overlapping spike has unknown status",
            "spike": "defect polygon eligible for image-positive truth only",
            "matching": MATCHING, "size_px": [128, 256],
            "background": "unknown; retain unmatched event counts; exclude from false positives and calibration",
            "runtime": "CUDA fp32 sequential; three synthetic warmups; synchronized model calls, no heatmap rendering in latency",
            "uncertainty": "95% cluster percentile bootstrap, board tokens plus similarity links, 500 replicates seed 71900",
            "visual_examples": "first two images per predefined category in source annotation order",
        },
    }
    identity = digest_json(protocol)
    with fresh_output(destination, source_path) as stage:
        atomic_write_json(stage / "protocol.json", {**protocol, "identity": identity})
    return identity


class TimedPredictor:
    def __init__(self, predictor, synchronize):
        self.predictor = predictor
        self.synchronize = synchronize
        self.ms = 0.0

    def __getattr__(self, name):
        return getattr(self.predictor, name)

    def _call(self, method, *args, **kwargs):
        start = perf_counter()
        try:
            return method(*args, **kwargs)
        finally:
            self.synchronize(self.predictor.device)
            self.ms += (perf_counter() - start) * 1000

    def predict(self, *args, **kwargs):
        return self._call(self.predictor.predict, *args, **kwargs)

    def capture(self, *args, **kwargs):
        return self._call(self.predictor.capture, *args, **kwargs)


def _example(stage, sample, result, category):
    from PIL import ImageDraw

    from ..inspection.visual_commands import _visualizations

    folder = stage / "examples" / sample["id"]
    folder.mkdir(parents=True)
    _visualizations(result, folder)
    truth = result.pixels.copy()
    draw = ImageDraw.Draw(truth)
    for row in sample["targets"]:
        draw.rectangle(row["box"], outline="#00ffff", width=3)
        draw.text(tuple(row["box"][:2]), row["source_label"], fill="#00ffff")
    truth.save(folder / "annotated-boxes.png")
    atomic_write_json(folder / "example.json", {"category": category, "targets": sample["targets"],
                                               "record": result.record})


def run(workspace, protocol_ref, identity, output_ref, resources, progress):
    from io import BytesIO

    import torch
    from PIL import Image

    protocol = _protocol(workspace, protocol_ref, identity)
    source = workspace.path(protocol["source"]["reference"])
    destination = workspace.path(output_ref, writable=True)
    if (protocol["source"]["sha256"] != SOLDEF_SHA or _hash_file(source) != SOLDEF_SHA
            or protocol["code"] != _region_code()):
        raise EvaluationError("SolDef_AI protocol code or archive changed.")
    if not resources.device.startswith("cuda") or not torch.cuda.is_available():
        raise EvaluationError("The frozen region diagnostic requires CUDA.")
    if not destination.relative_to(workspace.root).is_relative_to("outputs/evaluation") or destination.exists():
        raise EvaluationError("Choose a fresh output path under outputs/evaluation.")
    manifest, verified = verify_bundle(workspace, BUNDLE, BUNDLE_ID)
    started = perf_counter()
    base = VisualInspector.from_verified(manifest.config, resources, verified, started=started)
    predictors = {key: TimedPredictor(predictor, torch.cuda.synchronize) for key, predictor in base.predictors.items()}
    inspector = replace(base, predictors=predictors)
    devices = {predictor.device for predictor in predictors.values()}
    if len(devices) != 1:
        raise EvaluationError("All inspection models must use the same device.")
    device = devices.pop()
    torch.cuda.synchronize(device)
    loading_ms = (perf_counter() - started) * 1000
    torch.cuda.reset_peak_memory_stats(device)
    warmup = []
    for color in ("black", "#55745e", "white"):
        raw = BytesIO()
        Image.new("RGB", (512, 288), color).save(raw, format="PNG")
        start = perf_counter()
        result = inspector.inspect(raw.getvalue(), "warmup")
        if result.record["state"] == "inference_failed":
            raise EvaluationError("Synthetic inspection warm-up failed.")
        warmup.append((perf_counter() - start) * 1000)

    access = workspace.path(f"outputs/evaluation/external-access/{identity}", writable=True)
    access.parent.mkdir(parents=True, exist_ok=True)
    access.mkdir(exist_ok=False)
    receipt = {"status": "started", "role": protocol["role"], "purpose": "original-image region diagnostic",
               "protocol": identity, "bundle_id": BUNDLE_ID, "started_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(access / "access.json", receipt)
    population = [row for row in protocol["population"] if "exclusion" not in row]
    results, examples = [], Counter()
    with fresh_output(destination, source) as stage, ZipFile(source) as archive:
        wall = perf_counter()
        for index, sample in enumerate(population, 1):
            for timed in predictors.values():
                timed.ms = 0.0
            started = perf_counter()
            raw = archive.read(sample["member"])
            if sha256(raw) != sample["sha256"]:
                raise EvaluationError("An original image changed after the population freeze.")
            inspected = inspector.inspect(raw, sample["id"], heatmaps=True)
            record = inspected.record
            elapsed = (perf_counter() - started) * 1000
            record.pop("provenance")
            matches, missed = inspect_matches(sample, record)
            kinds = (
                ("inference_failed", record["execution"] != "complete"),
                ("missed_defect_region", any(target["target"] in ("misalignment", "other_defect") for target in missed)),
                ("correct_known_type", any(target["target"] == "misalignment" and
                                           obj["decision"]["defect_type"] == "misalignment"
                                           and obj["decision"]["state"] == "defective" for target, obj in matches)),
                ("other_defect_anomaly_review", any(target["target"] == "other_defect"
                                                    and obj["decision"]["unknown_anomaly"] for target, obj in matches)),
                ("normal_joint_anomaly_evidence", any(target["target"] == "normal"
                                                      and obj["decision"]["unknown_anomaly"] for target, obj in matches)),
                ("wrong_known_type", any(target["target"] == "misalignment"
                                         and obj["decision"]["state"] == "defective"
                                         and obj["decision"]["defect_type"] != "misalignment" for target, obj in matches)),
            )
            category = next((kind for kind, selected in kinds if selected and examples[kind] < 2), None)
            if category and inspected.pixels is not None:
                _example(stage, sample, inspected, category)
                examples[category] += 1
            results.append({"id": sample["id"], "record": record, "total_ms": elapsed,
                            "ms": {key: predictor.ms for key, predictor in predictors.items()}})
            progress(index, len(population))
        seconds = perf_counter() - wall
        if _hash_file(source) != SOLDEF_SHA:
            raise EvaluationError("SolDef_AI release changed during evaluation.")
        runtime = {
            "models": {key: value["runtime"] for key, value in base.provenance["models"].items()},
            "loading_ms": loading_ms, "warmup_ms": warmup, "seconds": seconds,
            "throughput_images_per_sec": len(results) / seconds,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
        try:
            import resource
        except ImportError:
            runtime["host_peak_rss_kib_linux"] = None
        else:
            import sys

            runtime["host_peak_rss_kib_linux"] = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                   if sys.platform.startswith("linux") else None)
        report = summarize(population, results)
        predictions = stage / "predictions.json"
        atomic_write_json(predictions, {"protocol": identity, "rows": results})
        report.update(protocol=identity, bundle_id=BUNDLE_ID, runtime=runtime, examples=dict(examples),
                      predictions_sha256=_hash_file(predictions))
        atomic_write_json(stage / "report.json", report)
    receipt.update(status="complete", completed_at=datetime.now(timezone.utc).isoformat(),
                   report=output_ref + "/report.json", report_sha256=_hash_file(destination / "report.json"))
    atomic_write_json(access / "access.json", receipt)
    return report["predictions_sha256"]


def verify(workspace, protocol_ref, identity, output_ref):
    protocol = _protocol(workspace, protocol_ref, identity)
    destination = workspace.path(output_ref)
    path = workspace.path(f"outputs/evaluation/external-access/{identity}/access.json")
    receipt = json.loads(path.read_bytes())
    report_path = destination / "report.json"
    if (receipt["status"] != "complete" or receipt["report"] != output_ref + "/report.json"
            or receipt["report_sha256"] != _hash_file(report_path)):
        raise EvaluationError("SolDef_AI report differs from its completion receipt.")
    report = json.loads(report_path.read_bytes())
    path = destination / "predictions.json"
    predictions = json.loads(path.read_bytes())
    if (report["protocol"] != identity or predictions["protocol"] != identity
            or report["predictions_sha256"] != _hash_file(path)):
        raise EvaluationError("SolDef_AI report and prediction artifact identities differ.")
    population = [row for row in protocol["population"] if "exclusion" not in row]
    metrics = summarize(population, predictions["rows"])
    if any(report[key] != value for key, value in metrics.items()):
        raise EvaluationError("SolDef_AI metrics cannot be reproduced from recorded predictions.")
    return report["predictions_sha256"]
