"""Build an image-isolated research draft of AI Hub component crops."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from io import BytesIO
from math import ceil, floor
from typing import Literal

from pydantic import BaseModel

from ..workspace import Workspace, atomic_write_json, digest_json
from .aihub_images import (
    SOURCE_CATEGORY_NAMES, _image_document, _read_category_table, _read_metadata, annotation_box,
)
from .grouping import Components, allocate_groups
from .image_contracts import DatasetPolicy, ImageRecord
from .image_dataset import DatasetAudit, _verify_inputs, audit_images, source_path
from .model import Box, DataError
from .preprocessing.common import raw_file_sha256
from .preprocessing.console import fresh_output
from .preprocessing.policy import TARGET_IDS

Family = Literal["cold_solder", "misalignment", "short", "missing_component", "tombstone"]
FILE_DATE = re.compile(r"^SD_(?:NOR|DEF)_[A-Z]{2}_[A-Z]_(\d{8})-\d{6}_\d{5}\.")


class ObjectSample(BaseModel):
    schema_version: Literal[1] = 1
    object_id: str
    image_id: str
    source_id: str
    source_version: str
    provider_split: str
    image: str
    image_sha256: str
    annotation: str
    annotation_sha256: str
    annotation_index: int
    source_category: int | None
    source_category_name: str | None
    object_state: Literal["normal", "defect"] | None
    binary_target: Literal[0, 1] | None
    family_target: Family | None
    disposition: Literal["target", "ignored", "review"]
    reason: str | None
    bbox_xyxy: Box | None
    crop_xyxy: tuple[int, int, int, int] | None
    crop: str | None
    crop_sha256: str | None
    group_id: str
    draft_split: Literal["train", "validation"]
    filename_date: str | None


def _study_groups(audit: DatasetAudit) -> list[list[int]]:
    rows = audit.records
    components = Components(len(rows))
    by_component = {}
    by_hash = {}
    for i, row in enumerate(rows):
        components.join(i, by_component.setdefault(row.component, i))
        by_hash.setdefault(row.image_sha256, i)
    evidence = audit.report["duplicates"]
    pairs = [q["images"] for q in evidence["near"]]
    pairs.extend(q["images"] for q in evidence["reviews"] if q["decision"] == "same")
    for left, right in pairs:
        if left in by_hash and right in by_hash:
            components.join(by_hash[left], by_hash[right])
    return components.groups(range(len(rows)))


def _annotation_rows(row: ImageRecord, workspace: Workspace) -> list[tuple[int | None, Box | None, str | None]]:
    if row.annotation is None:
        return []
    raw = workspace.path(row.annotation).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row.annotation_sha256:
        raise DataError("Source annotation changed during object preparation.")
    doc, _ = _image_document(raw)
    if not isinstance(doc, dict) or not isinstance(doc.get("annotations"), list):
        return []
    try:
        meta = _read_metadata(doc, workspace.path(row.image).name, row.size)
        declared = _read_category_table(doc["categories"]) if "categories" in doc else None
    except ValueError as exc:
        return [(None, None, str(exc)) for _ in doc["annotations"]]
    objects = []
    for ann in doc["annotations"]:
        cid = ann.get("category_id") if isinstance(ann, dict) else None
        cid = cid if type(cid) is int else None
        try:
            if not isinstance(ann, dict) or type(ann.get("image_id")) is not type(meta["id"]) or ann["image_id"] != meta["id"]:
                raise ValueError("annotation_image_id_mismatch")
            if cid not in SOURCE_CATEGORY_NAMES or (declared is not None and cid not in declared):
                raise ValueError("unknown_or_undeclared_source_category")
            box = annotation_box(ann.get("bbox"), row.size)
            objects.append((cid, box, None))
        except ValueError as exc:
            objects.append((cid, None, str(exc)))
    return objects


def prepare_objects(workspace: Workspace, policy: DatasetPolicy, output: str, validation_fraction: float) -> dict:
    from PIL import Image

    if not output.startswith("data/interim/"):
        raise DataError("Choose a fresh Workspace-relative output under data/interim/.")
    dest = workspace.path(output, writable=True)
    if dest.exists():
        raise DataError("Object draft output already exists. Choose a fresh directory.")
    if not 0 < validation_fraction < 1:
        raise DataError("Validation fraction must be between zero and one.")
    if any(s.role != "internal" for s in policy.sources):
        raise DataError("Object draft sources must be internal development sources.")
    if policy.sample_reviews:
        raise DataError("Use a source policy without image-level review overrides for the object draft.")
    audit = audit_images(workspace, policy.model_copy(update={"internal_fractions": {"train": 1.0}}))
    blockers = set(audit.report["publication_blockers"]) - {"conflicting_exact_duplicate_targets"}
    if blockers:
        raise DataError("Object draft blocked by source or duplicate evidence: " + ", ".join(sorted(blockers)))
    rows = audit.records
    groups = _study_groups(audit)
    if len(groups) < 2:
        raise DataError("A research split needs at least two independent draft components.")
    roots = {(s.source_id, s.source_version): Workspace(source_path(workspace, s)) for s in policy.sources}
    objects = [_annotation_rows(row, roots[row.source_id, row.source_version]) for row in rows]
    targets = {cid: name for defect, name in TARGET_IDS.items() for cid in (defect - 16, defect)}
    profiles = [Counter(cid for i in group for cid, _, reason in objects[i] if cid in targets and reason is None)
                for group in groups]
    allocations = allocate_groups([sum(len(objects[i]) for i in g) for g in groups], profiles,
                                  [1 - validation_fraction, validation_fraction], policy.seed, priority_labels=33)
    assigned = {}
    for group, index in zip(groups, allocations, strict=True):
        group_id = digest_json(sorted(rows[i].sample_id for i in group))
        for i in group:
            assigned[i] = group_id, ("train", "validation")[index]
    if {assigned[i][1] for i in assigned if any(cid in targets and reason is None for cid, _, reason in objects[i])} != {
        "train", "validation",
    }:
        raise DataError("Both research splits require eligible target objects.")

    disposition = Counter()
    other_states = Counter()
    review_reasons = Counter()
    family_counts = defaultdict(Counter)
    split_counts = defaultdict(Counter)
    with fresh_output(dest, workspace.path("data/raw")) as staged:
        (staged / "crops").mkdir()
        manifest = staged / "objects.jsonl"
        with manifest.open("xb") as stream:
            for i, (row, annotations) in enumerate(zip(rows, objects, strict=True)):
                if not annotations:
                    continue
                raw = roots[row.source_id, row.source_version].path(row.image).read_bytes()
                if hashlib.sha256(raw).hexdigest() != row.image_sha256:
                    raise DataError("Source image changed during object preparation.")
                with Image.open(BytesIO(raw)) as image:
                    rgb = image.convert("RGB")
                date = FILE_DATE.match(row.image.rsplit("/", 1)[-1])
                group, split = assigned[i]
                for j, (cid, box, reason) in enumerate(annotations):
                    object_id = digest_json([row.sample_id, j])
                    state = ("defect" if cid > 16 else "normal") if cid in SOURCE_CATEGORY_NAMES else None
                    family = targets.get(cid) if reason is None else None
                    kind = "review" if reason else "target" if family else "ignored"
                    if family:
                        family_counts[family][state] += 1
                    elif kind == "ignored":
                        other_states[state] += 1
                    else:
                        review_reasons[reason] += 1
                    disposition[kind] += 1
                    split_counts[split][kind] += 1
                    crop = crop_sha = bounds = None
                    if box is not None:
                        x1, y1, x2, y2 = box
                        bounds = floor(x1), floor(y1), ceil(x2), ceil(y2)
                        crop = f"crops/{object_id}.png"
                        with (staged / crop).open("xb") as handle:
                            rgb.crop(bounds).save(handle, format="PNG")
                        crop_sha = raw_file_sha256(staged / crop)
                    record = ObjectSample(
                        object_id=object_id, image_id=row.sample_id, source_id=row.source_id,
                        source_version=row.source_version, provider_split=row.provider_split, image=row.image,
                        image_sha256=row.image_sha256, annotation=row.annotation, annotation_sha256=row.annotation_sha256,
                        annotation_index=j, source_category=cid, source_category_name=SOURCE_CATEGORY_NAMES.get(cid),
                        object_state=state, binary_target=int(state == "defect") if family else None,
                        family_target=family, disposition=kind, reason=reason or ("outside_target_families" if not family else None),
                        bbox_xyxy=box, crop_xyxy=bounds, crop=crop, crop_sha256=crop_sha, group_id=group,
                        draft_split=split, filename_date=date[1] if date else None,
                    )
                    stream.write(record.model_dump_json().encode() + b"\n")
        summary = {
            "schema_version": 1, "kind": "object_research_draft", "sources": audit.report["sources"],
            "source_audit_issue_counts": audit.report["issue_counts"],
            "images": len(rows), "images_with_objects": sum(bool(v) for v in objects),
            "objects": sum(disposition.values()), "disposition": dict(disposition), "ignored_states": dict(other_states),
            "review_reasons": dict(review_reasons), "target_families": dict(family_counts), "splits": dict(split_counts),
            "groups": len(groups), "near_candidate_pairs": len(audit.report["duplicates"]["near"]),
            "duplicate_evidence": audit.report["duplicates"],
            "seed": policy.seed, "validation_fraction": validation_fraction,
            "manifest_sha256": raw_file_sha256(manifest),
        }
        atomic_write_json(staged / "draft.json", summary)
        _verify_inputs(workspace, audit)
    return summary
