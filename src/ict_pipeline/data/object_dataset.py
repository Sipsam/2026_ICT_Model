"""Build an image-isolated research draft of AI Hub component crops."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from io import BytesIO
from math import ceil, floor
from typing import Literal

from pydantic import BaseModel, ConfigDict

from ..workspace import Workspace, atomic_write_json, digest_json
from .aihub_images import (
    SOURCE_CATEGORY_NAMES, _image_document, _read_category_table, _read_metadata, annotation_box,
)
from .grouping import Components, allocate_groups
from .image_contracts import ADAPTER_VERSION, DatasetPolicy, ImageRecord, Source
from .image_dataset import DatasetAudit, _verify_inputs, audited_images, source_path, source_snapshot
from .model import Box, DataError
from .preprocessing.common import raw_file_sha256
from .preprocessing.console import fresh_output
from .preprocessing.policy import TARGET_IDS

CROP_CONTRACT = "rgb-png-floor-ceil-v1"
FILE_DATE = re.compile(r"^SD_(?:NOR|DEF)_[A-Z]{2}_[A-Z]_(\d{8})-\d{6}_\d{5}\.")


class ObjectSample(BaseModel):
    model_config = ConfigDict(frozen=True)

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
    family_target: str | None
    disposition: Literal["target", "ignored", "review"]
    reason: str | None
    bbox_xyxy: Box | None
    crop_xyxy: tuple[int, int, int, int] | None
    crop: str | None
    crop_sha256: str | None
    crop_root: str | None = None
    group_id: str
    draft_split: Literal["train", "validation"]
    filename_date: str | None


def _draft_policy(policy: DatasetPolicy) -> dict:
    return policy.model_dump(mode="json", include={
        "label_policy_version", "classes", "defect_categories", "normal_categories", "other_categories",
        "seed", "near_hamming", "near_mae", "duplicate_reviews",
    })


def _source_identity(workspace: Workspace, source: Source) -> tuple:
    return (source.source_id, source.source_version, source_path(workspace, source).relative_to(workspace.root).as_posix(),
            tuple(source.input_directories), source.group_namespace, source.role)


def _load_draft(workspace: Workspace, relative: str) -> tuple[dict, dict[str, ObjectSample]]:
    if not relative.startswith("data/interim/"):
        raise DataError("Use an object draft under data/interim/.")
    draft = Workspace(workspace.path(relative))
    metadata = json.loads(draft.path("draft.json").read_bytes())
    if (metadata.get("schema_version") != 1 or metadata.get("kind") != "object_research_draft"
            or metadata.get("crop_contract", CROP_CONTRACT) != CROP_CONTRACT):
        raise DataError("Object draft crop contract is incompatible.")
    if ("object_policy" in metadata or "metadata_sha256" in metadata) and metadata.get("metadata_sha256") != digest_json({
        key: value for key, value in metadata.items() if key != "metadata_sha256"
    }):
        raise DataError("Object draft metadata fingerprint mismatch.")
    content = draft.path("objects.jsonl").read_bytes()
    if hashlib.sha256(content).hexdigest() != metadata["manifest_sha256"]:
        raise DataError("Object manifest fingerprint mismatch.")
    rows = {}
    for line in content.splitlines():
        row = ObjectSample.model_validate_json(line)
        if row.object_id in rows or row.object_id != digest_json([row.image_id, row.annotation_index]):
            raise DataError("Object draft has an invalid or duplicate object identity.")
        if row.crop is not None and (row.crop != f"crops/{row.object_id}.png" or row.crop_xyxy is None or not row.crop_sha256):
            raise DataError("Object draft crop reference is invalid.")
        rows[row.object_id] = row
    if len(rows) != metadata["objects"]:
        raise DataError("Object draft record count mismatch.")
    return metadata, rows


def _verify_crop(workspace: Workspace, relative: str, row: ObjectSample) -> str:
    root = row.crop_root or relative
    if not root.startswith("data/interim/") or row.crop is None:
        raise DataError("Object crop reference is outside the interim Workspace.")
    path = workspace.path(f"{root}/{row.crop}")
    if raw_file_sha256(path) != row.crop_sha256:
        raise DataError("Object crop fingerprint mismatch.")
    return root


def validate_object_groups(rows: Iterable[ObjectSample], evidence: dict) -> None:
    by_image: dict[str, tuple[str, str]] = {}
    by_hash: dict[str, tuple[str, str]] = {}
    by_group: dict[str, str] = {}
    for row in rows:
        slot = row.group_id, row.draft_split
        if (by_image.setdefault(row.image_id, slot) != slot or by_hash.setdefault(row.image_sha256, slot) != slot
                or by_group.setdefault(row.group_id, row.draft_split) != row.draft_split):
            raise DataError("Object draft splits a source image, exact duplicate or group.")
    for exact in evidence["exact"]:
        slots = {by_image[key] for key in exact["samples"] if key in by_image}
        if len(slots) > 1:
            raise DataError("Object draft splits an exact duplicate group.")
    pairs = evidence["near"] + [
        review for review in evidence["reviews"] if review["decision"] == "same"
    ]
    hashes = {key: i for i, key in enumerate(sorted({h for pair in pairs for h in pair["images"]}))}
    components = Components(len(hashes))
    for pair in pairs:
        left, right = pair["images"]
        components.join(hashes[left], hashes[right])
    slots = {}
    for key, index in hashes.items():
        if key in by_hash and slots.setdefault(components.root(index), by_hash[key]) != by_hash[key]:
            raise DataError("Object draft splits a linked image component.")


def _verify_draft(workspace: Workspace, policy: DatasetPolicy, output: str, fraction: float) -> dict:
    metadata, rows = _load_draft(workspace, output)
    recorded = {}
    for info in metadata["sources"]:
        s = Source.model_validate_json(json.dumps({key: info[key] for key in Source.model_fields if key in info}))
        recorded[_source_identity(workspace, s)] = info["input_fingerprint"]
    current = {_source_identity(workspace, s): digest_json(source_snapshot(workspace, s)) for s in policy.sources}
    legacy = {
        "label_policy_version": policy.label_policy_version, "classes": list(TARGET_IDS.values()),
        "defect_categories": {str(k): v for k, v in TARGET_IDS.items()},
        "normal_categories": list(range(1, 17)),
        "other_categories": [i for i in range(17, 33) if i not in TARGET_IDS],
        "seed": metadata["seed"], "near_hamming": 4, "near_mae": 8.0, "duplicate_reviews": [],
    }
    settings = _draft_policy(policy)
    known = metadata.get("object_policy")
    if known is None:
        # Legacy drafts used a fixed mapping and default image similarity policy.
        # Class order does not enter the object manifest, which stores names.
        if set(settings["classes"]) == set(legacy["classes"]):
            legacy["classes"] = settings["classes"]
        known = legacy
    if (current != recorded or metadata["validation_fraction"] != fraction or settings != known
            or not rows or (metadata.get("adapter_version", "aihub-71900-image-v2") != ADAPTER_VERSION)):
        raise DataError("Existing object draft does not match the inputs or policy. Use a fresh output and --reuse-crops.")
    validate_object_groups(rows.values(), metadata["duplicate_evidence"])
    dispositions = Counter()
    reused = 0
    for row in rows.values():
        dispositions[row.disposition] += 1
        if row.crop is not None:
            _verify_crop(workspace, output, row)
            reused += 1
        elif row.disposition != "review":
            raise DataError("An eligible or ignored object is missing its crop.")
    if dispositions != metadata["disposition"]:
        raise DataError("Object draft disposition counts do not match.")
    return {**metadata, "draft_reused": True, "crops_reused": reused, "crops_created": 0}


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


def prepare_objects(workspace: Workspace, policy: DatasetPolicy, output: str, validation_fraction: float, *,
                    audit_cache: str | None = None, reuse_crops: str | None = None) -> dict:
    from PIL import Image

    if not output.startswith("data/interim/"):
        raise DataError("Choose a fresh Workspace-relative output under data/interim/.")
    dest = workspace.path(output, writable=True)
    if not 0 < validation_fraction < 1:
        raise DataError("Validation fraction must be between zero and one.")
    if any(s.role != "internal" for s in policy.sources):
        raise DataError("Object draft sources must be internal development sources.")
    if policy.sample_reviews:
        raise DataError("Use a source policy without image-level review overrides for the object draft.")
    if any(not 17 <= int(cid) <= 32 for cid in policy.defect_categories):
        raise DataError("Object family mapping requires AI Hub defect IDs 17 through 32.")
    if dest.exists():
        return _verify_draft(workspace, policy, output, validation_fraction)
    reusable = _load_draft(workspace, reuse_crops)[1] if reuse_crops is not None else {}
    audit = audited_images(workspace, policy.model_copy(update={"internal_fractions": {"train": 1.0}}), audit_cache)
    blockers = set(audit.report["publication_blockers"]) - {"conflicting_exact_duplicate_targets"}
    if blockers:
        raise DataError("Object draft blocked by source or duplicate evidence: " + ", ".join(sorted(blockers)))
    rows = audit.records
    groups = _study_groups(audit)
    if len(groups) < 2:
        raise DataError("A research split needs at least two independent draft components.")
    roots = {(s.source_id, s.source_version): Workspace(source_path(workspace, s)) for s in policy.sources}
    objects = [_annotation_rows(row, roots[row.source_id, row.source_version]) for row in rows]
    targets = {cid: name for defect, name in policy.defect_categories.items() for cid in (int(defect) - 16, int(defect))}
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
    reused = created = 0
    with fresh_output(dest, workspace.path("data/raw")) as staged:
        (staged / "crops").mkdir()
        manifest = staged / "objects.jsonl"
        with manifest.open("xb") as stream:
            for i, (row, annotations) in enumerate(zip(rows, objects, strict=True)):
                if not annotations:
                    continue
                rgb = None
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
                    crop = crop_sha = bounds = crop_root = None
                    if box is not None:
                        x1, y1, x2, y2 = box
                        bounds = floor(x1), floor(y1), ceil(x2), ceil(y2)
                        crop = f"crops/{object_id}.png"
                        old = reusable.get(object_id)
                        if old is not None and old.image_sha256 == row.image_sha256 and old.crop_xyxy == bounds and old.crop:
                            crop_root = _verify_crop(workspace, reuse_crops, old)
                            crop_sha = old.crop_sha256
                            reused += 1
                        else:
                            if rgb is None:
                                raw = roots[row.source_id, row.source_version].path(row.image).read_bytes()
                                if hashlib.sha256(raw).hexdigest() != row.image_sha256:
                                    raise DataError("Source image changed during object preparation.")
                                with Image.open(BytesIO(raw)) as image:
                                    rgb = image.convert("RGB")
                            with (staged / crop).open("xb") as handle:
                                rgb.crop(bounds).save(handle, format="PNG")
                            crop_sha = raw_file_sha256(staged / crop)
                            created += 1
                    record = ObjectSample(
                        object_id=object_id, image_id=row.sample_id, source_id=row.source_id,
                        source_version=row.source_version, provider_split=row.provider_split, image=row.image,
                        image_sha256=row.image_sha256, annotation=row.annotation, annotation_sha256=row.annotation_sha256,
                        annotation_index=j, source_category=cid, source_category_name=SOURCE_CATEGORY_NAMES.get(cid),
                        object_state=state, binary_target=int(state == "defect") if family else None,
                        family_target=family, disposition=kind, reason=reason or ("outside_target_families" if not family else None),
                        bbox_xyxy=box, crop_xyxy=bounds, crop=crop, crop_sha256=crop_sha, crop_root=crop_root, group_id=group,
                        draft_split=split, filename_date=date[1] if date else None,
                    )
                    stream.write(record.model_dump_json().encode() + b"\n")
        summary = {
            "schema_version": 1, "kind": "object_research_draft", "sources": audit.report["sources"],
            "adapter_version": ADAPTER_VERSION, "crop_contract": CROP_CONTRACT, "object_policy": _draft_policy(policy),
            "source_audit_issue_counts": audit.report["issue_counts"],
            "images": len(rows), "images_with_objects": sum(bool(v) for v in objects),
            "objects": sum(disposition.values()), "disposition": dict(disposition), "ignored_states": dict(other_states),
            "review_reasons": dict(review_reasons), "target_families": dict(family_counts), "splits": dict(split_counts),
            "groups": len(groups), "near_candidate_pairs": len(audit.report["duplicates"]["near"]),
            "duplicate_evidence": audit.report["duplicates"],
            "seed": policy.seed, "validation_fraction": validation_fraction,
            "manifest_sha256": raw_file_sha256(manifest),
        }
        summary["metadata_sha256"] = digest_json(summary)
        atomic_write_json(staged / "draft.json", summary)
        _verify_inputs(workspace, audit)
    return {**summary, "draft_reused": False, "audit_cache_reused": audit.cache_reused,
            "crops_reused": reused, "crops_created": created}
