"""Audit, partition and publish canonical image dataset revisions."""

import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from platform import python_version

from ..workspace import Workspace, atomic_write_json, digest_json, json_artifact_bytes
from .aihub_images import discover, observe
from .grouping import Components, allocate_groups, image_pairs
from .image_contracts import (
    ADAPTER_VERSION, INTERNAL_ROLES, ROLE_SPLITS, SCHEMA_VERSION, DatasetPolicy, ImageRecord, Role, Source,
)
from .model import DataError
from .preprocessing.common import raw_file_sha256
from .preprocessing.console import fresh_output

MANIFEST = "manifest.jsonl"
AUDIT = "audit.json"
REVISION = "revision.json"


@dataclass(frozen=True)
class DatasetAudit:
    policy: DatasetPolicy
    records: list[ImageRecord]
    report: dict
    inputs: dict[Path, dict[str, str]]
    cache_reused: bool = False


def source_path(workspace: Workspace, source: Source) -> Path:
    release = workspace.path(f"data/raw/{source.source_id}/{source.source_version}")
    path = workspace.path(source.path) if source.path is not None else release
    if not path.is_relative_to(release):
        raise DataError("Source path must be inside its declared raw release directory.")
    return path


def audit_images(workspace: Workspace, policy: DatasetPolicy) -> DatasetAudit:
    records = []
    issues = []
    blockers = set()
    inputs = {}
    sources = []
    signatures: dict[str, tuple[int, bytes]] = {}
    seen_reviews = set()
    for source in sorted(policy.sources, key=lambda s: (s.source_id, s.source_version)):
        path = source_path(workspace, source)
        if not path.is_dir():
            raise DataError("A declared raw release directory does not exist.")
        root = Workspace(path)
        snapshot = inputs[path] = {}
        discovery = discover(root, source.input_directories)
        for folder, reason in discovery.folder_issues:
            blockers.add(reason)
            issues.append({
                "source_id": source.source_id, "source_version": source.source_version,
                "folder": folder, "sample_id": None, "reasons": [reason],
            })
        pairs = discovery.pairs
        decoded = 0
        for pair in pairs:
            files = {name: root.path(name).read_bytes() for name in (*pair.images, *pair.annotations)}
            snapshot.update({name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
            record, signature, reasons = observe(source, pair, files, policy)
            if record is not None and signature is not None:
                records.append(record)
                signatures[record.sample_id] = signature
                if record.sample_id in policy.sample_reviews:
                    seen_reviews.add(record.sample_id)
                decoded += 1
            blockers.update(set(reasons) & {"ambiguous_image_label_mapping", "stale_sample_review"})
            if reasons:
                issues.append({
                    "source_id": source.source_id, "source_version": source.source_version,
                    "provider_split": pair.provider_split, "images": pair.images, "annotations": pair.annotations,
                    "sample_id": record.sample_id if record else None,
                    "image_sha256": record.image_sha256 if record else None,
                    "annotation_sha256": record.annotation_sha256 if record else None,
                    "reasons": reasons,
                    "review_reason": policy.sample_reviews[record.sample_id].reason
                    if record and record.sample_id in policy.sample_reviews else None,
                })
        if not decoded:
            blockers.add("source_has_no_decodable_images")
        sources.append({
            **source.model_dump(mode="json"), "path": path.relative_to(workspace.root).as_posix(),
            "input_fingerprint": digest_json(snapshot), "input_files": len(snapshot),
            "discovered_pairs": len(pairs), "decodable_images": decoded,
        })
    if seen_reviews != policy.sample_reviews.keys():
        blockers.add("sample_review_has_no_decodable_match")
    records.sort(key=lambda row: row.sample_id)
    records, distribution, evidence, conflicts = _split(records, policy, signatures)
    blockers.update(conflicts)
    report = {
        "schema_version": SCHEMA_VERSION, "adapter_version": ADAPTER_VERSION, "sources": sources,
        "label_policy": policy.model_dump(mode="json", include={
            "label_policy_version", "classes", "defect_categories", "normal_categories", "other_categories",
        }),
        "split_settings": policy.model_dump(mode="json", include={"seed", "internal_fractions", "near_hamming", "near_mae"}),
        "status_counts": dict(Counter(row.review_status for row in records)),
        "target_counts": dict(Counter(_target_kind(row) for row in records)),
        "issue_counts": dict(Counter(reason for item in issues for reason in item["reasons"])),
        "samples": [_sample_audit_row(record) for record in records],
        "issues": issues, "exclusion_count": sum(row.review_status == "excluded" for row in records)
        + sum(item["sample_id"] is None and "folder" not in item for item in issues),
        "distribution": distribution, "duplicates": evidence, "publication_blockers": sorted(blockers),
        "eligible_records": sum(row.role is not None for row in records),
    }
    return DatasetAudit(policy, records, report, inputs)


def _target_kind(row: ImageRecord) -> str:
    return {True: "defective", False: "normal", None: "unknown"}[row.any_defect]


def _sample_audit_row(row: ImageRecord) -> dict:
    return row.model_dump(mode="json", include={
        "sample_id", "source_id", "source_version", "provider_split", "image", "image_sha256", "annotation",
        "annotation_sha256", "annotation_evidence_sha256", "source_categories", "review_status",
        "targets", "any_defect", "size", "boxes", "bbox_scope", "groups", "component", "role",
    })


def _join(components: Components, members: list[int]) -> None:
    for member in members[1:]:
        components.join(members[0], member)


def _split(
    records: list[ImageRecord], policy: DatasetPolicy, signatures: dict[str, tuple[int, bytes]],
) -> tuple[list[ImageRecord], dict, dict, set[str]]:
    blockers = set()
    sources = {(s.source_id, s.source_version): s for s in policy.sources}
    by_hash: dict[str, list[int]] = defaultdict(list)
    physical: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(records):
        source = sources[row.source_id, row.source_version]
        by_hash[row.image_sha256].append(index)
        for kind in ("board", "session"):
            value = getattr(row.groups, kind)
            if value is not None:
                physical[source.group_namespace or source.source_id, kind, value].append(index)

    duplicates = Components(len(records))
    for members in by_hash.values():
        _join(duplicates, members)
    exact = [m for m in by_hash.values() if len(m) > 1]
    for members in exact:
        for name in policy.classes:
            states = {records[i].targets.classes[name] for i in members}
            if {"present", "absent"} <= states:
                blockers.add("conflicting_exact_duplicate_targets")
        if {True, False} <= {records[i].targets.other_defect for i in members}:
            blockers.add("conflicting_exact_duplicate_targets")

    reviews = {tuple(sorted(review.images)): review.decision for review in policy.duplicate_reviews}
    for (left, right), decision in reviews.items():
        if left not in by_hash or right not in by_hash:
            blockers.add("duplicate_review_has_no_decodable_match")
        elif decision == "same":
            duplicates.join(by_hash[left][0], by_hash[right][0])
    for (left, right), decision in reviews.items():
        if decision == "distinct" and left in by_hash and right in by_hash and (
            duplicates.root(by_hash[left][0]) == duplicates.root(by_hash[right][0])
        ):
            blockers.add("contradictory_duplicate_reviews")
    duplicate_groups = [m for m in duplicates.groups(range(len(records))) if len(m) > 1]
    duplicate_ids = {i: _group_id(records, members) for members in duplicate_groups for i in members}

    components = Components(len(records))
    for members in (*physical.values(), *duplicate_groups):
        _join(components, members)
    groups = components.groups(range(len(records)))
    component_ids = {i: _group_id(records, members) for members in groups for i in members}
    assignments = _assign(records, groups, sources, policy, blockers)
    result = [
        ImageRecord.model_validate({
            **row.model_dump(), "role": assignments.get(i), "split": ROLE_SPLITS.get(assignments.get(i)),
            "component": component_ids[i], "duplicate_group": duplicate_ids.get(i),
        })
        for i, row in enumerate(records)
    ]

    hashes = sorted(by_hash)
    representatives = [(sha, signatures[records[by_hash[sha][0]].sample_id]) for sha in hashes]
    near = []
    for left, right, match in image_pairs(representatives, policy.near_hamming, policy.near_mae):
        pair = hashes[left], hashes[right]
        decision = reviews.get(pair)
        near.append({"images": pair, "decision": decision or "pending", **match})
        if decision is None:
            components.join(by_hash[pair[0]][0], by_hash[pair[1]][0])
    for group in components.groups(assignments):
        if len({assignments[i] for i in group}) > 1:
            blockers.add("unresolved_cross_role_leakage")
    evidence = {
        "exact": [{"image_sha256": records[m[0]].image_sha256, "samples": [records[i].sample_id for i in m]} for m in exact],
        "near": near, "reviews": [r.model_dump(mode="json") for r in policy.duplicate_reviews],
    }
    roles = {*policy.internal_fractions, *(s.role for s in policy.sources if s.role != "internal")}
    return result, _distribution(result, policy.classes, roles), evidence, blockers


def _group_id(records: list[ImageRecord], members: list[int]) -> str:
    return digest_json(sorted(records[i].sample_id for i in members))


def _assign(
    records: list[ImageRecord], groups: list[list[int]], sources: dict[tuple[str, str], Source],
    policy: DatasetPolicy, blockers: set[str],
) -> dict[int, Role]:
    assignments: dict[int, Role] = {}
    internal = []
    for group in groups:
        eligible = [
            i for i in group if records[i].targets.has_known_target
            and records[i].groups.board is not None and records[i].groups.session is not None
        ]
        if not eligible:
            continue
        roles = {sources[records[i].source_id, records[i].source_version].role for i in eligible}
        if len(roles) > 1:
            blockers.add("conflicting_source_roles_in_component")
        elif roles == {"internal"}:
            internal.append(eligible)
        else:
            assignments.update(dict.fromkeys(eligible, roles.pop()))
    if internal:
        active = [role for role in INTERNAL_ROLES if role in policy.internal_fractions]
        labels = (*policy.classes, "other_defect", "normal")
        profiles = [Counter(
            i for member in group for i, positive in enumerate(_positive_labels(records[member], policy.classes)) if positive
        ) for group in internal]
        allocation = allocate_groups([len(g) for g in internal], profiles, [policy.internal_fractions[r] for r in active],
                                     policy.seed, priority_labels=len(labels))
        for group, role_index in zip(internal, allocation, strict=True):
            assignments.update(dict.fromkeys(group, active[role_index]))
        if any(role not in assignments.values() for role in active):
            blockers.add("insufficient_independent_components_for_requested_roles")
    return assignments


def _positive_labels(row: ImageRecord, classes: tuple[str, ...]) -> tuple[bool, ...]:
    return (*(row.targets.classes[name] == "present" for name in classes),
            row.targets.other_defect is True, row.any_defect is False)


def _distribution(records: list[ImageRecord], classes: tuple[str, ...], roles: set[str]) -> dict:
    by_role = defaultdict(list)
    for row in records:
        by_role[row.role or "unassigned"].append(row)
    result = {}
    for role in [*sorted(roles), "unassigned"]:
        rows = by_role[role]
        result[role] = {
            "samples": len(rows), "components": len({row.component for row in rows}),
            "image_targets": dict(Counter(_target_kind(row) for row in rows)),
            "class_states": {name: dict(Counter(row.targets.classes[name] for row in rows)) for name in classes},
            "positive_components": {
                name: len({row.component for row in rows if _positive_labels(row, classes)[i]})
                for i, name in enumerate((*classes, "other_defect", "normal"))
            },
        }
    return result


def _verify_inputs(workspace: Workspace, audit: DatasetAudit) -> None:
    for source in audit.policy.sources:
        path = source_path(workspace, source)
        if source_snapshot(workspace, source) != audit.inputs[path]:
            raise DataError("Image or annotation inputs changed during preparation.")


def source_snapshot(workspace: Workspace, source: Source) -> dict[str, str]:
    root = Workspace(source_path(workspace, source))
    discovery = discover(root, source.input_directories)
    if discovery.folder_issues:
        raise DataError("Source directory layout changed or is ambiguous.")
    return {name: raw_file_sha256(root.path(name)) for pair in discovery.pairs
            for name in (*pair.images, *pair.annotations)}


def audited_images(workspace: Workspace, policy: DatasetPolicy, cache: str | None = None) -> DatasetAudit:
    """Reuse local audit evidence after checking the artifact and every selected source byte."""
    if cache is None:
        return audit_images(workspace, policy)
    if not cache.startswith("data/interim/"):
        raise DataError("Use a Workspace-relative audit cache under data/interim/.")
    settings = policy.model_dump(mode="json")
    if len(policy.internal_fractions) <= 1:
        # Seed cannot affect image allocation with at most one internal role.
        settings.pop("seed")
    identity = {"schema": 1, "adapter": ADAPTER_VERSION, "pillow": version("Pillow"), "policy": settings}
    key = digest_json(identity)
    target = workspace.path(f"{cache}/{key}.json", writable=True)
    if target.exists():
        envelope = json.loads(target.read_bytes())
        payload = envelope["payload"]
        if envelope["sha256"] != digest_json(payload) or payload["identity"] != identity:
            raise DataError("Audit cache fingerprint mismatch. Use a fresh cache directory.")
        inputs = {source_path(workspace, s): source_snapshot(workspace, s) for s in policy.sources}
        relative = {p.relative_to(workspace.root).as_posix(): values for p, values in inputs.items()}
        if relative == payload["inputs"]:
            report = payload["report"]
            report["split_settings"]["seed"] = policy.seed
            return DatasetAudit(policy, [ImageRecord.model_validate_json(line) for line in payload["records"]],
                                report, inputs, cache_reused=True)
    audit = audit_images(workspace, policy)
    if not audit.report["publication_blockers"]:
        _verify_inputs(workspace, audit)
        payload = {
            "identity": identity, "records": [row.model_dump_json() for row in audit.records],
            "report": audit.report,
            "inputs": {p.relative_to(workspace.root).as_posix(): values for p, values in audit.inputs.items()},
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(target, {"sha256": digest_json(payload), "payload": payload})
    return audit


def read_image_revision(workspace: Workspace, revision_id: str) -> tuple[dict, list[ImageRecord]]:
    if len(revision_id) != 64 or any(ch not in "0123456789abcdef" for ch in revision_id):
        raise DataError("Invalid image dataset revision identifier.")
    root = f"data/prepared/{revision_id}"
    revision = json.loads(workspace.path(f"{root}/{REVISION}").read_text(encoding="utf-8"))
    if (not isinstance(revision, dict) or revision.get("revision_id") != revision_id
            or revision.get("schema_version") != SCHEMA_VERSION
            or digest_json({k: v for k, v in revision.items() if k != "revision_id"}) != revision_id):
        raise DataError("Dataset revision identity does not match its metadata.")
    manifest = workspace.path(f"{root}/{MANIFEST}").read_bytes()
    _verify_artifacts(workspace.path(root), revision, manifest)
    records = [ImageRecord.model_validate_json(line) for line in manifest.splitlines()]
    ids = [row.sample_id for row in records]
    if len(records) != revision["record_count"] or ids != sorted(set(ids)):
        raise DataError("Dataset revision record count or sample identities do not match.")
    if any(list(row.targets.classes) != revision["settings"]["classes"] for row in records):
        raise DataError("Dataset manifest classes do not match the revision taxonomy.")
    return revision, records


def _verify_artifacts(root: Path, metadata: dict, manifest: bytes) -> None:
    manifest_sha = hashlib.sha256(manifest).hexdigest()
    if manifest_sha != metadata.get("manifest_sha256") or metadata.get("artifacts") != {
        MANIFEST: manifest_sha, AUDIT: raw_file_sha256(Workspace(root).path(AUDIT)),
    }:
        raise DataError("Dataset revision artifact fingerprint does not match.")


def prepare_images(workspace: Workspace, audit: DatasetAudit, *, dry_run: bool = False) -> dict:
    if audit.report["publication_blockers"]:
        raise DataError("Dataset revision has unresolved audit or split findings.")
    # The JSONL digest is independent of OS newline handling, paths and timestamps.
    manifest = b"".join(row.model_dump_json().encode("utf-8") + b"\n" for row in audit.records)
    manifest_sha = hashlib.sha256(manifest).hexdigest()
    metadata = {
        "schema_version": SCHEMA_VERSION, "adapter_version": ADAPTER_VERSION, "manifest_sha256": manifest_sha,
        "settings": audit.policy.model_dump(mode="json"), "sources": audit.report["sources"],
        "record_count": len(audit.records),
        "grouping": {"linked_fields": ["board", "session"], "missing_group": "unassigned", "allocator": "seeded-group-stratification-v1"},
        "runtime": {"python": python_version(), "pillow": version("Pillow")},
        "artifacts": {MANIFEST: manifest_sha, AUDIT: hashlib.sha256(json_artifact_bytes(audit.report)).hexdigest()},
        "audit_summary": {key: audit.report[key] for key in ("status_counts", "issue_counts", "exclusion_count", "eligible_records")},
    }
    revision_id = digest_json(metadata)
    payload = {**metadata, "revision_id": revision_id}
    destination = workspace.path(f"data/prepared/{revision_id}", writable=True)
    if dry_run:
        _verify_inputs(workspace, audit)
        return {**payload, "dry_run": True}
    if destination.exists():
        _verify_inputs(workspace, audit)
        return read_image_revision(workspace, revision_id)[0]
    with fresh_output(destination, workspace.path("data/raw")) as working:
        with (working / MANIFEST).open("xb") as stream:
            stream.write(manifest)
            stream.flush()
            os.fsync(stream.fileno())
        atomic_write_json(working / AUDIT, audit.report)
        atomic_write_json(working / REVISION, payload)
        _verify_artifacts(working, payload, (working / MANIFEST).read_bytes())
        if (working / REVISION).read_bytes() != json_artifact_bytes(payload):
            raise DataError("Staged dataset metadata does not match the proposed revision.")
        _verify_inputs(workspace, audit)
    return payload
