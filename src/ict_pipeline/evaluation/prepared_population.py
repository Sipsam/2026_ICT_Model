"""Research roles and comparable populations for Architecture D."""

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from ..data.object_dataset import ObjectSample
from ..data.prepared_dataset import CLASSIFICATION_CLASSES, DEFECT_CLASSES, REGION_CLASSES, PreparedDataset
from ..workspace import digest_json
from .contracts import EvaluationError


class Role(StrEnum):
    RESEARCH = "research-validation"
    SELECTION = "selection"
    CALIBRATION = "calibration"
    POLICY = "policy"


class Task(StrEnum):
    CLASSIFICATION = "classification"
    ANOMALY = "anomaly"
    REGION = "inspection_region"
    DEFECT = "defect_aware"


ANOMALY_COHORTS = ("normal_research_validation", "known_defect_evaluation", "other_defect_evaluation")
DEVELOPMENT_ROLES = (Role.SELECTION, Role.CALIBRATION, Role.POLICY)
PARTITION = "sha256-group-mod-3-v1"


def family(task: Task) -> str:
    if task in (Task.CLASSIFICATION, Task.ANOMALY):
        return task.value
    return "detection"


def class_order(task: Task) -> tuple[str, ...]:
    return {
        Task.CLASSIFICATION: CLASSIFICATION_CLASSES, Task.ANOMALY: ("normal", "defect"),
        Task.REGION: REGION_CLASSES, Task.DEFECT: DEFECT_CLASSES,
    }[task]


def group_role(group_id: str) -> Role:
    return DEVELOPMENT_ROLES[int(digest_json([PARTITION, group_id]), 16) % len(DEVELOPMENT_ROLES)]


@dataclass(frozen=True)
class Member:
    source: ObjectSample
    path: Path
    targets: tuple[ObjectSample, ...]
    classes: tuple[int, ...]
    size: tuple[int, int]
    cohort: str | None = None

    def key(self, task: Task) -> str:
        return self.source.image_id if family(task) == "detection" else self.source.object_id


def _size(row: ObjectSample) -> tuple[int, int]:
    x0, y0, x1, y1 = row.crop_xyxy
    return x1 - x0, y1 - y0


def eligible(dataset: PreparedDataset, task: Task) -> tuple[list[Member], dict]:
    rows = []
    pending = 0
    review_only = 0
    if task == Task.CLASSIFICATION:
        for item in dataset.classification_view("validation"):
            rows.append(Member(item.source, item.crop, (item.source,), (item.class_index,), _size(item.source)))
    elif task == Task.ANOMALY:
        # Reuse the training adapter's eligibility checks and manifest order per cohort.
        from ..models.anomaly.data import _samples

        for cohort in ANOMALY_COHORTS:
            for item in _samples(dataset, cohort, "validation", "normal" if cohort == ANOMALY_COHORTS[0] else "defect"):
                source = item.source
                rows.append(Member(source, item.crop, (source,), (int(source.object_state == "defect"),),
                                   _size(source), cohort))
    else:
        review_only = sum(all(row.disposition == "review" for row in objects)
                          for objects in dataset._images.values() if objects[0].draft_split == "validation")
        for image in dataset.detection_view("validation", task):
            if image.pending:
                pending += 1
                continue
            rows.append(Member(image.targets[0].source, image.image, tuple(t.source for t in image.targets),
                               tuple(t.category_index for t in image.targets), image.size))
    return rows, {
        "eligible": statistics(rows, task),
        "mixed_pending_images_excluded": pending,
        "review_only_images_outside_detection_view": review_only,
        "detection_view_images_before_pending_exclusion": len(rows) + pending if family(task) == "detection" else None,
        "limitations": [
            "PreparedDataset research roles are already exposed development data.",
            "Groups preserve known source and duplicate relationships. Production independence is unverified.",
            *({
                "detection": ["Review-only and mixed pending images are excluded. Background is unverified.",
                              "A prediction on an unannotated region may count as a false positive."],
                "classification": ["Known-class closed set. Other defects are excluded."],
                "anomaly": ["Supplier normal is unverified. Other defect is a research cohort.",
                            "No pixel-level ground truth. No verified normal, unseen or out-of-domain evaluation."],
            }[family(task)]),
        ],
    }


def selection_groups(rows: list[Member], task: Task, contract: dict) -> set[str]:
    """Reconstruct checkpoint-selection exposure from the ordered, fingerprinted training cohorts."""
    records = contract["cohorts"]

    def verified(items: list[Member], record: dict, field: str, key) -> list[Member]:
        count = record[field]
        if type(count) is not int or not 0 <= count <= len(items):
            raise EvaluationError("Training Validation count disagrees with the prepared view.")
        selected = items[:count]
        if digest_json([key(row) for row in selected]) != record["fingerprint"]:
            raise EvaluationError("Cannot verify the training Validation membership.")
        return selected

    if task == Task.ANOMALY:
        selected = []
        for cohort in ANOMALY_COHORTS:
            selected.extend(verified([row for row in rows if row.cohort == cohort], records[cohort],
                                     "selected", lambda row: row.source.object_id))
        for cohort in ("unseen_defect_evaluation", "out_of_domain_evaluation"):
            verified([], records[cohort], "selected", lambda row: row.source.object_id)
    elif task == Task.CLASSIFICATION:
        selected = verified(rows, records["validation"], "objects", lambda row: row.source.object_id)
    else:
        selected = verified(rows, records["validation"], "images", lambda row: [
            row.source.image_id, row.source.group_id, "validation", row.source.provider_split,
            [target.object_id for target in row.targets],
        ])
    return {row.source.group_id for row in selected}


def population(rows: list[Member], task: Task, role: Role, exposed: set[str]) -> tuple[list[Member], dict]:
    assigned = [row for row in rows if role == Role.RESEARCH or group_role(row.source.group_id) == role]
    selected = [row for row in assigned if role not in (Role.CALIBRATION, Role.POLICY) or
                row.source.group_id not in exposed]
    selected.sort(key=lambda row: row.key(task))
    ids = [row.key(task) for row in selected]
    if len(set(ids)) != len(ids):
        raise EvaluationError("Evaluation members must have unique identities.")
    return selected, {
        **statistics(selected, task),
        "fingerprint": digest_json([[row.key(task), row.source.image_id, row.source.group_id] for row in selected]),
        "group_fingerprint": digest_json(sorted({row.source.group_id for row in selected})),
        "partition": PARTITION if role != Role.RESEARCH else None,
        "assigned_groups": len({row.source.group_id for row in assigned}),
        "checkpoint_selection_groups": len(exposed),
        "checkpoint_selection_overlap_groups": len({row.source.group_id for row in selected} & exposed),
        "checkpoint_selection_groups_excluded": len({row.source.group_id for row in assigned} & exposed)
        if role in (Role.CALIBRATION, Role.POLICY) else 0,
    }


def statistics(rows: list[Member], task: Task) -> dict:
    order = class_order(task)
    classes = Counter(order[index] for row in rows for index in row.classes)
    targets = [target for row in rows for target in row.targets]
    return {
        "samples": len(rows), "objects": len(targets),
        "source_images": len({row.source.image_id for row in rows}),
        "groups": len({row.source.group_id for row in rows}),
        "supplier_split_images": dict(Counter(split for _, split in {
            (row.source.image_id, row.source.provider_split) for row in rows
        })),
        "target_classes": {name: classes[name] for name in order},
        "missing_target_classes": [name for name in order if not classes[name]],
        "conditions": dict(Counter(row.object_state for row in targets)),
        "defect_families": dict(Counter(
            (row.family_target or "other_defect") for row in targets if row.object_state == "defect"
        )),
        "cohorts": dict(Counter(row.cohort for row in rows if row.cohort is not None)),
    }
