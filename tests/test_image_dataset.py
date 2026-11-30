"""Synthetic image-only revision and CLI acceptance checks."""

import json
from io import BytesIO

import pytest
from PIL import Image
from typer.testing import CliRunner

from ict_pipeline.cli import app
from ict_pipeline.data import image_dataset
from ict_pipeline.data.aihub_images import _decode
from ict_pipeline.data.image_contracts import DatasetPolicy
from ict_pipeline.data.image_dataset import audit_images, prepare_images, read_image_revision
from ict_pipeline.data.model import DataError
from ict_pipeline.data.object_dataset import ObjectSample
from ict_pipeline.data.preprocessing.common import raw_file_sha256
from ict_pipeline.workspace import Workspace, digest_json, fingerprint_path


def policy(*, roles=None, releases=None):
    return {
        "schema_version": 1, "label_policy_version": "fixture-v1", "seed": 27,
        "sources": [
            {"source_id": source, "source_version": "fixture", "origin": "Synthetic drawings",
             "usage": "Local fixture only", "role": role}
            for source, role in (releases or [("aihub-71900", "internal")])
        ],
        "internal_fractions": roles if roles is not None else {"train": 1},
        "classes": ["short", "cold_solder", "misalignment", "missing_component", "tombstone"],
        "near_hamming": 0, "near_mae": 0,
        "sample_reviews": {},
    }


def sample(
    root, stem, color, categories=(23,), *, source="aihub-71900", split="train", state="defect",
    box=(2, 3, 8, 6), board=None, session=None, label=True, missing_groups=False,
):
    release = root / "data" / "raw" / source / "fixture"
    image = release / f"{split}_images_soldering_{state}_cold_solder" / f"{stem}.PNG"
    annotation = release / f"{split}_annotations_soldering_{state}_cold_solder" / f"{stem}.json"
    image.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), color).save(image)
    meta = {"id": 1, "file_name": image.name, "width": 32, "height": 24, "inspection_view": "top"}
    if not missing_groups:
        meta.update(board_id=board or f"board-{stem}", session_id=session or f"session-{stem}", product_id="product-x")
    if label:
        annotation.parent.mkdir(parents=True, exist_ok=True)
        annotation.write_text(json.dumps({
            "images": [meta], "annotations": [
                {"image_id": 1, "category_id": category, "bbox": box} for category in categories
            ],
            "sensor_data": [{"image_id": -72, "sensor_sequence": [{"defect_detected": 0}]}],
        }), encoding="utf-8")
    sample_id = digest_json([source, "fixture", image.relative_to(release).as_posix()])
    return sample_id, image, annotation


def review(config, item, **decision):
    sample_id, image, annotation = item
    if annotation.exists():
        document = json.loads(annotation.read_text())
        evidence = digest_json({key: document[key] for key in ("images", "annotations")})
    else:
        evidence = None
    config["sample_reviews"][sample_id] = {
        "image_sha256": raw_file_sha256(image),
        "annotation_evidence_sha256": evidence,
        "reason": "Synthetic review evidence", **decision,
    }


def audit(workspace, config):
    return audit_images(workspace, DatasetPolicy.model_validate_json(json.dumps(config)))


def test_component_crop_draft_cli_keeps_mixed_objects_and_near_images_together(tmp_path):
    mixed = sample(tmp_path, "SD_NOR_CC_A_20251125-120000_00001", (20, 20, 20), (7, 23, 17, 1), state="normal")
    near = sample(tmp_path, "near", (21, 21, 21), (23,))
    separate = sample(tmp_path, "separate", (125, 100, 130), (24, 8, 24))
    doc = json.loads(separate[2].read_bytes())
    doc["annotations"][2]["bbox"] = [500, 0, 10, 10]
    separate[2].write_text(json.dumps(doc), encoding="utf-8")
    config = policy()
    config["near_mae"] = 2
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    raw = tmp_path / "data" / "raw"
    before = fingerprint_path(raw)
    result = CliRunner().invoke(app, ["--workspace", str(tmp_path), "data", "prepare-objects",
                                       "--policy", str(path), "--out", "data/interim/draft"])
    assert result.exit_code == 0, result.output
    draft = tmp_path / "data" / "interim" / "draft"
    summary = json.loads(result.stdout)
    assert summary["disposition"] == {"target": 5, "ignored": 2, "review": 1}
    assert summary["review_reasons"] == {"invalid_bbox": 1}
    records = [ObjectSample.model_validate_json(line) for line in (draft / "objects.jsonl").read_bytes().splitlines()]
    local = [r for r in records if r.image_id == mixed[0]]
    assert len(local) == 4
    assert {r.binary_target for r in local} == {None, 0, 1}
    assert {r.object_state for r in local if r.disposition == "ignored"} == {"normal", "defect"}
    assert {r.filename_date for r in local} == {"20251125"}
    assert len({(r.group_id, r.draft_split) for r in records if r.image_id in {mixed[0], near[0]}}) == 1
    assert len({r.draft_split for r in records}) == 2
    for record in records:
        if record.disposition == "review":
            assert record.crop is None and record.binary_target is None
        else:
            with Image.open(draft / record.crop) as crop:
                assert crop.mode == "RGB" and crop.size == (8, 6)
            assert raw_file_sha256(draft / record.crop) == record.crop_sha256
    assert fingerprint_path(raw) == before
    assert not (tmp_path / "data" / "prepared").exists()


def test_separate_supplier_split_directories_share_duplicate_audit(tmp_path):
    _, train, train_label = sample(tmp_path, "train", "red", split="train")
    _, val, val_label = sample(tmp_path, "val", "red", split="validation")
    source = train.parents[1]
    for name, image, label in (("training-main", train, train_label), ("validation-main", val, val_label)):
        target = source / name / "original"
        target.mkdir(parents=True)
        for folder in (image.parent, label.parent):
            folder.rename(target / folder.name)
    config = policy()
    config["sources"][0]["input_directories"] = ["training-main/original", "validation-main/original"]
    before = fingerprint_path(source)
    observed = audit(Workspace(tmp_path), config)
    assert {row.provider_split for row in observed.records} == {"train", "validation"}
    assert len({row.component for row in observed.records}) == 1
    assert len(observed.report["duplicates"]["exact"]) == 1
    assert {row.image.split("/")[0] for row in observed.records} == {"training-main", "validation-main"}
    assert prepare_images(Workspace(tmp_path), observed, dry_run=True)["dry_run"]
    assert fingerprint_path(source) == before
    config["sources"][0]["input_directories"].append("training-main")
    with pytest.raises(DataError, match="disjoint"):
        audit(Workspace(tmp_path), config)


def test_cli_reuses_audit_and_crops_across_policy_changes(tmp_path, monkeypatch):
    from ict_pipeline.data import aihub_images

    items = [sample(tmp_path, "first", "red", (23, 7)), sample(tmp_path, "second", "yellow", (24, 8)),
             sample(tmp_path, "third", "blue", (25, 9))]
    config = policy()
    path = tmp_path / "policy.json"
    client = CliRunner()
    cmd = ["--workspace", str(tmp_path), "data"]
    cache = "data/interim/cache"
    first = "data/interim/first"
    second = "data/interim/second"
    decode = aihub_images._decode
    calls = []

    def counted(data):
        calls.append(1)
        return decode(data)

    monkeypatch.setattr(aihub_images, "_decode", counted)

    def run(action, *options):
        path.write_text(json.dumps(config), encoding="utf-8")
        result = client.invoke(app, [*cmd, action, "--policy", str(path), "--audit-cache", cache, *options])
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)

    assert not run("audit")["audit_cache_reused"]
    assert len(calls) == 3
    prepared = run("prepare-objects", "--out", first)
    assert prepared["audit_cache_reused"] and prepared["crops_created"] == 6
    assert len(calls) == 3
    assert run("prepare-objects", "--out", first)["crops_reused"] == 6
    config["seed"] = 91
    prepared = run("prepare-objects", "--out", second, "--reuse-crops", first)
    assert prepared["audit_cache_reused"] and prepared["crops_created"] == 0 and prepared["crops_reused"] == 6
    assert not list((tmp_path / second / "crops").iterdir())
    assert len(calls) == 3
    # One changed crop invalidates the source audit and can reuse the other five.
    _, _, ann = items[0]
    doc = json.loads(ann.read_bytes())
    doc["annotations"][0]["bbox"] = [2, 3, 10, 6]
    ann.write_text(json.dumps(doc), encoding="utf-8")
    prepared = run("prepare-objects", "--out", "data/interim/changed", "--reuse-crops", second)
    assert not prepared["audit_cache_reused"] and prepared["crops_created"] == 1 and prepared["crops_reused"] == 5
    assert len(calls) == 6
    assert (tmp_path / first / "draft.json").is_file()
    config["defect_categories"] = {"23": "misalignment", "24": "cold_solder", "25": "short",
                                  "27": "missing_component", "30": "tombstone"}
    prepared = run("prepare-objects", "--out", "data/interim/relabeled",
                   "--reuse-crops", "data/interim/changed")
    assert not prepared["audit_cache_reused"] and prepared["crops_created"] == 0
    manifest = tmp_path / "data/interim/relabeled/objects.jsonl"
    assert {json.loads(line)["family_target"] for line in manifest.read_bytes().splitlines()
            if json.loads(line)["source_category"] == 23} == {"misalignment"}


def test_existing_draft_rejects_missing_crop_without_rebuilding(tmp_path):
    sample(tmp_path, "first", "red")
    sample(tmp_path, "second", "blue")
    from ict_pipeline.data.object_dataset import prepare_objects

    workspace = Workspace(tmp_path)
    config = DatasetPolicy.model_validate_json(json.dumps(policy()))
    relative = "data/interim/draft"
    prepare_objects(workspace, config, relative, 0.2)
    crop = next((tmp_path / relative / "crops").iterdir())
    crop.write_bytes(b"bad crop")
    with pytest.raises(DataError, match="fingerprint"):
        prepare_objects(workspace, config, relative, 0.2)
    assert crop.read_bytes() == b"bad crop"


@pytest.mark.parametrize("format", ["JPEG", "PNG"])
def test_decode_single_frame(format):
    raw = BytesIO()
    exif = Image.Exif()
    exif[274] = 1
    Image.new("RGB", (32, 24)).save(raw, format=format, exif=exif)
    assert _decode(raw.getvalue())[0] == (32, 24)


@pytest.mark.parametrize(
    ("format", "option", "reason"),
    [
        ("PNG", "animated", "unsupported_multiframe_image"),
        ("JPEG", "oriented", "unverified_exif_orientation"),
        ("BMP", None, "unsupported_image_format"),
        ("JPEG", "damaged", "image_decode_error"),
    ],
)
def test_decode_rejects_unsupported_image(format, option, reason):
    raw = BytesIO()
    image = Image.new("RGB", (32, 24))
    options = {}
    if option == "animated":
        options = {"save_all": True, "append_images": [Image.new("RGB", image.size, "red")]}
    if option == "oriented":
        exif = Image.Exif()
        exif[274] = 6
        options = {"exif": exif}
    image.save(raw, format=format, **options)
    data = raw.getvalue()[:20] if option == "damaged" else raw.getvalue()
    with pytest.raises(ValueError, match=f"^{reason}$"):
        _decode(data)


def test_native_soldering_folders_preserve_scope_and_labels(tmp_path):
    config = policy()
    _, image, annotation = sample(tmp_path, "SD_NOR_NM_A_20250807-090104_00001", "red", (1, 17),
                                  split="validation", state="normal")
    image.parent.rename(image.parent.parent / "VS_이미지데이터_납땜공정_정상_1.미납")
    annotation.parent.rename(annotation.parent.parent / "VL_납땜공정_정상_1.미납")
    _, image, annotation = sample(tmp_path, "SD_DEF_WM_A_20250807-090104_00002", "blue", (23, 26), split="validation")
    annotation_data = json.loads(annotation.read_bytes())
    annotation_data["categories"] = [
        {"id": 23, "name": "불량_냉납"}, {"id": 26, "name": "불량_오삽"},
    ]
    annotation.write_text(json.dumps(annotation_data), encoding="utf-8")
    image.parent.rename(image.parent.parent / "VS_이미지데이터_납땜공정_불량_5.오삽")
    label_dir = annotation.parent.parent / "VL_납땜공정_불량_5.오삽"
    annotation.parent.rename(label_dir)
    workspace = Workspace(tmp_path)
    before = fingerprint_path(image.parents[1])
    result = audit(workspace, config)
    assert len(result.records) == 2
    assert result.report["publication_blockers"] == []
    assert all(row.provider_split == "validation" and row.source_version == "fixture" for row in result.records)
    held = next(row for row in result.records if row.review_status == "held")
    assert held.source_categories == (1, 17) and held.any_defect is None and not held.boxes
    positive = next(row for row in result.records if row.review_status == "source_labeled")
    assert positive.targets.classes["cold_solder"] == "present"
    assert positive.targets.other_defect is True and positive.any_defect is True
    assert fingerprint_path(image.parents[1]) == before
    annotation_data["categories"][1]["name"] = "정상_오삽"
    (label_dir / annotation.name).write_text(json.dumps(annotation_data), encoding="utf-8")
    assert audit(workspace, config).report["issue_counts"]["source_category_name_mismatch"] == 1


def test_native_folder_issues_block_publication(tmp_path):
    _, image, _ = sample(tmp_path, "fixture", "red", split="validation")
    release = image.parents[1]
    bad = release / "VL_납땜공정_불량_99.오삽"
    bad.mkdir()
    alias = release / "VS_이미지데이터_납땜공정_불량_2.냉납"
    alias.mkdir()
    inspected = audit(Workspace(tmp_path), policy())
    assert inspected.report["publication_blockers"] == ["ambiguous_source_folder", "unrecognized_source_folder"]
    assert any(i.get("folder") == bad.name for i in inspected.report["issues"])
    assert not inspected.report["exclusion_count"]


def test_image_only_cli_label_contract_and_revision(tmp_path, monkeypatch):
    monkeypatch.delenv("ICT_WORKSPACE", raising=False)
    workspace = Workspace(tmp_path)
    config = policy()
    normal = sample(tmp_path, "normal", "black", (7,), state="normal")
    review(config, normal, targets={"classes": dict.fromkeys(reversed(config["classes"]), "absent"),
                                   "other_defect": False}, bbox_scope="complete")
    incomplete = sample(tmp_path, "incomplete", "white", (7,), state="normal")
    single = sample(tmp_path, "single", "red", box=(30, 20, 2.008, 4.008))
    multi = sample(tmp_path, "multiple", "blue", (7, 23, 25))
    other = sample(tmp_path, "other", "green", (17,), box=None)
    unlabeled = sample(tmp_path, "unlabeled", "orange", label=False)
    held = sample(tmp_path, "held", "brown")
    review(config, held, status="held")
    source = tmp_path / "data" / "raw"
    before = fingerprint_path(source)
    settings = tmp_path / "settings.yaml"
    settings.write_text(f"workspace: {json.dumps(str(tmp_path))}\nresources:\n  device: cpu\n", encoding="utf-8")
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    command = ["--config", str(settings), "data"]
    runner = CliRunner()
    result = runner.invoke(app, [*command, "audit", "--policy", str(path)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert not result.stderr
    assert report["target_counts"] == {"normal": 1, "defective": 3, "unknown": 3}
    assert report["issue_counts"]["missing_annotation"] == 1
    assert report["issue_counts"]["normal_requires_image_level_review"] == 1
    assert report["eligible_records"] == 4
    assert any(item["review_reason"] for item in report["issues"] if item["sample_id"] == held[0])

    command.extend(["prepare", "--policy", str(path)])
    result = runner.invoke(app, [*command, "--dry-run"])
    assert result.exit_code == 0, result.output
    preview = json.loads(result.stdout)
    assert preview["dry_run"]
    assert not (tmp_path / "data" / "prepared").exists()
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
    assert not result.stderr
    metadata = json.loads(result.stdout)
    assert metadata["revision_id"] == preview["revision_id"]
    revision, records = read_image_revision(workspace, metadata["revision_id"])
    assert revision == metadata
    records = {row.sample_id: row for row in records}
    assert revision["settings"]["classes"] == config["classes"]
    assert list(records[normal[0]].targets.classes) == config["classes"]
    assert records[normal[0]].any_defect is False
    assert records[normal[0]].boxes == ()
    assert records[normal[0]].bbox_scope == "complete"
    assert records[single[0]].view == "top"
    assert records[single[0]].boxes[0].xyxy == (30, 20, 32, 24)
    assert records[single[0]].bbox_scope == "partial"
    assert records[single[0]].targets.classes["short"] == "unknown"
    assert {cls for cls, state in records[multi[0]].targets.classes.items() if state == "present"} == {"short", "cold_solder"}
    assert records[other[0]].targets.other_defect is True
    assert records[other[0]].any_defect is True and not records[other[0]].boxes
    for item in (incomplete, unlabeled, held):
        assert records[item[0]].any_defect is None and records[item[0]].role is None
    destination = tmp_path / "data" / "prepared" / revision["revision_id"]
    assert raw_file_sha256(destination / "manifest.jsonl") == revision["manifest_sha256"]
    assert raw_file_sha256(destination / "audit.json") == revision["artifacts"]["audit.json"]
    published = fingerprint_path(destination)
    again = runner.invoke(app, command)
    assert again.exit_code == 0 and json.loads(again.stdout) == metadata
    assert fingerprint_path(destination) == published
    assert fingerprint_path(source) == before
    assert {path.name for path in destination.iterdir()} == {"manifest.jsonl", "audit.json", "revision.json"}
    with (destination / "manifest.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(DataError, match="fingerprint"):
        read_image_revision(workspace, metadata["revision_id"])


def test_invalid_data_and_unverified_groups(tmp_path):
    config = policy()
    valid = sample(tmp_path, "valid", "black")
    corrupt = sample(tmp_path, "corrupt", "red")
    corrupt[1].write_bytes(b"broken JPEG")
    wrong_bbox = sample(tmp_path, "bbox", "blue", box=(2, 3, 50, 6))
    unknown_category = sample(tmp_path, "category", "pink", (999,))
    wrong_size = sample(tmp_path, "size", "green")
    wrong_size[2].write_text(wrong_size[2].read_text().replace('"width": 32', '"width": 99'), encoding="utf-8")
    missing = sample(tmp_path, "missing", "white")
    missing[1].unlink()
    malformed = sample(tmp_path, "malformed", "yellow")
    malformed[2].write_text("{", encoding="utf-8")
    unverified = sample(tmp_path, "unverified", "orange", missing_groups=True)
    invalid_group = sample(tmp_path, "invalid_group", "cyan")
    invalid_group[2].write_text(invalid_group[2].read_text().replace('"board-invalid_group"', 'false'), encoding="utf-8")
    mismatch = sample(tmp_path, "mismatch", "silver")
    mismatch[2].write_text(mismatch[2].read_text().replace("mismatch.PNG", "other.PNG"), encoding="utf-8")

    workspace = Workspace(tmp_path)
    inspected = audit(workspace, config)
    assert not inspected.report["publication_blockers"]
    reasons = inspected.report["issue_counts"]
    for issue in ("image_decode_error", "invalid_bbox", "unmapped_category", "image_size_mismatch", "missing_image",
                  "invalid_json", "unverified_group_membership", "invalid_group_metadata", "image_label_mismatch"):
        assert issue in reasons
    assert inspected.report["exclusion_count"] == 7
    roles = {row.sample_id: row.role for row in inspected.records}
    assert roles[valid[0]] == "train"
    assert roles[unverified[0]] is None
    for item in (wrong_bbox, wrong_size, unknown_category, malformed, mismatch):
        row = next(record for record in inspected.records if record.sample_id == item[0])
        assert row.review_status == "excluded" and row.any_defect is None and row.boxes == ()
    prepare_images(workspace, inspected)
    # Adding another extension for the same stem is ambiguous, even with identical content.
    valid[1].with_suffix(".jpg").write_bytes(valid[1].read_bytes())
    inspected = audit(workspace, config)
    assert "ambiguous_image_label_mapping" in inspected.report["publication_blockers"]


def test_transitive_groups_all_roles_and_cross_source_exact_duplicate(tmp_path):
    roles = dict.fromkeys(("train", "selection", "calibration", "policy", "internal_test"), 0.2)
    releases = [("aihub-71900", "internal"), ("development", "external_development"), ("external", "external_test")]
    config = policy(roles=roles, releases=releases)
    left = sample(tmp_path, "left", "red", board="board-shared", session="session-a")
    bridge = sample(tmp_path, "bridge", "blue", board="board-shared", session="session-b", split="validation")
    right = sample(tmp_path, "right", "cyan", board="board-other", session="session-b")
    exact = sample(tmp_path, "exact", "red", split="validation")
    for index in range(4):
        sample(tmp_path, f"independent-{index}", (10 + index * 13, 40, 50))
    sample(tmp_path, "external-dev", "silver", source="development")
    external = sample(tmp_path, "external-test", "yellow", source="external")
    workspace = Workspace(tmp_path)
    inspected = audit(workspace, config)
    assert not inspected.report["publication_blockers"]
    rows = {row.sample_id: row for row in inspected.records}
    connected = [rows[item[0]] for item in (left, bridge, right, exact)]
    assert len({row.component for row in connected}) == len({row.role for row in connected}) == 1
    assert connected[0].duplicate_group == connected[3].duplicate_group is not None
    assert connected[0].provider_split != connected[3].provider_split
    assert {row.role for row in rows.values()} == {*roles, "external_development", "external_test"}
    for row in rows.values():
        if row.role in ("selection", "calibration", "policy"):
            assert row.split == "internal_validation"
    assert audit(workspace, config).records == inspected.records
    external[1].write_bytes(left[1].read_bytes())
    conflict = audit(workspace, config)
    assert "conflicting_source_roles_in_component" in conflict.report["publication_blockers"]
    assert len(conflict.report["duplicates"]["exact"][0]["samples"]) == 3
    with pytest.raises(DataError, match="unresolved"):
        prepare_images(workspace, conflict)
    assert not (tmp_path / "data" / "prepared").exists()


def test_near_duplicate_pending_confirmed_and_distinct(tmp_path):
    config = policy(releases=[("aihub-71900", "internal"), ("external", "external_test")])
    config["near_mae"] = 2
    first = sample(tmp_path, "first", (70, 80, 90))
    second = sample(tmp_path, "second", (71, 81, 91), source="external")
    workspace = Workspace(tmp_path)
    inspected = audit(workspace, config)
    assert inspected.report["duplicates"]["near"][0]["decision"] == "pending"
    assert "unresolved_cross_role_leakage" in inspected.report["publication_blockers"]
    config["duplicate_reviews"] = [{
        "images": [raw_file_sha256(first[1]), raw_file_sha256(second[1])],
        "decision": "distinct", "reason": "Fixture represents different boards.",
    }]
    inspected = audit(workspace, config)
    assert not inspected.report["publication_blockers"]
    assert inspected.report["duplicates"]["near"][0]["decision"] == "distinct"
    config["duplicate_reviews"][0]["decision"] = "same"
    inspected = audit(workspace, config)
    assert "conflicting_source_roles_in_component" in inspected.report["publication_blockers"]
    assert len({row.component for row in inspected.records}) == 1
    assert len({row.duplicate_group for row in inspected.records}) == 1


def test_input_recheck_and_failed_publication(tmp_path, monkeypatch):
    item = sample(tmp_path, "one", "blue")
    workspace = Workspace(tmp_path)
    config = policy()
    inspected = audit(workspace, config)
    before = fingerprint_path(item[1].parents[1])
    original_write = image_dataset.atomic_write_json

    def fail_revision(target, payload):
        if target.name == "revision.json":
            raise OSError("synthetic interrupted publication")
        original_write(target, payload)

    monkeypatch.setattr(image_dataset, "atomic_write_json", fail_revision)
    with pytest.raises(OSError, match="interrupted"):
        prepare_images(workspace, inspected)
    prepared = tmp_path / "data" / "prepared"
    assert not list(prepared.iterdir())
    assert fingerprint_path(item[1].parents[1]) == before
    monkeypatch.setattr(image_dataset, "atomic_write_json", original_write)
    item[2].write_bytes(item[2].read_bytes() + b" ")
    with pytest.raises(DataError, match="changed"):
        prepare_images(workspace, inspected)
    assert not list(prepared.iterdir())
    result = prepare_images(workspace, audit(workspace, config))
    assert read_image_revision(workspace, result["revision_id"])[0] == result


def test_normal_only_and_unlabeled_only_cohorts(tmp_path):
    config = policy()
    item = sample(tmp_path, "normal", "blue", (7,), state="normal")
    workspace = Workspace(tmp_path)
    unlabeled = audit(workspace, config)
    assert unlabeled.report["eligible_records"] == 0
    assert unlabeled.report["target_counts"] == {"unknown": 1}
    first = prepare_images(workspace, unlabeled)
    review(config, item, targets={"classes": dict.fromkeys(config["classes"], "absent"), "other_defect": False},
           bbox_scope="complete")
    normal = audit(workspace, config)
    assert normal.report["eligible_records"] == 1
    assert normal.report["target_counts"] == {"normal": 1}
    second = prepare_images(workspace, normal)
    assert first["revision_id"] != second["revision_id"]
    # Sensor values and sensor file presence cannot invalidate the image review.
    document = json.loads(item[2].read_text())
    document["sensor_data"] = {"invalid_timestamp": [], "image_id": "changed"}
    item[2].write_text(json.dumps(document), encoding="utf-8")
    sensor_dir = item[1].parents[1] / "train_sensors_soldering_normal_cold_solder"
    sensor_dir.mkdir()
    (sensor_dir / "unreadable.xlsx").write_bytes(b"invalid spreadsheet")
    sensor_changed = audit(workspace, config)
    assert not sensor_changed.report["publication_blockers"]
    assert sensor_changed.records[0].targets == normal.records[0].targets
    assert sensor_changed.records[0].role == normal.records[0].role == "train"
    assert sensor_changed.records[0].annotation_sha256 != normal.records[0].annotation_sha256
    document["images"][0]["width"] = 99
    item[2].write_text(json.dumps(document), encoding="utf-8")
    stale = audit(workspace, config)
    assert "stale_sample_review" in stale.report["publication_blockers"]


def test_partial_negative_targets_remain_known(tmp_path):
    config = policy()
    item = sample(tmp_path, "partial", "silver", (7,), state="normal")
    classes = dict.fromkeys(config["classes"], "unknown")
    classes["short"] = "absent"
    review(config, item, targets={"classes": classes, "other_defect": None})
    inspected = audit(Workspace(tmp_path), config)
    record = inspected.records[0]
    assert record.any_defect is None and record.role == "train"
    assert record.targets.classes["short"] == "absent"
    assert record.targets.classes["cold_solder"] == "unknown"


def test_cli_errors_and_cpu_dependency_boundary(tmp_path, monkeypatch):
    from builtins import __import__ as real_import

    def image_import(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "torchvision", "ultralytics", "openpyxl"}:
            pytest.fail(f"Unexpected model or spreadsheet dependency: {name}")
        return real_import(name, *args, **kwargs)

    config = policy()
    sample(tmp_path, "fixture", "blue")
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("ICT_WORKSPACE", str(tmp_path))
    monkeypatch.setattr("builtins.__import__", image_import)
    runner = CliRunner()
    result = runner.invoke(app, ["data", "prepare", "--policy", str(path)])
    assert result.exit_code == 0, result.output
    config["sources"][0]["path"] = "data/extracted"
    path.write_text(json.dumps(config), encoding="utf-8")
    result = runner.invoke(app, ["data", "prepare", "--policy", str(path)])
    assert result.exit_code == 1 and "raw release" in result.stderr and not result.stdout
    path.write_text("{}", encoding="utf-8")
    result = runner.invoke(app, ["data", "audit", "--policy", str(path)])
    assert result.exit_code == 2 and "configuration" in result.stderr and not result.stdout


def test_architecture_d_views_share_source_geometry_and_research_roles(tmp_path):
    from ict_pipeline.data.object_dataset import prepare_objects
    from ict_pipeline.data.prepared_dataset import CLASSIFICATION_CLASSES, DEFECT_CLASSES, PreparedDataset

    mixed = sample(tmp_path, "mixed", (15, 15, 15), (7, 23, 24, 25, 27, 30, 17, 1), box=(2.2, 3, 8, 6))
    near = sample(tmp_path, "near", (16, 16, 16), (7, 23), split="validation")
    separate = sample(tmp_path, "separate", (125, 100, 130), (8, 17, 24, 24))
    doc = json.loads(separate[2].read_bytes())
    doc["annotations"][3]["bbox"] = [500, 0, 10, 10]
    doc["annotations"][1].update(id=42, bbox=[24, 3, 8.005, 6])
    separate[2].write_text(json.dumps(doc), encoding="utf-8")
    cfg = policy()
    cfg["near_mae"] = 2
    dataset_policy = DatasetPolicy.model_validate_json(json.dumps(cfg))
    workspace = Workspace(tmp_path)
    owner, derived = "data/interim/owner", "data/interim/derived"
    prepare_objects(workspace, dataset_policy, owner, 0.2)
    prepare_objects(workspace, dataset_policy, derived, 0.2, reuse_crops=owner)
    raw_before = fingerprint_path(tmp_path / "data/raw")
    interim_before = fingerprint_path(tmp_path / "data/interim")

    data = PreparedDataset(workspace, derived)
    assert data.identity != PreparedDataset(workspace, owner).identity
    region = data.detection_image(mixed[0])
    detection = data.detection_image(mixed[0], "defect_aware")
    assert detection.image == mixed[1] and detection.size == (32, 24)
    assert all(t.category_index == 0 for t in region.targets)
    assert [DEFECT_CLASSES[t.category_index] for t in detection.targets] == [
        "normal", "cold_solder", "misalignment", "short", "missing", "tombstone", "other_defect", "normal",
    ]
    assert detection.targets[0].original_xywh == (2.2, 3, 8, 6)
    assert detection.targets[0].xyxy == (2.2, 3, 10.2, 9)
    with_pending = data.detection_image(separate[0])
    assert len(with_pending.targets) == 3 and len(with_pending.pending) == 1
    edge = with_pending.targets[1]
    assert edge.original_xywh == (24, 3, 8.005, 6) and edge.xyxy == (24, 3, 32, 9)
    assert edge.annotation_id == 42 and edge.source.annotation_index == 1
    assert with_pending.background_verified is False
    assert len(list(data.overlapping_annotations(mixed[0]))) == 28
    assert detection.targets[0].source.group_id == data.detection_image(near[0]).targets[0].source.group_id
    assert detection.targets[0].source.draft_split == data.detection_image(near[0]).targets[0].source.draft_split
    assert detection.targets[0].source.provider_split != data.detection_image(near[0]).targets[0].source.provider_split
    assert {img.image_id for img in data.detection_view(detection.targets[0].source.draft_split)} == {mixed[0], near[0]}

    classifier = [obj for split in ("train", "validation") for obj in data.classification_view(split)]
    local = [obj for obj in classifier if obj.source.image_id == mixed[0]]
    assert [CLASSIFICATION_CLASSES[obj.class_index] for obj in local] == list(CLASSIFICATION_CLASSES)
    assert local[4].source.family_target == "missing_component"
    assert all(obj.crop.parent == tmp_path / owner / "crops" for obj in classifier)
    normals = list(data.anomaly_view("supplier_normal_research_training"))
    assert normals and all(row.object_state == "normal" and row.draft_split == "train" for row, _ in normals)
    for cohort, expected in (("known_defect_evaluation", True), ("other_defect_evaluation", False)):
        found = list(data.anomaly_view(cohort))
        assert found
        assert all(row.object_state == "defect" and row.draft_split == "validation" and
                   (row.family_target is not None) == expected and crop is not None for row, crop in found)
    assert list(data.anomaly_view("pending_review")) == [(with_pending.pending[0], None)]
    for cohort in ("verified_normal_training", "unseen_defect_evaluation", "out_of_domain_evaluation"):
        assert list(data.anomaly_view(cohort)) == []

    result = CliRunner().invoke(app, ["--workspace", str(tmp_path), "data", "inspect-views", "--draft", derived,
                                     "--sample", "3", "--expected-id", data.identity])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert summary["official_evaluation_roles"] == []
    assert summary["detection"]["objects"] == 13 and summary["classification"]["objects"] == 10
    assert summary["crops_owned_by_prior_drafts"] == 13
    assert summary["sample_verification"] == {"images": 3, "annotations": 3, "crops": 13, "detection_images": 3}
    assert fingerprint_path(tmp_path / "data/raw") == raw_before
    assert fingerprint_path(tmp_path / "data/interim") == interim_before
    with pytest.raises(DataError, match="identity mismatch"):
        PreparedDataset(workspace, derived, expected_identity="different")

    source_annotation = mixed[2].read_bytes()
    mixed[2].write_bytes(source_annotation + b" ")
    with pytest.raises(DataError, match="annotation fingerprint"):
        data.detection_image(mixed[0])
    mixed[2].write_bytes(source_annotation)
    crop = local[0].crop
    crop.write_bytes(b"corrupted")
    with pytest.raises(DataError, match="crop fingerprint"):
        PreparedDataset(workspace, derived).verify_sample(3)
    crop.unlink()
    with pytest.raises(DataError, match="missing"):
        PreparedDataset(workspace, derived)
    with pytest.raises(ValueError, match="portable"):
        PreparedDataset(workspace, "data/interim/../raw")


def test_prepared_dataset_rejects_transitive_group_leak_and_crop_contract(tmp_path):
    from ict_pipeline.data.object_dataset import prepare_objects
    from ict_pipeline.data.prepared_dataset import PreparedDataset

    sample(tmp_path, "first", "red")
    sample(tmp_path, "second", "blue")
    workspace = Workspace(tmp_path)
    cfg = DatasetPolicy.model_validate_json(json.dumps(policy()))
    draft = "data/interim/draft"
    prepare_objects(workspace, cfg, draft, 0.2)
    meta = workspace.path(draft + "/draft.json")
    original = json.loads(meta.read_bytes())
    first, second = [json.loads(line) for line in workspace.path(draft + "/objects.jsonl").read_bytes().splitlines()]
    unseen_hash = "0" * 64
    changed = {**original, "duplicate_evidence": {**original["duplicate_evidence"], "near": [
        {"images": [first["image_sha256"], unseen_hash]},
        {"images": [unseen_hash, second["image_sha256"]]},
    ]}}
    changed["metadata_sha256"] = digest_json({key: value for key, value in changed.items() if key != "metadata_sha256"})
    meta.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(DataError, match="linked image component"):
        PreparedDataset(workspace, draft)
    meta.write_text(json.dumps({**original, "crop_contract": "incompatible"}), encoding="utf-8")
    with pytest.raises(DataError, match="crop contract"):
        PreparedDataset(workspace, draft)
