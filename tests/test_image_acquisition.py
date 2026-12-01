"""Network-free coverage of the pinned V2 acquisition commands."""

import hashlib
import io
import json
import tarfile
from zipfile import ZipFile

from typer.testing import CliRunner

from ict_pipeline.cli import app
from ict_pipeline.data import commands, image_acquisition
from ict_pipeline.data.providers import RetryableDownload
from ict_pipeline.workspace import fingerprint_path


def fixture_selection(tmp_path, *, unsafe=False):
    buf = io.BytesIO()
    items = []
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for index, (folder, extension) in enumerate((
            ("VS_이미지데이터_납땜공정_불량_5.오삽", "jpg"),
            ("VL_납땜공정_불량_5.오삽", "json"),
        ), 1):
            zip_bytes = io.BytesIO()
            with ZipFile(zip_bytes, "w") as zip_file:
                name = f"/SD_DEF_WM_A_000001.{extension}"
                zip_file.writestr("../outside.jpg" if unsafe and index == 1 else name, f"payload-{index}")
            data = zip_bytes.getvalue()
            path = f"release/Validation/{'01.원천데이터' if index == 1 else '02.라벨링데이터'}/{folder}.zip"
            info = tarfile.TarInfo(path)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            items.append({"key": index, "size": len(data), "provider_path": path,
                          "archive_sha256": hashlib.sha256(data).hexdigest()})
    policy = tmp_path / "selection.json"
    policy.write_text(json.dumps({"dataset_key": 71900, "release": "1.1", "archives": {"validation": items}}), encoding="utf-8")
    return policy, buf.getvalue()


def test_v2_preview_download_retry_extract_and_reuse(tmp_path, monkeypatch):
    policy, bundle = fixture_selection(tmp_path)
    verified = []
    monkeypatch.setattr(image_acquisition, "verify_catalog", lambda specs: verified.append(tuple(x.key for x in specs)))
    monkeypatch.setattr(image_acquisition, "sleep", lambda _: None)

    class Provider:
        attempts = 0

        def preflight(self):
            pass

        def download(self, dataset_key, split, target, progress):
            assert dataset_key == 71900 and split.file_keys == (1, 2)
            self.attempts += 1
            target.write_bytes(bundle if self.attempts > 1 else b"interrupted")
            if self.attempts == 1:
                raise RetryableDownload("fixture failure")

    provider = Provider()
    monkeypatch.setattr(commands, "provider_for", lambda *a, **kw: provider)
    runner = CliRunner()
    command = ["--workspace", str(tmp_path), "data", "--selection", str(policy)]

    def run(action, *args):
        result = runner.invoke(app, [*command, action, "--split", "validation", *args])
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)

    assert run("download")["preview"] and not verified
    assert not run("download", "--approve-download")["reused"]
    assert provider.attempts == 2 and verified == [(1, 2)]
    root = tmp_path / "data/raw/aihub-71900/1.1"
    assert len(list(root.glob("*.partial"))) == 1
    assert not run("extract")["reused"]
    before = fingerprint_path(root)
    assert run("download", "--approve-download")["reused"] and run("extract")["reused"]
    assert provider.attempts == 2 and len(verified) == 1
    assert fingerprint_path(root) == before
    assert len(list((root / "validation-main/original").glob("*/*"))) == 2


def test_v2_extract_rejects_traversal_without_publishing(tmp_path):
    policy, bundle = fixture_selection(tmp_path, unsafe=True)
    root = tmp_path / "data/raw/aihub-71900/1.1"
    root.mkdir(parents=True)
    tar = root / "validation-main.tar"
    tar.write_bytes(bundle)
    result = CliRunner().invoke(app, ["--workspace", str(tmp_path), "data", "--selection", str(policy),
                                      "extract", "--split", "validation"])
    assert result.exit_code == 1 and "Unsafe archive member path" in result.stderr
    assert not (root / "validation-main").exists()
    assert tar.read_bytes() == bundle


def test_download_requires_explicit_image_selection(tmp_path):
    result = CliRunner().invoke(app, ["--workspace", str(tmp_path), "data", "download", "--split", "train"])
    assert result.exit_code == 2 and "data --selection FILE" in result.stderr
    assert not (tmp_path / "data").exists()
