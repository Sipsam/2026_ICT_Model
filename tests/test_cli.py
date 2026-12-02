import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from textwrap import dedent

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from ict_pipeline.cli import app

COMMANDS = {
    "doctor", "data", "train", "detect", "anomaly", "evaluate", "evaluation", "compare",
    "inspect", "export", "bundle", "serve", "app", "weights", "integrity", "clean",
}
LEGACY_COMMANDS = {"setup", "run", "resume", "status", "runs", "runtime", "pilot", "history", "multimodal", "report"}


runner = CliRunner()


def test_doctor_core_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ict_pipeline import cli

    class Report:
        def to_dict(self) -> dict[str, object]:
            return {"schema_version": 1}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "collect_environment", lambda root: Report())
    monkeypatch.setenv("ICT_DEVICE", "cpu")
    monkeypatch.delenv("ICT_WORKSPACE", raising=False)
    monkeypatch.delenv("ICT_PRECISION", raising=False)
    (tmp_path / "core.yaml").write_text("resources: {device: cuda, batch_size: 3}\n", encoding="utf-8")
    result = runner.invoke(app, [
        "--workspace", "external", "--config", "core.yaml", "doctor", "--json", "--device", "cuda:2",
    ])

    assert result.exit_code == 0, result.output
    core = json.loads(result.stdout)["core"]
    assert core["workspace_configured"]
    assert core["resources"]["device"] == "cuda:2"
    assert core["resources"]["batch_size"] == 3
    assert not (tmp_path / "external").exists()

    result = runner.invoke(app, ["doctor", "--precision", "fp16"])
    assert result.exit_code == 2
    assert "incompatible" in result.stderr
    result = runner.invoke(app, ["--workspace", "external", "clean", "--dry-run"])
    assert result.exit_code == 2
    assert "apply to V2 research commands" in result.stderr


def test_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "--version" in result.stdout
    assert COMMANDS.issubset(result.stdout.split())
    assert set(get_command(app).commands) == COMMANDS
    assert LEGACY_COMMANDS.isdisjoint(get_command(app).commands)


def test_version_matches_installed_package() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == f"ict {version('ict-pipeline')}"
    assert result.stderr == ""


def test_cli_load_and_help_do_not_import_ml_libraries(tmp_path: Path) -> None:
    script = dedent("""\
        import sys
        from collections.abc import Sequence
        from importlib.abc import MetaPathFinder
        from types import ModuleType

        blocked = {
            "torch", "torchvision", "timm", "ultralytics", "rfdetr", "transformers", "cupy", "cuda", "pynvml",
            "mlflow", "PIL", "fastapi", "starlette", "uvicorn", "python_multipart",
        }
        attempted: list[str] = []

        class BlockMLImports(MetaPathFinder):
            def find_spec(
                self,
                fullname: str,
                path: Sequence[str] | None = None,
                target: ModuleType | None = None,
            ) -> None:
                if fullname.split(".", 1)[0] in blocked:
                    attempted.append(fullname)
                    raise ModuleNotFoundError(fullname)

        sys.meta_path.insert(0, BlockMLImports())
        from ict_pipeline.cli import app

        app(["--help"], standalone_mode=False)
        app(["train", "--help"], standalone_mode=False)
        app(["evaluate", "--help"], standalone_mode=False)
        app(["inspect", "--help"], standalone_mode=False)
        app(["export", "--help"], standalone_mode=False)
        app(["bundle", "--help"], standalone_mode=False)
        app(["serve", "--help"], standalone_mode=False)
        app(["compare", "--help"], standalone_mode=False)
        app(["weights", "--help"], standalone_mode=False)
        app(["evaluation", "external-crops", "--help"], standalone_mode=False)
        app(["evaluation", "external-regions", "--help"], standalone_mode=False)
        app(["data", "audit", "--help"], standalone_mode=False)
        app(["data", "prepare", "--help"], standalone_mode=False)
        app(["data", "inspect-views", "--help"], standalone_mode=False)
        assert not attempted, attempted
        """)

    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", script],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        timeout=20,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--version" in result.stdout
