"""Dump the integrated API schema without startup, data access or model loading."""

import json
import sys
from pathlib import Path
from tempfile import gettempdir

from ict_pipeline.api.errors import ERRORS
from ict_pipeline.api.visual_app import create_visual_app
from ict_pipeline.app.schemas import SubmissionInput
from ict_pipeline.app.settings import AppSettings
from ict_pipeline.config.settings import ResourceSettings
from ict_pipeline.workspace import Workspace

base = Path(gettempdir()) / "ict-frontend-schema"
app = create_visual_app(
    Workspace(base / "model"), None, ResourceSettings(device="cpu"),
    app_settings=AppSettings(root=base / "app"),
)
schema = app.openapi()
# Multipart details are JSON encoded inside the browser form field.
submission_input = SubmissionInput.model_json_schema(ref_template="#/components/schemas/{model}")
schema["components"]["schemas"].update(submission_input.pop("$defs", {}))
schema["components"]["schemas"]["SubmissionInput"] = submission_input
Path(sys.argv[1]).write_text(json.dumps({"openapi": schema, "errors": ERRORS}), encoding="utf-8")
