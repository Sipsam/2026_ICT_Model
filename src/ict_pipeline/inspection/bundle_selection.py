"""Explicit bundle dispatch shared by CLI and HTTP startup."""

from ..workspace import Workspace
from .bundle import load_bundle, verify_bundle
from .portable import PORTABLE_ROOT, PortableError, portable_reference, verify_portable


def verify_selected_bundle(workspace: Workspace, reference: str, expected_id: str | None):
    if not reference.startswith(f"{PORTABLE_ROOT}/"):
        manifest, _ = verify_bundle(workspace, reference, expected_id)
        return manifest
    root = portable_reference(workspace, reference)
    if expected_id is not None and root.name != expected_id:
        raise PortableError("portable_bundle_identity_mismatch")
    return verify_portable(root, expected_id)


def load_selected_bundle(workspace: Workspace, reference: str, resources, expected_id: str | None = None,
                         *, check_research_config=None):
    if not reference.startswith(f"{PORTABLE_ROOT}/"):
        if check_research_config is not None:
            from time import perf_counter

            from .visual import VisualInspector

            started = perf_counter()
            manifest, verified = verify_bundle(workspace, reference, expected_id)
            check_research_config(manifest.config)
            return manifest, VisualInspector.from_verified(manifest.config, resources, verified, started=started)
        return load_bundle(workspace, reference, resources, expected_id)
    root = portable_reference(workspace, reference)
    if expected_id is not None and root.name != expected_id:
        raise PortableError("portable_bundle_identity_mismatch")
    from .portable_predictors import load_portable

    return load_portable(root, resources, expected_id)
