"""Original-image pixel-edge geometry and optional anomaly map projection."""

from dataclasses import dataclass
from math import ceil, floor, isfinite

from ..data.model import Box, ImageSize
from ..evaluation.metrics import box_iou
from ..workspace import digest_json
from .visual_config import FusionPolicy, InspectionProfile

CropBounds = tuple[int, int, int, int]


def roi_contract(policy: FusionPolicy) -> dict:
    return {
        "version": 1,
        "box_boundary": policy.box_boundary,
        "minimum_roi_side": policy.minimum_roi_side,
        "context_margin_pixels": policy.context_margin_pixels,
        "max_rois": policy.max_rois,
        "roi_raw_floor": policy.roi_raw_floor,
        "integer_bounds": "floor min and ceil max, expand by context, clip to image",
    }


@dataclass(frozen=True)
class ROI:
    roi_id: str
    request_id: str
    candidate_index: int
    original_box: Box
    validated_box: Box
    crop_bounds: CropBounds
    original_size: ImageSize
    roi_size: ImageSize
    margin_pixels: int


def clip_box(box: Box, size: ImageSize) -> Box:
    width, height = size
    x0, y0, x1, y1 = box
    if not all(map(isfinite, box)) or x1 <= x0 or y1 <= y0:
        raise ValueError("invalid_box")
    clipped = (max(0, x0), max(0, y0), min(width, x1), min(height, y1))
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        raise ValueError("out_of_bounds_box")
    return clipped


def extract_roi(box: Box, size: ImageSize, request_id: str, source_sha: str, detector_sha: str,
                index: int, policy: FusionPolicy) -> ROI:
    width, height = size
    clipped = clip_box(box, size)
    if clipped != tuple(box) and policy.box_boundary == "reject":
        raise ValueError("out_of_bounds_box")
    # Establish minimum support before adding context so padding cannot rehabilitate a tiny detection.
    if min(clipped[2] - clipped[0], clipped[3] - clipped[1]) < policy.minimum_roi_side:
        raise ValueError("roi_too_small")
    margin = policy.context_margin_pixels
    bounds = (max(0, floor(clipped[0]) - margin), max(0, floor(clipped[1]) - margin),
              min(width, ceil(clipped[2]) + margin), min(height, ceil(clipped[3]) + margin))
    identifier = digest_json([request_id, source_sha, detector_sha, index, box, bounds, roi_contract(policy)])
    return ROI(identifier, request_id, index, tuple(box), clipped, bounds, size,
               (bounds[2] - bounds[0], bounds[3] - bounds[1]), margin)


def coverage(profile: InspectionProfile, size: ImageSize, objects: list[dict]) -> dict:
    expected = profile.expected_regions
    result = {"status": "unknown", "reference": profile.coverage_reference, "expected": len(expected), "matched": 0}
    if not expected:
        return result
    if any(x1 > size[0] or y1 > size[1] for _, _, x1, y1 in expected):
        return {**result, "status": "unsupported"}
    # High-overlap repeats are retained as model evidence but cannot close multiple profile regions.
    accepted = {}
    for item in objects:
        if item["detector"]["localization_signal"] is True and accepted.keys().isdisjoint(item["overlapping_rois"]):
            roi = item["roi"]
            accepted[roi["roi_id"]] = roi["validated_box"]
    if accepted:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        matches = np.array([[box_iou(box, detected) >= profile.coverage_iou for detected in accepted.values()]
                            for box in expected])
        rows, columns = linear_sum_assignment(matches, maximize=True)
        result["matched"] = int(matches[rows, columns].sum())
    return {**result, "status": "supported" if result["matched"] == len(expected) else "unsupported"}


def check_map(prediction):
    import torch
    transform = prediction.transform
    width, height = transform.input_size
    left, top, right, bottom = transform.padding
    if (any(type(value) is not int or value < 0 for value in transform.padding)
            or left + right >= width or top + bottom >= height
            or min(transform.original_size) <= 0 or prediction.raw_map.ndim != 2
            or min(prediction.map_size) <= 0 or not torch.isfinite(prediction.raw_map).all()):
        raise ValueError("invalid_anomaly_map")


def roi_map(prediction):
    """Remove input padding on the model grid and resample to original ROI pixels."""
    from torch.nn.functional import interpolate

    check_map(prediction)
    transform = prediction.transform
    width, height = transform.input_size
    left, top, right, bottom = transform.padding
    if not any(transform.padding):
        return prediction.map_in_original_roi()
    model_grid = interpolate(prediction.raw_map[None, None], size=(height, width),
                             mode="bilinear", align_corners=False)
    unpadded = model_grid[:, :, top:height - bottom, left:width - right]
    return interpolate(unpadded, size=transform.original_size[::-1], mode="bilinear", align_corners=False)[0, 0]


def place_map(canvas, valid, bounds: CropBounds, mapped) -> None:
    import numpy as np

    x0, y0, x1, y1 = bounds
    current, covered = canvas[y0:y1, x0:x1], valid[y0:y1, x0:x1]
    np.copyto(current, mapped, where=~covered)
    np.maximum(current, mapped, out=current)
    covered[:] = True
