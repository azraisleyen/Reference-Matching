"""Binary masks in original image coordinates, never silently resized."""

from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from PIL import Image
from ..core.types import LocalMatches


def validate_mask(mask, shape):
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.shape != tuple(shape[:2]):
        raise ValueError("Mask must match the original image height and width")
    if not np.isin(mask, [0, 1, 255]).all():
        raise ValueError("Expected a binary mask (0/1 or 0/255)")
    result = mask.astype(bool)
    if not result.any():
        raise ValueError("Reference mask is empty")
    return result


def load_reference_mask(path, image_shape, box=None):
    with Image.open(Path(path).expanduser()) as image:
        mask = validate_mask(np.asarray(image), image_shape)
    if box is not None:
        a, b, c, d = box
        if min(a, b) < 0 or c > mask.shape[1] or d > mask.shape[0] or c <= a or d <= b:
            raise ValueError("Reference box exceeds mask bounds")
        mask = mask[b:d, a:c].copy()
        if not mask.any():
            raise ValueError("Reference box excludes the foreground mask")
    mask.flags.writeable = False
    return mask


def point_membership(mask, points):
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Points must have shape Nx2")
    valid = np.isfinite(points).all(axis=1)
    valid &= (points >= 0).all(axis=1)
    valid &= (points[:, 0] < mask.shape[1]) & (points[:, 1] < mask.shape[0])
    result = np.zeros(len(points), dtype=bool)
    xy = np.floor(points[valid]).astype(int)
    result[valid] = mask[xy[:, 1], xy[:, 0]]
    return result


def audit_geometry(matches, reference_shape, candidate_shape, verifier, mask=None):
    """Reuse matches. The diagnostic never replaces the detection decision."""
    evidence = verifier.verify(matches, reference_shape, candidate_shape)
    if mask is None:
        return evidence
    if mask.shape != tuple(reference_shape[:2]):
        raise ValueError("Reference mask and matcher coordinates differ")
    keep = point_membership(mask, matches.reference_points)
    filtered = LocalMatches(
        matches.reference_points[keep], matches.candidate_points[keep], matches.confidence[keep]
    )
    foreground = verifier.verify(filtered, reference_shape, candidate_shape)
    return replace(
        evidence,
        diagnostics={
            **evidence.diagnostics,
            "reference_foreground": {
                "mode": "audit",
                "mask_fraction": float(mask.mean()),
                "raw_matches": len(keep),
                "retained_matches": int(keep.sum()),
                "geometry": asdict(foreground),
            },
        },
    )
