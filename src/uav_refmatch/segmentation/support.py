"""Object-versus-background evidence from soft mask occupancy of DINO patches.

This is an additional rejection signal, never a standalone identity decision.
"""

from dataclasses import dataclass
import cv2
import numpy as np


def occupancy(mask, features):
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.shape != features.image_shape:
        raise ValueError("Mask and spatial features must use the same image coordinates")
    if not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a binary foreground mask")
    h, w = features.grid
    return cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA).ravel()


def pool(descriptors, weights):
    descriptors = np.asarray(descriptors, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    if (
        descriptors.ndim != 2
        or weights.shape != (len(descriptors),)
        or not np.isfinite(descriptors).all()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("Invalid mask-weighted descriptors")
    if weights.sum() <= 0:
        raise ValueError("Mask provides no feature support")
    # Elementwise reduction avoids platform-specific BLAS floating-status flags.
    vector = (descriptors * weights[:, None]).sum(0)
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= 1e-12:
        raise ValueError("Degenerate mask-weighted descriptor")
    return vector / length


def mask_bounds(mask):
    y, x = np.nonzero(mask)
    return None if not len(x) else (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1)


@dataclass(frozen=True)
class ReferenceAppearance:
    foreground: np.ndarray
    background: np.ndarray

    @classmethod
    def from_mask(cls, features, mask):
        weights = occupancy(mask, features)
        foreground = pool(features.descriptors, weights)
        background = pool(features.descriptors, 1 - weights)
        foreground.flags.writeable = background.flags.writeable = False
        return cls(foreground, background)

    def score(self, features, mask):
        weights = occupancy(mask, features)
        if weights.sum() <= 0:
            return dict(
                status="empty_mask",
                foreground_cosine=None,
                background_cosine=None,
                margin=None,
                mask_fraction=0.0,
                suggested_bbox=None,
            )
        vector = pool(features.descriptors, weights)
        foreground = float(np.clip((vector * self.foreground).sum(), -1, 1))
        background = float(np.clip((vector * self.background).sum(), -1, 1))
        margin = foreground - background
        return dict(
            status="supported" if margin > 0 else "background_like",
            foreground_cosine=foreground,
            background_cosine=background,
            margin=margin,
            mask_fraction=float(np.asarray(mask).mean()),
            foreground_patch_mass=float(weights.sum()),
            suggested_bbox=mask_bounds(mask),
        )
