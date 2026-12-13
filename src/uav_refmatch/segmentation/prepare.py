"""One-time, reviewable reference mask preparation; never starts a video run."""

from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
from filelock import FileLock
from ..core.runtime import lock_path
from ..evaluation.profiler import Profiler
from ..outputs.recorder import file_hash, write_json
from .edgetam import EdgeTamSegmenter


def prepare_masks(
    reference,
    output,
    box=None,
    positives=None,
    negatives=None,
    device="cpu",
    local_files_only=False,
):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Select a new output directory to preserve reviewed masks")
    if box is None and not positives:
        raise ValueError("Provide --box or at least one --positive point")
    points = (positives or []) + (negatives or [])
    labels = [1] * len(positives or []) + [0] * len(negatives or [])
    with Image.open(reference) as image:
        rgb = np.array(image.convert("RGB"))
    with FileLock(str(lock_path()), timeout=0):
        model = EdgeTamSegmenter(device, local_files_only)
        profiler = Profiler(device)
        profiler.sync()
        start = perf_counter()
        model.set_image(rgb)
        result = model.predict(box, points or None, labels or None)
        profiler.sync()
        elapsed = (perf_counter() - start) * 1000
        output.mkdir(parents=True, exist_ok=False)
        alternatives = []
        for i, (mask, score) in enumerate(zip(result.masks, result.quality_scores)):
            path = output / f"mask_{i}.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(path)
            overlay = rgb.copy()
            overlay[mask] = (overlay[mask] * 0.5 + np.array([255, 0, 200]) * 0.5).astype(np.uint8)
            preview = Image.fromarray(overlay)
            preview.thumbnail((1400, 1000))
            preview.save(output / f"review_{i}.jpg")
            alternatives.append(
                dict(
                    path=path.name,
                    sha256=file_hash(path),
                    quality_score=float(score),
                    area_fraction=float(mask.mean()),
                )
            )
        write_json(
            output / "manifest.json",
            dict(
                reference_path=str(Path(reference).resolve()),
                reference_sha256=file_hash(reference),
                image_shape=list(rgb.shape),
                model=model.provenance,
                device=device,
                box=box,
                points=points,
                labels=labels,
                segmentation_ms=elapsed,
                image_embedding_bytes=model.image_embedding_bytes,
                alternatives=alternatives,
                review_required=True,
                note="Quality score is not target identity confidence.",
            ),
        )
        model.clear_image()
    return output
