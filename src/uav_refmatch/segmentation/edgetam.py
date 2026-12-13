"""Pinned EdgeTAM image adapter. One encoded image; no video or reference bank."""

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from PIL import Image

MODEL_ID = "yonigozlan/EdgeTAM-hf"
REVISION = "c266ce53b3fc00f0f495b583f6a116c4e57f53bb"


@dataclass(frozen=True)
class MaskProposals:
    masks: np.ndarray
    quality_scores: np.ndarray


class EdgeTamSegmenter:
    def __init__(self, device="cpu", local_files_only=False):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import EdgeTamConfig, EdgeTamModel, Sam2Processor

        self.device = device
        config_path = hf_hub_download(
            MODEL_ID, "config.json", revision=REVISION, local_files_only=local_files_only
        )
        raw = json.loads(Path(config_path).read_text())
        # The conversion contains video weights too. Use its explicit image
        # configuration without creating/downloading an unrelated default backbone.
        raw.pop("model_type", None)
        raw.pop("architectures", None)
        config = EdgeTamConfig(**raw)
        config.has_no_defaults_at_init = True
        config.vision_config.has_no_defaults_at_init = True
        self.processor = Sam2Processor.from_pretrained(
            MODEL_ID, revision=REVISION, local_files_only=local_files_only
        )
        self.model, loading = EdgeTamModel.from_pretrained(
            MODEL_ID,
            revision=REVISION,
            config=config,
            output_loading_info=True,
            local_files_only=local_files_only,
            dtype=torch.float32,
        )
        if (
            loading.get("missing_keys")
            or loading.get("mismatched_keys")
            or loading.get("error_msgs")
        ):
            raise RuntimeError("Incomplete EdgeTAM image checkpoint")
        self.model.eval().requires_grad_(False).to(device)
        self.provenance = dict(
            model_id=MODEL_ID,
            revision=REVISION,
            implementation="transformers.EdgeTamModel",
            precision="fp32",
            conversion_of="facebook/EdgeTAM",
            unused_video_keys=loading.get("unexpected_keys", []),
        )
        self.clear_image()

    def clear_image(self):
        self.embeddings = None
        self.image_size = None

    def set_image(self, image):
        import torch

        self.clear_image()
        image = np.asarray(image)
        if (
            image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or min(image.shape[:2]) < 1
        ):
            raise ValueError("Expected a nonempty uint8 RGB image")
        inputs = self.processor(images=Image.fromarray(image), return_tensors="pt")
        with torch.inference_mode():
            self.embeddings = self.model.get_image_embeddings(
                inputs["pixel_values"].to(self.device)
            )
        self.image_size = tuple(image.shape[:2])

    def predict(self, box=None, points=None, labels=None):
        """Return alternatives. The highest mask score does not verify the target."""
        import torch

        if self.embeddings is None:
            raise RuntimeError("set_image must precede predict")
        h, w = self.image_size
        if box is None and points is None:
            raise ValueError("A box or labelled points are required")
        prompts = {}
        if box is not None:
            b = np.asarray(box, dtype=float)
            if (
                b.shape != (4,)
                or not np.isfinite(b).all()
                or not (0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h)
            ):
                raise ValueError("Invalid segmentation box")
            prompts["input_boxes"] = [[b.tolist()]]
        if points is not None:
            xy = np.asarray(points, dtype=float)
            ls = np.asarray(labels)
            if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
                raise ValueError("Invalid segmentation points")
            if ls.shape != (len(xy),) or not np.isin(ls, [0, 1]).all() or not (ls == 1).any():
                raise ValueError("Points require labels 0/1 and at least one foreground point")
            if (xy < 0).any() or (xy[:, 0] >= w).any() or (xy[:, 1] >= h).any():
                raise ValueError("Segmentation point outside image")
            prompts.update(input_points=[[xy.tolist()]], input_labels=[[ls.tolist()]])
        elif labels is not None:
            raise ValueError("Labels require points")
        inputs = self.processor(original_sizes=[[h, w]], return_tensors="pt", **prompts)
        original_sizes = inputs.pop("original_sizes")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            result = self.model(image_embeddings=self.embeddings, **inputs)
        masks = self.processor.post_process_masks(result.pred_masks.cpu(), original_sizes)[0][
            0
        ].numpy()
        scores = result.iou_scores[0, 0].float().cpu().numpy()
        if not np.isfinite(scores).all() or masks.shape[1:] != (h, w):
            raise RuntimeError("Invalid segmentation output")
        return MaskProposals(masks.astype(bool), scores)

    @property
    def image_embedding_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.embeddings or [])
