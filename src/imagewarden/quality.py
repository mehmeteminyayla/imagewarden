"""Image checks and golden-set scores."""

import math

import numpy as np
from PIL import Image, ImageStat

REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"


def is_degenerate(image: Image.Image) -> bool:
    # Per channel, because a solid red image still varies between channels.
    variances = ImageStat.Stat(image).var
    return math.sqrt(sum(variances) / len(variances)) < 2


def detail_score(image: Image.Image) -> float:
    grey = np.asarray(image.convert("L"), dtype=np.float32)
    laplacian = (
        grey[:-2, 1:-1]
        + grey[2:, 1:-1]
        + grey[1:-1, :-2]
        + grey[1:-1, 2:]
        - 4 * grey[1:-1, 1:-1]
    )
    return math.log(laplacian.var(dtype=np.float64) + 1e-6)


class AlignmentScorer:
    def __init__(self):
        from transformers import AutoModel, AutoProcessor

        repo = "google/siglip2-base-patch16-224"
        self.processor = AutoProcessor.from_pretrained(repo, revision=REVISION)
        self.model = AutoModel.from_pretrained(repo, revision=REVISION).eval()

    def score(self, prompt: str, image: Image.Image) -> float:
        import torch

        text = self.processor(
            text=[prompt],
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        pixels = self.processor(images=image, return_tensors="pt")
        with torch.inference_mode():
            a = self.model.get_text_features(**text).pooler_output
            b = self.model.get_image_features(**pixels).pooler_output
            return torch.nn.functional.cosine_similarity(a, b, dim=-1).item()
