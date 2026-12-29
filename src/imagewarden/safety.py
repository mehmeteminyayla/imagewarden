"""NSFW filtering for generated images."""

from dataclasses import dataclass
from typing import Protocol

from PIL import Image

REVISION = "96cb0d0342c7afb80cab76ecc58b265fa44da256"


class SafetyClassifier(Protocol):
    def nsfw_probability(self, image: Image.Image) -> float: ...


def is_blocked(
    classifier: SafetyClassifier, image: Image.Image, threshold: float
) -> bool:
    probability = classifier.nsfw_probability(image)
    if not 0 <= probability <= 1:
        raise RuntimeError("Invalid classifier probability")
    return probability >= threshold


class FalconsaiClassifier:
    def __init__(self):
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        repo = "Falconsai/nsfw_image_detection"
        self.processor = AutoImageProcessor.from_pretrained(repo, revision=REVISION)
        self.model = AutoModelForImageClassification.from_pretrained(
            repo, revision=REVISION
        ).eval()
        labels = self.model.config.id2label
        for index, label in labels.items():
            if label.lower() == "nsfw":
                self.nsfw_index = int(index)
                break
        else:
            raise ValueError("Classifier has no nsfw label")

    def nsfw_probability(self, image: Image.Image) -> float:
        import torch

        inputs = self.processor(images=image, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(**inputs).logits
            return logits.softmax(dim=-1)[0, self.nsfw_index].item()


@dataclass
class FakeClassifier:
    probability: float = 0.0
    fail: bool = False

    def nsfw_probability(self, image: Image.Image) -> float:
        if self.fail:
            raise RuntimeError("Simulated classifier failure")
        return self.probability
