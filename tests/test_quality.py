import math
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image, ImageFilter

from imagewarden.quality import detail_score, is_degenerate
from imagewarden.safety import FakeClassifier, FalconsaiClassifier, is_blocked


@pytest.mark.parametrize("color", ["black", "red"])
def test_flat_image_is_degenerate(color):
    image = Image.new("RGB", (16, 16), color)
    assert is_degenerate(image)
    assert detail_score(image) == pytest.approx(math.log(1e-6))


def test_degeneracy_threshold_is_strict():
    image = Image.fromarray(np.array([[0, 4], [4, 0]], dtype=np.uint8))
    assert not is_degenerate(image)


def test_blurring_a_pattern_reduces_detail():
    grid = np.indices((64, 64)) // 4
    pattern = Image.fromarray(((grid.sum(axis=0) % 2) * 255).astype(np.uint8))
    assert not is_degenerate(pattern)
    assert detail_score(pattern.filter(ImageFilter.GaussianBlur(2))) < detail_score(
        pattern
    )


def test_safety_threshold_is_inclusive():
    image = Image.new("RGB", (16, 16))
    assert not is_blocked(FakeClassifier(0.49), image, 0.5)
    assert is_blocked(FakeClassifier(0.5), image, 0.5)
    assert is_blocked(FakeClassifier(0.99), image, 0.5)


@pytest.mark.parametrize(
    "classifier",
    [
        FakeClassifier(fail=True),
        FakeClassifier(float("nan")),
        FakeClassifier(-0.01),
        FakeClassifier(1.01),
    ],
)
def test_classifier_errors_are_never_treated_as_safe(classifier):
    with pytest.raises(RuntimeError):
        is_blocked(classifier, Image.new("RGB", (16, 16)), 0.5)


def test_classifier_rejects_missing_nsfw_label_at_startup(monkeypatch):
    model = Mock()
    model.from_pretrained.return_value.eval.return_value.config.id2label = {0: "normal"}
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoImageProcessor=Mock(),
            AutoModelForImageClassification=model,
        ),
    )
    with pytest.raises(ValueError, match="nsfw"):
        FalconsaiClassifier()
