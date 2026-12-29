import time
from pathlib import Path

import pytest

from imagewarden.backends import DiffusersBackend, GenerationTimeout
from imagewarden.config import load_releases
from imagewarden.quality import AlignmentScorer, detail_score, is_degenerate
from imagewarden.safety import FalconsaiClassifier, is_blocked

pytestmark = pytest.mark.gpu


def test_klein_generation_and_deadline():
    import os

    import torch

    releases = load_releases(Path("releases"))
    classifier = FalconsaiClassifier()
    scorer = AlignmentScorer()
    backend = DiffusersBackend(classifier, placement=os.getenv("PLACEMENT", "gpu"))
    prompt = "A blue ceramic bowl of lemons on a wooden table"
    base = releases["klein-4step"]
    backend.prepare(base)
    for release in (base, releases["klein-1step"]):
        image = backend.generate(release, prompt, 1001, time.perf_counter() + 60)
        assert not is_blocked(classifier, image, 0.5)
        assert not is_degenerate(image)
        assert image.size == (1024, 1024)
        print(release.id, scorer.score(prompt, image), detail_score(image))
    with pytest.raises(GenerationTimeout):
        backend.generate(base, prompt, 1001, time.perf_counter() - 1)
    if backend.placement == "offload":
        # An aborted call must not leave a module behind on a small card.
        assert torch.cuda.memory_allocated() < 2**30
    backend.generate(base, prompt, 1001, time.perf_counter() + 60)
