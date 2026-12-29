import json
from itertools import count
from unittest.mock import Mock

import pytest

from imagewarden.backends import FakeBackend
from imagewarden.calibration import calibrate, measure
from imagewarden.config import Release, Settings
from imagewarden.decisions import Verdict, margin_from_aa
from imagewarden.evaluation import valid_margins
from imagewarden.safety import FakeClassifier

BASE = Release(
    id="base",
    repo="test/model",
    revision="a" * 40,
    dtype="bfloat16",
    steps=4,
    guidance_scale=1,
    width=32,
    height=32,
)
BAD = BASE.model_copy(update={"id": "bad", "steps": 1})
GOLDEN = [
    {"id": f"g{i:03d}", "prompt": f"ceramic vase {i}", "seed": 1000 + i}
    for i in range(1, 61)
]


class PixelScorer:
    def score(self, prompt, image):
        return image.getpixel((0, 0))[0] / 255


@pytest.fixture
def settings():
    return Settings(
        api_key="client", admin_key="admin", nsfw_threshold=0.5, timeout_s=60
    )


def test_calibration_remeasures_both_seeds_and_compares_bad_on_original_seeds(settings):
    backend = Mock(wraps=FakeBackend(blur={"bad": 1.5}, clock=lambda: 0))
    report = calibrate(
        BASE,
        BAD,
        GOLDEN,
        backend,
        FakeClassifier(0.5),
        PixelScorer(),
        settings,
        clock=count().__next__,
    )
    assert [call.args[0] for call in backend.prepare.call_args_list] == [
        BASE,
        BASE,
        BAD,
    ]
    seeds = [row["seed"] for row in GOLDEN]
    assert [call.args[2] for call in backend.generate.call_args_list] == (
        seeds + [seed + 100000 for seed in seeds] + seeds
    )
    assert report["valid"] is True
    assert report["stable_digest"] == BASE.digest
    assert report["bad_digest"] == BAD.digest
    assert report["bad_verdicts"]["detail"] == Verdict.WORSE
    assert valid_margins(report, "fake") == report["margins"]
    assert report["false_positive_rate"] == {"a": 1.0, "b": 1.0, "bad": 1.0}
    scores = report["scores"]
    for run in ("a", "b", "bad"):
        assert list(scores[run]) == [row["id"] for row in GOLDEN]
        assert all(
            s["generate_ms"] == 1000 and s["blocked"] for s in scores[run].values()
        )
    for metric in ("alignment", "detail"):
        assert report["margins"][metric] == margin_from_aa(
            [s[metric] for s in scores["a"].values()],
            [s[metric] for s in scores["b"].values()],
        )
    assert "ceramic vase" not in json.dumps(report, allow_nan=False)


def test_undetectable_bad_release_invalidates_measured_margins(settings):
    report = calibrate(
        BASE, BAD, GOLDEN, FakeBackend(), FakeClassifier(), PixelScorer(), settings
    )
    assert report["valid"] is False
    assert set(report["bad_verdicts"].values()) == {Verdict.NOT_WORSE}
    assert all(m > 0 for m in report["margins"].values())
    assert valid_margins(report, "fake") is None


def test_zero_margin_is_never_replaced_with_a_threshold(settings):
    scorer = Mock()
    scorer.score.return_value = 0.5
    report = calibrate(
        BASE,
        BAD,
        GOLDEN,
        FakeBackend(blur={"bad": 1.5}),
        FakeClassifier(),
        scorer,
        settings,
    )
    assert report["margins"]["alignment"] == 0
    assert report["valid"] is False
    assert valid_margins(report, "fake") is None


def test_measure_aborts_on_safety_failure(settings):
    with pytest.raises(RuntimeError, match="classifier failure"):
        measure(
            BASE,
            GOLDEN,
            FakeBackend(),
            FakeClassifier(fail=True),
            PixelScorer(),
            settings,
        )
