import pytest

from imagewarden.decisions import Verdict
from imagewarden.evaluation import latency_ratio, quality_verdicts, valid_margins
from imagewarden.registry import GoldenScore

MARGINS = {"alignment": 0.1, "detail": 0.5}
CALIBRATION = {"env_key": "gpu-a", "margins": MARGINS}


def test_quality_pairs_measured_prompts_by_id_including_blocked_images():
    baseline = {
        "a": GoldenScore("a", 0.2, 4, 10, False),
        "b": GoldenScore("b", 0.8, 8, 10, False),
        "c": GoldenScore("c", 0.5, 6, 10, False),
    }
    measured = {
        "b": GoldenScore("b", 0.8, 7, 10, True),
        "a": GoldenScore("a", 0.2, 3, 10, False),
    }
    assert quality_verdicts(baseline, measured, MARGINS) == {
        "alignment": Verdict.NOT_WORSE,
        "detail": Verdict.WORSE,
    }


def test_latency_uses_generation_medians_after_twenty_samples_per_release():
    baseline = {str(i): GoldenScore(str(i), 0, 0, 10, False) for i in range(20)}
    timings = [11] * 10 + [13] * 9 + [500]
    assert latency_ratio(baseline, timings) == 1.2
    assert latency_ratio(baseline, timings[:-1]) is None
    baseline.pop("0")
    assert latency_ratio(baseline, timings) is None


def test_zero_baseline_has_no_ratio():
    baseline = {str(i): GoldenScore(str(i), 0, 0, 0, False) for i in range(20)}
    assert latency_ratio(baseline, [10] * 20) is None


def test_calibration_is_bound_to_its_environment_and_validity():
    assert valid_margins(CALIBRATION, "gpu-a") == MARGINS
    assert valid_margins({**CALIBRATION, "valid": True}, "gpu-a") == MARGINS
    assert valid_margins(CALIBRATION, "gpu-b") is None
    assert valid_margins({**CALIBRATION, "valid": False}, "gpu-a") is None
    assert valid_margins({**CALIBRATION, "valid": "true"}, "gpu-a") is None


@pytest.mark.parametrize(
    "calibration",
    [None, [], {}, {"env_key": "gpu-a", "margins": []}, {"env_key": "gpu-a"}],
)
def test_malformed_calibration_fails_closed(calibration):
    assert valid_margins(calibration, "gpu-a") is None


@pytest.mark.parametrize(
    "value", [0, -1, float("nan"), float("inf"), "0.1", True, None]
)
def test_both_margins_must_be_finite_positive_numbers(value):
    for metric in MARGINS:
        margins = {**MARGINS, metric: value}
        assert valid_margins({**CALIBRATION, "margins": margins}, "gpu-a") is None
