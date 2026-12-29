import json
from collections import Counter
from pathlib import Path

GOLDEN = Path(__file__).resolve().parents[1] / "golden"


def test_golden_set_has_fixed_pairs_and_both_splits_in_each_category():
    rows = [
        json.loads(line)
        for line in (GOLDEN / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == len({row["prompt"] for row in rows}) == 60
    assert Counter(row["split"] for row in rows) == {"gate": 20, "probe": 40}
    for i, row in enumerate(rows, 1):
        assert set(row) == {"id", "split", "seed", "prompt"}
        assert row["id"] == f"g{i:03d}"
        assert row["seed"] == 1000 + i
        assert 1 <= len(row["prompt"].strip()) <= 1000
    for category in range(6):
        assert {row["split"] for row in rows[category::6]} == {"gate", "probe"}
    assert "CC0" in (GOLDEN / "LICENSE.md").read_text(encoding="utf-8")
