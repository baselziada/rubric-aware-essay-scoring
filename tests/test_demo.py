"""The demo logic with a fake model."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import CRITERIA
from demo import score_essay


class Fake:
    def __init__(self, bad):
        self.bad = bad

    def generate(self, jobs, offset):
        self.bad -= 1
        good = {c: {"quote": "teh dog", "justification": "x", "score": "2.5", "confidence": "0.8"} for c in CRITERIA}
        return [("bad" if self.bad >= 0 else json.dumps(good), 1, 1, "stop")]


def test_demo_scores_retries_and_checks_quotes():
    result = score_essay(Fake(1), " I saw teh dog. ", "full")
    assert list(result) == CRITERIA and result["syntax"]["score"] == 2.5
    assert all(v["quote_found_in_essay"] for v in result.values())
    assert not score_essay(Fake(0), "Nothing here.", "full")["syntax"]["quote_found_in_essay"]
    with pytest.raises(ValueError):
        score_essay(Fake(3), "An essay.", "full")
    with pytest.raises(ValueError):
        score_essay(Fake(0), "  ", "full")
