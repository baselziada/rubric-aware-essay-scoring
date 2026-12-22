"""Checks that need no GPU. Run with: python -m pytest tests"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import (CONFIG, CRITERIA, LEVELS, RUBRIC, build_messages, output_schema, parse_output,
                    quote_is_verbatim, rubric_block, shuffled_levels)
from score import run

GOOD = json.dumps({c: {"quote": "a b", "justification": "x", "score": "3.0", "confidence": "0.5"} for c in CRITERIA})


def test_no_descriptor_keeps_its_level():
    maps = [shuffled_levels(s) for s in CONFIG["shuffle_seeds"]]
    for m in maps:
        for c in CRITERIA:
            assert sorted(m[c].values()) == LEVELS
            assert all(k != v for k, v in m[c].items())
    assert maps[0] != maps[1] != maps[2] != maps[0]
    assert maps[0] == shuffled_levels(CONFIG["shuffle_seeds"][0])


def test_full_and_shuffled_hold_the_same_text():
    full = rubric_block("full", 0)
    for r in range(3):
        shuffled = rubric_block("shuffled", r)
        assert len(full) == len(shuffled) and full != shuffled
        for c in CRITERIA:
            for level in LEVELS:
                assert RUBRIC[c][level] in shuffled


def test_only_the_rubric_block_differs():
    for r in range(3):
        rest = {build_messages("E", c, r)[1]["content"].replace(rubric_block(c, r), "#") for c in CONFIG["conditions"]}
        assert len(rest) == 1


def test_parser():
    assert parse_output(GOOD)["syntax"]["score"] == 3.0
    assert parse_output(GOOD.replace("3.0", "3.2")) is None
    assert parse_output(GOOD[:-5]) is None
    assert list(output_schema()["properties"]) == CRITERIA


def test_every_score_can_be_written_in_the_schema():
    # Numbers in an enum lose their form inside xgrammar (3.0 becomes 3), so the schema must use strings.
    fields = output_schema()["properties"]["cohesion"]["properties"]
    assert fields["score"]["enum"] == ["1.0", "1.5", "2.0", "2.5", "3.0", "3.5", "4.0", "4.5", "5.0"]
    assert all(isinstance(x, str) for x in fields["confidence"]["enum"])


def test_quotes():
    assert quote_is_verbatim("I  don\u2019t know", "Well, I don't know it")
    assert not quote_is_verbatim("I do not know", "Well, I don't know it")
    assert not quote_is_verbatim("", "text")


class FakeEngine:
    def __init__(self):
        self.calls = 0

    def generate(self, jobs, offset):
        self.calls += len(jobs)
        return [("bad" if j["id"] == "x" and offset == 0 else GOOD, 10, 5, "stop") for j in jobs]


def test_retry_and_resume(tmp_path):
    jobs = [{"id": i, "condition": "full", "run": 0, "essay": "a b"} for i in ("x", "y", "z")]
    path, engine = tmp_path / "o.jsonl", FakeEngine()
    run(engine, jobs[:2], path, 2)
    assert engine.calls == 3
    run(engine, jobs, path, 2)
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert engine.calls == 4 and [r["id"] for r in rows] == ["x", "y", "z"]
    assert rows[0]["attempts"] == 2 and all(r["valid"] for r in rows)
