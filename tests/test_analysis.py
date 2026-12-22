"""Checks of the statistics on simulated scores."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from analyse import analyse, decide, holm, qwk


def matrix_qwk(a, b):
    a, b = (np.asarray(a) * 2).astype(int), (np.asarray(b) * 2).astype(int)
    n = 11
    observed = np.zeros((n, n))
    np.add.at(observed, (a, b), 1)
    w = (np.arange(n)[:, None] - np.arange(n)) ** 2
    expected = np.outer(observed.sum(1), observed.sum(0)) / observed.sum()
    return 1 - (w * observed).sum() / (w * expected).sum()


def simulate(noise, n=400, seed=0):
    rng = np.random.default_rng(seed)
    ability = rng.normal(3, 0.6, (n, 1))
    grid = lambda x: np.clip(np.round(x * 2) / 2, 1, 5)
    truth = grid(ability + rng.normal(0, 0.3, (n, 6)))
    score = np.stack([grid(ability[:, None] + rng.normal(0, s, (n, 3, 6))) for s in noise], 1)
    ones = np.ones_like(score)
    return score, ones * rng.random(score.shape), ones, truth


def test_qwk_matches_confusion_matrix_and_resampling():
    s, _, _, t = simulate([0.5, 0.5, 0.5])
    a, b = s[:, 0, 0, 0], t[:, 0]
    assert abs(qwk(a, b) - matrix_qwk(a, b)) < 1e-9
    i = np.random.default_rng(1).integers(0, 400, 400)
    w = np.bincount(i, minlength=400).astype(float)
    assert abs(qwk(a, b, w) - matrix_qwk(a[i], b[i])) < 1e-9


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_decisions():
    assert decide([-0.10, -0.06], [-0.09, -0.07], -1) == ["supported"]
    assert decide([0.06, 0.10], [0.07, 0.09], -1) == ["refuted"]
    assert decide([-0.03, 0.02], [-0.02, 0.01], -1) == ["no meaningful difference"]
    assert decide([-0.04, -0.01], [-0.03, -0.02], -1) == ["supported", "no meaningful difference"]
    assert decide([-0.09, 0.02], [-0.08, 0.01], -1) == ["inconclusive"]
    assert decide([-0.03, 0.02], [-0.02, 0.01], 1) == ["inconclusive"]


def test_known_effects_are_recovered():
    # order of conditions: names, full, shuffled
    r = analyse(*simulate([0.3, 0.9, 1.6]), train_means=[3] * 6, samples=500)
    assert r["hypotheses"]["H1_full_minus_names"]["decision"] == ["supported"]
    assert r["hypotheses"]["H2_full_minus_shuffled"]["decision"] == ["supported"]
    r = analyse(*simulate([0.5, 0.5, 0.5], n=600), train_means=[3] * 6, samples=500)
    assert r["hypotheses"]["H1_full_minus_names"]["decision"] == ["no meaningful difference"]


def test_missing_outputs_drop_the_whole_essay():
    s, c, q, t = simulate([0.5, 0.5, 0.5])
    s[3, 1, 2] = np.nan
    r = analyse(s, c, q, t, train_means=[3] * 6, samples=50)
    assert r["essays_analysed"] == 399 and r["missing_outputs"] == {"names": 0, "full": 1, "shuffled": 0}
