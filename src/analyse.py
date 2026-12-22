"""Pre-registered analysis. Reads model outputs and human scores, writes results/analysis.json."""
import argparse
import json

import numpy as np
import pandas as pd

from common import CONFIG, CRITERIA, ROOT, quote_is_verbatim

SAMPLES = 10_000
MARGIN = 0.05
PAIRS = {"H1_full_minus_names": ("full", "names"), "H2_full_minus_shuffled": ("full", "shuffled")}


def qwk(pred, true, weight=None):
    """Quadratic weighted kappa over the first axis (essays), in closed form.

    1 - mean squared difference / the value expected if pred and true were independent.
    With quadratic weights this equals the usual confusion-matrix formula.
    `weight` holds how often each essay was drawn in a bootstrap resample.
    """
    w = np.ones(len(pred)) if weight is None else weight
    w = (w / w.sum()).reshape((-1,) + (1,) * (pred.ndim - 1))
    mp, mt = (w * pred).sum(0), (w * true).sum(0)
    vp, vt = (w * pred**2).sum(0) - mp**2, (w * true**2).sum(0) - mt**2
    expected = vp + vt + (mp - mt) ** 2
    observed = (w * (pred - true) ** 2).sum(0)
    return 1 - observed / np.where(expected > 0, expected, np.nan)


def holm(p):
    p = np.asarray(p, float)
    order, out, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def interval(x, level):
    a = (100 - level) / 2
    return [round(float(v), 4) for v in np.percentile(x, [a, 100 - a], axis=0)]


def p_value(x):
    """Two-sided bootstrap p-value for a difference of zero."""
    return min(1.0, 2 * min((np.sum(x <= 0) + 1), (np.sum(x >= 0) + 1)) / (len(x) + 1))


def decide(ci95, ci90, expected_sign):
    labels = []
    low, high = ci95
    if low > 0 or high < 0:
        labels.append("supported" if (low > 0) == (expected_sign > 0) else "refuted")
    if expected_sign < 0 and -MARGIN < ci90[0] and ci90[1] < MARGIN:
        labels.append("no meaningful difference")
    return labels or ["inconclusive"]


def load(folder, size):
    ids = json.loads((ROOT / "data" / "sample_ids.json").read_text())["test"][:size]
    rows = [json.loads(x) for f in sorted((ROOT / folder).glob("test_shard*.jsonl"))
            for x in f.read_text(encoding="utf-8").splitlines()]
    human = pd.read_csv(ROOT / "data" / "ELLIPSE_Final_github_test.csv", dtype={"text_id_kaggle": str})
    human = human.set_index("text_id_kaggle")
    conditions, runs = CONFIG["conditions"], len(CONFIG["run_seeds"])
    position = {i: k for k, i in enumerate(ids)}
    shape = (len(ids), len(conditions), runs, len(CRITERIA))
    score, confidence, quote = np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, np.nan)
    for r in rows:
        if r["id"] in position and r["valid"]:
            at = (position[r["id"]], conditions.index(r["condition"]), r["run"])
            for k, c in enumerate(CRITERIA):
                item = r["result"][c]
                score[at][k], confidence[at][k] = item["score"], item["confidence"]
                quote[at][k] = quote_is_verbatim(item["quote"], human.loc[r["id"], "full_text"])
    truth = human.loc[ids, [c.capitalize() for c in CRITERIA]].to_numpy(float)
    return ids, score, confidence, quote, truth


def analyse(score, confidence, quote, truth, train_means, samples=SAMPLES, seed=CONFIG["sample_seed"]):
    from scipy.stats import spearmanr, wilcoxon

    conditions = CONFIG["conditions"]
    missing = {c: int(np.isnan(score[:, k, :, 0]).sum()) for k, c in enumerate(conditions)}
    keep = ~np.isnan(score).any(axis=(1, 2, 3))
    score, confidence, quote, truth = score[keep], confidence[keep], quote[keep], truth[keep]
    n = len(score)
    target = np.broadcast_to(truth[:, None, None, :], score.shape)
    point = qwk(score, target)  # condition x run x criterion
    error = score - target

    rng = np.random.default_rng(seed)
    boot_q = np.empty((samples, len(conditions), len(CRITERIA)))
    boot_mae, boot_bias = np.empty_like(boot_q), np.empty_like(boot_q)
    abs_error, mean_error = np.abs(error).mean(2), error.mean(2)
    for b in range(samples):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        boot_q[b] = qwk(score, target, w).mean(1)
        boot_mae[b] = np.tensordot(w / n, abs_error, 1)
        boot_bias[b] = np.tensordot(w / n, mean_error, 1)

    out = {"essays_analysed": n, "missing_outputs": missing, "conditions": {}, "hypotheses": {}, "exploratory": []}
    for k, c in enumerate(conditions):
        runs = score[:, k]
        pairs = [(0, 1), (0, 2), (1, 2)]
        rho = spearmanr(confidence[:, k].ravel(), np.abs(error[:, k]).ravel()).statistic
        out["conditions"][c] = {
            "qwk": round(float(point[k].mean()), 4), "qwk_ci95": interval(boot_q[:, k].mean(1), 95),
            "qwk_by_run": [round(float(x), 4) for x in point[k].mean(1)],
            "mae": round(float(abs_error[:, k].mean()), 4), "mae_ci95": interval(boot_mae[:, k].mean(1), 95),
            "bias": round(float(mean_error[:, k].mean()), 4), "bias_ci95": interval(boot_bias[:, k].mean(1), 95),
            "run_to_run_qwk": round(float(np.mean([qwk(runs[:, i], runs[:, j]).mean() for i, j in pairs])), 4),
            "verbatim_quotes": round(float(quote[:, k].mean()), 4),
            "confidence_mean": round(float(confidence[:, k].mean()), 4),
            "confidence_error_spearman": None if np.isnan(rho) else round(float(rho), 4),
            "criteria": {
                name: {"qwk": round(float(point[k, :, j].mean()), 4), "qwk_ci95": interval(boot_q[:, k, j], 95),
                       "mae": round(float(abs_error[:, k, j].mean()), 4), "mae_ci95": interval(boot_mae[:, k, j], 95),
                       "bias": round(float(mean_error[:, k, j].mean()), 4)}
                for j, name in enumerate(CRITERIA)},
        }

    raw = []
    for (name, (a, b)), sign in zip(PAIRS.items(), (-1, 1)):
        a, b = conditions.index(a), conditions.index(b)
        d = (boot_q[:, a] - boot_q[:, b]).mean(1)
        gap = abs_error[:, a].mean(1) - abs_error[:, b].mean(1)
        raw.append(p_value(d))
        out["hypotheses"][name] = {
            "difference": round(float(point[a].mean() - point[b].mean()), 4),
            "ci95": interval(d, 95), "ci90": interval(d, 90), "p": raw[-1],
            "decision": decide(interval(d, 95), interval(d, 90), sign),
            "abs_error_difference": round(float(gap.mean()), 4),
            "cohens_dz": round(float(gap.mean() / gap.std(ddof=1)), 4),
            "wilcoxon_p": float(wilcoxon(gap).pvalue),
        }
        for j, criterion in enumerate(CRITERIA):
            dj = boot_q[:, a, j] - boot_q[:, b, j]
            out["exploratory"].append({"comparison": name, "criterion": criterion,
                                       "difference": round(float((point[a, :, j] - point[b, :, j]).mean()), 4),
                                       "ci95": interval(dj, 95), "p": p_value(dj)})
    for h, p in zip(out["hypotheses"].values(), holm(raw)):
        h["p_holm"] = float(p)
    for row, p in zip(out["exploratory"], holm([r["p"] for r in out["exploratory"]])):
        row["p_holm"] = float(p)

    base = np.round(np.asarray(train_means) * 2) / 2
    out["baseline_train_mean"] = {"prediction": dict(zip(CRITERIA, base.tolist())), "qwk": 0.0,
                                  "mae": round(float(np.abs(truth - base).mean()), 4),
                                  "mae_by_criterion": dict(zip(CRITERIA, np.abs(truth - base).mean(0).round(4).tolist()))}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--folder", default="results")
    a = p.parse_args()
    _, score, confidence, quote, truth = load(a.folder, a.size)
    train = pd.read_csv(ROOT / "data" / "ELLIPSE_Final_github_train.csv")
    means = train[[c.capitalize() for c in CRITERIA]].mean().to_numpy()
    report = analyse(score, confidence, quote, truth, means)
    text = json.dumps(report, indent=2)
    (ROOT / a.folder / "analysis.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
