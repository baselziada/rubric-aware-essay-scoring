"""Error analysis (exploratory): by criterion, by score level, by essay, and of the quotes.

Also gives the human reference on exactly the essays that were scored.
Writes results/errors.json and results/worst_essays.csv.
"""
import argparse
import difflib
import json
import urllib.request
import warnings
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analyse import load, qwk
from common import CONFIG, CRITERIA, ROOT, normalise, quote_is_verbatim
from prepare_data import BASE

RAW = "ellipsis_raw_rater_scores_anon_all_essay"
COLUMNS = [c.capitalize() for c in CRITERIA]


def r4(x):
    return None if x is None or np.isnan(x) else round(float(x), 4)


def by_criterion(values):
    return {c: r4(v) for c, v in zip(CRITERIA, values)} | {"mean": r4(np.mean(values))}


def rater_scores():
    path = ROOT / "data" / f"{RAW}.zip"
    if not path.exists():
        urllib.request.urlretrieve(BASE + path.name, path)
    with zipfile.ZipFile(path) as z, z.open(f"{RAW}.csv", pwd=b"ellipse_raw_data") as f:
        raw = pd.read_csv(f, encoding="utf-8", encoding_errors="replace", dtype={"text_id_kaggle": str})
    return raw.dropna(subset=["text_id_kaggle"]).drop_duplicates("text_id_kaggle").set_index("text_id_kaggle")


def human_reference(ids, score):
    """Rater 1 against rater 2, and the model against each single rater, on the same essays."""
    raw = rater_scores()
    has = np.array([i in raw.index for i in ids])
    frame = raw.loc[np.array(ids)[has]]
    one, two = (frame[[f"{c}_{k}" for c in COLUMNS]].to_numpy(float) for k in (1, 2))
    ok = ~(np.isnan(one) | np.isnan(two)).any(1)
    one, two, model = one[ok], two[ok], score[has][ok]
    out = {"essays": int(ok.sum()), "rater1_vs_rater2": by_criterion(qwk(one, two)),
           "rater1_vs_rater2_mae": by_criterion(np.abs(one - two).mean(0)), "model_vs_single_rater": {}}
    for k, c in enumerate(CONFIG["conditions"]):
        pairs = [qwk(model[:, k, r], h) for r in range(model.shape[2]) for h in (one, two)]
        out["model_vs_single_rater"][c] = by_criterion(np.mean(pairs, 0))
    return out


def by_level(score, truth):
    """Mean model score and bias at each human score level, all criteria pooled."""
    out = {}
    for k, c in enumerate(CONFIG["conditions"]):
        mean = score[:, k].mean(1)
        out[c] = [{"human": float(h), "n": int((truth == h).sum()), "model_mean": r4(mean[truth == h].mean()),
                   "bias": r4((mean - truth)[truth == h].mean()),
                   "mae": r4(np.abs(score[:, k] - truth[:, None])[np.broadcast_to((truth == h)[:, None], score[:, k].shape)].mean())}
                  for h in np.unique(truth)]
    return out


def spread(score, truth):
    """How much the scores vary between essays and between the six criteria of one essay."""
    out = {"human": {"sd": r4(truth.std(0).mean()), "within_essay_sd": r4(truth.std(1).mean()),
                     "six_identical": r4((np.ptp(truth, axis=1) == 0).mean())}}
    for k, c in enumerate(CONFIG["conditions"]):
        s = score[:, k]
        out[c] = {"sd": r4(s.std(0).mean()), "within_essay_sd": r4(s.std(2).mean()),
                  "six_identical": r4((np.ptp(s, axis=2) == 0).mean()),
                  "distribution": {str(v): r4((s == v).mean()) for v in np.unique(s)}}
    return out


def by_essay(ids, score, truth, words):
    error = np.abs(score - truth[:, None, None]).mean((2, 3))
    out = {}
    for k, c in enumerate(CONFIG["conditions"]):
        out[c] = {"essay_mae_quantiles": [r4(v) for v in np.quantile(error[:, k], [0.05, 0.25, 0.5, 0.75, 0.95])],
                  "spearman_error_words": r4(spearmanr(error[:, k], words).statistic),
                  "spearman_score_words": r4(spearmanr(score[:, k].mean((1, 2)), words).statistic)}
    out["spearman_human_words"] = r4(spearmanr(truth.mean(1), words).statistic)
    table = pd.DataFrame(error.round(3), columns=[f"mae_{c}" for c in CONFIG["conditions"]], index=ids)
    table["words"], table["human_mean"] = words, truth.mean(1).round(3)
    for k, c in enumerate(CONFIG["conditions"]):
        table[f"model_mean_{c}"] = score[:, k].mean((1, 2)).round(3)
    return out, table.sort_values(f"mae_{CONFIG['conditions'][0]}", ascending=False)


def quotes(folder, ids, text):
    """Verbatim share by criterion, and how close the other quotes are to the essay."""
    keep, tally = set(ids), {c: [] for c in CONFIG["conditions"]}
    for f in sorted((ROOT / folder).glob("test_shard*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["id"] not in keep or not row["valid"]:
                continue
            essay = normalise(text[row["id"]])
            used = [normalise(v["quote"]) for v in row["result"].values()]
            for criterion, quote in zip(CRITERIA, used):
                exact = quote_is_verbatim(quote, essay)
                kind = "verbatim"
                if not exact:
                    block = difflib.SequenceMatcher(None, essay.lower(), quote.lower(), autojunk=False)
                    size = sum(m.size for m in block.get_matching_blocks() if m.size >= 5)
                    kind = "altered" if quote and size / len(quote) >= 0.7 else "not_in_essay"
                tally[row["condition"]].append((criterion, kind, len(quote.split()), used.count(quote) > 1))
    out = {}
    for c, rows in tally.items():
        t = pd.DataFrame(rows, columns=["criterion", "kind", "words", "repeated"])
        out[c] = {"kinds": {k: r4(v) for k, v in t["kind"].value_counts(normalize=True).items()},
                  "verbatim_by_criterion": {k: r4((g["kind"] == "verbatim").mean()) for k, g in t.groupby("criterion", sort=False)},
                  "within_3_to_20_words": r4(t["words"].between(3, 20).mean()),
                  "over_20_words": r4((t["words"] > 20).mean()),
                  "same_quote_for_two_criteria": r4(t["repeated"].mean())}
    return out


def post_hoc(score, truth, samples=2000, splits=200):
    """Added after seeing the results. How much of each gain is only a smaller constant offset?

    Pearson correlation ignores any constant shift. The shift test removes each condition's mean
    error, learned on a random half of the essays, and scores the other half.
    """
    names = CONFIG["conditions"]
    target = np.broadcast_to(truth[:, None, None], score.shape)

    def pearson(idx):
        x, y = score[idx], target[idx]
        x, y = (x - x.mean(0)) / x.std(0), (y - y.mean(0)) / y.std(0)
        return (x * y).mean(0)

    n, rng = len(score), np.random.default_rng(CONFIG["sample_seed"])
    boot = np.array([pearson(rng.integers(0, n, n)).mean((1, 2)) for _ in range(samples)])
    full = names.index("full")
    out = {"pearson": {c: r4(v) for c, v in zip(names, pearson(np.arange(n)).mean((1, 2)))},
           "pearson_difference_ci95": {
               f"full_minus_{c}": [r4(v) for v in np.percentile(boot[:, full] - boot[:, names.index(c)], [2.5, 97.5])]
               for c in ("names", "shuffled")}}
    shifted = []
    for _ in range(splits):
        order = rng.permutation(n)
        fit, test = order[: n // 2], order[n // 2:]
        moved = np.clip(np.round((score[test] - (score[fit] - target[fit]).mean(0)) * 2) / 2, 1, 5)
        shifted.append([qwk(moved, target[test]).mean((1, 2)), np.abs(moved - target[test]).mean((0, 2, 3))])
    for k, metric in enumerate(("qwk", "mae")):
        out[f"{metric}_after_shift"] = {c: r4(v) for c, v in zip(names, np.mean(shifted, 0)[k])}
    out["shuffled_qwk_by_shuffle_and_criterion"] = np.round(qwk(score, target)[names.index("shuffled")], 3).tolist()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--folder", default="results")
    a = p.parse_args()
    ids, score, _, _, truth = load(a.folder, a.size)
    keep = ~np.isnan(score).any(axis=(1, 2, 3))
    ids, score, truth = list(np.array(ids)[keep]), score[keep], truth[keep]
    frame = pd.read_csv(ROOT / "data" / "ELLIPSE_Final_github_test.csv", dtype={"text_id_kaggle": str})
    text = frame.set_index("text_id_kaggle")["full_text"]
    words = np.array([len(text[i].split()) for i in ids])
    essay_summary, table = by_essay(ids, score, truth, words)
    report = {"essays": len(ids), "human_reference": human_reference(ids, score), "by_level": by_level(score, truth),
              "spread": spread(score, truth), "by_essay": essay_summary, "quotes": quotes(a.folder, ids, text), "post_hoc": post_hoc(score, truth)}
    (ROOT / a.folder / "errors.json").write_text(json.dumps(report, indent=2))
    table.to_csv(ROOT / a.folder / "worst_essays.csv", index_label="text_id_kaggle")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
