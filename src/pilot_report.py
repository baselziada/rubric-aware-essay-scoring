"""Technical pilot report: speed, format, quotes and range of scores. Human scores are never read."""
import json
from collections import Counter

import pandas as pd

from common import CONFIG, ROOT, quote_is_verbatim


def main(folder="results", max_hours=5.0):
    rows = [json.loads(x) for f in sorted((ROOT / folder).glob("pilot_shard*.jsonl"))
            for x in f.read_text(encoding="utf-8").splitlines()]
    shards = len(list((ROOT / folder).glob("pilot_shard*.jsonl")))
    frame = pd.read_csv(ROOT / "data" / "ELLIPSE_Final_github_train.csv",
                        usecols=["text_id_kaggle", "full_text"], dtype={"text_id_kaggle": str})
    essays = frame.set_index("text_id_kaggle")["full_text"]
    expected = CONFIG["pilot_size"] * len(CONFIG["conditions"]) * len(CONFIG["run_seeds"])
    report = {"outputs": len(rows), "expected": expected, "conditions": {}}
    for c in CONFIG["conditions"]:
        part = [r for r in rows if r["condition"] == c]
        quotes = [quote_is_verbatim(v["quote"], essays[r["id"]])
                  for r in part if r["valid"] for v in r["result"].values()]
        report["conditions"][c] = {
            "outputs": len(part),
            "valid": sum(r["valid"] for r in part),
            "valid_first_attempt": sum(r["valid"] and r["attempts"] == 1 for r in part),
            "verbatim_quotes": round(sum(quotes) / len(quotes), 3) if quotes else None,
            "scores_given": dict(sorted(Counter(v["score"] for r in part if r["valid"] for v in r["result"].values()).items())),
            "confidences_given": dict(sorted(Counter(v["confidence"] for r in part if r["valid"] for v in r["result"].values()).items())),
            "mean_tokens_in": round(sum(r["tokens_in"] for r in part) / len(part)) if part else None,
            "mean_tokens_out": round(sum(r["tokens_out"] for r in part) / len(part)) if part else None,
        }
    seconds = sum(r["batch_seconds_per_item"] for r in rows) / len(rows) / shards
    calls = len(CONFIG["conditions"]) * len(CONFIG["run_seeds"])
    hours = {n: round(n * calls * seconds / 3600, 2) for n in (600, 400, 300)}
    report["seconds_per_call_all_gpus"] = round(seconds, 3)
    report["projected_hours"] = hours
    report["sample_size_by_rule"] = next((n for n, h in hours.items() if h <= max_hours), None)
    text = json.dumps(report, indent=2)
    (ROOT / folder / "pilot_report.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
