"""Download ELLIPSE at a fixed commit and draw the pilot and test samples."""
import json
import random
import urllib.request
import zipfile

import pandas as pd

from common import CONFIG, ROOT

BASE = f"https://raw.githubusercontent.com/scrosseye/ELLIPSE-Corpus/{CONFIG['corpus_commit']}/"
TRAIN = "ELLIPSE_Final_github_train.csv"
TEST_ZIP = "ELLIPSE_Final_github_test.zip"
TEST = "ELLIPSE_Final_github_test.csv"
ZIP_PASSWORD = b"ellipse_test"  # published in the corpus README


def main():
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    for name in (TRAIN, TEST_ZIP):
        if not (data / name).exists():
            urllib.request.urlretrieve(BASE + name, data / name)
    if not (data / TEST).exists():
        with zipfile.ZipFile(data / TEST_ZIP) as z:
            z.extract(TEST, data, pwd=ZIP_PASSWORD)

    ids = {}
    for split, file, size in (("pilot", TRAIN, CONFIG["pilot_size"]), ("test", TEST, CONFIG["test_size_max"])):
        frame = pd.read_csv(data / file, dtype={"text_id_kaggle": str})
        population = sorted(frame["text_id_kaggle"])
        ids[split] = random.Random(CONFIG["sample_seed"]).sample(population, size)
    path = ROOT / "data" / "sample_ids.json"
    if path.exists() and json.loads(path.read_text()) != ids:
        raise SystemExit("The drawn sample differs from the committed sample_ids.json")
    path.write_text(json.dumps(ids, indent=1))
    print({k: len(v) for k, v in ids.items()})


if __name__ == "__main__":
    main()
