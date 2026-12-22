# Does rubric-aware prompting improve criterion-level essay scoring?

A controlled experiment on the ELLIPSE corpus. One open-weight LLM scores the same essays on six criteria
under three prompts that differ only in their rubric block:

- **names**: criterion names and scale
- **full**: the official descriptor of every level
- **shuffled**: the same descriptors attached to the wrong levels

The question, hypotheses, metric, test and refutation criteria are in [PREREGISTRATION.md](PREREGISTRATION.md),
committed before any model output was produced.

## Result

600 held-out essays, 3 conditions, 3 runs (5,400 outputs, all valid). Agreement with human scores, mean of six criteria:

| | QWK [95% CI] | MAE |
|---|---|---|
| names | 0.183 [0.157, 0.211] | 0.897 |
| full | 0.328 [0.294, 0.361] | 0.684 |
| shuffled | 0.246 [0.219, 0.272] | 0.702 |
| train-mean baseline | 0 | 0.511 |
| rater 1 vs rater 2 | 0.520 | 0.498 |

The full rubric helped, against the registered prediction. Details and limits are in the [report](report/report.pdf) and the [slides](slides/slides.pdf).
Changes made after the pilot are listed under "Amendments" in the pre-registration.

## Files

| Path | Content |
|---|---|
| `config.json` | Model, revision, decoding settings and every seed |
| `rubric/rubric.json` | The ELLIPSE rubric as JSON |
| `data/sample_ids.json` | Ids of the pilot (train) and evaluation (test) essays |
| `src/common.py` | Prompts, shuffles, output schema, checks |
| `src/prepare_data.py` | Downloads the corpus at a fixed commit and draws the samples |
| `src/score.py` | Scoring; resumes after an interruption |
| `src/pilot_report.py` | Speed, format and quote checks; never reads human scores |
| `src/analyse.py` | The pre-registered analysis; writes `results/analysis.json` |
| `src/errors.py` | Error analysis, human reference and the post-hoc check; writes `results/errors.json` |
| `src/figures.py` | Draws `results/figure1.png` and `results/figure2.png` |
| `src/demo.py` | Live demo |
| `results/` | Raw model outputs of the main run and everything computed from them |
| `requirements-gpu.lock`, `requirements-demo.lock`, `requirements-analysis.txt` | Package versions |
| `AI_TOOLS.md` | Declaration of AI tools |
| `tests/` | Checks that need no GPU |

## Reproduce the results (one command, no GPU)

```
pip install -r requirements-analysis.txt   # Python 3.12
bash reproduce.sh
```

This rebuilds every number and both figures from the saved model outputs.

## Run the model again

Needs an NVIDIA GPU with 16 GB of memory. Model: `Qwen/Qwen3-8B-AWQ`, revision in `config.json`. The full run took
3.3 hours on two Kaggle T4 GPUs.

```
pip install -r requirements-gpu.lock   # Python 3.12
bash run.sh pilot 20
bash run.sh test 600
```

On Kaggle, import `kaggle/pilot.ipynb` or `kaggle/main.ipynb`, select GPU T4 x2, turn the internet on, and use Save & Run All.
`run.sh` skips outputs that already exist, so delete `results/test_shard*.jsonl` first for a fresh run.

## Demo

On Kaggle, import `kaggle/demo.ipynb`, select GPU T4 x2, turn the internet on, and use Run All. The last cell prints a link
to a page that scores a pasted essay. On your own GPU:

```
pip install -r requirements-demo.lock
python src/demo.py                    # web page
python src/demo.py --file essay.txt   # JSON in the terminal
```

Tests: `python -m pytest tests`

## Data

ELLIPSE corpus: Crossley et al. (2023), https://doi.org/10.1075/ijlcr.22026.cro. The full essays are not copied into this
repository; the model outputs contain short quotes from them. The challenge brief gives the licence as CC BY-NC-SA 4.0; the corpus README currently states CC BY 4.0.
The rubric file is adapted from the corpus repository (formatting only).
