# Does rubric-aware prompting improve criterion-level essay scoring?

A controlled experiment on the ELLIPSE corpus. One open-weight LLM scores the same essays on six criteria
under three prompts that differ only in their rubric block:

- **names**: criterion names and scale
- **full**: the official descriptor of every level
- **shuffled**: the same descriptors attached to the wrong levels

The question, hypotheses, metric, test and refutation criteria are in [PREREGISTRATION.md](PREREGISTRATION.md),
committed before any model output was produced.

Status: code ready, technical pilot not yet run.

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
| `tests/` | Checks that need no GPU |

## Run

Needs an NVIDIA GPU with 16 GB of memory. Written for a Kaggle session with two T4 GPUs.

```
pip install -r requirements-gpu.txt
bash run.sh pilot 20
```

On Kaggle, import `kaggle/pilot.ipynb`, select GPU T4 x2, turn the internet on, and use Save & Run All.

Tests: `python -m pytest tests`

## Data

ELLIPSE corpus: Crossley et al. (2023), https://doi.org/10.1075/ijlcr.22026.cro. The essays are not copied into this
repository. The challenge brief gives the licence as CC BY-NC-SA 4.0; the corpus README currently states CC BY 4.0.
The rubric file is adapted from the corpus repository (formatting only).
