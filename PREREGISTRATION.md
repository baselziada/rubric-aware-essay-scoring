# Pre-registration: Does rubric-aware prompting improve criterion-level essay scoring?

Author: Basel Zeyada
Date: 22 December 2026
Rule: this file is committed before any model output is produced. Later changes go under "Amendments", with date and reason.

## 1. Question

Does giving an LLM the full scoring rubric improve its agreement with expert raters on the ELLIPSE corpus, compared with giving it only the criterion names? If the rubric changes the scores, is the model using the meaning of the level descriptors?

## 2. Conditions (the only factor that varies)

| Condition | Rubric block in the prompt |
|---|---|
| Names | The six criterion names and the 1.0-5.0 scale |
| Full | The same, plus the official descriptor for each level (1-5) of each criterion |
| Shuffled | The same text as Full, but within each criterion the five descriptors are attached to the wrong levels (no descriptor keeps its own level) |

Full and Shuffled contain the same descriptors, so they match in content and length. A difference between them can only come from which descriptor is attached to which level.

Three shuffles are generated from fixed seeds, one per run, so the result does not depend on a single shuffle.

## 3. Hypotheses

**H1 (primary). Full vs Names.** Expected direction: Full scores LOWER than Names.
Reason: Kucia et al. (2026) compare the same two prompt types with five open-weight models. On their two multi-trait datasets, the short prompt agreed better with human scores in 7 of 10 model-dataset pairs, the full guidelines in 2, with 1 tie. For the model closest in size to ours, Llama-3.1-8B, the short prompt was better on both: mean QWK 0.184 against 0.173 on ELLIPSE and 0.267 against 0.216 on DREsS. The expected difference on ELLIPSE is therefore negative but may be small, and the evidence is mixed there: two larger models did better with the full guidelines.

The test is two-sided, so a result in the other direction can be detected.

- Supported: the 95% CI of QWK(Full) - QWK(Names) is entirely below 0.
- Refuted: the 95% CI is entirely above 0 (the full rubric helps).
- No meaningful difference: the 90% CI lies entirely inside -0.05 to +0.05 (equivalence test at the 5% level). A QWK change of 0.05 is taken as the smallest one of practical interest. This label can apply together with "supported" or "refuted" when a difference is detectable but small.
- Inconclusive: none of the above.

**H2 (secondary). Full vs Shuffled.** Expected direction: Full scores HIGHER than Shuffled.

- Supported: the 95% CI of QWK(Full) - QWK(Shuffled) is entirely above 0. The model uses the level descriptors.
- Refuted: the 95% CI is entirely below 0.
- Inconclusive: the 95% CI contains 0. There is then no evidence that the model uses the link between descriptors and levels.

## 4. Data

- Source: ELLIPSE corpus, GitHub commit 710963bbf1acf23a28e40643d9f937d06f047dd4.
- The corpus's own split is kept: 3,911 train and 2,571 test essays (39.7% held out).
- Evaluation sample: up to 600 essays drawn by simple random sampling from the test split, seed 20261222. The size is fixed by the rule below before any test essay is scored.
- Train essays are used only for the baseline, for prompt debugging and for the technical pilot.
- No test essay is used to write or adjust a prompt.

**Sample size rule.** The technical pilot measures speed. The sample is the largest of 600, 400 or 300 essays whose projected run time is at most 5 hours of one Kaggle session with two T4 GPUs, taken from the start of the same random order. The chosen size is recorded as an amendment.

**Why up to 600.** Using the two human raters on the test split, the 95% half-width of a mean QWK is about 0.052 at n = 300, 0.044 at n = 400 and 0.035 at n = 600. This is a guide only: the paired difference between two model conditions may be more or less precise. A difference as small as the 0.011 reported for Llama-3.1-8B is unlikely to be detected at any of these sizes, which is why the equivalence margin is set in advance.

## 5. Held constant

- Model: Qwen/Qwen3-8B-AWQ (4-bit), revision 4da05a8edb55c6046cce958586c33b61da07bb79, thinking mode off
- Software versions, hardware type and output schema
- Instructions, criterion order, essay text (complete, never truncated)
- Decoding: temperature 0.7, top_p 0.8, top_k 20, presence penalty 0
- One call returns all six criteria
- Three runs per condition with seeds 11, 22 and 33, the same seeds in every condition

The model card recommends a presence penalty of 1.5 for quantized models. It is set to 0 because the penalty discourages repeating words, and the output must quote the essay verbatim.

Total at 600 essays: 600 x 3 conditions x 3 runs = 5,400 calls (2,700 at 300 essays).

## 6. Output

For each criterion, in this order: a verbatim quote from the essay, a short justification, a score from {1.0, 1.5, ..., 5.0}, and a confidence from {0.0, 0.1, ..., 1.0}. The order is the same in every condition. The JSON schema is enforced during decoding.

## 7. Measures

- **Primary:** quadratic weighted kappa (QWK) against the released human score, on the nine score levels, averaged over the six criteria and the three runs.
- **Secondary:** QWK per criterion, mean absolute error (MAE), mean signed error (bias), run-to-run agreement, share of quotes found verbatim in the essay, relation between confidence and error.

**Baseline.** The train-set mean of each criterion, rounded to the nearest 0.5. A constant prediction has QWK 0, so MAE is the informative comparison.

**Human ceiling.** QWK between the two human raters: 0.47 to 0.52 across criteria on the 2,549 test essays that could be matched to the raw rater file. The kappas published in the corpus paper (0.518 to 0.593) are reported next to it. The released score is the average of two raters and is less noisy than one rater, so rater-to-rater QWK is a reference point and not a strict upper limit.

## 8. Analysis

- Paired bootstrap over essays: 10,000 resamples, seed 20261222. Each resample keeps all conditions, runs and criteria of an essay together.
- 95% percentile intervals. Two-sided bootstrap p-values, Holm-corrected over H1 and H2.
- Effect size: the QWK difference. Also Cohen's dz on the per-essay difference in absolute error, with a Wilcoxon signed-rank test as a check.
- Per-criterion comparisons are exploratory and Holm-corrected over 12 tests.

**Invalid outputs.** An output that is not valid is retried up to two times with new fixed seeds, then counted as missing. The main analysis uses essays that are complete in all conditions and runs. Missing counts are reported per condition.

## 9. Technical pilot

20 train essays, all three conditions. It checks speed, valid JSON and verbatim quotes only. Agreement with human scores is not computed in the pilot.

## 10. Threats to validity

- **Contamination:** the train split was released on Kaggle in 2022 and the test file is public on GitHub, so the model may have seen essays or scores. This could raise all conditions; it does not by itself favour one.
- **Prompt sensitivity:** one wording is tested per condition.
- **Length:** Names is shorter than Full. H1 therefore mixes rubric content with prompt length. H2 does not.
- **Rubric gaps:** the rubric describes whole levels only, while scores use half points.
- **Generality:** one 8B, 4-bit model and one corpus.
- **Label noise:** human agreement is moderate.

## Amendments

All amendments were made on 22 December 2026, after the technical pilot on 20 training essays and before any test essay was scored. The pilot outputs were not compared with human scores.

1. **Sample size: 600 essays.** The pilot projects 3.38 hours for 600 essays on two T4 GPUs, below the 5-hour limit, so the rule in section 4 gives 600.
2. **Inference engine: vLLM 0.8.5.post1 instead of 0.10.2.** Version 0.10.2 was too slow on T4 GPUs to finish the pilot: 11 and 13 of 90 outputs per GPU after about 26 minutes. The model, its revision and the decoding settings did not change. All package versions are pinned in `requirements-gpu.lock`.
3. **Output format: scores and confidences are constrained as strings and then converted to numbers.** With numeric values, the JSON constraint library stored 3.0 as "3", so the model could not write "3.0" and was pushed to 3.5. In a first complete pilot run, 1,079 of the 1,080 scores were half scores (1.5, 2.5, 3.5, 4.5). That run was discarded and the pilot was repeated. The prompt text did not change.

Final pilot: 180 of 180 outputs were valid on the first attempt. Quotes were verbatim in 93.6% (names), 89.2% (full) and 91.7% (shuffled) of cases.
