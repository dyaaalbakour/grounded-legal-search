# Grounded legal search experiments: evaluation report

Written by `gls-report` from the files in `results/`; do not edit by hand. The setup and how to run it are in the [README](../README.md). Every judge disagreement is listed in [disagreements.md](disagreements.md), and [viewer.html](viewer.html) (download it and open it in a browser) shows every question, answer and full contract.

## Results

Recall and MRR are over the 20 answerable questions. Correct decline is over the 10 unanswerable questions, wrong decline over the 20 answerable ones. V1 to V4 give plain answers with no citations or quotes, so citation validity and quote overlap do not apply to them.

### Retrieval (V1 to V4)

| Variant | Adds | recall@10 | recall@8 | MRR@10 |
|---|---|---|---|---|
| V1 | BM25, plain answer | 0.80 | 0.75 | 0.43 |
| V2 | dense, plain answer | 0.85 | 0.85 | 0.63 |
| V3 | hybrid (RRF), plain answer | 0.80 | 0.80 | 0.54 |
| V4 | + reranker, plain answer | 0.80 | 0.80 | 0.56 |

### Answers (V1 to V7)

**Citation validity** share of citations whose ID and quote pass the validator.

**Faithfulness (auto)**: share of answer sentences the entailment model marks as supported.

**Abstention (Correct/Wrong Decline)** : on the 10 unanswerable questions, the share correctly declined; on the 20 answerable ones, the share wrongly declined.

**Quote overlaps gold** (automatic, rough): whether the answer's quotes overlap the gold span.
Cost and latency: tokens in and out, estimated cost, and seconds per question for each variant

| Variant | Adds | Citation validity | Faithfulness (auto) | Correct decline | Wrong decline | Quote overlaps gold | $ per question | s per question |
|---|---|---|---|---|---|---|---|---|
| V1 | BM25, plain answer | – | 0.72 | 1.00 | 0.35 | – | 0.00020 | 0.72 |
| V2 | dense, plain answer | – | 0.84 | 1.00 | 0.20 | – | 0.00019 | 0.76 |
| V3 | hybrid (RRF), plain answer | – | 0.86 | 1.00 | 0.20 | – | 0.00018 | 0.77 |
| V4 | + reranker, plain answer | – | 0.70 | 1.00 | 0.15 | – | 0.00022 | 1.18 |
| V5 | + cited structured answer | 1.00 | 0.91 | 1.00 | 0.15 | 0.85 | 0.00027 | 1.91 |
| V6 | + citation validator | 1.00 | 0.91 | 1.00 | 0.15 | 0.85 | 0.00027 | 1.91 |
| V7 | + entailment check | 1.00 | 0.96 | 1.00 | 0.30 | 0.70 | 0.00027 | 1.95 |

V6 Citation validator. A quote must appear in a cited chunk that was shown, after normalising case, quote marks, dashes and spaces ("..." may join fragments). A citation needs at least one valid quote. Sentences left with no valid citation are dropped; if none remain, the answer becomes a decline

V7 Entailment check (nli-deberta-v3-base). The premise is the sentence's own valid quotes, or its cited chunks if the quotes are under 40 characters. A sentence stays if P(entailment) ≥ 0.5; if none stay, the answer becomes a decline

### DeepEval by variant (V1 to V7)

DeepEval faithfulness and the DAG scored every variant's 30 answers once, with DeepSeek V4 Pro as the judge (`gls-judge-variants`). Faithfulness passes at 0.5 and the DAG at 0.7; the V4 and V7 rows are DeepSeek V4 Pro's first run in the judge tables below. The DAG asks whether every statement is cited, so it fails every plain answer of V1 to V4 at that step, and their DAG passes are correct declines. The last DAG columns count where each failed item ended in the tree. The judge calls behind this table cost $1.30.

| Variant | Adds | Faithfulness pass rate | Faithfulness mean | DAG pass rate | DAG mean | DAG fail: not cited | DAG fail: wrong refusal | DAG fail: unsupported or off-question | Errors |
|---|---|---|---|---|---|---|---|---|---|
| V1 | BM25, plain answer | 0.97 | 0.97 | 0.53 | 0.63 | 14 | 0 | 0 | 1 |
| V2 | dense, plain answer | 0.97 | 0.97 | 0.40 | 0.51 | 16 | 2 | 0 | 0 |
| V3 | hybrid (RRF), plain answer | 0.86 | 0.86 | 0.47 | 0.57 | 16 | 0 | 0 | 1 |
| V4 | + reranker, plain answer | 0.93 | 0.93 | 0.40 | 0.51 | 17 | 1 | 0 | 0 |
| V5 | + cited structured answer | 1.00 | 1.00 | 0.90 | 0.94 | 0 | 1 | 2 | 0 |
| V6 | + citation validator | 1.00 | 1.00 | 0.90 | 0.94 | 0 | 1 | 2 | 0 |
| V7 | + entailment check | 1.00 | 1.00 | 0.77 | 0.83 | 0 | 4 | 3 | 0 |

### The judges

Each DeepEval metric ran with two judge models on the same 60 items (the V4 and V7 answers to the 30 questions), twice each; the entailment check needs no LLM.

| Judge | Pass at | Pass rate | V4 | V7 | Same verdict on rerun | Same score on rerun | Errors |
|---|---|---|---|---|---|---|---|
| DeepEval faithfulness · DeepSeek V4 Pro | 0.50 | 0.97 | 0.93 | 1.00 | 0.95 | 0.93 | 0 |
| DeepEval faithfulness · Kimi K3 | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 |
| DeepEval DAG · DeepSeek V4 Pro | 0.70 | 0.58 | 0.40 | 0.77 | 0.95 | 0.95 | 0 |
| DeepEval DAG · Kimi K3 | 0.70 | 0.60 | 0.40 | 0.80 | 0.98 | 0.98 | 0 |
| Entailment check (V7 premise) | 0.50 | 0.88 | 0.77 | 1.00 | – | – | 0 |
| Entailment check (all excerpts) | 0.50 | 0.87 | 0.77 | 0.97 | – | – | 0 |

### The two judge models against each other

| Metric | Items | Agreement | Cohen's kappa | Both pass | Both fail | Only DeepSeek V4 Pro fails | Only Kimi K3 fails | Same score |
|---|---|---|---|---|---|---|---|---|
| DeepEval faithfulness | 60 | 0.97 | 0.00 | 58 | 0 | 2 | 0 | 0.95 |
| DeepEval DAG | 60 | 0.95 | 0.90 | 34 | 23 | 2 | 1 | 0.95 |

Cohen's kappa is 0 whenever one judge never fails (DeepEval faithfulness · Kimi K3), however high the agreement; the counts show what happened.

Agreement (kappa) by slice:

| Metric | V4 | V7 | Answers only | Declines only |
|---|---|---|---|---|
| DeepEval faithfulness | 0.93 (0.00), n=30 | 1.00 (–), n=30 | 1.00 (–), n=31 | 0.93 (0.00), n=29 |
| DeepEval DAG | 1.00 (1.00), n=30 | 0.90 (0.71), n=30 | 0.90 (0.79), n=31 | 1.00 (1.00), n=29 |

### Every pair of raters

Cohen's kappa, with agreement in brackets. Faith. Kimi failed no item, so its kappa is 0 against every rater.

|  | Faith. DeepSeek | Faith. Kimi | DAG DeepSeek | DAG Kimi | Entail. V7 | Entail. all |
|---|---|---|---|---|---|---|
| Faith. DeepSeek | – | 0.00 (0.97) | 0.01 (0.58) | 0.02 (0.60) | -0.06 (0.85) | -0.06 (0.83) |
| Faith. Kimi | 0.00 (0.97) | – | 0.00 (0.58) | 0.00 (0.60) | 0.00 (0.88) | 0.00 (0.87) |
| DAG DeepSeek | 0.01 (0.58) | 0.00 (0.58) | – | 0.90 (0.95) | 0.31 (0.70) | 0.28 (0.68) |
| DAG Kimi | 0.02 (0.60) | 0.00 (0.60) | 0.90 (0.95) | – | 0.33 (0.72) | 0.30 (0.70) |
| Entail. V7 | -0.06 (0.85) | 0.00 (0.88) | 0.31 (0.70) | 0.33 (0.72) | – | 0.92 (0.98) |
| Entail. all | -0.06 (0.83) | 0.00 (0.87) | 0.28 (0.68) | 0.30 (0.70) | 0.92 (0.98) | – |

## Key findings

1. **Retrieval.** recall@10 went 0.80 with BM25, 0.85 dense, 0.80 with RRF fusion and 0.80 after reranking (MRR@10 0.43, 0.63, 0.54, 0.56). Each of the 20 answerable questions moves recall by 0.05, so gaps under 0.1 are one or two questions.
2. **Verification.** Asking for cited quotes (V5) raised automatic faithfulness from 0.70 to 0.91 at 1.3x the cost per question. Citation validity was already 1.00, so the validator (V6) removed nothing. The entailment check (V7) raised faithfulness to 0.96 but wrong declines went from 0.15 to 0.30: it also removes correct sentences. Both DAG judges scored 3 of V7's declines as wrong refusals where V5 had answered (q03, q07, q12): the check that removed those answers was wrong, and the LLM judges caught it.
3. **Two judge models.** DeepSeek V4 Pro and Kimi K3 gave the same verdict on 97% of 60 items with DeepEval faithfulness (kappa 0.00; 2 failed only by DeepSeek, 0 only by Kimi) and on 95% of 60 items with DeepEval DAG (kappa 0.90; 2 failed only by DeepSeek, 1 only by Kimi). Don't read much into the kappa of 0.00 for DeepEval faithfulness: Kimi K3 failed no item, and kappa against a judge that never fails is 0 by definition (chance agreement equals observed agreement). DeepSeek failed 2 items and Kimi 0, none in common, so every fail is a disagreement; the 2 disagreements are both V4 declines (see disagreements.md). The kappa says the metric rarely fails these answers, leaving too few fail cases to compare the judges on; it does not say the judges disagree.
4. **Metric against model.** Holding the judge model fixed, DeepEval faithfulness and the DAG agreed on 58% of items with DeepSeek V4 Pro (kappa 0.01) and 60% of items with Kimi K3 (kappa 0.00). Faithfulness and the DAG passed 97% and 58% with DeepSeek V4 Pro; 100% and 60% with Kimi K3. Swapping the judge model barely changed the DAG's verdicts (kappa 0.90), so the choice of metric matters more than the choice of judge model.
5. **Stability and cost.** A second identical run (temperature 0, fixed seed) changed this share of verdicts: DeepEval faithfulness · DeepSeek V4 Pro 5%, DeepEval faithfulness · Kimi K3 0%, DeepEval DAG · DeepSeek V4 Pro 5%, DeepEval DAG · Kimi K3 2%. 2 runs over 60 answers took 1759 judge calls and cost DeepSeek V4 Pro $0.80, Kimi K3 $2.83, against $0.03 to generate every answer for V1 to V7.

## Limitations

- 30 questions: 20 answerable, 6 with the clause absent and 4 out of corpus. One question moves a rate by 0.05 or more, so most differences between neighbouring variants are within noise.
- One labeller (me), if labels are present. The labelling tool hides the variant, but cited answers carry citations and quotes, so the format gives it away.
- Two judges agreeing is not the same as two judges being right: without hand labels, judge agreement measures consistency, not accuracy.
- CUAD is US commercial contracts from SEC filings. Its gold spans are noisy and some texts carry OCR errors; the test set avoids multi-span and long gold answers.
- Thresholds were set on 10 tuning questions where the grid was flat, so they are rough.
- DeepSeek V4 Pro is from the generator's family (DeepSeek V4.1 Flash) and may favour its answers; Kimi K3 (Moonshot AI) is not. Both judges run on DeepInfra with quantised weights (fp8 and mxfp4).
- V7's premise is a sentence's own quotes, so it rejects correct sentences that refer back to an earlier one or restate the parties (for example q19's "Such a termination requires ninety days' notice"). An answer-level premise fixes this but was not applied.
- Automatic faithfulness uses the same NLI model as the V7 check, so part of V7's gain on it is built in.
- The DAG asks whether every statement is cited, so it fails every uncited V4 answer by construction.
- The DAG treats a correct "the contract has no such clause" answer as a refusal, then asks whether the excerpts answer the question; they do (the answer is no), so it scores the answer 0 (q24).
