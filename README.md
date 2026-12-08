# Grounded legal search experiments

Experiments in grounded question answering over 80 CUAD commercial contracts: BM25 and dense retrieval
fused with reciprocal rank fusion, a cross-encoder reranker, answers with a source chunk on every
sentence, a citation validator, an entailment check per sentence, and abstention gates. An ablation
adds one component at a time (V1 to V8) and measures what each adds on a 30-question test set.

Then two judge models, DeepSeek V4 Pro and Kimi K3, scored the V4 and V8 answers with DeepEval
faithfulness and a DeepEval DAG metric, next to the pipeline's own entailment check, to measure how far
the judges agree with each other and with themselves on a rerun. Hand labels (`make label`) are
optional; when present, every judge is also compared with them. Everything between the report markers
below is written by `gls-report` from `results/`.

<!-- report:start -->
## Results

Recall and MRR are over the 20 answerable questions. Correct decline is over the 10 unanswerable questions, wrong decline over the 20 answerable ones.

### Retrieval (V1 to V4)

| Variant | Adds | recall@10 | recall@8 | MRR@10 |
|---|---|---|---|---|
| V1 | BM25, plain answer | 0.80 | 0.75 | 0.43 |
| V2 | dense, plain answer | 0.85 | 0.85 | 0.63 |
| V3 | hybrid (RRF), plain answer | 0.80 | 0.80 | 0.54 |
| V4 | + reranker, plain answer | 0.80 | 0.80 | 0.56 |

### Answers (V4 to V8)

| Variant | Adds | Citation validity | Faithfulness (auto) | Correct decline | Wrong decline | Quote overlaps gold | $ per question | s per question |
|---|---|---|---|---|---|---|---|---|
| V4 | + reranker, plain answer | – | 0.70 | 1.00 | 0.15 | – | 0.00022 | 1.18 |
| V5 | + cited structured answer | 1.00 | 0.91 | 1.00 | 0.15 | 0.85 | 0.00027 | 1.91 |
| V6 | + citation validator | 1.00 | 0.91 | 1.00 | 0.15 | 0.85 | 0.00027 | 1.91 |
| V7 | + entailment check | 1.00 | 0.96 | 1.00 | 0.30 | 0.70 | 0.00027 | 1.95 |
| V8 | + abstention gates | 1.00 | 0.96 | 1.00 | 0.30 | 0.70 | 0.00025 | 1.80 |

### The judges

Each DeepEval metric ran with two judge models on the same 60 items (the V4 and V8 answers to the 30 questions), twice each; the entailment check needs no LLM.

| Judge | Pass at | Pass rate | V4 | V8 | Same verdict on rerun | Same score on rerun | Errors |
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

Agreement (kappa) by slice:

| Metric | V4 | V8 | Answers only | Declines only |
|---|---|---|---|---|
| DeepEval faithfulness | 0.93 (0.00), n=30 | 1.00 (–), n=30 | 1.00 (–), n=31 | 0.93 (0.00), n=29 |
| DeepEval DAG | 1.00 (1.00), n=30 | 0.90 (0.71), n=30 | 0.90 (0.79), n=31 | 1.00 (1.00), n=29 |

### Every pair of raters

Cohen's kappa, with agreement in brackets.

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
2. **Verification.** Asking for cited quotes (V5) raised automatic faithfulness from 0.70 to 0.91 at 1.3x the cost per question. Citation validity was already 1.00, so the validator (V6) removed nothing. The entailment check (V7) raised faithfulness to 0.96 but wrong declines went from 0.15 to 0.30: it also removes correct sentences. Both DAG judges scored 3 of V8's declines as wrong refusals where V5 had answered (q03, q07, q12): the check that removed those answers was wrong, and the LLM judges caught it.
3. **Two judge models.** DeepSeek V4 Pro and Kimi K3 gave the same verdict on 97% of 60 items with DeepEval faithfulness (kappa 0.00; 2 failed only by DeepSeek, 0 only by Kimi) and on 95% of 60 items with DeepEval DAG (kappa 0.90; 2 failed only by DeepSeek, 1 only by Kimi). High agreement with a kappa near 0 (DeepEval faithfulness) means both judges pass almost everything, so most of the agreement is chance: raw agreement alone would have looked like a validated judge.
4. **Metric against model.** Holding the judge model fixed, DeepEval faithfulness and the DAG agreed on 58% of items with DeepSeek V4 Pro (kappa 0.01) and 60% of items with Kimi K3 (kappa 0.00). Faithfulness and the DAG passed 97% and 58% with DeepSeek V4 Pro; 100% and 60% with Kimi K3. Swapping the judge model barely changed the DAG's verdicts (kappa 0.90), so the choice of metric matters more than the choice of judge model.
5. **Stability and cost.** A second identical run (temperature 0, fixed seed) changed this share of verdicts: DeepEval faithfulness · DeepSeek V4 Pro 5%, DeepEval faithfulness · Kimi K3 0%, DeepEval DAG · DeepSeek V4 Pro 5%, DeepEval DAG · Kimi K3 2%. 2 runs over 60 answers took 1753 judge calls and cost DeepSeek V4 Pro $0.78, Kimi K3 $2.76, against $0.03 to generate every answer for V1 to V8.

## Limitations

- 30 questions: 20 answerable, 6 with the clause absent and 4 out of corpus. One question moves a rate by 0.05 or more, so most differences between neighbouring variants are within noise.
- One labeller (me), if labels are present. The labelling tool hides the variant, but V8 answers carry citations and quotes, so the format gives it away.
- Two judges agreeing is not the same as two judges being right: without hand labels, judge agreement measures consistency, not accuracy.
- CUAD is US commercial contracts from SEC filings. Its gold spans are noisy and some texts carry OCR errors; the test set avoids multi-span and long gold answers.
- Thresholds were set on 10 tuning questions where the grid was flat, so they are rough.
- DeepSeek V4 Pro is from the generator's family (DeepSeek V4.1 Flash) and may favour its answers; Kimi K3 (Moonshot AI) is not. Both judges run on DeepInfra with quantised weights (fp8 and mxfp4).
- V7's premise is a sentence's own quotes, so it rejects correct sentences that refer back to an earlier one or restate the parties (for example q19's "Such a termination requires ninety days' notice"). An answer-level premise fixes this but was not applied.
- Automatic faithfulness uses the same NLI model as the V7 check, so part of V7's gain on it is built in.
- The DAG asks whether every statement is cited, so it fails every uncited V4 answer by construction.
- The DAG treats a correct "the contract has no such clause" answer as a refusal, then asks whether the excerpts answer the question; they do (the answer is no), so it scores the answer 0 (q24).
<!-- report:end -->

## Run it

```
cp .env.example .env    # add OPENROUTER_API_KEY
make install
make index testset run  # about 4 minutes on an M1; LLM responses are cached, so reruns are free
make judge report       # both judge models (2 runs each), agreement, this README; about $3.50 uncached
make label              # optional: label the 60 V4 and V8 answers by hand, then make report
make viewer             # results/viewer.html: browse questions, answers and full contracts
make test
```

## Setup in brief

| Part | Choice |
|---|---|
| Corpus | 80 contracts sampled from the CUAD v1 test split; 3,953 chunks of up to 300 tokens, split on section headings |
| Embeddings | `BAAI/bge-small-en-v1.5`, cosine, brute force in numpy |
| Reranker | `BAAI/bge-reranker-base` over the top 30 fused results, top 8 shown to the generator |
| Entailment | `cross-encoder/nli-deberta-v3-base` |
| Generator | `deepseek/deepseek-v4.1-flash-1017` via OpenRouter, pinned to DeepInfra (fp8), temperature 0, reasoning off |
| Test set | 20 answerable (11 categories, 20 contracts), 6 clause absent from the named contract, 4 out of corpus |

CUAD gold labels are noisy: a category can have several spans, and a clause can be present but
unlabelled. The test set skips multi-span answers and gold spans over 60 words, and uses absent
questions only where related categories are also empty and a keyword check finds no such clause.
Some CUAD texts carry OCR errors (for example q26's contract name).
