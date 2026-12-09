# Grounded legal search experiments: measured component by component

## How to use this file

1. Create a private repo (for example `grounded-legal-search`), clone it to `~/workspace/grounded-legal-search`, and put this file in it as `PLAN.md`.
2. Add API keys to `.env` (see below).
3. Start Claude Code in the repo and paste:

   > Read PLAN.md. Use uv and the project conventions from `~/workspace/sentiment-data/pyproject.toml` (src layout, console scripts, short Makefile). Before writing code, show me a short plan for Phases 0 and 1 and wait for my OK. After each phase, run its acceptance checks, commit, and stop so I can review. Work in priority order: P0, then P1. Do not start P2 unless I ask.

## Context

A set of experiments on grounded question answering over legal text. Two questions drive them: how much does each component (hybrid retrieval, reranking, citations, quote validation, per-sentence entailment, abstention) reduce hallucination and ground the answers, and how far can automatic judges (LLM-as-judge, DeepEval) be trusted? The aim is a small working system on contracts, with numbers showing what each component adds, and a measured comparison of automatic judges against hand labels.

Keep the code simple and readable.

## Goal

1. A retrieval-and-answer pipeline over contracts: BM25 plus dense retrieval fused with reciprocal rank fusion (RRF), a cross-encoder reranker, answers with a source ID on every sentence, a citation validator, an entailment check per sentence, and abstention.
2. An ablation that adds one component at a time and measures what each adds.
3. A 30-question test set with gold evidence, including questions with no answer.
4. My own labels on two variants, and agreement between my labels and three automatic checks: DeepEval faithfulness, a DeepEval DAG metric, and the pipeline's own entailment check.
5. A report (`results/report.md`, linked from the README) with the results tables and five key findings.

## Data: CUAD

- Source: CUAD v1 from The Atticus Project. Do **not** use `load_dataset("theatticusproject/cuad-qa")`: it relies on a loading script that current versions of the `datasets` library no longer support. Download the official `CUAD_v1.zip` from Zenodo (record 4595826) into `data/raw/` instead. It contains `CUAD_v1.json` (SQuAD 2.0 style: one entry per contract, one question per category, answer spans with character offsets, empty answer lists where a clause is absent), `master_clauses.csv` and `full_contract_txt/`. Commercial contracts with expert-annotated spans for 41 clause categories, such as Governing Law, Expiration Date, Renewal Term, Termination for Convenience, Non-Compete, Cap on Liability and Anti-Assignment.
- Expect noisy gold labels: a category can have several spans, and a related category can be empty where you would expect a span (for example an empty Agreement Date next to a filled Effective Date). Skip such cases when picking test questions, and mention the noise in the README.
- **Corpus:** 60 to 100 contracts from the test split, to keep indexing fast on a laptop.
- **Why CUAD:** the expert spans give gold evidence for free, so recall@10 can be computed without labelling relevance by hand. A category with no annotated span for a contract gives a natural "not in the document" question.

### Test set (`data/testset.jsonl`, built by `gls-build-testset`, then checked by me)

30 questions, each naming its contract (for example "Under the distribution agreement between X and Y, which state's law governs?"):

- 20 answerable: one contract and one category each, spread across at least 8 categories and 15 contracts. Store the gold span text, its character offsets and the contract ID.
- 6 "absent in the contract": the category has no span for that contract (for example a non-compete question for a contract without one). Correct behaviour is to say the contract does not appear to contain it, citing nothing or the closest relevant section.
- 4 "out of corpus": questions about a contract or topic not in the corpus. Correct behaviour is to abstain.

Use templates per category to write the questions, then print them for me to edit. Prefer short, unambiguous gold spans. Seed everything so the set is reproducible.

## Models and keys

- **Embeddings:** `BAAI/bge-small-en-v1.5` (fast on an M1). Configurable.
- **Reranker:** `BAAI/bge-reranker-base` or `cross-encoder/ms-marco-MiniLM-L-6-v2`. Configurable.
- **Entailment:** `cross-encoder/nli-deberta-v3-base` (labels: contradiction, entailment, neutral). Check the label order in its config.
- **Generator:** a current Claude Haiku model via the Anthropic API (`ANTHROPIC_API_KEY`). Configurable, with an option for a local MLX model.
- **Judge for DeepEval:** ideally a different model family from the generator (for example an OpenAI model if `OPENAI_API_KEY` is set), to avoid a judge favouring its own model's answers. If only one key is available, use a different Claude model and note the caveat in the README.
- Use PyTorch MPS where it helps (embeddings, reranker, entailment) and fall back to CPU.
- Cache every LLM response on disk, keyed by model, prompt and parameters, so reruns are free and repeatable.

## Repo layout

```
PLAN.md
CLAUDE.md
README.md                 # overview, setup and how to run; links to results/report.md
pyproject.toml
Makefile                  # install, test, index, testset, run, label, judge, report
.env.example
configs/default.yaml      # models, chunk size, k values, thresholds
src/gls/
  corpus.py               # load CUAD, chunk contracts, map gold spans to chunk IDs
  index.py                # BM25 (rank_bm25) and dense index (numpy), saved to disk
  retrieve.py             # bm25, dense, rrf, rerank
  generate.py             # plain answers and cited structured answers
  verify.py               # citation validator, entailment check, abstention gates
  pipeline.py             # composes variants V1 to V8
  testset.py              # build the 30-question set
  metrics.py              # recall@k, MRR, citation precision, faithfulness, abstention
  label.py                # gls-label: terminal labelling tool
  judges.py               # DeepEval faithfulness, DeepEval DAG, own entailment judge
  agreement.py            # agreement, Cohen's kappa, confusion matrices
  agent.py                # P2: Pydantic AI agent
  report.py               # results/report.md: tables, key findings, limitations
tests/
data/                     # testset.jsonl, labels.jsonl (committed); indexes (not committed)
results/                  # per-variant outputs, metrics, report.md, viewer.html (committed)
```

## P0: pipeline, test set and automatic metrics

### Chunking

- Split each contract by its structure where possible (numbered sections and headings), then into chunks of about 200 to 400 tokens with a small overlap.
- Chunk IDs are stable and readable: `<contract_id>#<section>-<n>`.
- Prefix each chunk with its contract title for retrieval (contextual chunking), but keep the raw chunk text for quote validation.
- Map each gold span to the chunk or chunks it overlaps. Test this mapping.

### Retrieval

- BM25 with simple legal-friendly tokenisation (lowercase, keep numbers and section references).
- Dense: normalised embeddings, cosine similarity, brute force in numpy (the corpus is small).
- RRF: `score = sum(1 / (60 + rank))` over the two lists, top 50 from each.
- Reranker: cross-encoder over the top 30 fused results, keep the top 8 for generation.

### Answering

- **Plain answer** (for V1 to V4): the top 8 chunks with IDs, an instruction to answer from them only.
- **Cited answer** (V5 onwards): structured output (JSON schema or tool use) with fields: `status` (`answered`, `not_in_document`, `insufficient_evidence`) and `sentences`, each with `text`, `chunk_ids` and `quotes` (verbatim supporting text from the cited chunks). Validate with Pydantic; retry once on invalid output.

### Verification (`verify.py`)

- **Citation validator:** every cited chunk ID must be among the chunks given to the model, and every quote must appear in its cited chunk after normalising whitespace, quote marks and case. Record invalid citations; drop sentences with none left.
- **Entailment check:** for each sentence, premise = its quotes (or cited chunk text if quotes are short), hypothesis = the sentence. Mark the sentence supported if the entailment probability is at least a threshold (default 0.5). Drop unsupported sentences.
- **Abstention gates:** (1) before generation, abstain if the top reranker score is below a threshold; (2) after verification, abstain if fewer than half the sentences survive, or none do.
- Thresholds live in config. Tune them on 10 questions and report on all 30, and say plainly in the README that with 30 questions the thresholds are rough.

### Variants (the ablation ladder)

| Variant | Adds | Generation |
|---|---|---|
| V1 | BM25 only, plain answer | new |
| V2 | dense only, plain answer | new |
| V3 | hybrid with RRF, plain answer | new |
| V4 | + cross-encoder reranker, plain answer | new |
| V5 | + cited structured answer | new |
| V6 | + citation validator | reuses V5 output |
| V7 | + entailment check | reuses V5 output |
| V8 | + abstention gates | reuses V5 output (pre-generation gate applied as a filter) |

V6 to V8 post-process the same V5 generations, so they cost nothing extra and differences come only from the added component.

### Automatic metrics (`metrics.py`)

- **Retrieval (V1 to V4):** recall@10 and MRR against gold chunks, answerable questions only. Also recall@8 after reranking.
- **Citation validity (V5 to V8):** share of citations whose ID and quote pass the validator.
- **Automatic faithfulness:** share of answer sentences the entailment model marks as supported.
- **Abstention:** on the 10 unanswerable questions, the share correctly declined; on the 20 answerable ones, the share wrongly declined.
- **Answer correctness (automatic, rough):** whether the answer's quotes overlap the gold span.
- **Cost and latency:** tokens in and out, estimated cost, and seconds per question for each variant.

**Acceptance:** `make index testset run` builds everything and writes `results/variants.csv` with one row per variant; tests pass (chunk mapping, RRF, quote validator, citation parsing).

## P1: my labels and judge agreement

### Labelling tool (`gls-label`)

- Label two variants: **V4** (reranked, plain answer, no checks) and **V8** (the full pipeline). That is 60 items. As built (2026-12-09): V7 instead of V8, which the report leaves out because its answers are V7's apart from 3 declines that Gate 1 makes before generating. Show them in random order without saying which variant they come from, so I am not biased.
- For each item, show the question, the answer and the retrieved or cited chunks, with gold evidence available on request.
- I record, per answer: `supported` (every statement is backed by the shown sources), `partly`, or `unsupported`; and for unanswerable questions, whether it correctly declined. Optional free-text note.
- Keyboard-only, saves after every item, resumable.

### Judges (`judges.py`)

1. **DeepEval FaithfulnessMetric** on each item (input, actual output, retrieval context = the chunks shown to the model).
2. **DeepEval DAG metric:** a decision tree of narrow yes-or-no questions. Suggested tree (check the current DAG API: judgement nodes, verdict nodes):
   - Is this a refusal or "not found" answer? If yes: is there clearly relevant evidence in the context? Yes scores 0 (wrong refusal), no scores 10 (correct refusal).
   - If not a refusal: does every factual statement have a citation? No scores 2.
   - Is every cited statement stated or directly implied by the cited text? No scores 3.
   - Does the answer address the question? No scores 6, yes scores 10.
3. **Own entailment judge:** the V7 verification result turned into a pass or fail per answer.

### Agreement (`agreement.py`)

- Convert each judge to pass or fail (DeepEval at its threshold; DAG at 7 or above), and my labels to pass (`supported`) or fail (`partly` or `unsupported`).
- Report for each judge: agreement percentage, Cohen's kappa, precision and recall at catching answers I marked as failing, and a confusion matrix. Also check how much the thresholds change the results.
- List every disagreement with the question, answer and both verdicts in `results/disagreements.md`, for review.
- Run each DeepEval judge twice on the same items and report how often its verdict changes between runs (stability).

**Acceptance:** `make judge report` produces the agreement table and the disagreements file from `data/labels.jsonl`.

## P2 (only if I ask): agent against fixed pipeline

As built (2026-12-08): a plain-Python ReAct loop with native tool calling instead of Pydantic AI, so its calls go through the project's LLM cache; an `answer` tool that runs generate.py's cited answer and V8's checks; an interactive chat (`gls-agent`) where the agent decides per message whether it needs tools; no comparison with V8 yet.

- A Pydantic AI agent with tools: `search(query, k)` (hybrid plus rerank), `get_chunk(chunk_id)` and `list_contracts(name_contains)`. Its output type is the same cited-answer model, and it goes through the same validator, entailment check and abstention gate.
- Step limit (for example 6 tool calls) and a token budget.
- Compare with V8 on the same 30 questions: the automatic metrics above, average tool calls, tokens, cost and latency per question. Report where the agent did better (for example vague contract names that need a lookup) and where it did worse.

## Report (`report.py` -> `results/report.md`)

1. **Retrieval table:** V1 to V4, recall@10, MRR.
2. **Answer table:** V1 to V8 (as built: V1 to V7, plus DeepEval faithfulness and the DAG for each variant), citation validity, automatic faithfulness, correct abstention, wrong abstention, cost and latency per question.
3. **My labels:** share of supported answers for V4 against V8.
4. **Judge agreement table:** DeepEval faithfulness, DeepEval DAG and the entailment judge against my labels: agreement, kappa, precision and recall on failures, stability.
5. **(P2) Agent against pipeline table.**
6. **Five key findings**, each with a number, for example what hybrid retrieval added over BM25, what verification removed, how well each judge agreed with me and where it failed.
7. **Limitations:** 30 questions, one labeller (me), CUAD is US commercial contracts, thresholds tuned on a small set.

## Working rules for Claude Code

- Small commits, one per phase. Run `pytest` before every commit.
- Never commit `.env`, API keys or the indexes. Do commit `data/testset.jsonl`, `data/labels.jsonl` and `results/`.
- Check the installed versions' docs or source for DeepEval, Pydantic AI and the Anthropic SDK rather than guessing APIs, and pin versions.
- Before any step that calls paid APIs at scale, print the number of calls and an estimated cost, and wait for my OK.
- Keep functions small and typed.
