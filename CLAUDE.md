# grounded-legal-search: Claude context

Experiments in grounded question answering over CUAD contracts, measured component by component (ablation V1 to V8),
plus (P1) agreement between automatic judges and hand labels, and (P2) a ReAct agent over the same
tools. `PLAN.md` is the spec.

## Commands

```
make install     # uv sync
make test        # pytest
make index       # downloads CUAD if missing, chunks 80 contracts, builds BM25 + dense index
make testset     # gls-build-testset; never overwrites data/testset.jsonl without --force
make run         # gls-run: V1 to V8, writes results/runs/V*.jsonl and results/variants.csv
make tune        # gls-tune: threshold grid on the 10 split=tune questions (uses stored V5 outputs)
uv run gls-run --dry-run   # retrieval metrics + count/cost of uncached LLM calls, no API calls
make viewer      # results/viewer.html (committed, about 5 MB): questions, answers, full contracts
make label       # gls-label: the user labels the 60 V4/V7 items blind into data/labels.jsonl (resumable)
make judge       # gls-judge: DeepEval faithfulness + DAG per judge model (2 runs each) + entailment
uv run gls-judge --dry-run           # estimated calls/cost from earlier scored tasks; no API calls
uv run gls-judge --limit 2 --runs 1  # a small paid sample to measure cost per task
make judge-variants  # gls-judge-variants: faithfulness + DAG on every variant's answers (pro, 1 run); --dry-run
make report      # gls-agreement (agreement.json/csv, disagreements.md) then gls-report (results/report.md)
make chat                       # gls-agent: chat with the P2 ReAct agent (about $0.001 a message)
make agent Q=q19                # the agent on one test-set question, with its trace, then exit
uv run gls-agent "any question"  # or one question of your own; --quiet hides the trace
```

## Layout

`src/gls/`: `config.py` (typed configs/default.yaml), `corpus.py` (CUAD loading, chunking, gold-span
mapping), `index.py`, `retrieve.py` (BM25, dense, RRF, rerank), `llm.py` (OpenRouter client + disk
cache), `generate.py` (prompts, cited-answer schema), `verify.py` (citation validator, NLI check,
gates), `pipeline.py` (ladder, run, tune), `metrics.py`, `testset.py`, `viewer.py` (+
`viewer_template.html`). P1: `items.py` (the 60 blind V4/V7 items, seeded order; `variant_items` for every variant), `label.py`,
`judges.py`, `agreement.py`, `report.py` (writes `results/report.md`; the README links to it). P2:
`agent.py` (the tools `list_contracts`, `search`, `get_chunk`, `answer`; one ReAct turn per user
message; `Chat`; the interactive CLI).

## Conventions

- uv, src layout, click console scripts (`gls-*`), exact version pins. No LangChain or LangGraph.
- Keep functions small and typed; keep the code simple and readable.
- LLMs go through OpenRouter (`OPENROUTER_API_KEY` in `.env`) with the `openai` SDK. The generator is
  DeepSeek V4.1 Flash (`llm.generator: flash`), pinned to DeepInfra fp8 with no fallbacks, reasoning
  off, temperature 0, seed 13. The P1 judge models are `llm.judges: [pro, kimi]`: DeepSeek V4 Pro (same
  family as the generator, a README caveat) and Kimi K3 (`moonshotai/kimi-k3`, Moonshot AI). Kimi is
  routed by `llm.providers.kimi` to DeepInfra mxfp4 (Moonshot's own endpoint has no `seed`); its output
  costs $14.25/M, so it is most of the judge bill. Reasoning is off for both (0 reasoning tokens).
- Every LLM response is cached in `data/cache/llm/` (keyed by model, messages, params) with its
  original tokens, cost and latency. Before any uncached run at scale, print the call count and
  estimated cost (`--dry-run`) and wait for the user's OK.
- DeepEval 4.3.7 is pinned with a uv override to click 8.5.1 (DeepEval caps click below 8.4 for its CLI;
  transformers needs 8.4.2 or later). `judges.py` sets `DEEPEVAL_TELEMETRY_OPT_OUT=1` and
  `DEEPEVAL_DISABLE_DOTENV=1` before importing DeepEval; pytest runs with `-p no:deepeval`. The judge
  goes through `gls.llm` (custom `DeepEvalBaseLLM`, JSON mode), so its calls are cached and costed;
  `run=2` gives the stability rerun its own cache entries.
- Commit `data/testset.jsonl`, `data/labels.jsonl` and `results/`; never `.env`, `data/raw`,
  `data/index` or `data/cache`. One commit per phase, `pytest` first.

## Decisions to keep

- Corpus: 80 contracts sampled (seed 13) from the CUAD paper's 102-contract test split (titles from
  the CUAD GitHub `data.zip`; text and spans from Zenodo `CUAD_v1.json`). Out-of-corpus questions use
  held-out test-split contracts.
- The V7 entailment premise is the sentence's own valid quotes (or its cited chunks if quotes are
  under 40 chars). An answer-level premise (all quotes in the answer) fixes false rejections such as
  q19's "Such a termination requires ninety days' notice", but the user chose on 2026-12-07 not to
  apply it. Keep the current premise unless asked; report the false rejections as a limitation.
- The tuning grid was flat on the 10 tuning questions; thresholds are set by rule (see the comments
  in `configs/default.yaml`).
- Judges (P1), as planned: the DAG follows PLAN.md's tree exactly, so its "every statement cited?"
  node fails every uncited V4 answer by construction (report it; per-variant slices show it).
  DeepEval faithfulness counts `borderline` claims as passing (its default). The entailment judge has
  two forms, both free: `entailment_v7` (V7 premise; it passes every answered V7 item by construction,
  since V7 already removed failing sentences) and `entailment_shown` (each sentence against all
  excerpts shown). Declines pass both. Hand labels pass `supported` and `decline_correct`.
- 2026-12-08: the user changed P1 to two judge models (DeepSeek V4 Pro and Kimi K3) and measuring their
  agreement. `gls-agreement` works without hand labels (judge against judge, every rater pair, rerun
  stability) and adds the comparison with `data/labels.jsonl` only when labels exist.
- 2026-12-08, P2: a plain-Python ReAct loop on `gls.llm` with native tool calling (tools are part of the
  cache key), not Pydantic AI, so agent calls are cached and costed like every other call. The agent
  model is `agent.model: flash` (DeepInfra fp8 supports tools and seed). `search` can be limited to
  one contract (`Retriever` takes `contract_id`); `answer` runs generate.py's V5 prompt on the chosen
  chunks, then V8's checks (`verify.add_entailment` is shared with the pipeline). The user chose not
  to evaluate the agent against V8.
- 2026-12-08, P2 chat: `gls-agent` with no argument is an interactive chat. Each user message is one
  ReAct turn, and the model decides whether it needs tools (a greeting gets a direct reply). `answer`
  takes the question, rewritten by the agent to stand alone, so follow-ups work. The user reads the
  last checked `answer` result (plus the agent's note if it is not "done"), or the agent's own reply
  when it called no `answer`. Only user messages and the replies shown carry over between turns, not
  tool calls or search results. Limits (6 tool calls, 40k prompt tokens, 2 answers) are per message.
- 2026-12-09: the user removed V8 from the report as noise. Its answers are V7's apart from 3
  out-of-corpus declines that Gate 1 makes before generating (q27, q29, q30), and counting those as free
  made V8 look cheaper than what the experiment spent. The report shows V1 to V7 (`report.VARIANT_NAMES`),
  and P1 judges V4 and V7 (`judges.variants`). The pipeline, viewer and agent keep V8.
- 2026-12-09: `gls-judge-variants` scores every variant with DeepSeek V4 Pro, one run, into
  `results/judges_variants.jsonl`, for the report's "DeepEval by variant" table. It leaves
  `judges.jsonl` alone and pays only for cases no earlier run scored (`judges.new_cases`).
