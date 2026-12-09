# Grounded legal search experiments

Experiments in grounded question answering over 80 CUAD commercial contracts: BM25 and dense retrieval
fused with reciprocal rank fusion, a cross-encoder reranker, answers with a source chunk on every
sentence, a citation validator, an entailment check per sentence, and abstention gates. An ablation
adds one component at a time (V1 to V8) and measures what each adds on a 30-question test set.

Then two judge models, DeepSeek V4 Pro and Kimi K3, scored the V4 and V7 answers with DeepEval
faithfulness and a DeepEval DAG metric, next to the pipeline's own entailment check, to measure how far
the judges agree with each other and with themselves on a rerun. Hand labels (`make label`) are
optional; when present, every judge is also compared with them.

## Results

The evaluation results are in [results/report.md](results/report.md): retrieval and answer metrics
for each variant, the judges and their agreement, key findings and limitations. `gls-report` writes
it from the files in `results/`. [results/disagreements.md](results/disagreements.md) lists every
item the judges disagree on, and [results/viewer.html](results/viewer.html) (download it and open it
in a browser) shows every question, answer and full contract.

## Run it

```
cp .env.example .env    # add OPENROUTER_API_KEY
make install
make index testset run  # about 4 minutes on an M1; LLM responses are cached, so reruns are free
make judge report       # both judge models (2 runs each), agreement, results/report.md; about $3.50 uncached
make judge-variants report  # DeepSeek V4 Pro on every variant's answers, one run; about $1 uncached
make label              # optional: label the 60 V4 and V7 answers by hand, then make report
make viewer             # results/viewer.html: browse questions, answers and full contracts
make chat               # chat with the ReAct agent (below); about $0.001 a message
make agent Q=q19        # the agent on one test-set question, with its trace
make test
```

## The agent

`gls-agent` (or `make chat`) opens a chat with a ReAct agent run by DeepSeek V4.1 Flash. For each
message it decides whether it needs tools; when it does, it writes a one-line thought, calls a tool,
reads the result, and repeats until it replies without a tool call (at most 6 tool calls and 40,000
prompt tokens per message). Its tools are `list_contracts` (find a contract by name), `search` (the V4
retriever, optionally within one contract), `get_chunk` (read a passage and its neighbours) and
`answer`, which writes the cited answer with the V5 prompt and runs V8's checks on it, so an answer
you read is checked exactly as V8's is. Follow-up questions work: the agent rewrites them to stand
alone before answering. `gls-agent "question"` or `--qid q19` answers one question and exits; `--quiet`
hides the trace. The agent has not been evaluated against V8.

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
