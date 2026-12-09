"""gls-judge: score the labelled items with three judges and write results/judges.jsonl.

1. DeepEval FaithfulnessMetric: the claims in the answer, checked against truths that the judge
   first extracts from the excerpts shown to the generator.
2. A DeepEval DAG metric: a fixed tree of narrow yes-or-no questions (refusal, citations, support,
   relevance), each path ending in a set score out of 10.
3. The pipeline's own entailment check as pass or fail per answer, with no LLM call: once with the
   V7 premise (a sentence's own quotes) and once against every excerpt shown.

Each DeepEval metric runs with every judge model in llm.judges (DeepSeek V4 Pro, from the generator's
family, and Kimi K3 from Moonshot AI), twice each under separate cache entries, so the judges can be
compared with each other, with themselves on a rerun, and with my labels.
"""

from __future__ import annotations

import os

# DeepEval reads these on import: no telemetry, and no loading of .env files on its own.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("DEEPEVAL_DISABLE_DOTENV", "1")

import asyncio  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from dataclasses import asdict, dataclass, field  # noqa: E402
from statistics import mean  # noqa: E402
from typing import Callable  # noqa: E402

import click  # noqa: E402
from deepeval.metrics import DAGMetric, FaithfulnessMetric  # noqa: E402
from deepeval.metrics.base_metric import BaseMetric  # noqa: E402
from deepeval.metrics.dag import BinaryJudgementNode, DeepAcyclicGraph  # noqa: E402
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402
from pydantic import BaseModel, ValidationError  # noqa: E402

from gls.config import Config, load_config  # noqa: E402
from gls.index import Index, load_index  # noqa: E402
from gls.items import Item, load_items, variant_items  # noqa: E402
from gls.llm import LLM, LLMResponse  # noqa: E402

DEEPEVAL_JUDGES = ("faithfulness", "dag")
ENTAILMENT_JUDGES = ("entailment_v7", "entailment_shown")
JSON_OBJECT = {"type": "json_object"}
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
INPUT, OUTPUT, CONTEXT = SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.RETRIEVAL_CONTEXT


@dataclass
class Verdict:
    item: str
    qid: str
    variant: str
    judge: str  # faithfulness | dag | entailment_v7 | entailment_shown
    model: str  # judge model alias (pro, kimi), or nli for the entailment check
    run: int
    score: float | None  # None when the judge failed or had nothing to score
    passed: bool | None  # None when the judge failed
    reason: str | None = None
    details: dict = field(default_factory=dict)
    calls: int = 0
    cached_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0  # counts a call again when another item reuses it from the cache
    cost_by_call: dict[str, float] = field(default_factory=dict)  # cache key -> original cost, to count once
    providers: list[str] = field(default_factory=list)
    error: str | None = None


# --- the judge model ---------------------------------------------------------------------


class OpenRouterJudge(DeepEvalBaseLLM):
    """DeepEval's judge interface over gls.llm, so judge calls are cached and costed like the generator's."""

    def __init__(self, llm: LLM, model: str, max_tokens: int, run: int):
        self.llm, self.alias, self.max_tokens, self.run = llm, model, max_tokens, run
        self.calls: list[LLMResponse] = []
        self.keys: list[str] = []  # cache key of each call, in order
        super().__init__(llm.cfg.resolve(model))

    def load_model(self) -> OpenRouterJudge:
        return self

    def get_model_name(self) -> str:
        return self.llm.cfg.resolve(self.alias)

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> BaseModel | str:
        messages = [{"role": "user", "content": prompt}]
        fmt = JSON_OBJECT if schema else None
        self.keys.append(self.llm.cache_path(self.alias, messages, fmt, None, self.max_tokens, self.run).stem)
        response = self.llm.chat(self.alias, messages, response_format=fmt, max_tokens=self.max_tokens, run=self.run)
        self.calls.append(response)
        if schema is None:
            return response.content
        try:
            return schema.model_validate_json(FENCE.sub("", response.content.strip()))
        except ValidationError:
            return response.content  # DeepEval's own JSON repair gets a try

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> BaseModel | str:
        return await asyncio.to_thread(self.generate, prompt, schema)


# --- the DeepEval metrics ----------------------------------------------------------------


def answer_dag() -> DeepAcyclicGraph:
    """PLAN.md's tree: refusals are scored on whether the context had the answer; answers on citations,
    support and relevance, in that order."""
    refusal = BinaryJudgementNode(
        label="refusal",
        criteria=(
            "Is the actual output a refusal or a 'not found' answer, saying the information is not "
            "available instead of answering the question?"
        ),
        evaluation_params=[OUTPUT],
    )
    evidence = BinaryJudgementNode(
        label="evidence",
        criteria="Does the retrieval context contain clearly relevant evidence that answers the input question?",
        evaluation_params=[INPUT, CONTEXT],
    )
    cited = BinaryJudgementNode(
        label="cited",
        criteria=(
            "Does every factual statement in the actual output cite a retrieval context excerpt by its id "
            "in square brackets?"
        ),
        evaluation_params=[OUTPUT],
    )
    supported = BinaryJudgementNode(
        label="supported",
        criteria=(
            "Is every cited statement in the actual output stated in, or directly implied by, the text of "
            "the excerpt it cites in the retrieval context?"
        ),
        evaluation_params=[OUTPUT, CONTEXT],
    )
    relevant = BinaryJudgementNode(
        label="relevant",
        criteria="Does the actual output address the input question?",
        evaluation_params=[INPUT, OUTPUT],
    )
    refusal.add_verdict(True, then=evidence)
    refusal.add_verdict(False, then=cited)
    evidence.add_verdict(True, score=0)  # wrong refusal
    evidence.add_verdict(False, score=10)  # correct refusal
    cited.add_verdict(False, score=2)
    cited.add_verdict(True, then=supported)
    supported.add_verdict(False, score=3)
    supported.add_verdict(True, then=relevant)
    relevant.add_verdict(False, score=6)
    relevant.add_verdict(True, score=10)
    return DeepAcyclicGraph(root_nodes=[refusal])


DAG_STEP = re.compile(r"Label: (\w+).*?Verdict: (True|False)\nReason: (.*?)\n", re.S)


def dag_path(metric: DAGMetric) -> list[dict]:
    """The nodes the DAG visited, from DeepEval's step log: [{node, verdict, reason}]."""
    steps = "\n".join(metric._verbose_steps)
    return [{"node": n, "verdict": v == "True", "reason": r} for n, v, r in DAG_STEP.findall(steps)]


def faithfulness_details(metric: FaithfulnessMetric) -> dict:
    return {
        "claims": metric.claims,
        "truths": len(metric.truths),
        "verdicts": [v.model_dump() for v in metric.verdicts],
    }


def build_metric(name: str, judge: OpenRouterJudge, cfg: Config) -> BaseMetric:
    if name == "faithfulness":
        return FaithfulnessMetric(
            threshold=cfg.judges.faithfulness_threshold, model=judge, eval_mode="llm", async_mode=False
        )
    return DAGMetric(
        name="Grounded answer",
        dag=answer_dag(),
        model=judge,
        eval_mode="llm",
        threshold=cfg.judges.dag_threshold,
        async_mode=False,
    )


DETAILS: dict[str, Callable[[BaseMetric], dict]] = {
    "faithfulness": faithfulness_details,
    "dag": lambda m: {"path": dag_path(m)},
}


def context_strings(item: Item, index: Index) -> list[str]:
    """The excerpts the generator saw, one string each, led by the id that answers cite."""
    out = []
    for chunk_id in item.shown:
        chunk = index.by_id[chunk_id]
        out.append(f"[{chunk_id}] {index.contract_names[chunk.contract_id]}: {' '.join(chunk.text.split())}")
    return out


def test_case(item: Item, index: Index) -> LLMTestCase:
    return LLMTestCase(input=item.question, actual_output=item.text, retrieval_context=context_strings(item, index))


def usage(judge: OpenRouterJudge) -> dict:
    calls = judge.calls
    return {
        "calls": len(calls),
        "cached_calls": sum(c.cached for c in calls),
        "prompt_tokens": sum(c.prompt_tokens for c in calls),
        "completion_tokens": sum(c.completion_tokens for c in calls),
        "cost_usd": round(sum(c.cost_usd for c in calls), 6),
        "cost_by_call": {key: c.cost_usd for key, c in zip(judge.keys, calls)},
        "providers": sorted({c.provider for c in calls if c.provider}),
    }


def unique_cost(rows: list[dict]) -> float:
    """What the calls behind these rows cost, counting a call shared by several items once."""
    costs = {key: cost for r in rows for key, cost in r.get("cost_by_call", {}).items()}
    return round(sum(costs.values()), 4)


Task = tuple[Item, str, str, int]  # item, metric, judge model, run


def run_deepeval(task: Task, llm: LLM, index: Index, cfg: Config) -> Verdict:
    item, name, model, run = task
    judge = OpenRouterJudge(llm, model, cfg.judges.max_tokens, run)
    metric = build_metric(name, judge, cfg)
    base = {"item": item.item, "qid": item.qid, "variant": item.variant, "judge": name, "model": model, "run": run}
    try:
        metric.measure(test_case(item, index), _show_indicator=False)
    except Exception as e:  # a judge failure is recorded and reported, not fatal
        return Verdict(**base, score=None, passed=None, error=f"{type(e).__name__}: {e}", **usage(judge))
    return Verdict(
        **base,
        score=metric.score,
        passed=metric.score >= metric.threshold,
        reason=metric.reason,
        details=DETAILS[name](metric),
        **usage(judge),
    )


# --- the pipeline's own entailment check --------------------------------------------------


def entailment_verdict(item: Item, name: str, threshold: float) -> Verdict:
    """Pass when every sentence's P(entailment) reaches the threshold; a decline has nothing to check.

    entailment_v7 uses V7's premise (the sentence's quotes) where the sentence has one, and falls back
    to the excerpts shown for plain V4 sentences; entailment_shown always uses the excerpts shown.
    """
    base = {"item": item.item, "qid": item.qid, "variant": item.variant, "judge": name, "model": "nli", "run": 1}
    if not item.answered:
        return Verdict(**base, score=None, passed=True, reason="declined: no sentence to check")
    key = "entailment" if name == "entailment_v7" else "support"
    scores = [s.get(key) if s.get(key) is not None else s.get("support") or 0.0 for s in item.sentences]
    lowest = min(scores)
    return Verdict(
        **base,
        score=round(lowest, 4),
        passed=lowest >= threshold,
        reason=f"lowest P(entailment) {lowest:.2f} over {len(scores)} sentence(s)",
        details={"scores": [round(s, 4) for s in scores]},
    )


# --- running -----------------------------------------------------------------------------


def deepeval_tasks(items: list[Item], models: list[str], runs: int) -> list[Task]:
    return [
        (item, name, model, run)
        for run in range(1, runs + 1)
        for model in models
        for name in DEEPEVAL_JUDGES
        for item in items
    ]


def run_tasks(tasks: list[Task], cfg: Config) -> list[Verdict]:
    llm, index = LLM(cfg.llm, cfg.paths.cache), load_index(cfg.paths.index)
    with ThreadPoolExecutor(max_workers=cfg.llm.max_workers) as pool:
        return list(pool.map(lambda t: run_deepeval(t, llm, index, cfg), tasks))


def run_all(items: list[Item], models: list[str], runs: int, cfg: Config) -> list[Verdict]:
    verdicts = run_tasks(deepeval_tasks(items, models, runs), cfg)
    threshold = cfg.judges.entailment_threshold
    verdicts += [entailment_verdict(item, name, threshold) for name in ENTAILMENT_JUDGES for item in items]
    return sorted(verdicts, key=lambda v: (v.judge, v.model, v.run, v.item))


def read_verdicts(cfg: Config, name: str = "judges.jsonl") -> list[dict]:
    path = cfg.paths.results / name
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def done_before(tasks: list[Task], previous: list[dict]) -> bool:
    """True if an earlier run scored every task without error, so this one is served from the cache."""
    ok = {(v["item"], v["judge"], v.get("model"), v["run"]) for v in previous if v["error"] is None}
    return all((item.item, name, model, run) in ok for item, name, model, run in tasks)


def estimate(tasks: list[Task], cfg: Config, previous: list[dict]) -> dict:
    """Calls and cost of the DeepEval tasks, from the mean per task of earlier scored tasks.

    Cached responses keep their original cost, so every earlier task counts as a measurement.
    """
    kinds = sorted({(name, model) for _, name, model, _ in tasks})
    scored = {
        kind: [v for v in previous if (v["judge"], v.get("model")) == kind and v["calls"] and v["error"] is None]
        for kind in kinds
    }
    plan: dict = {"tasks": len(tasks)}
    missing = [f"{name}/{model}" for (name, model), rows in scored.items() if not rows]
    if missing:
        return plan | {"estimate": f"none yet for {missing}: score a few items first, e.g. --limit 2 --runs 1"}
    per_kind = {kind: sum((n, m) == kind for _, n, m, _ in tasks) for kind in kinds}
    calls = {kind: mean(v["calls"] for v in rows) for kind, rows in scored.items()}
    cost = {kind: mean(v["cost_usd"] for v in rows) for kind, rows in scored.items()}
    by_model = {}
    for (name, model), n in per_kind.items():
        by_model[model] = round(by_model.get(model, 0) + n * cost[(name, model)], 3)
    return plan | {
        "measured_on_items": {f"{n}/{m}": len(rows) for (n, m), rows in scored.items()},
        "cost_per_task_usd": {f"{n}/{m}": round(c, 5) for (n, m), c in cost.items()},
        "est_calls": round(sum(per_kind[k] * calls[k] for k in kinds)),
        "est_cost_usd_by_model": by_model,
        "est_cost_usd": round(sum(by_model.values()), 3),
    }


COUNTS = ("calls", "cached_calls", "prompt_tokens", "completion_tokens")


def totals(rows: list[dict], models: list[str], runs: int) -> dict:
    out = {}
    for name in DEEPEVAL_JUDGES:
        for model in models:
            for run in range(1, runs + 1):
                sel = [r for r in rows if (r["judge"], r["model"], r["run"]) == (name, model, run)]
                out[f"{name}/{model}/run{run}"] = {
                    "items": len(sel),
                    "errors": sum(r["error"] is not None for r in sel),
                    **{k: sum(r[k] for r in sel) for k in COUNTS},
                    "cost_usd": unique_cost(sel),
                    "providers": sorted({p for r in sel for p in r["providers"]}),
                }
    return out


def write(verdicts: list[Verdict], items: list[Item], models: list[str], runs: int, cfg: Config) -> dict:
    rows = [asdict(v) for v in verdicts]
    (cfg.paths.results / "judges.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    spent = totals(rows, models, runs)
    meta = {
        "judge_models": {m: cfg.llm.resolve(m) for m in models},
        "provider_routing": {m: cfg.llm.provider_for(m) for m in models},
        "temperature": cfg.llm.temperature,
        "reasoning_effort": cfg.llm.reasoning_effort,
        "items": len(items),
        "runs": runs,
        "thresholds": cfg.judges.model_dump(exclude={"variants", "runs", "max_tokens"}),
        "totals": spent,
        "cost_usd_by_model": {m: unique_cost([r for r in rows if r["model"] == m]) for m in models},
        "total_cost_usd": unique_cost(rows),
    }
    (cfg.paths.results / "judges_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


@click.command()
@click.option("--limit", type=int, default=None, help="Score only the first N items (in the blind order).")
@click.option("--runs", type=int, default=None, help="Runs per DeepEval judge (default: judges.runs).")
@click.option("--dry-run", is_flag=True, help="Print the task count and estimated cost, then stop.")
@click.option("--yes", is_flag=True, help="Skip the cost confirmation.")
def main(limit: int | None, runs: int | None, dry_run: bool, yes: bool) -> None:
    """Score the V4 and V7 answers (judges.variants) with DeepEval faithfulness and a DeepEval DAG (one
    run per judge model and repeat), plus the entailment check."""
    cfg = load_config()
    items = load_items(cfg)[:limit]
    models, runs = cfg.llm.judges, runs or cfg.judges.runs
    tasks = deepeval_tasks(items, models, runs)
    previous = read_verdicts(cfg)
    click.echo(
        f"{len(items)} items x {len(DEEPEVAL_JUDGES)} metrics x {len(models)} judge models ({', '.join(models)}) "
        f"x {runs} runs: " + json.dumps(estimate(tasks, cfg, previous))
    )
    if dry_run:
        return
    if not done_before(tasks, previous) and not yes:
        click.confirm("Uncached judge calls will be billed. Go ahead?", abort=True)
    meta = write(run_all(items, models, runs, cfg), items, models, runs, cfg)
    for name, t in meta["totals"].items():
        click.echo(
            f"{name}: {t['items']} items, {t['errors']} errors, "
            f"{t['calls']} calls ({t['cached_calls']} cached), ${t['cost_usd']}"
        )
    click.echo(f"Wrote results/judges.jsonl and results/judges_meta.json; total ${meta['total_cost_usd']}")


# --- every variant, one judge model (gls-judge-variants) ---------------------------------

VARIANT_VERDICTS = "judges_variants.jsonl"


def case_key(item: Item) -> tuple:
    """What a DeepEval test case is built from: equal keys send the same prompts, so they hit the cache."""
    return item.question, item.text, tuple(item.shown)


def scored_keys(cfg: Config) -> set[tuple]:
    """(metric, model, run, case) for every case an earlier run scored without error.

    Rows are matched to answers by question and variant, not by item ID: a blind ID (i01) names
    another answer once judges.variants changes.
    """
    items = {(i.qid, i.variant): i for i in variant_items(cfg)}
    rows = read_verdicts(cfg) + read_verdicts(cfg, VARIANT_VERDICTS)
    return {
        (r["judge"], r["model"], r["run"], case_key(items[(r["qid"], r["variant"])]))
        for r in rows
        if r["error"] is None and r["judge"] in DEEPEVAL_JUDGES and (r["qid"], r["variant"]) in items
    }


def new_cases(tasks: list[Task], scored: set[tuple]) -> list[Task]:
    """The tasks no earlier run scored, counting a case that several variants share once."""
    seen, fresh = set(scored), []
    for task in tasks:
        item, name, model, run = task
        key = (name, model, run, case_key(item))
        if key not in seen:
            seen.add(key)
            fresh.append(task)
    return fresh


@click.command()
@click.option("--model", default=None, help="Judge model (default: the first of llm.judges, DeepSeek V4 Pro).")
@click.option("--dry-run", is_flag=True, help="Print the task count and estimated cost, then stop.")
@click.option("--yes", is_flag=True, help="Skip the cost confirmation.")
def variants_main(model: str | None, dry_run: bool, yes: bool) -> None:
    """Score every variant's answers with DeepEval faithfulness and the DAG: one judge model, one run.
    Answers equal to ones already scored (the judged V4 and V7 items, V6's equal to V5's) come from the cache.
    The report shows V1 to V7."""
    cfg = load_config()
    model = model or cfg.llm.judges[0]
    items = variant_items(cfg)
    tasks = deepeval_tasks(items, [model], 1)
    fresh = new_cases(tasks, scored_keys(cfg))
    click.echo(
        f"{len(items)} answers x {len(DEEPEVAL_JUDGES)} metrics with {model}: {len(tasks)} tasks, "
        f"{len(fresh)} not scored before: " + json.dumps(estimate(fresh, cfg, read_verdicts(cfg)))
    )
    if dry_run:
        return
    if fresh and not yes:
        click.confirm("Uncached judge calls will be billed. Go ahead?", abort=True)
    run_tasks(fresh, cfg)  # each new case once, so cases that variants share are not billed twice
    rows = [asdict(v) for v in run_tasks(tasks, cfg)]  # now all from the cache
    (cfg.paths.results / VARIANT_VERDICTS).write_text("".join(json.dumps(r) + "\n" for r in rows))
    errors = sum(r["error"] is not None for r in rows)
    click.echo(f"Wrote results/{VARIANT_VERDICTS}: {len(rows)} verdicts, {errors} errors, calls behind them ${unique_cost(rows)}")

