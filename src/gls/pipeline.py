"""The ablation ladder V1 to V8: run it over the test set and write results/.

V1 to V4 change retrieval and give plain answers. V5 asks for a cited structured answer.
V6 to V8 post-process the same V5 generations, so each adds exactly one check at no extra LLM cost.
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Literal

import click
from rich.console import Console
from rich.table import Table

from gls.config import Config, VerifyConfig, load_config, torch_device
from gls.corpus import gold_chunk_ids
from gls.generate import (
    CITED_SYSTEM,
    NOT_FOUND,
    PLAIN_SYSTEM,
    RESPONSE_FORMAT,
    CitedAnswer,
    Generation,
    cited_answer,
    is_refusal,
    messages_for,
    parse_cited,
    plain_answer,
    split_sentences,
)
from gls.index import Index, load_index
from gls.llm import LLM
from gls.metrics import answer_metrics, retrieval_metrics
from gls.retrieve import Hit, Retriever
from gls.testset import Question, load_testset
from gls.verify import (
    CheckedSentence,
    EntailmentModel,
    check_citations,
    post_verification_abstain,
    pre_generation_abstain,
    premise,
)

VARIANTS = {
    "V1": "BM25 only, plain answer",
    "V2": "dense only, plain answer",
    "V3": "hybrid with RRF, plain answer",
    "V4": "+ cross-encoder reranker, plain answer",
    "V5": "+ cited structured answer",
    "V6": "+ citation validator",
    "V7": "+ entailment check",
    "V8": "+ abstention gates",
}
PLAIN_MODES = {"V1": "bm25", "V2": "dense", "V3": "hybrid", "V4": "rerank"}
MODES = ("bm25", "dense", "hybrid", "rerank")


@dataclass
class Retrieval:
    hits: list[Hit]
    seconds: float


@dataclass
class Answer:
    status: Literal["answered", "declined"]
    reason: str | None = None  # why an answer was declined
    sentences: list[dict] = field(default_factory=list)  # text, chunk_ids, quotes


# --- the V5 to V8 ladder -------------------------------------------------------------------


def decline(reason: str, explanation: list[dict] | None = None) -> Answer:
    return Answer("declined", reason, explanation or [])


def ladder(
    cited: CitedAnswer | None, checked: list[CheckedSentence], top_rerank_score: float, v: VerifyConfig
) -> dict[str, Answer]:
    """V5 to V8 answers from one cited generation; each variant adds one check to the previous one."""
    gated = pre_generation_abstain(top_rerank_score, v.rerank_threshold)
    if cited is None or cited.status != "answered":
        reason = "invalid_output" if cited is None else cited.status
        explanation = [s.model_dump() for s in cited.sentences] if cited else []
        same = decline(reason, explanation)
        return {"V5": same, "V6": same, "V7": same, "V8": decline("low_retrieval_score") if gated else same}

    valid = [c for c in checked if c.chunk_ids]
    supported = [c for c in valid if (c.entailment or 0.0) >= v.entailment_threshold]
    answers = {
        "V5": Answer("answered", None, [s.model_dump() for s in cited.sentences]),
        "V6": Answer("answered", None, [_kept(c) for c in valid]) if valid else decline("no_valid_citation"),
        "V7": Answer("answered", None, [_kept(c) for c in supported]) if supported else decline("no_supported_sentence"),
    }
    if gated:
        answers["V8"] = decline("low_retrieval_score")
    elif post_verification_abstain(len(cited.sentences), len(supported), v.min_surviving_fraction):
        answers["V8"] = decline("too_few_supported")
    else:
        answers["V8"] = answers["V7"]
    return answers


def _kept(c: CheckedSentence) -> dict:
    return {"text": c.text, "chunk_ids": c.chunk_ids, "quotes": c.quotes}


def render(answer: Answer) -> str:
    if answer.status == "answered":
        return " ".join(f"{s['text']} [{', '.join(s['chunk_ids'])}]" for s in answer.sentences)
    explanation = " ".join(s["text"] for s in answer.sentences)
    return f"[declined: {answer.reason}] {explanation or NOT_FOUND}".strip()


# --- running -----------------------------------------------------------------------------


class Runner:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.index: Index = load_index(cfg.paths.index)
        self.questions: list[Question] = load_testset(cfg.paths.testset)
        self.retriever = Retriever(self.index, cfg)
        self.llm = LLM(cfg.llm, cfg.paths.cache)
        self.model = cfg.llm.generator
        self._nli: EntailmentModel | None = None

    @property
    def nli(self) -> EntailmentModel:
        if self._nli is None:
            self._nli = EntailmentModel(self.cfg.models.nli, torch_device(self.cfg.models.device))
        return self._nli

    def shown(self, retrieval: Retrieval) -> list:
        return [self.index.by_id[h.chunk_id] for h in retrieval.hits[: self.cfg.retrieval.final_k]]

    def retrieve_all(self) -> dict[str, dict[str, Retrieval]]:
        self.retriever.search("warm-up", "rerank", 5)  # load models before timing
        results: dict[str, dict[str, Retrieval]] = {}
        for q in self.questions:
            results[q.qid] = {}
            for mode in MODES:
                start = perf_counter()
                hits = self.retriever.search(q.question, mode, self.cfg.retrieval.rerank_k)
                results[q.qid][mode] = Retrieval(hits, perf_counter() - start)
        return results

    def tasks(self, retrievals) -> list[tuple[Question, str]]:
        return [(q, v) for q in self.questions for v in [*PLAIN_MODES, "V5"]]

    def messages(self, q: Question, variant: str, retrievals) -> tuple[list[dict], dict | None]:
        mode = PLAIN_MODES.get(variant, "rerank")
        system, fmt = (PLAIN_SYSTEM, None) if variant in PLAIN_MODES else (CITED_SYSTEM, RESPONSE_FORMAT)
        chunks = self.shown(retrievals[q.qid][mode])
        return messages_for(system, q.question, chunks, self.index.contract_names), fmt

    def estimate(self, retrievals) -> dict:
        """Calls not yet cached and their estimated cost (about 4 characters per token)."""
        price_in, price_out = self.cfg.llm.prices.get(self.model, (0.0, 0.0))
        todo = []
        for q, variant in self.tasks(retrievals):
            messages, fmt = self.messages(q, variant, retrievals)
            if not self.llm.cache_path(self.model, messages, fmt).exists():
                chars = sum(len(m["content"]) for m in messages)
                todo.append((chars / 4, 400 if fmt else 150))
        tokens_in, tokens_out = sum(t[0] for t in todo), sum(t[1] for t in todo)
        return {
            "calls": len(self.tasks(retrievals)),
            "uncached": len(todo),
            "tokens_in": int(tokens_in),
            "tokens_out": int(tokens_out),
            "cost_usd": round((tokens_in * price_in + tokens_out * price_out) / 1e6, 4),
            "model": self.cfg.llm.resolve(self.model),
        }

    def generate_all(self, retrievals) -> dict[tuple[str, str], Generation]:
        def run(task: tuple[Question, str]) -> Generation:
            q, variant = task
            mode = PLAIN_MODES.get(variant, "rerank")
            chunks = self.shown(retrievals[q.qid][mode])
            answer = plain_answer if variant in PLAIN_MODES else cited_answer
            return answer(self.llm, self.model, q.question, chunks, self.index.contract_names)

        tasks = self.tasks(retrievals)
        with ThreadPoolExecutor(self.cfg.llm.max_workers) as pool:
            generations = list(pool.map(run, tasks))
        return {(q.qid, v): g for (q, v), g in zip(tasks, generations)}

    def support(self, sentences: list[str], chunk_texts: list[str]) -> list[float]:
        """Automatic faithfulness: max P(entailment) of each sentence over the chunks shown."""
        pairs = [(c, s) for s in sentences for c in chunk_texts]
        probs = self.nli.entailment(pairs)
        n = len(chunk_texts)
        return [max(probs[i * n : (i + 1) * n], default=0.0) for i in range(len(sentences))]

    def question_records(self, q: Question, retrievals, gens) -> list[dict]:
        records = []
        for variant, mode in PLAIN_MODES.items():
            records.append(self.plain_record(q, variant, retrievals[q.qid][mode], gens[(q.qid, variant)]))
        records.extend(self.cited_records(q, retrievals[q.qid]["rerank"], gens[(q.qid, "V5")]))
        return records

    def plain_record(self, q: Question, variant: str, retrieval: Retrieval, gen: Generation) -> dict:
        chunks = self.shown(retrieval)
        if is_refusal(gen.text):
            answer = decline("model_declined", [{"text": gen.text, "chunk_ids": [], "quotes": []}])
        else:
            answer = Answer("answered", None, [{"text": s, "chunk_ids": [], "quotes": []} for s in split_sentences(gen.text)])
        self.add_support(answer, [c.text for c in chunks])
        latency = retrieval.seconds + sum(c.latency_s for c in gen.calls)
        return self.record(q, variant, retrieval, gen, answer, latency, citations=None)

    def cited_records(self, q: Question, retrieval: Retrieval, gen: Generation) -> list[dict]:
        chunks = self.shown(retrieval)
        shown = {c.id: c.text for c in chunks}
        start = perf_counter()
        checked = [check_citations(s, shown) for s in gen.cited.sentences] if gen.cited else []
        validate_s = perf_counter() - start
        start = perf_counter()
        to_check = [c for c in checked if c.chunk_ids]
        pairs = [(premise(c, shown, self.cfg.verify.min_quote_chars), c.text) for c in to_check]
        for c, p in zip(to_check, self.nli.entailment(pairs)):
            c.entailment = p
        entail_s = perf_counter() - start
        top_score = retrieval.hits[0].score if retrieval.hits else 0.0
        answers = ladder(gen.cited, checked, top_score, self.cfg.verify)

        gen_s = sum(c.latency_s for c in gen.calls)
        latency = {"V5": gen_s, "V6": gen_s + validate_s, "V7": gen_s + validate_s + entail_s}
        latency["V8"] = latency["V7"]
        gated = answers["V8"].reason == "low_retrieval_score"
        if gated:
            latency["V8"] = 0.0  # the gate runs before generation, so no LLM call is made

        records = []
        for variant, answer in answers.items():
            self.add_support(answer, [c.text for c in chunks])
            citations = self.citation_counts(variant, answer, checked, gen.cited)
            extra = {"checked": [asdict(c) for c in checked], "top_rerank_score": top_score} if variant == "V5" else {}
            free = variant == "V8" and gated
            records.append(
                self.record(q, variant, retrieval, gen, answer, retrieval.seconds + latency[variant], citations, free, extra)
            )
        return records

    def add_support(self, answer: Answer, chunk_texts: list[str]) -> None:
        if answer.status != "answered":
            return
        for s, p in zip(answer.sentences, self.support([s["text"] for s in answer.sentences], chunk_texts)):
            s["support"] = round(p, 4)

    @staticmethod
    def citation_counts(variant: str, answer: Answer, checked: list[CheckedSentence], cited: CitedAnswer | None) -> dict:
        """V5 counts the raw citations it made; V6 onwards keep only citations that passed."""
        if answer.status != "answered":
            return {"total": 0, "valid": 0}
        if variant == "V5":
            return {"total": sum(c.n_cited for c in checked), "valid": sum(len(c.chunk_ids) for c in checked)}
        n = sum(len(s["chunk_ids"]) for s in answer.sentences)
        return {"total": n, "valid": n}

    def record(self, q, variant, retrieval, gen, answer, latency, citations, free=False, extra=None) -> dict:
        calls = [] if free else gen.calls
        return {
            "qid": q.qid,
            "kind": q.kind,
            "split": q.split,
            "variant": variant,
            "question": q.question,
            "retrieved": [h.chunk_id for h in retrieval.hits],
            "scores": [round(h.score, 5) for h in retrieval.hits],
            "shown": [h.chunk_id for h in retrieval.hits[: self.cfg.retrieval.final_k]],
            "raw": gen.text,
            "answer": {**asdict(answer), "text": render(answer)},
            "citations": citations,
            "usage": {
                "prompt_tokens": sum(c.prompt_tokens for c in calls),
                "completion_tokens": sum(c.completion_tokens for c in calls),
                "reasoning_tokens": sum(c.reasoning_tokens for c in calls),
                "cost_usd": sum(c.cost_usd for c in calls),
                "calls": len(calls),
                "providers": sorted({c.provider or "?" for c in calls}),
            },
            "latency_s": round(latency, 3),
            **(extra or {}),
        }


# --- metrics and files -------------------------------------------------------------------


def read_runs(results: Path, variants: list[str] | None = None) -> dict[str, dict[str, dict]]:
    """results/runs/V*.jsonl as {variant: {qid: record}}."""
    runs = {}
    for variant in variants or list(VARIANTS):
        lines = (results / "runs" / f"{variant}.jsonl").read_text().splitlines()
        runs[variant] = {r["qid"]: r for r in map(json.loads, lines)}
    return runs


def gold_sets(questions: list[Question], index: Index) -> dict[str, set[str]]:
    return {
        q.qid: set(gold_chunk_ids(index.chunks, q.contract_id, q.gold.start, q.gold.end))
        for q in questions
        if q.gold and q.contract_id
    }


def variant_rows(records: list[dict], questions: list[Question], index: Index, cfg: Config) -> list[dict]:
    gold = gold_sets(questions, index)
    kinds = {q.qid: q.kind for q in questions}
    gold_text = {q.qid: q.gold.text for q in questions if q.gold}
    rows = []
    for variant, adds in VARIANTS.items():
        rs = [r for r in records if r["variant"] == variant]
        row = {"variant": variant, "adds": adds}
        if variant in PLAIN_MODES:
            row |= retrieval_metrics(rs, gold, cfg.retrieval.final_k)
        row |= answer_metrics(rs, kinds, gold_text, cfg.verify.entailment_threshold)
        rows.append(row)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows([{k: ("" if row.get(k) is None else row[k]) for k in columns} for row in rows])


def print_rows(rows: list[dict], columns: list[str]) -> None:
    table = Table()
    for col in columns:
        table.add_column(col)
    for row in rows:
        table.add_row(*["" if row.get(c) is None else str(row[c]) for c in columns])
    Console(width=220).print(table)


SUMMARY = ["variant", "recall@10", "recall@8", "mrr@10", "citation_validity", "faithfulness_auto",
           "correct_abstain", "wrong_abstain", "correct_quote_auto", "cost_usd_per_q", "latency_s_per_q"]


@click.command()
@click.option("--dry-run", is_flag=True, help="Retrieve and estimate LLM calls and cost, then stop.")
def main(dry_run: bool) -> None:
    """Run variants V1 to V8 over the test set; write results/runs/*.jsonl and results/variants.csv."""
    cfg = load_config()
    runner = Runner(cfg)
    retrievals = runner.retrieve_all()
    estimate = runner.estimate(retrievals)
    click.echo(f"LLM calls: {json.dumps(estimate)}")
    if dry_run:
        gold = gold_sets(runner.questions, runner.index)
        rows = []
        for variant, mode in PLAIN_MODES.items():
            ranked = [{"qid": qid, "retrieved": [h.chunk_id for h in r[mode].hits]} for qid, r in retrievals.items()]
            seconds = sum(r[mode].seconds for r in retrievals.values()) / len(retrievals)
            rows.append({"variant": variant, "mode": mode, **retrieval_metrics(ranked, gold, cfg.retrieval.final_k), "seconds": round(seconds, 3)})
        print_rows(rows, list(rows[0]))
        return

    generations = runner.generate_all(retrievals)
    records = [r for q in runner.questions for r in runner.question_records(q, retrievals, generations)]

    runs = cfg.paths.results / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS:
        with (runs / f"{variant}.jsonl").open("w") as f:
            for r in records:
                if r["variant"] == variant:
                    f.write(json.dumps(r) + "\n")

    rows = variant_rows(records, runner.questions, runner.index, cfg)
    write_csv(rows, cfg.paths.results / "variants.csv")
    meta = {
        "generator": cfg.llm.resolve(cfg.llm.generator),
        "provider_routing": cfg.llm.provider,
        "providers_seen": sorted({p for r in records for p in r["usage"]["providers"]}),
        "verify": cfg.verify.model_dump(),
        "questions": len(runner.questions),
        # V6 to V8 reuse V5's generation, so only V1 to V5 made LLM calls.
        "total_cost_usd": round(sum(r["usage"]["cost_usd"] for r in records if r["variant"] in (*PLAIN_MODES, "V5")), 4),
    }
    (cfg.paths.results / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print_rows(rows, SUMMARY)
    click.echo(f"Wrote {runs}/V*.jsonl and {cfg.paths.results / 'variants.csv'}")


# --- threshold tuning --------------------------------------------------------------------


@click.command()
def tune_main() -> None:
    """Grid-search the verification thresholds on the 10 tuning questions, using stored V5 outputs."""
    cfg = load_config()
    v5 = [json.loads(line) for line in (cfg.paths.results / "runs" / "V5.jsonl").read_text().splitlines()]
    tune = [r for r in v5 if r["split"] == "tune"]
    top_scores = sorted({round(r["top_rerank_score"], 3) for r in tune})
    rows = []
    for rerank, entail, frac in product([0.0, *top_scores], [0.3, 0.5, 0.7, 0.9], [0.5, 1.0]):
        v = cfg.verify.model_copy(update={"rerank_threshold": rerank, "entailment_threshold": entail, "min_surviving_fraction": frac})
        v8 = [(r["kind"], ladder(_cited(r), _checked(r), r["top_rerank_score"], v)["V8"]) for r in tune]
        answerable = [a for k, a in v8 if k == "answerable"]
        unanswerable = [a for k, a in v8 if k != "answerable"]
        rows.append({
            "rerank_threshold": rerank,
            "entailment_threshold": entail,
            "min_surviving_fraction": frac,
            "correct_abstain": sum(a.status == "declined" for a in unanswerable) / max(len(unanswerable), 1),
            "wrong_abstain": sum(a.status == "declined" for a in answerable) / max(len(answerable), 1),
        })
    rows.sort(key=lambda r: (r["wrong_abstain"] - r["correct_abstain"], -r["entailment_threshold"]))
    write_csv(rows, cfg.paths.results / "tuning.csv")
    print_rows(rows[:15], list(rows[0]))
    click.echo(f"{len(tune)} tuning questions; full grid in {cfg.paths.results / 'tuning.csv'}")


def _cited(record: dict) -> CitedAnswer | None:
    try:
        return parse_cited(record["raw"])
    except ValueError:
        return None


def _checked(record: dict) -> list[CheckedSentence]:
    return [CheckedSentence(**c) for c in record["checked"]]
