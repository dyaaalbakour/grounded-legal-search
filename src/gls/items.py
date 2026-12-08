"""The items I label by hand and the judges score: the V4 and V8 answers to the 30 questions.

Items come in a fixed random order under IDs (i01 to i60) that do not reveal the variant, so the
labelling tool can show them blind. V8 sentences carry the V7 entailment score from the V5 record
they were kept from; plain V4 sentences have none.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from gls.config import Config
from gls.generate import NOT_FOUND
from gls.pipeline import read_runs


@dataclass(frozen=True)
class Item:
    item: str  # blind ID, i01 to i60
    qid: str
    variant: str
    kind: str  # answerable | absent | out_of_corpus
    question: str
    status: str  # answered | declined
    reason: str | None  # why it declined, if it did
    sentences: list[dict]  # text, chunk_ids, quotes, support; entailment (V7 premise) for cited sentences
    shown: list[str]  # IDs of the chunks retrieved for the generator (top 8 after reranking)

    @property
    def answered(self) -> bool:
        return self.status == "answered"

    @property
    def text(self) -> str:
        """The answer as a reader sees it: sentences with their cited chunk IDs in brackets."""
        return answer_text(self.sentences) or NOT_FOUND


def answer_text(sentences: list[dict]) -> str:
    parts = []
    for s in sentences:
        ids = s.get("chunk_ids") or []
        parts.append(f"{s['text']} [{', '.join(ids)}]" if ids else s["text"])
    return " ".join(parts)


def with_entailment(sentences: list[dict], v5: dict) -> list[dict]:
    """Add V7's entailment score, looked up by sentence text in the V5 record's checks."""
    scores = {c["text"]: c["entailment"] for c in v5.get("checked", [])}
    return [s | {"entailment": scores.get(s["text"])} for s in sentences]


def to_item(item_id: str, record: dict, v5: dict) -> Item:
    answer = record["answer"]
    sentences = answer["sentences"]
    if record["variant"] != "V4":
        sentences = with_entailment(sentences, v5)
    return Item(
        item=item_id,
        qid=record["qid"],
        variant=record["variant"],
        kind=record["kind"],
        question=record["question"],
        status=answer["status"],
        reason=answer["reason"],
        sentences=sentences,
        shown=record["shown"],
    )


def load_items(cfg: Config) -> list[Item]:
    """The judged variants' answers in a seeded random order, numbered in that order."""
    variants = cfg.judges.variants
    runs = read_runs(cfg.paths.results, sorted(set(variants) | {"V5"}))
    pairs = [(qid, v) for qid in sorted(runs["V5"]) for v in variants]
    random.Random(cfg.seed).shuffle(pairs)
    width = len(str(len(pairs)))
    return [
        to_item(f"i{n:0{width}d}", runs[v][qid], runs["V5"][qid])
        for n, (qid, v) in enumerate(pairs, start=1)
    ]
