"""Automatic metrics per variant: retrieval, citation validity, faithfulness, abstention, cost and latency."""

from __future__ import annotations

from difflib import SequenceMatcher
from statistics import mean

from gls.verify import normalise


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    """1 if any chunk overlapping the gold span is in the top k (each question has one gold span)."""
    return float(any(cid in gold for cid in ranked[:k]))


def reciprocal_rank(ranked: list[str], gold: set[str], k: int = 10) -> float:
    for rank, cid in enumerate(ranked[:k], start=1):
        if cid in gold:
            return 1.0 / rank
    return 0.0


def overlaps_gold(quote: str, gold: str) -> bool:
    """Rough answer correctness: the quote and the gold span share a long common substring."""
    q, g = normalise(quote), normalise(gold)
    if not q or not g:
        return False
    if q in g or g in q:
        return True
    match = SequenceMatcher(None, q, g, autojunk=False).find_longest_match()
    return match.size >= min(30, 0.5 * min(len(q), len(g)))


def _mean(values: list[float]) -> float | None:
    return round(mean(values), 3) if values else None


def retrieval_metrics(records: list[dict], gold: dict[str, set[str]], final_k: int) -> dict:
    """recall@10, recall@final_k (the chunks shown to the generator) and MRR@10, answerable only."""
    rows = [(r["retrieved"], gold[r["qid"]]) for r in records if r["qid"] in gold]
    return {
        "recall@10": _mean([recall_at_k(ranked, g, 10) for ranked, g in rows]),
        f"recall@{final_k}": _mean([recall_at_k(ranked, g, final_k) for ranked, g in rows]),
        "mrr@10": _mean([reciprocal_rank(ranked, g, 10) for ranked, g in rows]),
    }


def answer_metrics(records: list[dict], kinds: dict[str, str], gold_text: dict[str, str], threshold: float) -> dict:
    """Citation validity, automatic faithfulness, abstention and rough correctness for one variant."""
    answered = [r for r in records if r["answer"]["status"] == "answered"]
    sentences = [s for r in answered for s in r["answer"]["sentences"]]
    cited = [r for r in records if r.get("citations") is not None]
    n_citations = sum(r["citations"]["total"] for r in cited)

    def declined(kind_filter) -> list[float]:
        return [float(r["answer"]["status"] == "declined") for r in records if kind_filter(kinds[r["qid"]])]

    correct = [
        float(any(overlaps_gold(q, gold_text[r["qid"]]) for s in r["answer"]["sentences"] for q in s["quotes"]))
        for r in records
        if r["qid"] in gold_text and r.get("citations") is not None
    ]
    usage = [r["usage"] for r in records]
    return {
        "citation_validity": round(sum(r["citations"]["valid"] for r in cited) / n_citations, 3) if n_citations else None,
        "faithfulness_auto": _mean([float(s["support"] >= threshold) for s in sentences]),
        "sentences_per_answer": _mean([len(r["answer"]["sentences"]) for r in answered]),
        "correct_abstain": _mean(declined(lambda k: k != "answerable")),
        "correct_abstain_absent": _mean(declined(lambda k: k == "absent")),
        "correct_abstain_out": _mean(declined(lambda k: k == "out_of_corpus")),
        "wrong_abstain": _mean(declined(lambda k: k == "answerable")),
        "correct_quote_auto": _mean(correct),
        "tokens_in": _mean([u["prompt_tokens"] for u in usage]),
        "tokens_out": _mean([u["completion_tokens"] for u in usage]),
        "cost_usd_per_q": round(mean(u["cost_usd"] for u in usage), 6) if usage else None,
        "latency_s_per_q": _mean([r["latency_s"] for r in records]),
    }
