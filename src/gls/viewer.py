"""Write results/viewer.html (gls-viewer): pick a question and a variant to see its answer, the
retrieved chunks and the full contract, with the gold span, shown chunks and cited quotes highlighted.

The page is self-contained (data inlined as JSON, no network), so it opens straight from disk.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import click

from gls.config import load_config
from gls.corpus import load_corpus
from gls.index import Index, load_index
from gls.metrics import overlaps_gold
from gls.pipeline import PLAIN_MODES, VARIANTS, gold_sets, read_runs
from gls.testset import Question, load_testset
from gls.verify import locate_quote

TEMPLATE = Path(__file__).with_name("viewer_template.html")


def quote_spans(sentence: dict, index: Index) -> list[list]:
    """[contract_id, start, end] for every place a quote is found in one of the sentence's cited chunks."""
    spans = []
    for chunk_id in sentence.get("chunk_ids", []):
        chunk = index.by_id.get(chunk_id)
        if chunk is None:
            continue
        for quote in sentence.get("quotes", []):
            spans += [[chunk.contract_id, chunk.start + s, chunk.start + e] for s, e in locate_quote(chunk.text, quote)]
    return spans


def verdict(record: dict, q: Question) -> str:
    """'good' or 'bad' behaviour, or 'unchecked' for a plain answer to an answerable question."""
    declined = record["answer"]["status"] == "declined"
    if q.kind != "answerable":
        return "good" if declined else "bad"
    if declined:
        return "bad"
    quotes = [quote for s in record["answer"]["sentences"] for quote in s["quotes"]]
    if not quotes:
        return "unchecked"
    return "good" if any(overlaps_gold(quote, q.gold.text) for quote in quotes) else "bad"


def removal_reason(checked: dict, variant: str, threshold: float) -> str | None:
    """Which check removed a V5 sentence by this variant, if any."""
    if not checked["chunk_ids"]:
        return "no valid citation (V6 validator)"
    if variant in ("V7", "V8") and (checked["entailment"] or 0.0) < threshold:
        return f"P(entailment) {checked['entailment']:.2f} < {threshold} (V7 check)"
    return None


def removed_sentences(record: dict, variant: str, v5: dict, threshold: float) -> list[dict]:
    if variant not in ("V6", "V7", "V8") or v5["answer"]["status"] != "answered":
        return []
    kept = {s["text"] for s in record["answer"]["sentences"]} if record["answer"]["status"] == "answered" else set()
    gate = f"answer declined by the V8 gate ({record['answer']['reason']})"
    return [
        {"text": c["text"], "reason": removal_reason(c, variant, threshold) or gate}
        for c in v5["checked"]
        if c["text"] not in kept
    ]


def slim_sentences(record: dict, variant: str, v5: dict, index: Index) -> list[dict]:
    """Answer sentences with quote positions, plus validator and entailment results where V5 has them."""
    checked = v5.get("checked", [])
    by_text = {c["text"]: c for c in checked}
    out = []
    for i, s in enumerate(record["answer"]["sentences"]):
        item = {k: s.get(k) for k in ("text", "chunk_ids", "quotes", "support")} | {"spans": quote_spans(s, index)}
        check = (checked[i] if i < len(checked) else None) if variant == "V5" else by_text.get(s["text"])
        if check and variant not in PLAIN_MODES:
            item |= {k: check[k] for k in ("invalid_ids", "invalid_quotes", "entailment")}
        out.append(item)
    return out


def build_data() -> dict:
    cfg = load_config()
    index = load_index(cfg.paths.index)
    corpus, _ = load_corpus(cfg.paths.raw, cfg.corpus.n_contracts, cfg.seed)
    questions = load_testset(cfg.paths.testset)
    runs = read_runs(cfg.paths.results)
    meta = json.loads((cfg.paths.results / "run_meta.json").read_text())
    threshold = meta["verify"]["entailment_threshold"]
    gold = gold_sets(questions, index)

    records: dict[str, dict[str, dict]] = {}
    for q in questions:
        records[q.qid] = {}
        v5 = runs["V5"][q.qid]
        for variant in VARIANTS:
            r = runs[variant][q.qid]
            records[q.qid][variant] = {
                "status": r["answer"]["status"],
                "reason": r["answer"]["reason"],
                "raw": r["raw"],
                "sentences": slim_sentences(r, variant, v5, index),
                "removed": removed_sentences(r, variant, v5, threshold),
                "retrieved": [[cid, score] for cid, score in zip(r["retrieved"], r["scores"])],
                "shown_k": len(r["shown"]),
                "mode": PLAIN_MODES.get(variant, "rerank"),
                "usage": r["usage"],
                "latency_s": r["latency_s"],
                "verdict": verdict(r, q),
            }
    return {
        "meta": meta | {"variants": VARIANTS, "built": date.today().isoformat()},
        "questions": [
            q.model_dump()
            | {"gold_chunk_ids": sorted(gold.get(q.qid, [])), "contract_name": index.contract_names.get(q.contract_id or "")}
            for q in questions
        ],
        "records": records,
        "contracts": {c.id: {"name": c.name, "title": c.title, "text": c.text} for c in corpus},
        "chunks": {c.id: [c.contract_id, c.start, c.end] for c in index.chunks},
    }


@click.command()
def main() -> None:
    """Write results/viewer.html from data/, data/index/ and results/runs/."""
    cfg = load_config()
    data = json.dumps(build_data(), separators=(",", ":")).replace("</", "<\\/")
    path = cfg.paths.results / "viewer.html"
    path.write_text(TEMPLATE.read_text().replace("/*__DATA__*/", data))
    click.echo(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB); open it in a browser")
