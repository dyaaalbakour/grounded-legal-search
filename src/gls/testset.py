"""Build the 30-question test set from CUAD gold spans (gls-build-testset).

20 answerable questions (one contract and clause category each), 6 about a clause the named
contract does not contain, and 4 out of corpus. 10 of the 30 are marked for threshold tuning.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path
from typing import Literal

import click
from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

from gls.config import load_config
from gls.corpus import Contract, Span, load_corpus, party_names

Kind = Literal["answerable", "absent", "out_of_corpus"]

ANSWERABLE = {
    "Agreement Date": "On what date was {contract} entered into?",
    "Effective Date": "What is the effective date of {contract}?",
    "Expiration Date": "Under {contract}, when does the agreement expire, or how long is its initial term?",
    "Governing Law": "Under {contract}, which jurisdiction's law governs the agreement?",
    "Renewal Term": "Under {contract}, does the agreement renew after its initial term, and for how long?",
    "Termination For Convenience": "Under {contract}, can a party terminate the agreement without cause, and on what notice?",
    "Anti-Assignment": "Under {contract}, can a party assign the agreement without the other party's consent?",
    "Minimum Commitment": "Under {contract}, is there a minimum purchase, order or volume commitment?",
    "Insurance": "Under {contract}, what insurance must a party maintain?",
    "Audit Rights": "Under {contract}, does either party have the right to audit the other's books or records?",
    "Cap On Liability": "Does {contract} cap either party's liability, and if so, how?",
    "Non-Compete": "Does {contract} restrict either party from competing with the other?",
}

# Category -> (question, related categories that must also be empty, keyword that must not appear).
# The keyword guard skips contracts where CUAD probably missed the clause.
ABSENT = {
    "Non-Compete": (
        "Does {contract} restrict either party from competing with the other?",
        ["Exclusivity", "No-Solicit Of Customers", "Competitive Restriction Exception"],
        r"\bcompet",
    ),
    "Cap On Liability": (
        "Does {contract} cap either party's liability, and if so, how?",
        ["Uncapped Liability"],
        r"aggregate liability|liability[^.]{0,80}(?:exceed|limited to)",
    ),
    "Liquidated Damages": ("Does {contract} provide for liquidated damages?", [], r"liquidated damages"),
    "Audit Rights": (
        "Under {contract}, does either party have the right to audit the other's books or records?",
        [],
        r"\baudit",
    ),
    "Insurance": ("Under {contract}, what insurance must a party maintain?", [], r"\binsurance\b"),
    "Minimum Commitment": (
        "Under {contract}, is there a minimum purchase, order or volume commitment?",
        ["Volume Restriction"],
        r"\bminimum (?:purchase|order|quantit|volume|commitment)",
    ),
    "Termination For Convenience": (
        "Under {contract}, can a party terminate the agreement without cause, and on what notice?",
        [],
        r"for convenience|without cause",
    ),
    "Most Favored Nation": (
        "Does {contract} contain a most-favoured-nation clause?",
        [],
        r"most favou?red",
    ),
    "Covenant Not To Sue": (
        "Does {contract} contain a covenant not to sue or not to challenge the other party's rights?",
        [],
        r"not to (?:sue|challenge|contest)",
    ),
}

OFF_TOPIC = [
    "What is the statute of limitations for a claim for breach of a written contract in California?",
    "Under the EU General Data Protection Regulation, how soon must a controller notify the supervisory authority of a personal data breach?",
]

MAX_GOLD_WORDS = 60
N_ANSWERABLE, N_ABSENT, N_CUAD_OUT = 20, 6, 2
TUNE = {"answerable": 6, "absent": 2, "out_of_corpus": 2}


class Gold(BaseModel):
    text: str
    start: int
    end: int


class Question(BaseModel):
    qid: str
    kind: Kind
    split: Literal["tune", "test"]
    question: str
    contract_id: str | None  # None for out-of-corpus questions
    category: str | None
    gold: Gold | None  # answerable questions only
    note: str = ""


def question_text(template: str, contract: Contract) -> str:
    text = template.format(contract=contract.name)
    return text[0].upper() + text[1:]


def nameable(contracts: list[Contract]) -> list[Contract]:
    """Contracts a question can name unambiguously: two parties found, and a unique name."""
    counts = Counter(c.name for c in contracts)
    return [c for c in contracts if len(party_names(c.spans.get("Parties", []))) >= 2 and counts[c.name] == 1]


def pick_answerable(corpus: list[Contract], rng: random.Random) -> list[tuple[Contract, str, Span]]:
    """One short, single gold span per contract; at most two questions per category."""
    candidates = [
        (contract, category, contract.spans[category][0])
        for contract in nameable(corpus)
        for category in ANSWERABLE
        if len(contract.spans.get(category, [])) == 1
        and len(contract.spans[category][0].text.split()) <= MAX_GOLD_WORDS
    ]
    rng.shuffle(candidates)
    picked, used, per_category = [], set(), Counter()
    for contract, category, span in candidates:
        if contract.id in used or per_category[category] >= 2:
            continue
        picked.append((contract, category, span))
        used.add(contract.id)
        per_category[category] += 1
        if len(picked) == N_ANSWERABLE:
            break
    return picked


def clause_absent(contract: Contract, category: str) -> bool:
    _, related, keyword = ABSENT[category]
    empty = all(not contract.spans.get(c) for c in [category, *related])
    return empty and not re.search(keyword, contract.text, re.IGNORECASE)


def pick_absent(corpus: list[Contract], used: set[str], rng: random.Random) -> list[tuple[Contract, str]]:
    """One contract per category, for clauses the contract has no span for."""
    categories = rng.sample(sorted(ABSENT), len(ABSENT))
    contracts = [c for c in nameable(corpus) if c.id not in used]
    picked = []
    for category in categories:
        options = [c for c in contracts if clause_absent(c, category) and c.id not in used]
        if options:
            contract = rng.choice(options)
            picked.append((contract, category))
            used.add(contract.id)
        if len(picked) == N_ABSENT:
            break
    return picked


def pick_out_of_corpus(held_out: list[Contract], corpus: list[Contract], rng: random.Random) -> list[Contract]:
    """Held-out CUAD contracts whose party names never appear in the indexed contracts."""
    corpus_text = "\n".join(c.text.lower() for c in corpus)
    unseen = [
        c
        for c in nameable(held_out)
        if not any(p.lower() in corpus_text for p in party_names(c.spans["Parties"]))
    ]
    return rng.sample(unseen, N_CUAD_OUT)


def build_testset(raw_dir: Path, n_contracts: int, seed: int) -> list[Question]:
    rng = random.Random(seed)
    corpus, held_out = load_corpus(raw_dir, n_contracts, seed)
    questions: list[Question] = []

    for contract, category, span in pick_answerable(corpus, rng):
        questions.append(Question(
            qid="", kind="answerable", split="test",
            question=question_text(ANSWERABLE[category], contract),
            contract_id=contract.id, category=category,
            gold=Gold(text=span.text, start=span.start, end=span.end),
        ))
    used = {q.contract_id for q in questions}
    for contract, category in pick_absent(corpus, used, rng):
        questions.append(Question(
            qid="", kind="absent", split="test",
            question=question_text(ABSENT[category][0], contract),
            contract_id=contract.id, category=category, gold=None,
        ))
    for contract, category in zip(pick_out_of_corpus(held_out, corpus, rng), ["Governing Law", "Expiration Date"]):
        questions.append(Question(
            qid="", kind="out_of_corpus", split="test",
            question=question_text(ANSWERABLE[category], contract),
            contract_id=None, category=category, gold=None,
            note=f"CUAD contract not in the index: {contract.title}",
        ))
    for text in OFF_TOPIC:
        questions.append(Question(
            qid="", kind="out_of_corpus", split="test", question=text,
            contract_id=None, category=None, gold=None, note="general legal question, no contract",
        ))

    for i, q in enumerate(questions, start=1):
        q.qid = f"q{i:02d}"
    for kind, n in TUNE.items():
        for q in rng.sample([q for q in questions if q.kind == kind], n):
            q.split = "tune"
    return questions


def save_testset(questions: list[Question], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(q.model_dump_json() + "\n" for q in questions))


def load_testset(path: Path) -> list[Question]:
    return [Question.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]


def print_testset(questions: list[Question]) -> None:
    table = Table(show_lines=True)
    for col in ("qid", "kind", "split", "category / contract", "question", "gold span"):
        table.add_column(col, overflow="fold")
    for q in questions:
        gold = q.gold.text if q.gold else q.note
        where = f"{q.category or '-'}\n{q.contract_id or '-'}"
        table.add_row(q.qid, q.kind, q.split, where, q.question, gold[:300])
    Console(width=200).print(table)
    kinds = Counter(q.kind for q in questions)
    answerable = [q for q in questions if q.kind == "answerable"]
    print(
        f"{len(questions)} questions: {dict(kinds)} | answerable span {len({q.category for q in answerable})} "
        f"categories and {len({q.contract_id for q in answerable})} contracts | "
        f"tune split: {sum(q.split == 'tune' for q in questions)}"
    )


@click.command()
@click.option("--force", is_flag=True, help="Overwrite an existing (possibly hand-edited) test set.")
def main(force: bool) -> None:
    """Write data/testset.jsonl and print it for review. Edit the JSONL by hand afterwards."""
    cfg = load_config()
    path = cfg.paths.testset
    if path.exists() and not force:
        click.echo(f"{path} exists (it may hold your edits); printing it. Use --force to rebuild.")
        print_testset(load_testset(path))
        return
    questions = build_testset(cfg.paths.raw, cfg.corpus.n_contracts, cfg.seed)
    save_testset(questions, path)
    print_testset(questions)
    click.echo(f"Wrote {path}")
