"""gls-label: label the V4 and V7 answers by hand, blind to the variant, one key per decision.

An answer is `supported` when every statement is backed by the excerpts shown, `partly` when only
some are, and `unsupported` when none are. A decline is right when nothing in the excerpts answers
the question. Keys: 1 2 3 for answers, y n for declines; t adds a note, g shows the gold evidence,
b goes back one item and q quits.

Every label is appended to data/labels.jsonl straight away. A rerun resumes at the first unlabelled
item, and the last label given for an item is the one that counts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import click
from rich.console import Console, Group
from rich.panel import Panel
from rich.text import Text

from gls.config import load_config
from gls.corpus import Chunk
from gls.index import Index, load_index
from gls.items import Item, load_items
from gls.pipeline import gold_sets
from gls.testset import Question, load_testset
from gls.verify import locate_quote

ANSWER_KEYS = {"1": "supported", "2": "partly", "3": "unsupported"}
DECLINE_KEYS = {"y": "decline_correct", "n": "decline_wrong"}
PASSING = {"supported", "decline_correct"}
QUOTE_STYLE = "black on yellow"


@dataclass
class Context:
    index: Index
    questions: dict[str, Question]
    gold: dict[str, set[str]]


def human_pass(label: str) -> bool:
    return label in PASSING


def load_labels(path: Path) -> dict[str, dict]:
    """The latest label per item."""
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {row["item"]: row for row in rows}


def save_label(path: Path, item: Item, label: str, note: str) -> dict:
    row = {
        "item": item.item,
        "qid": item.qid,
        "variant": item.variant,
        "label": label,
        "note": note,
        "at": datetime.now().isoformat(timespec="seconds"),
    }
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


# --- display -----------------------------------------------------------------------------


def excerpt(chunk: Chunk, quotes: list[str]) -> Text:
    text = Text(chunk.text)
    for quote in quotes:
        for start, end in locate_quote(chunk.text, quote):
            text.stylize(QUOTE_STYLE, start, end)
    return text


def excerpt_panels(item: Item, ctx: Context) -> list[Panel]:
    cited = {cid for s in item.sentences for cid in s.get("chunk_ids") or []}
    quotes = [q for s in item.sentences for q in s.get("quotes") or []]
    panels = []
    for n, chunk_id in enumerate(item.shown, start=1):
        chunk = ctx.index.by_id[chunk_id]
        title = f"[{n}] {chunk_id} · {ctx.index.contract_names[chunk.contract_id]}"
        panels.append(
            Panel(
                excerpt(chunk, quotes),
                title=title + ("  (cited)" if chunk_id in cited else ""),
                title_align="left",
                border_style="cyan" if chunk_id in cited else "grey50",
            )
        )
    return panels


def gold_panel(item: Item, ctx: Context) -> Panel:
    q = ctx.questions[item.qid]
    if q.gold is None:
        why = "the clause is absent from this contract" if q.kind == "absent" else "it is not in the corpus"
        body = Text(f"No gold evidence: {why}. A decline is the correct behaviour.")
    else:
        numbers = [f"[{n}]" for n, cid in enumerate(item.shown, start=1) if cid in ctx.gold.get(q.qid, set())]
        where = f"in excerpt {', '.join(numbers)}" if numbers else "not in any excerpt shown"
        body = Text.assemble(Text(q.gold.text, style="italic"), f"\n\nGold chunk {where}.")
    return Panel(body, title="Gold evidence", title_align="left", border_style="green")


def answer_panel(item: Item, position: str, note: str, previous: dict | None) -> Panel:
    numbers = {cid: str(n) for n, cid in enumerate(item.shown, start=1)}
    lines = [Text("Question", style="bold"), Text(item.question), Text(""), Text("Answer", style="bold")]
    if not item.sentences:
        lines.append(Text(item.text))
    for s in item.sentences:
        refs = [numbers.get(cid, cid) for cid in s.get("chunk_ids") or []]
        lines.append(Text(s["text"] + (f"  [{', '.join(refs)}]" if refs else "")))
        lines += [Text(f"    “{quote}”", style=QUOTE_STYLE) for quote in s.get("quotes") or []]
    if previous:
        lines += [Text(""), Text(f"Earlier label: {previous['label']}  {previous.get('note') or ''}", style="magenta")]
    if note:
        lines += [Text(f"Note: {note}", style="magenta")]
    return Panel(Group(*lines), title=position, title_align="left", border_style="bold")


def keys_line(item: Item) -> Text:
    decide = (
        "1 supported   2 partly   3 unsupported"
        if item.answered
        else "y right to decline   n wrong to decline (the excerpts answer it)"
    )
    return Text(f"{decide}   ·   t note   g gold   b back   q quit", style="bold cyan")


def show(console: Console, item: Item, ctx: Context, position: str, gold: bool, note: str, previous: dict | None):
    console.clear()
    console.print(Text("Excerpts shown to the model", style="bold"))
    for panel in excerpt_panels(item, ctx):
        console.print(panel)
    if gold:
        console.print(gold_panel(item, ctx))
    console.print(answer_panel(item, position, note, previous))
    console.print(keys_line(item))


# --- loop --------------------------------------------------------------------------------


def first_unlabelled(items: list[Item], labels: dict[str, dict]) -> int:
    return next((i for i, item in enumerate(items) if item.item not in labels), len(items))


def summary(items: list[Item], labels: dict[str, dict]) -> str:
    counts: dict[str, int] = {}
    for row in labels.values():
        counts[row["label"]] = counts.get(row["label"], 0) + 1
    parts = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    return f"{len(labels)} of {len(items)} items labelled ({parts or 'none yet'})"


@click.command()
@click.option("--start", "start_at", default=None, help="Item to start from, such as i07 (default: first unlabelled).")
def main(start_at: str | None) -> None:
    """Label the V4 and V7 answers blind, saving after every item."""
    cfg = load_config()
    items = load_items(cfg)
    index = load_index(cfg.paths.index)
    questions = load_testset(cfg.paths.testset)
    ctx = Context(index, {q.qid: q for q in questions}, gold_sets(questions, index))
    labels = load_labels(cfg.paths.labels)
    ids = [item.item for item in items]
    pos = ids.index(start_at) if start_at in ids else first_unlabelled(items, labels)
    console = Console()
    gold, note = False, ""
    while pos < len(items):
        item = items[pos]
        position = f"{item.item} · {pos + 1} of {len(items)} · {len(labels)} labelled"
        show(console, item, ctx, position, gold, note, labels.get(item.item))
        key = click.getchar()
        if key == "q":
            break
        elif key == "g":
            gold = not gold
        elif key == "b":
            pos, note = max(pos - 1, 0), ""
        elif key == "t":
            note = click.prompt("Note", default=note, show_default=False)
        elif label := (ANSWER_KEYS if item.answered else DECLINE_KEYS).get(key):
            labels[item.item] = save_label(cfg.paths.labels, item, label, note)
            gold, note, pos = False, "", pos + 1
    console.print(summary(items, labels))
