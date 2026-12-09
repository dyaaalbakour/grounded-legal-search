"""gls-agreement: how far the judges agree with each other, with themselves on a rerun, and with me.

A rater is one judge metric with one judge model (for example DeepEval faithfulness with Kimi K3), or
the pipeline's entailment check. Each gives a pass or fail per item. This module reports every pair of
raters (agreement and Cohen's kappa), the two judge models head to head on each metric, how often a
rerun changes a verdict, and, once data/labels.jsonl exists, each rater against my labels.

My label passes an answer marked `supported` and a decline marked right; `partly`, `unsupported` and
wrong declines fail. Fails are the positive class, so precision and recall say how well a rater
catches the items the reference rater failed. Writes results/agreement.json, results/agreement.csv
and results/disagreements.md.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import click

from gls.config import Config, load_config
from gls.items import Item, load_items
from gls.label import human_pass, load_labels
from gls.pipeline import read_runs

METRICS = {
    "faithfulness": "DeepEval faithfulness",
    "dag": "DeepEval DAG",
    "entailment_v7": "Entailment check (V7 premise)",
    "entailment_shown": "Entailment check (all excerpts)",
}
MODELS = {"pro": "DeepSeek V4 Pro", "kimi": "Kimi K3"}
SWEEPS = {
    "faithfulness": [0.3, 0.5, 0.7, 0.8, 0.9, 1.0],
    "dag": [0.2, 0.3, 0.6, 1.0],  # DAG scores are 0, 0.2, 0.3, 0.6 or 1.0
    "entailment_v7": [0.1, 0.3, 0.5, 0.7, 0.9],
    "entailment_shown": [0.1, 0.3, 0.5, 0.7, 0.9],
}
ME = "me"

Verdicts = dict[str, bool]  # item -> pass
RunRows = dict[str, dict[str, dict]]  # rater -> item -> verdict row, for one run


@dataclass
class Scores:
    n: int
    agreement: float | None
    kappa: float | None
    precision: float | None  # of the items the rater failed, the share the reference failed too
    recall: float | None  # of the items the reference failed, the share the rater failed
    tp: int  # both fail
    fp: int  # rater fails, reference passes
    fn: int  # rater passes, reference fails
    tn: int  # both pass


def ratio(a: int, b: int) -> float | None:
    return round(a / b, 3) if b else None


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    """Agreement corrected for chance; None when chance agreement is 1 (both raters constant and equal)."""
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    return None if chance == 1 else round((observed - chance) / (1 - chance), 3)


def compare(rater: list[bool], reference: list[bool]) -> Scores:
    """Pass/fail verdicts in item order; fails (False) are the positive class."""
    pairs = list(zip(rater, reference))
    tp = sum(not r and not f for r, f in pairs)
    fp = sum(not r and f for r, f in pairs)
    fn = sum(r and not f for r, f in pairs)
    tn = sum(r and f for r, f in pairs)
    return Scores(
        n=len(pairs),
        agreement=ratio(tp + tn, len(pairs)),
        kappa=cohen_kappa([not r for r in rater], [not f for f in reference]),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
    )


def passes(verdict: dict, threshold: float) -> bool | None:
    """The judge's verdict at a threshold; None if the judge failed on this item."""
    if verdict["error"]:
        return None
    if verdict["score"] is None:  # a decline, which the entailment check passes
        return verdict["passed"]
    return verdict["score"] >= threshold


def judged_variants(items: list[Item]) -> list[str]:
    """The variants whose answers the judges scored (configs: judges.variants)."""
    return sorted({item.variant for item in items})


def slices(items: list[Item]) -> list[str]:
    """Every item, each judged variant, then answers and declines."""
    return ["all", *judged_variants(items), "answered", "declined"]


def in_slice(item: Item, name: str) -> bool:
    if name == "all":
        return True
    if name in ("answered", "declined"):
        return item.answered == (name == "answered")
    return item.variant == name


# --- raters ------------------------------------------------------------------------------


def rater_key(judge: str, model: str) -> str:
    return f"{judge}/{model}"


def metric_of(key: str) -> str:
    return key.split("/")[0]


def rater_label(key: str) -> str:
    if key == ME:
        return "My labels"
    judge, model = key.split("/")
    return METRICS[judge] if model == "nli" else f"{METRICS[judge]} · {MODELS.get(model, model)}"


def thresholds(cfg: Config) -> dict[str, float]:
    j = cfg.judges
    return {
        "faithfulness": j.faithfulness_threshold,
        "dag": j.dag_threshold,
        "entailment_v7": j.entailment_threshold,
        "entailment_shown": j.entailment_threshold,
    }


def by_rater(rows: list[dict], run: int) -> RunRows:
    out: RunRows = {}
    for r in rows:
        if r["run"] == run:
            out.setdefault(rater_key(r["judge"], r["model"]), {})[r["item"]] = r
    return out


def verdicts_at(rows: dict[str, dict], threshold: float) -> Verdicts:
    return {item: v for item, row in rows.items() if (v := passes(row, threshold)) is not None}


def my_verdicts(labels: dict[str, dict]) -> Verdicts:
    return {item: human_pass(row["label"]) for item, row in labels.items()}


def scores(rater: Verdicts, reference: Verdicts, items: list[Item], slice_name: str = "all") -> Scores:
    shared = [i.item for i in items if i.item in rater and i.item in reference and in_slice(i, slice_name)]
    return compare([rater[i] for i in shared], [reference[i] for i in shared])


def pass_rates(v: Verdicts, items: list[Item]) -> dict[str, float | None]:
    out = {}
    for name in ("all", *judged_variants(items)):
        sel = [v[i.item] for i in items if i.item in v and in_slice(i, name)]
        out[name] = ratio(sum(sel), len(sel))
    return out


def stability(run1: dict[str, dict], run2: dict[str, dict], threshold: float) -> dict | None:
    """How often a second run of the same judge gives the same verdict and the same score."""
    both = [i for i in run1 if i in run2 and not run1[i]["error"] and not run2[i]["error"]]
    if not both:
        return None
    same = sum(passes(run1[i], threshold) == passes(run2[i], threshold) for i in both)
    same_score = sum(run1[i]["score"] == run2[i]["score"] for i in both)
    return {"n": len(both), "same_verdict": ratio(same, len(both)), "same_score": ratio(same_score, len(both))}


def label_summary(labels: dict[str, dict], items: list[Item]) -> dict[str, dict]:
    out = {}
    for variant in judged_variants(items):
        rows = [labels[i.item]["label"] for i in items if i.variant == variant and i.item in labels]
        counts = {k: rows.count(k) for k in ("supported", "partly", "unsupported", "decline_correct", "decline_wrong")}
        out[variant] = {"n": len(rows), **counts, "pass_rate": ratio(sum(map(human_pass, rows)), len(rows))}
    return out


# --- analysis ----------------------------------------------------------------------------


def rater_summary(key: str, runs: dict[int, RunRows], items: list[Item], me: Verdicts | None, cfg: Config) -> dict:
    threshold = thresholds(cfg)[metric_of(key)]
    run1 = runs[1][key]
    summary = {
        "label": rater_label(key),
        "threshold": threshold,
        "errors": sum(bool(r["error"]) for r in run1.values()),
        "pass_rate": pass_rates(verdicts_at(run1, threshold), items),
        "stability": stability(run1, runs.get(2, {}).get(key, {}), threshold),
    }
    if me:
        v = verdicts_at(run1, threshold)
        summary["vs_me"] = {s: asdict(scores(v, me, items, s)) for s in slices(items)}
        summary["sweep_vs_me"] = [
            {"threshold": t, **asdict(scores(verdicts_at(run1, t), me, items))} for t in SWEEPS[metric_of(key)]
        ]
    return summary


def model_pairs(run1: RunRows, models: list[str]) -> list[tuple[str, str]]:
    """Same metric, different judge model: the pairs to compare head to head."""
    pairs = []
    for judge in ("faithfulness", "dag"):
        keys = [rater_key(judge, m) for m in models if rater_key(judge, m) in run1]
        pairs += list(combinations(keys, 2))
    return pairs


def head_to_head(a: dict[str, dict], b: dict[str, dict], items: list[Item], judge: str, threshold: float) -> dict:
    """Judge model b against judge model a (the reference) on one metric."""
    shared = [i for i in a if i in b and not a[i]["error"] and not b[i]["error"]]
    va, vb = verdicts_at(a, threshold), verdicts_at(b, threshold)
    return {
        "slices": {s: asdict(scores(vb, va, items, s)) for s in slices(items)},
        "same_score": ratio(sum(a[i]["score"] == b[i]["score"] for i in shared), len(shared)),
        "sweep": [
            {"threshold": t, **asdict(scores(verdicts_at(b, t), verdicts_at(a, t), items))} for t in SWEEPS[judge]
        ],
    }


def pair_matrix(raters: dict[str, Verdicts], items: list[Item]) -> list[dict]:
    """Agreement and kappa for every pair of raters, on the items both scored."""
    out = []
    for a, b in combinations(raters, 2):
        s = scores(raters[b], raters[a], items)
        out.append({"a": a, "b": b, "n": s.n, "agreement": s.agreement, "kappa": s.kappa})
    return out


def dag_end(row: dict | None) -> dict | None:
    path = (row or {}).get("details", {}).get("path") or []
    return path[-1] if path else None


def wrong_refusals(run1: RunRows, items: list[Item], v5_status: dict[str, str], models: list[str]) -> list[dict]:
    """Declines the DAG scores 0 because it found evidence in the excerpts, and whether V5 had answered."""
    out = []
    for item in items:
        ends = {m: dag_end(run1.get(rater_key("dag", m), {}).get(item.item)) for m in models}
        flagged = [m for m, end in ends.items() if end and end["node"] == "evidence" and end["verdict"]]
        if flagged:
            out.append({"item": item.item, "qid": item.qid, "variant": item.variant, "kind": item.kind,
                        "v5_answered": v5_status.get(item.qid) == "answered", "models": flagged})
    return out


def analyse(rows: list[dict], labels: dict[str, dict], items: list[Item], cfg: Config) -> dict:
    runs = {run: by_rater(rows, run) for run in sorted({r["run"] for r in rows})}
    t = thresholds(cfg)
    order = {m: n for n, m in enumerate(cfg.llm.judges)}
    keys = sorted(runs[1], key=lambda k: (list(METRICS).index(metric_of(k)), order.get(k.split("/")[1], len(order))))
    me = my_verdicts(labels) if labels else None
    raters = ({ME: me} if me else {}) | {k: verdicts_at(runs[1][k], t[metric_of(k)]) for k in keys}
    return {
        "items": len(items),
        "variants": judged_variants(items),
        "labels": label_summary(labels, items) if labels else None,
        "raters": {k: rater_summary(k, runs, items, me, cfg) for k in keys},
        "between_models": {
            f"{a} vs {b}": {"metric": metric_of(a), "a": a, "b": b}
            | head_to_head(runs[1][a], runs[1][b], items, metric_of(a), t[metric_of(a)])
            for a, b in model_pairs(runs[1], cfg.llm.judges)
        },
        "pairs": pair_matrix(raters, items),
        "dag_wrong_refusals": wrong_refusals(runs[1], items, v5_status(cfg), cfg.llm.judges),
    }


def v5_status(cfg: Config) -> dict[str, str]:
    return {qid: r["answer"]["status"] for qid, r in read_runs(cfg.paths.results, ["V5"])["V5"].items()}


# --- disagreements -----------------------------------------------------------------------


def verdict_text(verdict: dict, threshold: float) -> str:
    if verdict["error"]:
        return f"error ({verdict['error'][:80]})"
    score = "" if verdict["score"] is None else f", score {verdict['score']:.2f}"
    return f"{'pass' if passes(verdict, threshold) else 'fail'}{score}"


def explanation(verdict: dict) -> list[str]:
    lines = [f"  - Reason: {verdict['reason']}"] if verdict.get("reason") else []
    for step in verdict.get("details", {}).get("path", []):
        lines.append(f"  - {step['node']}: {'yes' if step['verdict'] else 'no'} ({step['reason']})")
    for v in verdict.get("details", {}).get("verdicts", []):
        if v["verdict"] != "yes":
            lines.append(f"  - claim verdict {v['verdict']}: {v.get('reason') or ''}")
    return lines


def item_header(item: Item) -> list[str]:
    return [
        f"### {item.item} · {item.qid} · {item.variant} · {item.kind}",
        "",
        f"- Question: {item.question}",
        f"- Answer: {item.text}",
    ]


def model_disagreements(run1: RunRows, items: list[Item], cfg: Config) -> list[str]:
    out = []
    for a, b in model_pairs(run1, cfg.llm.judges):
        t = thresholds(cfg)[metric_of(a)]
        va, vb = verdicts_at(run1[a], t), verdicts_at(run1[b], t)
        found = [i for i in items if i.item in va and i.item in vb and va[i.item] != vb[i.item]]
        out += ["", f"## {rater_label(a)} against {rater_label(b)}: {len(found)} disagreements", ""]
        for item in found:
            out += item_header(item)
            for key in (a, b):
                row = run1[key][item.item]
                out += [f"- {rater_label(key)}: {verdict_text(row, t)}", *explanation(row)]
            out.append("")
    return out


def label_disagreements(run1: RunRows, labels: dict[str, dict], items: list[Item], cfg: Config) -> list[str]:
    out, mine = [], my_verdicts(labels)
    for key, rows in run1.items():
        t = thresholds(cfg)[metric_of(key)]
        judged = verdicts_at(rows, t)
        found = [i for i in items if i.item in mine and i.item in judged and judged[i.item] != mine[i.item]]
        out += ["", f"## {rater_label(key)} against my labels (pass at {t}): {len(found)} disagreements", ""]
        for item in found:
            label, row = labels[item.item], rows[item.item]
            note = f" ({label['note']})" if label.get("note") else ""
            out += [
                *item_header(item),
                f"- My label: {label['label']}{note}",
                f"- {rater_label(key)}: {verdict_text(row, t)}",
                *explanation(row),
                "",
            ]
    return out


def disagreements(rows: list[dict], labels: dict[str, dict], items: list[Item], cfg: Config) -> str:
    run1 = by_rater(rows, 1)
    source = " and `data/labels.jsonl`." if labels else "; there are no hand labels yet."
    out = [
        "# Where the judges disagree",
        "",
        f"Generated by `gls-agreement` from `results/judges.jsonl` (run 1 of each judge){source}",
        "",
        "# The judge models against each other",
        *model_disagreements(run1, items, cfg),
    ]
    out += ["", "# Declines the DAG scores as wrong refusals", *refusal_section(run1, items, cfg)]
    if labels:
        out += ["", "# Each judge against my labels", *label_disagreements(run1, labels, items, cfg)]
    return "\n".join(out) + "\n"


def refusal_section(run1: RunRows, items: list[Item], cfg: Config) -> list[str]:
    by_id = {i.item: i for i in items}
    out = ["", "The DAG's evidence question found an answer in the excerpts behind these declines.", ""]
    for r in wrong_refusals(run1, items, v5_status(cfg), cfg.llm.judges):
        item = by_id[r["item"]]
        v5 = "V5 had answered it" if r["v5_answered"] else "V5 declined it too"
        out += [*item_header(item), f"- {v5}; flagged by {', '.join(MODELS.get(m, m) for m in r['models'])}"]
        for m in cfg.llm.judges:
            end = dag_end(run1.get(rater_key("dag", m), {}).get(item.item))
            if end:
                answer = "yes" if end["verdict"] else "no"
                out.append(f"  - {MODELS.get(m, m)}, {end['node']}: {answer} ({end['reason']})")
        out.append("")
    return out


def write_csv(result: dict, path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["a", "b", "n", "agreement", "kappa"])
        writer.writeheader()
        writer.writerows(result["pairs"])


@click.command()
def main() -> None:
    """Compare the judges in results/judges.jsonl with each other and, if present, with data/labels.jsonl."""
    cfg = load_config()
    path = cfg.paths.results / "judges.jsonl"
    if not path.exists():
        raise click.ClickException("No judge verdicts: run gls-judge first")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    labels = load_labels(cfg.paths.labels)
    items = load_items(cfg)
    result = analyse(rows, labels, items, cfg)
    results = cfg.paths.results
    (results / "agreement.json").write_text(json.dumps(result, indent=1) + "\n")
    write_csv(result, results / "agreement.csv")
    (results / "disagreements.md").write_text(disagreements(rows, labels, items, cfg))
    for name, pair in result["between_models"].items():
        s = pair["slices"]["all"]
        click.echo(f"{name}: n={s['n']} agreement={s['agreement']} kappa={s['kappa']} same score={pair['same_score']}")
    for r in result["raters"].values():
        same = (r["stability"] or {}).get("same_verdict")
        vs_me = r.get("vs_me", {}).get("all", {}).get("kappa")
        click.echo(f"{r['label']:<46} pass rate {r['pass_rate']['all']}, same on rerun {same}, kappa vs me {vs_me}")
    click.echo(f"{len(labels)} hand labels; wrote results/agreement.json, agreement.csv and disagreements.md")
