"""gls-report: write the evaluation report (results tables, key findings, limitations) to results/report.md.

Reads results/variants.csv, results/run_meta.json and, once the judges have run, results/agreement.json
and results/judges_meta.json; the hand-label sections appear only if labels exist. The whole file is
regenerated on every run.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import click

from gls.agreement import METRICS, MODELS, dag_end
from gls.config import load_config

# V8 (abstention gates) is left out: its answers are V7's, apart from 3 declines Gate 1 makes before
# generating, and counting those 3 as free made its cost look lower than what the experiment spent.
VARIANT_NAMES = {
    "V1": "BM25, plain answer",
    "V2": "dense, plain answer",
    "V3": "hybrid (RRF), plain answer",
    "V4": "+ reranker, plain answer",
    "V5": "+ cited structured answer",
    "V6": "+ citation validator",
    "V7": "+ entailment check",
}
SPAN = f"{min(VARIANT_NAMES)} to {max(VARIANT_NAMES)}"
ANSWER_ROWS = ["V4", "V5", "V6", "V7"]  # the user's choice for the answer table
LABEL_COLUMNS = ["supported", "partly", "unsupported", "decline_correct", "decline_wrong"]

# Column definitions for the answer table and notes on the checks, as the user wrote them.
ANSWER_COLUMNS = [
    '**Citation validity** share of citations whose ID and quote pass the validator.',
    '',
    '**Faithfulness (auto)**: share of answer sentences the entailment model marks as supported.',
    '',
    '**Abstention (Correct/Wrong Decline)** : on the 10 unanswerable questions, the share correctly declined; on the 20 answerable ones, the share wrongly declined.',
    '',
    "**Quote overlaps gold** (automatic, rough): whether the answer's quotes overlap the gold span.",
    'Cost and latency: tokens in and out, estimated cost, and seconds per question for each variant',
]
CHECK_NOTES = [
    'V6 Citation validator. A quote must appear in a cited chunk that was shown, after normalising case, quote marks, dashes and spaces ("..." may join fragments). A citation needs at least one valid quote. Sentences left with no valid citation are dropped; if none remain, the answer becomes a decline',
    '',
    "V7 Entailment check (nli-deberta-v3-base). The premise is the sentence's own valid quotes, or its cited chunks if the quotes are under 40 characters. A sentence stays if P(entailment) ≥ 0.5; if none stay, the answer becomes a decline",
]


def num(x: object, digits: int = 2) -> str:
    if x is None or x == "":
        return "–"
    return f"{float(x):.{digits}f}"


def pct(x: float | None) -> str:
    return "–" if x is None else f"{x:.0%}"


def model_names(pair: dict) -> tuple[str, str]:
    return tuple(MODELS.get(k.split("/")[1], k) for k in (pair["a"], pair["b"]))


def table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# --- tables ------------------------------------------------------------------------------


def retrieval_table(v: dict[str, dict]) -> str:
    rows = [[k, VARIANT_NAMES[k], num(v[k]["recall@10"]), num(v[k]["recall@8"]), num(v[k]["mrr@10"])]
            for k in ("V1", "V2", "V3", "V4")]
    return table(["Variant", "Adds", "recall@10", "recall@8", "MRR@10"], rows)


def answer_table(v: dict[str, dict]) -> str:
    rows = [
        [k, VARIANT_NAMES[k], num(v[k]["citation_validity"]), num(v[k]["faithfulness_auto"]),
         num(v[k]["correct_abstain"]), num(v[k]["wrong_abstain"]), num(v[k]["correct_quote_auto"]),
         num(v[k]["cost_usd_per_q"], 5), num(v[k]["latency_s_per_q"])]
        for k in ANSWER_ROWS
    ]
    headers = ["Variant", "Adds", "Citation validity", "Faithfulness (auto)", "Correct decline",
               "Wrong decline", "Quote overlaps gold", "$ per question", "s per question"]
    return table(headers, rows)


def mean_or_none(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def dag_fails(rows: list[dict]) -> list[int]:
    """Where the DAG's failed items ended: not cited, wrong refusal, unsupported or off the question."""
    ends = [dag_end(r) or {} for r in rows if r["passed"] is False]
    cited = sum(e.get("node") == "cited" for e in ends)
    refusal = sum(e.get("node") == "evidence" for e in ends)
    return [cited, refusal, len(ends) - cited - refusal]


def variant_judges_table(rows: list[dict]) -> str:
    """DeepEval faithfulness and the DAG for every variant, from one judge model's single run."""
    out = []
    for k in VARIANT_NAMES:
        mine = [r for r in rows if r["variant"] == k and r["error"] is None]
        faith = [r for r in mine if r["judge"] == "faithfulness"]
        dag = [r for r in mine if r["judge"] == "dag"]
        out.append([
            k, VARIANT_NAMES[k],
            num(mean_or_none([float(r["passed"]) for r in faith])), num(mean_or_none([r["score"] for r in faith])),
            num(mean_or_none([float(r["passed"]) for r in dag])), num(mean_or_none([r["score"] for r in dag])),
            *map(str, dag_fails(dag)),
            str(sum(r["variant"] == k and r["error"] is not None for r in rows)),
        ])
    headers = ["Variant", "Adds", "Faithfulness pass rate", "Faithfulness mean", "DAG pass rate", "DAG mean",
               "DAG fail: not cited", "DAG fail: wrong refusal", "DAG fail: unsupported or off-question", "Errors"]
    return table(headers, out)


def calls_cost(rows: list[dict]) -> float:
    """What the judge calls behind these rows cost, counting a call shared by several rows once."""
    return sum({key: cost for r in rows for key, cost in r.get("cost_by_call", {}).items()}.values())


def variant_judges_section(rows: list[dict], judged: list[str]) -> list[str]:
    """The per-variant table; judged names the variants the judge section below scored too."""
    rows = [r for r in rows if r["variant"] in VARIANT_NAMES]
    model = MODELS.get(rows[0]["model"], rows[0]["model"])
    same = f"; the {' and '.join(judged)} rows are {model}'s first run in the judge tables below" if judged else ""
    return [
        f"### DeepEval by variant ({SPAN})",
        "",
        f"DeepEval faithfulness and the DAG scored every variant's 30 answers once, with {model} as the judge "
        f"(`gls-judge-variants`). Faithfulness passes at 0.5 and the DAG at 0.7{same}. The DAG asks whether "
        "every statement is cited, so it fails every plain answer of V1 to V4 at that step, and their DAG "
        "passes are correct declines. The last DAG columns count where each failed item ended in the tree. "
        f"The judge calls behind this table cost ${calls_cost(rows):.2f}.",
        "",
        variant_judges_table(rows),
        "",
    ]


def labels_table(a: dict) -> str:
    rows = [[k, str(s["n"]), *(str(s[c]) for c in LABEL_COLUMNS), num(s["pass_rate"])] for k, s in a["labels"].items()]
    headers = ["Variant", "Labelled", "Supported", "Partly", "Unsupported", "Right decline", "Wrong decline",
               "Pass rate"]
    return table(headers, rows)


def raters_table(a: dict) -> str:
    rows = []
    for r in a["raters"].values():
        p, st = r["pass_rate"], r["stability"] or {}
        rows.append([r["label"], num(r["threshold"]), num(p["all"]), *(num(p[k]) for k in a["variants"]),
                     num(st.get("same_verdict")), num(st.get("same_score")), str(r["errors"])])
    headers = ["Judge", "Pass at", "Pass rate", *a["variants"], "Same verdict on rerun", "Same score on rerun",
               "Errors"]
    return table(headers, rows)


def models_table(a: dict) -> str:
    """Judge model b against judge model a: tp both fail, fp only b fails, fn only a fails, tn both pass."""
    pairs = list(a["between_models"].values())
    ma, mb = model_names(pairs[0])
    rows = []
    for pair in pairs:
        s = pair["slices"]["all"]
        rows.append([METRICS[pair["metric"]], str(s["n"]), num(s["agreement"]), num(s["kappa"]), str(s["tn"]),
                     str(s["tp"]), str(s["fn"]), str(s["fp"]), num(pair["same_score"])])
    headers = ["Metric", "Items", "Agreement", "Cohen's kappa", "Both pass", "Both fail", f"Only {ma} fails",
               f"Only {mb} fails", "Same score"]
    return table(headers, rows)


def models_slices_table(a: dict) -> str:
    slices = [*a["variants"], "answered", "declined"]
    rows = []
    for pair in a["between_models"].values():
        cells = [pair["slices"][s] for s in slices]
        cells = [f"{num(c['agreement'])} ({num(c['kappa'])}), n={c['n']}" for c in cells]
        rows.append([METRICS[pair["metric"]], *cells])
    return table(["Metric", *a["variants"], "Answers only", "Declines only"], rows)


def short(key: str) -> str:
    if key == "me":
        return "Me"
    judge, model = key.split("/")
    names = {"faithfulness": "Faith.", "dag": "DAG", "entailment_v7": "Entail. V7", "entailment_shown": "Entail. all"}
    return names[judge] if model == "nli" else f"{names[judge]} {MODELS.get(model, model).split()[0]}"


def matrix_table(a: dict) -> str:
    """Cohen's kappa for every pair of raters; agreement in brackets."""
    keys = list(dict.fromkeys([p["a"] for p in a["pairs"]] + [p["b"] for p in a["pairs"]]))
    cell = {}
    for p in a["pairs"]:
        cell[(p["a"], p["b"])] = cell[(p["b"], p["a"])] = f"{num(p['kappa'])} ({num(p['agreement'])})"
    rows = [[short(k), *("–" if k == c else cell.get((k, c), "") for c in keys)] for k in keys]
    return table(["", *map(short, keys)], rows)


def vs_me_table(a: dict) -> str:
    rows = []
    for r in a["raters"].values():
        s = r["vs_me"]["all"]
        rows.append([r["label"], num(r["threshold"]), str(s["n"]), num(s["agreement"]), num(s["kappa"]),
                     num(s["precision"]), num(s["recall"])])
    return table(["Judge", "Pass at", "Items", "Agreement", "Cohen's kappa", "Precision on my fails",
                  "Recall on my fails"], rows)


def sweep_table(a: dict) -> str:
    rows = []
    for r in a["raters"].values():
        cells = [f"{num(p['threshold'])}: {num(p['agreement'])} / {num(p['kappa'])}" for p in r["sweep_vs_me"]]
        rows.append([r["label"], "; ".join(cells)])
    return table(["Judge", "Pass threshold: agreement / kappa against my labels"], rows)


# --- key findings -------------------------------------------------------------------------


def retrieval_point(v: dict[str, dict]) -> str:
    r = {k: num(v[k]["recall@10"]) for k in ("V1", "V2", "V3", "V4")}
    m = {k: num(v[k]["mrr@10"]) for k in ("V1", "V2", "V3", "V4")}
    return (
        f"**Retrieval.** recall@10 went {r['V1']} with BM25, {r['V2']} dense, {r['V3']} with RRF fusion "
        f"and {r['V4']} after reranking (MRR@10 {m['V1']}, {m['V2']}, {m['V3']}, {m['V4']}). Each of the "
        "20 answerable questions moves recall by 0.05, so gaps under 0.1 are one or two questions."
    )


def caught_point(a: dict | None) -> str:
    """The checked variant's declines that both DAG judges call wrong refusals although V5 had answered."""
    if not a:
        return ""
    checked = a["variants"][-1]
    models = {m for pair in a["between_models"].values() for m in (pair["a"], pair["b"]) if m.startswith("dag/")}
    hits = [r for r in a["dag_wrong_refusals"]
            if r["variant"] == checked and r["v5_answered"] and len(r["models"]) == len(models)]
    if not hits:
        return ""
    qids = ", ".join(sorted(r["qid"] for r in hits))
    return (f" Both DAG judges scored {len(hits)} of {checked}'s declines as wrong refusals where V5 had answered "
            f"({qids}): the check that removed those answers was wrong, and the LLM judges caught it.")


def verification_point(v: dict[str, dict], a: dict | None = None) -> str:
    cost = float(v["V5"]["cost_usd_per_q"]) / float(v["V4"]["cost_usd_per_q"])
    return (
        f"**Verification.** Asking for cited quotes (V5) raised automatic faithfulness from "
        f"{num(v['V4']['faithfulness_auto'])} to {num(v['V5']['faithfulness_auto'])} at {cost:.1f}x the cost per "
        f"question. Citation validity was already {num(v['V5']['citation_validity'])}, so the validator (V6) removed "
        f"nothing. The entailment check (V7) raised faithfulness to {num(v['V7']['faithfulness_auto'])} but wrong "
        f"declines went from {num(v['V6']['wrong_abstain'])} to {num(v['V7']['wrong_abstain'])}: it also removes "
        "correct sentences." + caught_point(a)
    )


def models_point(a: dict) -> str:
    pairs = list(a["between_models"].values())
    ma, mb = model_names(pairs[0])
    parts = []
    for pair in pairs:
        s = pair["slices"]["all"]
        parts.append(
            f"{pct(s['agreement'])} of {s['n']} items with {METRICS[pair['metric']]} (kappa {num(s['kappa'])}; "
            f"{s['fn']} failed only by {ma.split()[0]}, {s['fp']} only by {mb.split()[0]})"
        )
    text = f"**Two judge models.** {ma} and {mb} gave the same verdict on {' and on '.join(parts)}."
    flat = [p for p in pairs if (p["slices"]["all"]["agreement"] or 0) >= 0.9 and (p["slices"]["all"]["kappa"] or 0) < 0.2]
    return text + "".join(kappa_caveat(a, p) for p in flat)


def never_fails(a: dict) -> list[str]:
    """Raters that passed every item: Cohen's kappa against them is 0 whatever the agreement."""
    return [k for k, r in a["raters"].items() if r["pass_rate"]["all"] == 1.0]


def disagreements_in(pair: dict, variants: list[str]) -> str:
    """The slices that hold all of a pair's disagreements, for example 'V4 declines'."""
    s = pair["slices"]
    off = s["all"]["fn"] + s["all"]["fp"]
    names = {k: k for k in variants} | {"answered": "answers", "declined": "declines"}
    return " ".join(name for key, name in names.items() if off and s[key]["fn"] + s[key]["fp"] == off)


def kappa_caveat(a: dict, pair: dict) -> str:
    """Why a kappa near 0 next to high agreement says little about the judges here."""
    s, (ma, mb) = pair["slices"]["all"], model_names(pair)
    never = [name for key, name in ((pair["a"], ma), (pair["b"], mb)) if key in never_fails(a)]
    why = (f"{never[0]} failed no item, and kappa against a judge that never fails is 0 by definition (chance "
           "agreement equals observed agreement)") if never else "fails are so rare that chance agreement is high"
    shared = "none in common, so every fail is a disagreement" if s["tp"] == 0 else f"{s['tp']} in common"
    off, where = s["fn"] + s["fp"], disagreements_in(pair, a["variants"])
    return (
        f" Don't read much into the kappa of {num(s['kappa'])} for {METRICS[pair['metric']]}: {why}. "
        f"{ma.split()[0]} failed {s['fn'] + s['tp']} items and {mb.split()[0]} {s['fp'] + s['tp']}, {shared}"
        + (f"; the {off} disagreements are {'both' if off == 2 else 'all'} {where} (see disagreements.md)."
           if where else ".")
        + " The kappa says the metric rarely fails these answers, leaving too few fail cases to compare the "
        "judges on; it does not say the judges disagree."
    )


def pair_kappa(a: dict, x: str, y: str) -> dict | None:
    return next((p for p in a["pairs"] if {p["a"], p["b"]} == {x, y}), None)


def metric_point(a: dict) -> str:
    """How much the choice of metric matters, with the judge model held fixed."""
    parts, rates = [], []
    for model, name in MODELS.items():
        p = pair_kappa(a, f"faithfulness/{model}", f"dag/{model}")
        if p:
            parts.append(f"{pct(p['agreement'])} of items with {name} (kappa {num(p['kappa'])})")
        r = a["raters"]
        if f"faithfulness/{model}" in r and f"dag/{model}" in r:
            rates.append(f"{pct(r[f'faithfulness/{model}']['pass_rate']['all'])} and "
                         f"{pct(r[f'dag/{model}']['pass_rate']['all'])} with {name}")
    same_metric = [p["slices"]["all"]["kappa"] for p in a["between_models"].values() if p["metric"] == "dag"]
    contrast = (f" Swapping the judge model barely changed the DAG's verdicts (kappa {num(same_metric[0])}), "
                "so the choice of metric matters more than the choice of judge model.") if same_metric else ""
    return (
        "**Metric against model.** Holding the judge model fixed, DeepEval faithfulness and the DAG agreed on "
        f"{' and '.join(parts) or 'no shared items'}. Faithfulness and the DAG passed {'; '.join(rates)}." + contrast
    )


def labels_point(a: dict) -> str:
    s, (base, checked) = a["labels"], a["variants"]
    vs_me = {r["label"]: r["vs_me"]["all"] for r in a["raters"].values()}
    best = max(vs_me, key=lambda k: vs_me[k]["kappa"] if vs_me[k]["kappa"] is not None else -2)
    b = vs_me[best]
    return (
        f"**My labels.** {num(s[checked]['pass_rate'])} of {checked} items passed (a supported answer or a right "
        f"decline) against {num(s[base]['pass_rate'])} of {base}. The judge closest to me was {best}: agreement "
        f"{num(b['agreement'])}, kappa {num(b['kappa'])}, catching {b['tp']} of my {b['tp'] + b['fn']} fails."
    )


def stability_point(a: dict, judges_meta: dict, run_meta: dict) -> str:
    flips = [
        f"{r['label']} {1 - r['stability']['same_verdict']:.0%}"
        for r in a["raters"].values()
        if r["stability"] and r["stability"]["same_verdict"] is not None
    ]
    by_model = ", ".join(f"{MODELS.get(m, m)} ${c:.2f}" for m, c in judges_meta["cost_usd_by_model"].items())
    calls = sum(t["calls"] for t in judges_meta["totals"].values())
    runs = judges_meta["runs"]
    return (
        f"**Stability and cost.** A second identical run (temperature 0, fixed seed) changed this share of verdicts: "
        f"{', '.join(flips) or 'not measured'}. {runs} run{'s' if runs > 1 else ''} over {judges_meta['items']} "
        f"answers took {calls} judge calls and cost {by_model}, against ${run_meta['total_cost_usd']:.2f} to "
        f"generate every answer for {SPAN}."
    )


LIMITATIONS = [
    "30 questions: 20 answerable, 6 with the clause absent and 4 out of corpus. One question moves a rate "
    "by 0.05 or more, so most differences between neighbouring variants are within noise.",
    "One labeller (me), if labels are present. The labelling tool hides the variant, but cited answers "
    "carry citations and quotes, so the format gives it away.",
    "Two judges agreeing is not the same as two judges being right: without hand labels, judge agreement "
    "measures consistency, not accuracy.",
    "CUAD is US commercial contracts from SEC filings. Its gold spans are noisy and some texts carry OCR "
    "errors; the test set avoids multi-span and long gold answers.",
    "Thresholds were set on 10 tuning questions where the grid was flat, so they are rough.",
    "DeepSeek V4 Pro is from the generator's family (DeepSeek V4.1 Flash) and may favour its answers; Kimi "
    "K3 (Moonshot AI) is not. Both judges run on DeepInfra with quantised weights (fp8 and mxfp4).",
    "V7's premise is a sentence's own quotes, so it rejects correct sentences that refer back to an "
    "earlier one or restate the parties (for example q19's \"Such a termination requires ninety days' "
    "notice\"). An answer-level premise fixes this but was not applied.",
    "Automatic faithfulness uses the same NLI model as the V7 check, so part of V7's gain on it is built in.",
    "The DAG asks whether every statement is cited, so it fails every uncited V4 answer by construction.",
]


def absent_limitation(a: dict | None) -> list[str]:
    """PLAN.md's tree treats a correct 'no such clause' answer as a refusal, then asks if the excerpts answer it."""
    hits = sorted({r["qid"] for r in (a or {}).get("dag_wrong_refusals", []) if r["kind"] == "absent"})
    if not hits:
        return []
    return [
        "The DAG treats a correct \"the contract has no such clause\" answer as a refusal, then asks whether the "
        f"excerpts answer the question; they do (the answer is no), so it scores the answer 0 ({', '.join(hits)})."
    ]


# --- assembly ----------------------------------------------------------------------------


def flat_note(a: dict) -> list[str]:
    names = [a["raters"][k]["label"] for k in never_fails(a)]
    if not names:
        return []
    return [f"Cohen's kappa is 0 whenever one judge never fails ({', '.join(names)}), however high the "
            "agreement; the counts show what happened.", ""]


def judge_sections(a: dict) -> list[str]:
    out = [
        "### The judges",
        "",
        f"Each DeepEval metric ran with two judge models on the same {a['items']} items (the "
        f"{' and '.join(a['variants'])} answers to the 30 questions), twice each; the entailment check needs no LLM.",
        "",
        raters_table(a),
        "",
        "### The two judge models against each other",
        "",
        models_table(a),
        "",
        *flat_note(a),
        "Agreement (kappa) by slice:",
        "",
        models_slices_table(a),
        "",
        "### Every pair of raters",
        "",
        "Cohen's kappa, with agreement in brackets."
        + "".join(f" {short(k)} failed no item, so its kappa is 0 against every rater." for k in never_fails(a)),
        "",
        matrix_table(a),
        "",
    ]
    if a["labels"]:
        out += [
            f"### My labels ({' against '.join(a['variants'])})",
            "",
            labels_table(a),
            "",
            "### Judges against my labels",
            "",
            "A judge's fail is the positive class: precision and recall say how well it catches the answers I failed.",
            "",
            vs_me_table(a),
            "",
            sweep_table(a),
            "",
        ]
    return out


def report(results: Path) -> str:
    with (results / "variants.csv").open() as f:
        v = {row["variant"]: row for row in csv.DictReader(f)}
    run_meta = read_json(results / "run_meta.json") or {}
    a = read_json(results / "agreement.json")
    judges_meta = read_json(results / "judges_meta.json")
    out = [
        "# Grounded legal search experiments: evaluation report",
        "",
        "Written by `gls-report` from the files in `results/`; do not edit by hand. The setup and how to "
        "run it are in the [README](../README.md). Every judge disagreement is listed in "
        "[disagreements.md](disagreements.md), and [viewer.html](viewer.html) (download it and open it "
        "in a browser) shows every question, answer and full contract.",
        "",
        "## Results",
        "",
        "Recall and MRR are over the 20 answerable questions. Correct decline is over the 10 unanswerable "
        "questions, wrong decline over the 20 answerable ones. V1 to V4 give plain answers with no citations "
        "or quotes, so citation validity and quote overlap do not apply to them.",
        "",
        "### Retrieval (V1 to V4)",
        "",
        retrieval_table(v),
        "",
        f"### Answers ({ANSWER_ROWS[0]} to {ANSWER_ROWS[-1]})",
        "",
        *ANSWER_COLUMNS,
        "",
        answer_table(v),
        "",
        *CHECK_NOTES,
        "",
    ]
    judged = read_jsonl(results / "judges_variants.jsonl")
    out += variant_judges_section(judged, a["variants"] if a else []) if judged else []
    points = [retrieval_point(v), verification_point(v, a)]
    if a and judges_meta:
        out += judge_sections(a)
        points += [labels_point(a)] if a["labels"] else []
        points += [models_point(a)] + ([] if a["labels"] else [metric_point(a)])
        points += [stability_point(a, judges_meta, run_meta)]
    else:
        out += ["### Judges", "", "Pending: run `make judge report`.", ""]
    out += ["## Key findings", "", *[f"{n}. {p}" for n, p in enumerate(points, 1)], ""]
    out += ["## Limitations", "", *[f"- {line}" for line in LIMITATIONS + absent_limitation(a)]]
    return "\n".join(out)


@click.command()
def main() -> None:
    """Regenerate results/report.md."""
    cfg = load_config()
    path = cfg.paths.results / "report.md"
    path.write_text(report(cfg.paths.results) + "\n")
    click.echo(f"Wrote {path}")
