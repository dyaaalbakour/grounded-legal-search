from gls.agreement import analyse, cohen_kappa, compare, passes, stability
from gls.config import load_config
from gls.items import Item


def test_kappa_matches_a_hand_computed_case():
    # observed 0.75; chance 0.5 * 0.25 + 0.5 * 0.75 = 0.5; kappa (0.75 - 0.5) / 0.5
    assert cohen_kappa([True, True, False, False], [True, False, False, False]) == 0.5
    assert cohen_kappa([True, False], [True, False]) == 1.0
    assert cohen_kappa([True, True], [True, True]) is None  # chance agreement is 1


def test_compare_treats_failures_as_the_positive_class():
    judge = [False, False, True, True, True]
    human = [False, True, False, True, True]
    s = compare(judge, human)
    assert (s.tp, s.fp, s.fn, s.tn) == (1, 1, 1, 2)
    assert s.precision == 0.5 and s.recall == 0.5 and s.agreement == 0.6


def test_passes_uses_the_threshold_inclusively_and_skips_errors():
    assert passes({"error": None, "score": 0.7, "passed": True}, 0.7) is True
    assert passes({"error": None, "score": 0.69, "passed": True}, 0.7) is False
    assert passes({"error": None, "score": None, "passed": True}, 0.7) is True
    assert passes({"error": "ValueError", "score": None, "passed": None}, 0.7) is None


def test_stability_counts_same_verdicts_and_scores():
    run1 = {"a": {"error": None, "score": 1.0}, "b": {"error": None, "score": 0.8}, "c": {"error": None, "score": 0.2}}
    run2 = {"a": {"error": None, "score": 1.0}, "b": {"error": None, "score": 0.6}, "c": {"error": None, "score": 0.9}}
    assert stability(run1, run2, 0.5) == {"n": 3, "same_verdict": 0.667, "same_score": 0.333}


def row(item: str, judge: str, model: str, score: float, run: int = 1) -> dict:
    return {"item": item, "judge": judge, "model": model, "run": run, "score": score, "passed": None, "error": None}


def test_analyse_compares_judge_models_without_labels_and_with_them():
    cfg = load_config()
    items = [Item(f"i{n}", f"q{n}", "V7", "answerable", "Q?", "answered", None, [], []) for n in range(4)]
    pro = [1.0, 1.0, 0.2, 0.2]
    kimi = [1.0, 0.2, 0.2, 0.2]
    rows = [row(f"i{n}", "dag", "pro", s) for n, s in enumerate(pro)]
    rows += [row(f"i{n}", "dag", "kimi", s) for n, s in enumerate(kimi)]
    rows += [row(f"i{n}", "dag", "kimi", s, run=2) for n, s in enumerate(pro)]
    result = analyse(rows, {}, items, cfg)
    pair = result["between_models"]["dag/pro vs dag/kimi"]["slices"]["all"]
    assert (pair["tn"], pair["tp"], pair["fn"], pair["fp"]) == (1, 2, 0, 1)  # only Kimi fails i1
    assert result["raters"]["dag/kimi"]["stability"]["same_verdict"] == 0.75
    assert result["labels"] is None and "vs_me" not in result["raters"]["dag/pro"]
    assert result["items"] == 4 and result["variants"] == ["V7"]
    assert list(result["between_models"]["dag/pro vs dag/kimi"]["slices"]) == ["all", "V7", "answered", "declined"]

    labels = {f"i{n}": {"item": f"i{n}", "label": lab} for n, lab in enumerate(["supported", "partly", "partly", "supported"])}
    with_me = analyse(rows, labels, items, cfg)
    assert with_me["raters"]["dag/kimi"]["vs_me"]["all"]["agreement"] == 0.75
    assert {p["a"] for p in with_me["pairs"]} >= {"me"}
