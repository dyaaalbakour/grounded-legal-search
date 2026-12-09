from gls.report import dag_fails, variant_judges_table


def row(variant: str, judge: str, score: float, passed: bool, end: str | None = None) -> dict:
    path = [{"node": end, "verdict": end == "evidence", "reason": ""}] if end else []
    return {"variant": variant, "judge": judge, "score": score, "passed": passed, "error": None,
            "details": {"path": path}}


def test_dag_fails_counts_where_failed_items_ended():
    rows = [row("V4", "dag", 0.2, False, "cited"), row("V4", "dag", 0.0, False, "evidence"),
            row("V4", "dag", 0.6, False, "relevant"), row("V4", "dag", 1.0, True, "relevant")]
    assert dag_fails(rows) == [1, 1, 1]


def test_variant_judges_table_has_a_row_per_reported_variant_and_leaves_v8_out():
    rows = [row("V1", "faithfulness", 1.0, True), row("V1", "faithfulness", 0.0, False),
            row("V1", "dag", 0.2, False, "cited"), row("V1", "dag", 1.0, True, "evidence"),
            row("V8", "dag", 1.0, True, "relevant")]
    lines = variant_judges_table(rows).splitlines()
    assert len(lines) == 2 + 7 and lines[-1].startswith("| V7 |")
    assert lines[2] == "| V1 | BM25, plain answer | 0.50 | 0.50 | 0.50 | 0.60 | 1 | 0 | 0 | 0 |"
    assert lines[3].startswith("| V2 |") and "–" in lines[3]
