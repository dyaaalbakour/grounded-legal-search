from gls.metrics import overlaps_gold, recall_at_k, reciprocal_rank


def test_recall_and_reciprocal_rank():
    ranked = ["a", "b", "c", "d"]
    assert recall_at_k(ranked, {"c"}, 3) == 1.0 and recall_at_k(ranked, {"d"}, 3) == 0.0
    assert reciprocal_rank(ranked, {"c", "d"}) == 1 / 3
    assert reciprocal_rank(ranked, {"z"}) == 0.0


def test_quote_overlap_with_gold_span():
    gold = "This Agreement shall be governed by the laws of the State of New York."
    assert overlaps_gold("governed by the laws of the State of New York", gold)
    assert overlaps_gold("May 31, 2019", "May 31, 2019")
    assert not overlaps_gold("The initial term is five years.", gold)
