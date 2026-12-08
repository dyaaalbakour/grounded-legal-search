import numpy as np
import pytest

from gls.retrieve import rrf, top_k


def test_rrf_scores_and_order():
    hits = rrf([["a", "b", "c"], ["b", "c", "d"]], k=60)
    assert [h.chunk_id for h in hits] == ["b", "c", "a", "d"]
    assert hits[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert hits[-1].score == pytest.approx(1 / 63)


def test_rrf_rewards_agreement_over_a_single_top_rank():
    # "x" is first in one list only; "y" is second in both, so fusion ranks it higher.
    hits = rrf([["x", "y"], ["z", "y"]], k=60)
    assert hits[0].chunk_id == "y"


def test_rrf_breaks_ties_by_id_and_handles_empty_input():
    assert [h.chunk_id for h in rrf([["x"], ["w"]])] == ["w", "x"]
    assert rrf([]) == []


def test_top_k_is_sorted_and_stable():
    hits = top_k(["a", "b", "c", "d"], np.array([0.1, 0.9, 0.9, 0.5]), 3)
    assert [h.chunk_id for h in hits] == ["b", "c", "d"]
