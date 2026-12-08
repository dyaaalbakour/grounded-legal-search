from gls.config import load_config
from gls.generate import CitedAnswer, Sentence
from gls.pipeline import ladder
from gls.verify import (
    CheckedSentence,
    check_citations,
    locate_quote,
    normalise,
    post_verification_abstain,
    pre_generation_abstain,
    premise,
)

SHOWN = {
    "acme#s12-1": "12. Governing Law. This Agreement shall be governed by the laws of the State of New York.",
    "acme#s3-1": "3. Term. The initial term is five (5) years from the Effective Date.",
}


def sentence(text: str, ids: list[str], quotes: list[str]) -> Sentence:
    return Sentence(text=text, chunk_ids=ids, quotes=quotes)


def test_normalise_quotes_dashes_whitespace_and_case():
    assert normalise("“The  Seller’s rights” – X") == "\"the seller's rights\" - x"


def test_valid_citation_passes():
    c = check_citations(sentence("NY law governs.", ["acme#s12-1"], ["governed by the laws of the State of New York"]), SHOWN)
    assert c.chunk_ids == ["acme#s12-1"] and not c.invalid_ids and not c.invalid_quotes


def test_quote_matches_after_normalising():
    quote = "SHALL BE  governed by the laws of the\nState of New York"
    assert check_citations(sentence("NY law.", ["acme#s12-1"], [quote]), SHOWN).chunk_ids == ["acme#s12-1"]


def test_quote_not_in_chunk_is_invalid():
    c = check_citations(sentence("Delaware law.", ["acme#s12-1"], ["governed by the laws of Delaware"]), SHOWN)
    assert c.chunk_ids == [] and c.invalid_ids == ["acme#s12-1"] and c.invalid_quotes == ["governed by the laws of Delaware"]


def test_citation_to_a_chunk_not_shown_is_invalid():
    c = check_citations(sentence("NY law.", ["acme#s99-1"], ["governed by the laws of the State of New York"]), SHOWN)
    assert c.chunk_ids == [] and c.invalid_ids == ["acme#s99-1"]


def test_quote_must_be_in_a_cited_chunk_not_just_any_shown_chunk():
    c = check_citations(sentence("Five years.", ["acme#s12-1"], ["initial term is five (5) years"]), SHOWN)
    assert c.chunk_ids == []


def test_only_the_supported_citation_survives():
    c = check_citations(sentence("Five years.", ["acme#s3-1", "acme#s12-1"], ["initial term is five (5) years"]), SHOWN)
    assert c.chunk_ids == ["acme#s3-1"] and c.invalid_ids == ["acme#s12-1"]


def test_ellipsis_joins_fragments_but_each_must_exist():
    ok = "This Agreement ... State of New York"
    bad = "This Agreement ... State of Delaware"
    assert check_citations(sentence("x", ["acme#s12-1"], [ok]), SHOWN).chunk_ids == ["acme#s12-1"]
    assert check_citations(sentence("x", ["acme#s12-1"], [bad]), SHOWN).chunk_ids == []


def test_locate_quote_returns_raw_offsets():
    text = "12. Governing  Law.\nThis “Agreement” shall be governed by the laws of New York."
    [(start, end)] = locate_quote(text, 'this "agreement" shall be GOVERNED')
    assert text[start:end] == "This “Agreement” shall be governed"
    parts = locate_quote(text, "Governing Law ... laws of New York")
    assert [text[s:e] for s, e in parts] == ["Governing  Law", "laws of New York"]
    assert locate_quote(text, "laws of Delaware") == []


def test_sentence_without_quotes_has_no_valid_citation():
    assert check_citations(sentence("NY law.", ["acme#s12-1"], []), SHOWN).chunk_ids == []


def test_premise_uses_quotes_or_falls_back_to_chunk_text():
    long_q = CheckedSentence("x", ["acme#s12-1"], ["governed by the laws of the State of New York"], [], [])
    short_q = CheckedSentence("x", ["acme#s12-1"], ["New York"], [], [])
    assert premise(long_q, SHOWN, 40) == "governed by the laws of the State of New York"
    assert premise(short_q, SHOWN, 40) == SHOWN["acme#s12-1"]


def test_abstention_gates():
    assert pre_generation_abstain(0.05, 0.1) and not pre_generation_abstain(0.5, 0.1)
    assert post_verification_abstain(3, 0, 0.5)
    assert post_verification_abstain(3, 1, 0.5)
    assert not post_verification_abstain(2, 1, 0.5)


def _ladder(entailment: float, top_score: float = 0.9, status: str = "answered"):
    cited = CitedAnswer(
        status=status,
        sentences=[
            sentence("NY law governs.", ["acme#s12-1"], ["governed by the laws of the State of New York"]),
            sentence("It is Delaware.", ["acme#s12-1"], ["laws of Delaware"]),
        ],
    )
    checked = [check_citations(s, SHOWN) for s in cited.sentences]
    checked[0].entailment = entailment
    v = load_config().verify.model_copy(update={"rerank_threshold": 0.2, "entailment_threshold": 0.5, "min_surviving_fraction": 0.5})
    return ladder(cited, checked, top_score, v)


def test_ladder_each_variant_adds_one_check():
    answers = _ladder(entailment=0.9)
    assert len(answers["V5"].sentences) == 2  # raw output
    assert [s["text"] for s in answers["V6"].sentences] == ["NY law governs."]  # invalid citation dropped
    assert answers["V7"].status == "answered" and answers["V8"].status == "answered"


def test_ladder_entailment_and_gates():
    assert _ladder(entailment=0.1)["V7"].reason == "no_supported_sentence"
    assert _ladder(entailment=0.9, top_score=0.1)["V8"].reason == "low_retrieval_score"
    assert all(a.status == "declined" for a in _ladder(0.9, status="not_in_document").values())
