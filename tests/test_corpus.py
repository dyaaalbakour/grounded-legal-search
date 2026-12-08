import re

from gls.corpus import Contract, Span, chunk_contract, gold_chunk_ids, party_names, unique_slugs, windows


def ws_spans(text: str) -> list[tuple[int, int]]:
    """Whitespace tokenizer: stands in for the Hugging Face tokenizer in tests."""
    return [m.span() for m in re.finditer(r"\S+", text)]


TEXT = "\n".join(
    [
        "SUPPLY AGREEMENT",
        "1. Definitions " + " ".join(f"def{i}" for i in range(30)),
        "2. Term " + " ".join(f"term{i}" for i in range(120)),
        "3. Governing Law This Agreement is governed by the laws of the State of New York. "
        + " ".join(f"law{i}" for i in range(20)),
    ]
)


def contract(text: str = TEXT, cid: str = "acme-supply") -> Contract:
    return Contract(cid, "Acme_Supply Agreement", text, {})


def chunks(size: int = 50, overlap: int = 10, min_section: int = 5):
    return chunk_contract(contract(), ws_spans, size, overlap, min_section)


def test_windows_cover_every_token_within_size():
    for n in [1, 50, 51, 120, 333]:
        ws = windows(n, 50, 10)
        assert ws[0][0] == 0 and ws[-1][1] == n
        assert all(hi - lo <= 50 for lo, hi in ws)
        assert all(nxt[0] < cur[1] for cur, nxt in zip(ws, ws[1:]))  # consecutive windows overlap


def test_chunks_are_exact_slices_with_readable_unique_ids():
    cs = chunks()
    assert all(TEXT[c.start : c.end] == c.text for c in cs)
    assert len({c.id for c in cs}) == len(cs)
    assert all(re.fullmatch(r"acme-supply#s\d+-\d+", c.id) for c in cs)


def test_sections_split_on_headings_and_tiny_title_is_merged():
    cs = chunks(size=500)
    sections = {c.id.split("#")[1].split("-")[0] for c in cs}
    assert sections == {"s1", "s2", "s3"}  # title line merged into section 1
    first = next(c for c in cs if c.id.endswith("#s1-1"))
    assert first.text.startswith("SUPPLY AGREEMENT") and "def29" in first.text
    assert next(c for c in cs if "#s3-" in c.id).text.startswith("3. Governing Law")


def test_gold_span_maps_to_the_chunk_that_contains_it():
    cs = chunks()
    span = "governed by the laws of the State of New York"
    start = TEXT.index(span)
    ids = gold_chunk_ids(cs, "acme-supply", start, start + len(span))
    assert ids and all(span in next(c for c in cs if c.id == i).text for i in ids)


def test_long_gold_span_maps_to_every_chunk_it_overlaps():
    cs = chunks()
    start, end = TEXT.index("term5"), TEXT.index("term100") + len("term100")
    ids = gold_chunk_ids(cs, "acme-supply", start, end)
    assert len(ids) >= 2
    assert all(i.startswith("acme-supply#s2-") for i in ids)


def test_gold_mapping_ignores_other_contracts():
    cs = chunks() + chunk_contract(contract(cid="other-lease"), ws_spans, 50, 10, 5)
    start = TEXT.index("New York")
    ids = gold_chunk_ids(cs, "acme-supply", start, start + 8)
    assert ids and all(i.startswith("acme-supply#") for i in ids)


def test_slugs_are_readable_and_deduplicated():
    titles = [
        "LohaCompanyltd_20191209_F-1_EX-10.16_11917878_EX-10.16_Supply Agreement",
        "LohaCompanyltd_20191209_F-1_EX-10.16_11917878_EX-10.16_Supply Agreement",
        "CENTRACKINTERNATIONALINC_10_29_1999-EX-10.3-WEB SITE HOSTING AGREEMENT",
    ]
    assert unique_slugs(titles) == ["lohacompanyltd-supply", "lohacompanyltd-supply-2", "centrackinternationa-web-site-hosting"]


def test_party_names_skip_role_labels_and_defined_terms():
    spans = [Span(t, 0) for t in ["The seller:", "Company", "Distributor", "The buyer: Shenzhen LOHAS Co., Ltd.", "Acme Corp"]]
    assert party_names(spans) == ["Shenzhen LOHAS Co., Ltd", "Acme Corp"]
