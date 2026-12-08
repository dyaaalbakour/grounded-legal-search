"""Load CUAD, choose the corpus, split contracts into chunks and map gold spans to chunks."""

from __future__ import annotations

import json
import math
import random
import re
import zipfile
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import click

from gls.config import load_config

ZENODO_URL = "https://zenodo.org/api/records/4595826/files/CUAD_v1.zip/content"
SPLIT_URL = "https://github.com/The-Atticus-Project/cuad/raw/main/data.zip"

# A tokenizer reduced to what chunking needs: the character span of every token.
TokenSpans = Callable[[str], list[tuple[int, int]]]

# Numbered or titled headings at the start of a line: "12. Governing Law", "2.1 Term",
# "ARTICLE IV", "Section 5", or a short all-caps line such as "TERMINATION".
HEADING = re.compile(
    r"^[ \t]*(?:"
    r"(?:ARTICLE|Article|SECTION|Section)\s+[0-9IVXLC]+\b"
    r"|\d{1,2}(?:\.\d{1,2})*\.?[ \t]+[A-Z]"
    r"|[A-Z][A-Z0-9 ,&/'()-]{3,60}$"
    r")",
    re.MULTILINE,
)
CORPORATE = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|l\.l\.c|lp|l\.p|llp|plc"
    r"|gmbh|ag|s\.a|n\.v|b\.v|bank|trust|group|holdings|partners)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Span:
    text: str
    start: int

    @property
    def end(self) -> int:
        return self.start + len(self.text)


@dataclass
class Contract:
    id: str  # short readable slug, e.g. "lohacompanyltd-supply"
    title: str  # CUAD title (the original file name)
    text: str
    spans: dict[str, list[Span]]  # category -> gold spans; an empty list means the clause is absent

    @property
    def name(self) -> str:
        """How questions and prompts refer to the contract, e.g. 'the supply contract between A and B'."""
        doc = _document_name(self)
        parties = party_names(self.spans.get("Parties", []))
        if len(parties) >= 2:
            return f"the {doc} between {parties[0]} and {parties[1]}"
        if parties:
            return f"the {doc} with {parties[0]}"
        return f"the {doc} of {self.title.split('_')[0]}"


@dataclass(frozen=True)
class Chunk:
    id: str  # "<contract_id>#s<section>-<n>"
    contract_id: str
    start: int  # character offsets into the contract text
    end: int
    text: str  # raw text, used for quote validation

    def overlaps(self, start: int, end: int) -> bool:
        return self.start < end and start < self.end


# --- loading -----------------------------------------------------------------------------


def load_cuad(raw_dir: Path) -> list[Contract]:
    """All 510 CUAD v1 contracts, with gold spans grouped by clause category."""
    data = json.loads((raw_dir / "CUAD_v1" / "CUAD_v1.json").read_text())["data"]
    contracts = []
    for entry in sorted(data, key=lambda e: e["title"]):
        paragraph = entry["paragraphs"][0]
        spans = {
            qa["id"].split("__")[-1]: [Span(a["text"], a["answer_start"]) for a in qa["answers"]]
            for qa in paragraph["qas"]
        }
        contracts.append(Contract("", entry["title"], paragraph["context"], spans))
    for contract, slug in zip(contracts, unique_slugs([c.title for c in contracts])):
        contract.id = slug
    return contracts


def test_split_titles(raw_dir: Path) -> set[str]:
    """Titles of the 102 contracts in the CUAD paper's test split."""
    data = json.loads((raw_dir / "cuad_split" / "test.json").read_text())["data"]
    return {entry["title"] for entry in data}


def select_corpus(
    contracts: list[Contract], test_titles: set[str], n: int, seed: int
) -> tuple[list[Contract], list[Contract]]:
    """A seeded sample of n test-split contracts, and the test-split contracts left out."""
    pool = [c for c in contracts if c.title in test_titles]
    chosen = set(random.Random(seed).sample(range(len(pool)), n))
    corpus = [c for i, c in enumerate(pool) if i in chosen]
    held_out = [c for i, c in enumerate(pool) if i not in chosen]
    return corpus, held_out


def load_corpus(raw_dir: Path, n: int, seed: int) -> tuple[list[Contract], list[Contract]]:
    return select_corpus(load_cuad(raw_dir), test_split_titles(raw_dir), n, seed)


# --- names -------------------------------------------------------------------------------


def unique_slugs(titles: list[str]) -> list[str]:
    """Readable contract ids: company prefix plus the document type, e.g. 'lohacompanyltd-supply'."""
    seen: dict[str, int] = {}
    slugs = []
    for title in titles:
        company = re.sub(r"[^a-z0-9]", "", title.split("_")[0].lower())[:20]
        doc_words = re.findall(r"[a-z]+", re.split(r"[_-]", title)[-1].lower())
        doc = "-".join(w for w in doc_words if w not in {"agreement", "contract", "and", "of"})[:24]
        slug = f"{company}-{doc}".strip("-") or "contract"
        seen[slug] = seen.get(slug, 0) + 1
        slugs.append(slug if seen[slug] == 1 else f"{slug}-{seen[slug]}")
    return slugs


def party_names(spans: list[Span], limit: int = 2) -> list[str]:
    """Organisation names among the 'Parties' spans, skipping role labels such as 'Distributor'."""
    names: list[str] = []
    for span in spans:
        name = re.sub(r"\s+", " ", span.text.split(":")[-1]).strip(" ,.;:\"'()")
        looks_like_org = (
            4 <= len(name) <= 80
            and len(name.split()) >= 2  # "Company" alone is a defined term, not a name
            and CORPORATE.search(name) is not None
            and not re.search(r'^(?:the|collectively)\b|"', name, re.IGNORECASE)
        )
        if looks_like_org and name.lower() not in map(str.lower, names):
            names.append(name)
    return names[:limit]


def _document_name(contract: Contract) -> str:
    spans = contract.spans.get("Document Name", [])
    name = spans[0].text if spans else re.split(r"[_-]", contract.title)[-1]
    name = re.sub(r"[^\w\s.,&'/-]", " ", name)
    return re.sub(r"\s+", " ", name).strip(" .,-").lower()


# --- chunking ----------------------------------------------------------------------------


def section_starts(text: str) -> list[int]:
    return sorted({0, *(m.start() for m in HEADING.finditer(text))})


def merge_small_sections(
    starts: list[int], text_len: int, token_starts: list[int], min_tokens: int
) -> list[tuple[int, int]]:
    """Character ranges of sections; a section under min_tokens is merged into the next one."""
    bounds = [*starts, text_len]
    sections: list[tuple[int, int]] = []
    open_start: int | None = None
    for a, b in zip(bounds, bounds[1:]):
        start = a if open_start is None else open_start
        n_tokens = bisect_left(token_starts, b) - bisect_left(token_starts, start)
        if n_tokens < min_tokens and b < text_len:
            open_start = start
            continue
        sections.append((start, b))
        open_start = None
    return sections


def windows(n_tokens: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Evenly sized token windows of at most `size` tokens that overlap by `overlap` tokens."""
    if n_tokens <= size:
        return [(0, n_tokens)] if n_tokens else []
    n = math.ceil((n_tokens - overlap) / (size - overlap))
    step = (n_tokens - overlap) / n
    return [(round(i * step), min(n_tokens, round((i + 1) * step + overlap))) for i in range(n)]


def chunk_contract(
    contract: Contract, token_spans: TokenSpans, size: int, overlap: int, min_section_tokens: int
) -> list[Chunk]:
    """Split by section headings, then into overlapping windows of about `size` tokens."""
    spans = token_spans(contract.text)
    token_starts = [s for s, _ in spans]
    sections = merge_small_sections(
        section_starts(contract.text), len(contract.text), token_starts, min_section_tokens
    )
    chunks = []
    for s_idx, (a, b) in enumerate(sections, start=1):
        first, last = bisect_left(token_starts, a), bisect_left(token_starts, b)
        for n, (lo, hi) in enumerate(windows(last - first, size, overlap), start=1):
            start, end = spans[first + lo][0], spans[first + hi - 1][1]
            chunk_id = f"{contract.id}#s{s_idx}-{n}"
            chunks.append(Chunk(chunk_id, contract.id, start, end, contract.text[start:end]))
    return chunks


def gold_chunk_ids(chunks: list[Chunk], contract_id: str, start: int, end: int) -> list[str]:
    """Every chunk of the contract that overlaps the gold span [start, end)."""
    return [c.id for c in chunks if c.contract_id == contract_id and c.overlaps(start, end)]


def hf_token_spans(model_name: str) -> TokenSpans:
    """Token character spans from a Hugging Face tokenizer, with no length limit."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_pretrained(model_name)
    tokenizer.no_truncation()
    return lambda text: tokenizer.encode(text, add_special_tokens=False).offsets


# --- download ----------------------------------------------------------------------------


@click.command()
def download_main() -> None:
    """Download CUAD v1 (Zenodo) and the CUAD paper's train/test split (GitHub) into data/raw/."""
    raw = load_config().paths.raw
    raw.mkdir(parents=True, exist_ok=True)
    if not (raw / "CUAD_v1" / "CUAD_v1.json").exists():
        click.echo("Downloading CUAD_v1.zip from Zenodo (106 MB)...")
        urlretrieve(ZENODO_URL, raw / "CUAD_v1.zip")
        with zipfile.ZipFile(raw / "CUAD_v1.zip") as z:
            z.extract("CUAD_v1/CUAD_v1.json", raw)
    if not (raw / "cuad_split" / "test.json").exists():
        click.echo("Downloading the CUAD test split from GitHub (18 MB)...")
        urlretrieve(SPLIT_URL, raw / "cuad_github_data.zip")
        with zipfile.ZipFile(raw / "cuad_github_data.zip") as z:
            (raw / "cuad_split").mkdir(exist_ok=True)
            (raw / "cuad_split" / "test.json").write_bytes(z.read("test.json"))
    click.echo(f"CUAD ready in {raw}")
