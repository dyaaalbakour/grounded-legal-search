"""Checks applied after generation: the citation validator, the entailment check and abstention gates."""

from __future__ import annotations

import re
from dataclasses import dataclass

from gls.generate import Sentence

QUOTE_CHARS = str.maketrans(
    {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", " ": " ", "…": "..."}
)


def normalise(text: str) -> str:
    """Lowercase, plain quote marks and dashes, single spaces."""
    return re.sub(r"\s+", " ", text.translate(QUOTE_CHARS)).strip().lower()


def quote_in(quote: str, normalised_chunk: str) -> bool:
    """True if the quote appears in the chunk after normalising; '...' may join quoted fragments."""
    fragments = _fragments(quote)
    return bool(fragments) and all(f in normalised_chunk for f in fragments)


def locate_quote(text: str, quote: str) -> list[tuple[int, int]]:
    """Raw character spans in `text` of each fragment of `quote`, matched as quote_in matches; [] if any is missing."""
    norm, raw_index = _normalise_with_index(text)
    spans = []
    for fragment in _fragments(quote):
        pos = norm.find(fragment)
        if pos < 0:
            return []
        spans.append((raw_index[pos], raw_index[pos + len(fragment) - 1] + 1))
    return spans


def _fragments(quote: str) -> list[str]:
    return [f for f in (part.strip() for part in normalise(quote).split("...")) if f]


def _normalise_with_index(text: str) -> tuple[str, list[int]]:
    """normalise(text) without the final strip, plus the raw position of every normalised character."""
    chars: list[str] = []
    raw_index: list[int] = []
    for i, ch in enumerate(text):
        piece = ch.translate(QUOTE_CHARS)
        if piece.isspace():
            if chars and chars[-1] == " ":
                continue
            piece = " "
        for out in piece.lower():
            chars.append(out)
            raw_index.append(i)
    return "".join(chars), raw_index


@dataclass
class CheckedSentence:
    text: str
    chunk_ids: list[str]  # citations that passed
    quotes: list[str]  # quotes that passed
    invalid_ids: list[str]
    invalid_quotes: list[str]
    entailment: float | None = None  # P(entailment) of the sentence given its evidence

    @property
    def n_cited(self) -> int:
        return len(self.chunk_ids) + len(self.invalid_ids)


def check_citations(sentence: Sentence, shown: dict[str, str]) -> CheckedSentence:
    """Validate one sentence's citations against the chunks shown to the model.

    A quote is valid if it appears in one of the sentence's cited chunks that were shown.
    A citation is valid if its chunk was shown and contains at least one valid quote.
    """
    cited = {cid: normalise(shown[cid]) for cid in dict.fromkeys(sentence.chunk_ids) if cid in shown}
    quotes = [q for q in sentence.quotes if any(quote_in(q, text) for text in cited.values())]
    ids = [cid for cid, text in cited.items() if any(quote_in(q, text) for q in quotes)]
    return CheckedSentence(
        text=sentence.text,
        chunk_ids=ids,
        quotes=quotes,
        invalid_ids=[cid for cid in dict.fromkeys(sentence.chunk_ids) if cid not in ids],
        invalid_quotes=[q for q in sentence.quotes if q not in quotes],
    )


def premise(sentence: CheckedSentence, shown: dict[str, str], min_quote_chars: int) -> str:
    """The evidence for the entailment check: the quotes, or the cited chunks if the quotes are short."""
    quotes = " ".join(sentence.quotes)
    if len(quotes) >= min_quote_chars:
        return quotes
    return "\n".join(shown[cid] for cid in sentence.chunk_ids)


class EntailmentModel:
    """An NLI cross-encoder returning P(entailment) for (premise, hypothesis) pairs."""

    def __init__(self, model_name: str, device: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device)
        id2label = self.model.model.config.id2label
        self.entailment_index = next(int(i) for i, label in id2label.items() if label.lower() == "entailment")

    def entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        probs = self.model.predict(pairs, apply_softmax=True, batch_size=16)
        return [float(p[self.entailment_index]) for p in probs]


def add_entailment(
    checked: list[CheckedSentence], shown: dict[str, str], nli: EntailmentModel, min_quote_chars: int
) -> None:
    """The V7 check: set P(entailment) on every sentence that kept a valid citation."""
    to_check = [c for c in checked if c.chunk_ids]
    pairs = [(premise(c, shown, min_quote_chars), c.text) for c in to_check]
    for c, p in zip(to_check, nli.entailment(pairs)):
        c.entailment = p


def pre_generation_abstain(top_rerank_score: float, threshold: float) -> bool:
    """Gate 1: decline before generating if even the best chunk looks irrelevant."""
    return top_rerank_score < threshold


def post_verification_abstain(n_generated: int, n_kept: int, min_fraction: float) -> bool:
    """Gate 2: decline if verification removed every sentence, or more than allowed."""
    return n_kept == 0 or n_kept < min_fraction * n_generated
