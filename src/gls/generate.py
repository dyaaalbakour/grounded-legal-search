"""Prompts and answer formats: plain answers (V1 to V4) and cited structured answers (V5 onwards)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from gls.corpus import Chunk
from gls.llm import LLM, LLMResponse

NOT_FOUND = "The provided excerpts do not contain this information."

Status = Literal["answered", "not_in_document", "insufficient_evidence"]


class Sentence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    chunk_ids: list[str]
    quotes: list[str]


class CitedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Status
    sentences: list[Sentence]


# The schema sent to the model, written out without $ref because strict structured-output
# support varies by provider. tests/test_generate.py checks it matches the models above.
CITED_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", "not_in_document", "insufficient_evidence"]},
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "chunk_ids": {"type": "array", "items": {"type": "string"}},
                    "quotes": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "chunk_ids", "quotes"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["status", "sentences"],
    "additionalProperties": False,
}
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "cited_answer", "strict": True, "schema": CITED_SCHEMA},
}

PLAIN_SYSTEM = f"""You answer questions about commercial contracts using only the contract excerpts provided.
Each excerpt is labelled with the contract it comes from. Answer in at most three sentences, without outside knowledge.
If the excerpts do not answer the question, or do not come from the contract the question asks about, reply exactly:
"{NOT_FOUND}\""""

CITED_SYSTEM = """You answer questions about commercial contracts using only the contract excerpts provided, and you cite the evidence for every sentence.

Each excerpt has an id and names the contract it comes from. Reply with JSON:
- "status": "answered" when the excerpts answer the question; "not_in_document" when the excerpts come from the contract the question asks about but that contract does not appear to contain what is asked; "insufficient_evidence" when the excerpts do not come from that contract or are not enough to answer.
- "sentences": your answer, at most three sentences. For each sentence give "chunk_ids", the ids of the excerpts that support it, and "quotes", one or more passages copied exactly, character for character, from those excerpts, that together support the sentence.

When the status is not "answered", give one sentence that says what is missing. Cite the closest relevant excerpt if there is one; otherwise leave chunk_ids and quotes empty.
Use only the excerpts, never outside knowledge."""


@dataclass
class Generation:
    text: str  # the plain answer, or the raw JSON of a cited answer
    cited: CitedAnswer | None = None  # None for plain answers, or if both cited attempts were invalid
    calls: list[LLMResponse] = field(default_factory=list)


def format_excerpts(chunks: list[Chunk], contract_names: dict[str, str]) -> str:
    return "\n\n".join(
        f'<excerpt id="{c.id}" contract="{contract_names[c.contract_id]}">\n{c.text}\n</excerpt>'
        for c in chunks
    )


def messages_for(system: str, question: str, chunks: list[Chunk], names: dict[str, str]) -> list[dict]:
    user = f"Excerpts:\n\n{format_excerpts(chunks, names)}\n\nQuestion: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def plain_answer(llm: LLM, model: str, question: str, chunks: list[Chunk], names: dict[str, str]) -> Generation:
    response = llm.chat(model, messages_for(PLAIN_SYSTEM, question, chunks, names))
    return Generation(response.content.strip(), None, [response])


def cited_answer(llm: LLM, model: str, question: str, chunks: list[Chunk], names: dict[str, str]) -> Generation:
    """Structured cited answer, validated with Pydantic; one retry if the output is invalid."""
    messages = messages_for(CITED_SYSTEM, question, chunks, names)
    first = llm.chat(model, messages, response_format=RESPONSE_FORMAT)
    try:
        return Generation(first.content, parse_cited(first.content), [first])
    except ValidationError as err:
        retry = [
            *messages,
            {"role": "assistant", "content": first.content},
            {"role": "user", "content": f"That reply was invalid ({str(err)[:400]}). Reply again with JSON that matches the schema."},
        ]
    second = llm.chat(model, retry, response_format=RESPONSE_FORMAT)
    try:
        return Generation(second.content, parse_cited(second.content), [first, second])
    except ValidationError:
        return Generation(second.content, None, [first, second])


def parse_cited(content: str) -> CitedAnswer:
    """Parse a cited answer, tolerating a Markdown code fence around the JSON."""
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", content)
    return CitedAnswer.model_validate_json(text)


DECLINE = re.compile(
    r"\b(?:do(?:es)? not (?:contain|include|specify|mention|address|provide|state)"
    r"|not (?:specified|mentioned|addressed|stated|provided)"
    r"|no (?:information|provision|clause)"
    r"|cannot (?:be )?(?:determined|found|answered))\b",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def is_refusal(text: str) -> bool:
    """A plain answer declines if it gives the fixed not-found reply, or is one sentence saying so."""
    if NOT_FOUND.lower().rstrip(".") in text.lower():
        return True
    return len(split_sentences(text)) == 1 and bool(DECLINE.search(text))
