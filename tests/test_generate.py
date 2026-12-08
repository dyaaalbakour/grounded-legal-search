import json
import typing

import pytest
from pydantic import ValidationError

from gls.config import load_config
from gls.generate import CITED_SCHEMA, NOT_FOUND, CitedAnswer, Sentence, Status, is_refusal, parse_cited, split_sentences
from gls.llm import LLM, LLMResponse, cache_key

VALID = {
    "status": "answered",
    "sentences": [{"text": "New York law governs.", "chunk_ids": ["acme#s12-1"], "quotes": ["laws of the State of New York"]}],
}


def test_parse_valid_cited_answer():
    answer = parse_cited(json.dumps(VALID))
    assert answer.status == "answered" and answer.sentences[0].chunk_ids == ["acme#s12-1"]


def test_parse_tolerates_a_code_fence():
    assert parse_cited(f"```json\n{json.dumps(VALID)}\n```").status == "answered"


@pytest.mark.parametrize(
    "bad",
    [
        {**VALID, "status": "maybe"},
        {**VALID, "extra": 1},
        {"status": "answered", "sentences": [{"text": "x", "chunk_ids": []}]},
        {"status": "answered"},
    ],
)
def test_parse_rejects_invalid_answers(bad):
    with pytest.raises(ValidationError):
        parse_cited(json.dumps(bad))


def test_hand_written_schema_matches_the_pydantic_models():
    assert set(CITED_SCHEMA["properties"]) == set(CitedAnswer.model_fields) == set(CITED_SCHEMA["required"])
    item = CITED_SCHEMA["properties"]["sentences"]["items"]
    assert set(item["properties"]) == set(Sentence.model_fields) == set(item["required"])
    assert CITED_SCHEMA["properties"]["status"]["enum"] == list(typing.get_args(Status))


def test_refusal_detection():
    assert is_refusal(NOT_FOUND)
    assert is_refusal("The excerpts do not specify a governing law.")
    assert not is_refusal("The agreement is governed by New York law.")
    assert not is_refusal("The term is five years. Renewal is not specified in the excerpts.")


def test_split_sentences():
    assert split_sentences("One is here. Two (2) follows! \"Three\" ends?") == ["One is here.", "Two (2) follows!", "\"Three\" ends?"]


def test_cache_key_is_deterministic_and_sensitive():
    msgs = [{"role": "user", "content": "hi"}]
    assert cache_key("m", msgs, {"a": 1, "b": 2}) == cache_key("m", msgs, {"b": 2, "a": 1})
    assert cache_key("m", msgs, {"a": 1}) != cache_key("m", msgs, {"a": 2})
    assert cache_key("m", msgs, {}) != cache_key("n", msgs, {})


def test_cached_response_is_returned_without_an_api_call(tmp_path):
    llm = LLM(load_config().llm, tmp_path)
    msgs = [{"role": "user", "content": "hi"}]
    path = llm.cache_path("flash", msgs)
    path.parent.mkdir(parents=True)
    saved = LLMResponse("hello", "m", "DeepInfra", 10, 2, 0, 0.0001, 1.5)
    path.write_text(json.dumps(saved.__dict__))
    response = llm.chat("flash", msgs)  # no API key is set, so a cache miss would raise
    assert response.cached and response.content == "hello" and response.latency_s == 1.5
