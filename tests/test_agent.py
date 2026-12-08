import json

import numpy as np

from gls.agent import Chat, Toolbox, describe, removed, run_turn
from gls.config import load_config
from gls.corpus import Chunk
from gls.index import Index
from gls.llm import LLM, LLMResponse
from gls.pipeline import Answer
from gls.retrieve import Hit, Retriever
from gls.verify import CheckedSentence

CFG = load_config()


def reply(content: str, tool_calls: list[dict] | None = None, prompt_tokens: int = 100) -> LLMResponse:
    return LLMResponse(content, "m", "DeepInfra", prompt_tokens, 10, 0, 0.001, 0.1, tool_calls=tool_calls or [])


class ScriptedLLM:
    """Replays turns: a string is a final reply; (thought, [(tool, args), ...]) calls tools. args may be raw JSON."""

    def __init__(self, turns: list, prompt_tokens: int = 100):
        self.turns, self.prompt_tokens, self.requests = list(turns), prompt_tokens, []

    def chat(self, model, messages, response_format=None, tools=None, **_):
        self.requests.append([dict(m) for m in messages])
        turn = self.turns.pop(0)
        if isinstance(turn, str):
            return reply(turn, prompt_tokens=self.prompt_tokens)
        thought, actions = turn
        calls = [
            {"id": f"t{len(self.requests)}-{i}", "name": name, "arguments": raw if isinstance(raw, str) else json.dumps(raw)}
            for i, (name, raw) in enumerate(actions)
        ]
        return reply(thought, calls, self.prompt_tokens)


class FakeToolbox:
    def __init__(self):
        self.answers, self.calls, self.seen = [], [], []

    def start_turn(self):
        self.answers, self.calls = [], []

    def call(self, name, args):
        self.seen.append(name)
        if name == "answer":
            self.answers.append(Answer("answered", None, [{"text": "X.", "chunk_ids": args["chunk_ids"], "quotes": []}]))
            return {"status": "answered"}
        return {"results": []}


ANSWER = {"question": "Q?", "chunk_ids": ["acme#s1-1"]}


def test_the_loop_feeds_observations_back_and_the_user_reads_the_checked_answer():
    llm = ScriptedLLM([
        ("Find the contract.", [("list_contracts", {"name_contains": "acme"})]),
        ("Answer from its governing-law clause.", [("answer", ANSWER)]),
        "done",
    ])
    turn = run_turn("Q?", [], FakeToolbox(), llm, CFG)
    assert (turn.stop, turn.note, turn.answer.status, turn.reply) == ("finished", "done", "answered", "X. [acme#s1-1]")
    assert [s.thought for s in turn.steps] == ["Find the contract.", "Answer from its governing-law clause."]
    last = llm.requests[-1]
    assert last[2]["tool_calls"][0]["function"]["name"] == "list_contracts"
    assert last[3] == {"role": "tool", "tool_call_id": "t1-0", "content": json.dumps({"results": []})}


def test_a_message_that_needs_no_evidence_gets_a_direct_reply():
    turn = run_turn("Hello!", [], FakeToolbox(), ScriptedLLM(["Hi. Ask me about the 80 contracts."]), CFG)
    assert (turn.steps, turn.answer, turn.reply) == ([], None, "Hi. Ask me about the 80 contracts.")


def test_the_chat_keeps_only_what_the_user_saw_and_resets_per_message_limits():
    llm = ScriptedLLM([("Answer it.", [("answer", ANSWER)]), "Only clause 2 covers notice.", "You are welcome."])
    chat = Chat(FakeToolbox(), llm, CFG)
    first = chat.send("Which law governs?")
    assert first.reply == "X. [acme#s1-1]\n\nOnly clause 2 covers notice."
    second = chat.send("Thanks")
    assert second.answer is None and chat.toolbox.answers == []
    assert [m["role"] for m in llm.requests[-1]] == ["system", "user", "assistant", "user"]
    assert llm.requests[-1][2] == {"role": "assistant", "content": first.reply}


def test_the_step_limit_stops_the_loop_and_answers_every_tool_call():
    llm = ScriptedLLM([("Search everything at once.", [("search", {"query": str(i)}) for i in range(8)])])
    turn = run_turn("Q?", [], FakeToolbox(), llm, CFG)
    assert turn.stop == "step_limit" and len(turn.steps) == CFG.agent.max_tool_calls
    replies = [m for m in turn.messages if m["role"] == "tool"]
    assert len(replies) == 8 and "step limit" in replies[-1]["content"]
    assert turn.answer is None and turn.reply == "I stopped (step limit) before I could answer."


def test_the_token_budget_stops_the_loop():
    llm = ScriptedLLM([("Search.", [("search", {"query": "q"})])] * 5, prompt_tokens=30_000)
    turn = run_turn("Q?", [], FakeToolbox(), llm, CFG)
    assert turn.stop == "token_budget" and len(llm.requests) == 2


def test_bad_arguments_are_reported_and_a_decline_reads_plainly():
    llm = ScriptedLLM([("Look it up.", [("search", "not json")]), "That contract is not in the corpus."])
    turn = run_turn("Q?", [], FakeToolbox(), llm, CFG)
    assert turn.steps[0].observation == {"error": "the arguments are not valid JSON"}
    assert turn.reply == "That contract is not in the corpus."
    gated = describe(Answer("declined", "low_retrieval_score", []))
    assert gated == "I can't give a supported answer: the passages do not look relevant enough to answer from."


# --- the tools, over a three-chunk index ----------------------------------------------------

CHUNKS = [
    Chunk("acme-supply#s1-1", "acme-supply", 0, 50, "This Agreement is governed by New York law."),
    Chunk("acme-supply#s2-1", "acme-supply", 50, 100, "Either party may terminate on 30 days notice."),
    Chunk("beta-license#s1-1", "beta-license", 0, 30, "The licence fee is $10."),
]
NAMES = {
    "acme-supply": "the supply agreement between Acme Corp and Widget Inc",
    "beta-license": "the license agreement between Beta LLC and Gamma Inc",
}


def index() -> Index:
    return Index(CHUNKS, NAMES, np.zeros((3, 2), dtype=np.float32))


class FakeRetriever:
    def __init__(self, score: float = 0.99):
        self.score, self.searches = score, []

    def search(self, query, mode, k, contract_id=None):
        self.searches.append((query, mode, k, contract_id))
        return [Hit(c.id, self.score) for c in CHUNKS if contract_id in (None, c.contract_id)][:k]

    def rerank(self, query, hits, k):
        return [Hit(h.chunk_id, self.score) for h in hits][:k]


class FakeNLI:
    def entailment(self, pairs):
        return [0.9 if "New York" in sentence or "terminate" in sentence else 0.1 for _, sentence in pairs]


def toolbox(llm=None, score: float = 0.99) -> Toolbox:
    return Toolbox(index(), FakeRetriever(score), FakeNLI(), llm or ScriptedLLM([]), CFG)


def test_list_contracts_matches_every_word_and_get_chunk_gives_neighbours():
    tools = toolbox()
    matches = tools.call("list_contracts", {"name_contains": "Widget, acme"})["matches"]
    assert [m["contract_id"] for m in matches] == ["acme-supply"]
    assert len(tools.call("list_contracts", {"name_contains": ""})["matches"]) == 2
    chunk = tools.call("get_chunk", {"chunk_id": "acme-supply#s1-1"})
    assert (chunk["previous_chunk_id"], chunk["next_chunk_id"]) == (None, "acme-supply#s2-1")
    assert "error" in tools.call("get_chunk", {"chunk_id": "nope"})


def test_search_checks_its_arguments_and_caps_k():
    tools = toolbox()
    assert "error" in tools.call("search", {"query": "law", "contract_id": "nope"})
    assert "bad arguments" in tools.call("search", {"q": "law"})["error"]
    tools.call("search", {"query": "law", "contract_id": "beta-license", "k": 50})
    assert tools.retriever.searches[-1] == ("law", "rerank", CFG.agent.max_k, "beta-license")


CITED = {
    "status": "answered",
    "sentences": [
        {"text": "New York law governs.", "chunk_ids": ["acme-supply#s1-1"], "quotes": ["governed by New York law"]},
        {"text": "Either party may terminate.", "chunk_ids": ["acme-supply#s2-1"], "quotes": ["may terminate on 30 days"]},
        {"text": "The fee is $10.", "chunk_ids": ["acme-supply#s1-1"], "quotes": ["fee is $10"]},
    ],
}


def test_answer_runs_the_v8_checks_and_reports_what_they_removed():
    tools = toolbox(ScriptedLLM([json.dumps(CITED)]))
    result = tools.call("answer", {"question": "Which law governs?", "chunk_ids": ["acme-supply#s1-1", "acme-supply#s2-1"]})
    assert result["status"] == "answered" and len(result["sentences"]) == 2
    assert result["removed"] == [{"text": "The fee is $10.", "why": "no valid citation"}]
    assert tools.answers[-1].status == "answered" and len(tools.calls) == 1


def test_answer_has_a_call_limit_and_the_rerank_gate_skips_generation():
    gated = toolbox(score=0.01)
    assert gated.call("answer", {"question": "What is the fee?", "chunk_ids": ["beta-license#s1-1"]})["reason"] == "low_retrieval_score"
    assert gated.calls == []
    for _ in range(CFG.agent.max_answer_calls - 1):
        gated.call("answer", {"question": "What is the fee?", "chunk_ids": ["beta-license#s1-1"]})
    assert "maximum" in gated.call("answer", {"question": "What is the fee?", "chunk_ids": ["beta-license#s1-1"]})["error"]


def test_removed_names_the_check_that_dropped_each_sentence():
    weak = CheckedSentence("Weak.", ["a"], ["q"], [], [], entailment=0.2)
    final = Answer("answered", None, [{"text": "Kept.", "chunk_ids": ["a"], "quotes": ["q"]}])
    assert removed([weak], final, 0.5) == [{"text": "Weak.", "why": "not entailed by its quotes (P = 0.20)"}]


def test_the_retriever_can_search_one_contract():
    retriever = Retriever(index(), CFG)
    assert retriever.bm25("terminate notice", 3)[0].chunk_id == "acme-supply#s2-1"
    assert [h.chunk_id for h in retriever.bm25("terminate notice", 3, "beta-license")] == ["beta-license#s1-1"]


# --- tool calls through the cached LLM client ------------------------------------------------


def test_tools_are_part_of_the_cache_key_and_tool_calls_are_cached(tmp_path):
    llm = LLM(CFG.llm, tmp_path)
    msgs = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
    plain, with_tools = llm.cache_path("flash", msgs), llm.cache_path("flash", msgs, tools=tools)
    assert plain != with_tools
    plain.parent.mkdir(parents=True)
    old = reply("hello").__dict__ | {}
    del old["tool_calls"]  # entries written before tool support have no tool_calls
    plain.write_text(json.dumps(old))
    call = {"id": "t1", "name": "search", "arguments": "{}"}
    with_tools.write_text(json.dumps(reply("", [call]).__dict__))
    assert llm.chat("flash", msgs).tool_calls == []
    assert llm.chat("flash", msgs, tools=tools).tool_calls == [call]
