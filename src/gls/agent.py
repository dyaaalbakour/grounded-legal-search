"""gls-agent (P2): chat with a ReAct agent that answers questions about the CUAD contracts with tools.

Each user message is one turn. Within a turn the model decides whether it needs tools: if so, it writes a
one-line thought, calls a tool, reads the result as an observation, and repeats until it replies
without calling a tool, or reaches the step limit or the token budget. The `answer` tool writes a cited
answer with generate.py's V5 prompt and runs V8's checks on it (citation validator, entailment check,
both abstention gates), so what the user reads as an answer is checked exactly as V8's is. Messages
that need no evidence (a greeting, a question about what the agent can do) get a direct reply.

Between turns only the user's messages and the replies they saw are kept, not the tool calls, so the
context stays small and follow-up questions still work.
"""

from __future__ import annotations

import inspect
import json
import re
from dataclasses import dataclass, field
from time import perf_counter

import click
from rich.console import Console
from rich.markup import escape

from gls.config import Config, load_config, torch_device
from gls.corpus import Chunk
from gls.generate import cited_answer
from gls.index import Index, load_index
from gls.llm import LLM, LLMResponse
from gls.pipeline import Answer, decline, ladder, render
from gls.retrieve import Hit, Retriever
from gls.testset import load_testset
from gls.verify import CheckedSentence, EntailmentModel, add_entailment, check_citations, pre_generation_abstain

SYSTEM = """You are an assistant for questions about commercial contracts. You have tools over a corpus of 80 CUAD contracts, which you cannot see directly.

For each user message, decide whether you need the tools:
- Questions about what a contract says, or about which contracts the corpus holds, need the tools. Never answer them from memory.
- Other messages, such as a greeting or a question about what you can do, need no tools: reply briefly.

When you use tools, work in steps: first write one short sentence saying what you will do next and why, then call a tool, and read its result before the next step.
- If the question names a contract, find its id with list_contracts, then search within it (pass contract_id). Search with the wording a contract clause would use.
- If no contract in the corpus matches, or the question is not about these contracts, do not call answer: tell the user briefly why you cannot answer.
- To answer a question about what contracts say, call answer with the question (rewritten to stand alone if it depends on earlier messages) and the passages that hold the evidence for every part of it (at most {max_chunks}). It writes the cited answer the user will read, and checks each sentence against its quotes, so it may remove sentences or decline.
- When answer returns a result you accept, reply "done": the user already sees it. If part of the question is still unanswered, reply with one short sentence saying which part instead. Call answer again only if it declined or removed sentences and other passages could fix that; you can call it at most {max_answers} times per message.
- You have at most {max_tools} tool calls per message."""


def system_prompt(cfg: Config) -> str:
    a = cfg.agent
    return SYSTEM.format(max_chunks=cfg.retrieval.final_k, max_answers=a.max_answer_calls, max_tools=a.max_tool_calls)


def function(name: str, description: str, properties: dict, required: list[str]) -> dict:
    parameters = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


def tool_specs(cfg: Config) -> list[dict]:
    a = cfg.agent
    return [
        function(
            "list_contracts",
            "Find contracts in the corpus by words from their name or their parties' names. Returns contract "
            "ids and names; an empty name_contains lists every contract.",
            {"name_contains": {"type": "string", "description": "Words that must all appear, e.g. 'Harpoon AbbVie'."}},
            ["name_contains"],
        ),
        function(
            "search",
            "Find the passages most relevant to a query (BM25 and dense retrieval, fused and reranked). Returns "
            "passage ids, relevance scores from 0 to 1, contract names and texts.",
            {
                "query": {"type": "string"},
                "contract_id": {"type": "string", "description": "Search only this contract (an id from list_contracts)."},
                "k": {
                    "type": "integer", "minimum": 1, "maximum": a.max_k,
                    "description": f"Passages to return (default {a.search_k}).",
                },
            },
            ["query"],
        ),
        function(
            "get_chunk",
            "Read one passage in full, with the ids of the passages before and after it in the same contract.",
            {"chunk_id": {"type": "string"}},
            ["chunk_id"],
        ),
        function(
            "answer",
            "Write the answer the user will read, from these passages, with a citation and quotes for every "
            "sentence, and check it. Returns the checked answer.",
            {
                "question": {"type": "string", "description": "The user's question, standing alone."},
                "chunk_ids": {
                    "type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": cfg.retrieval.final_k,
                },
            },
            ["question", "chunk_ids"],
        ),
    ]


# --- the tools -----------------------------------------------------------------------------


@dataclass
class Toolbox:
    """The agent's tools. `answers` and `calls` collect the answer tool's results and LLM calls for one turn."""

    index: Index
    retriever: Retriever
    nli: EntailmentModel
    llm: LLM
    cfg: Config
    answers: list[Answer] = field(default_factory=list)
    calls: list[LLMResponse] = field(default_factory=list)

    def start_turn(self) -> None:
        self.answers, self.calls = [], []

    def call(self, name: str, args: dict) -> dict:
        tools = {
            "list_contracts": self.list_contracts, "search": self.search, "get_chunk": self.get_chunk, "answer": self.answer,
        }
        if name not in tools:
            return {"error": f"unknown tool {name!r}"}
        try:
            inspect.signature(tools[name]).bind(**args)
        except TypeError as err:
            return {"error": f"bad arguments for {name}: {err}"}
        return tools[name](**args)

    def list_contracts(self, name_contains: str) -> dict:
        words = re.findall(r"[a-z0-9]+", name_contains.lower())
        names = sorted(self.index.contract_names.items())
        matches = [{"contract_id": c, "name": n} for c, n in names if all(w in f"{c} {n}".lower() for w in words)]
        return {"matches": matches}

    def search(self, query: str, contract_id: str | None = None, k: int | None = None) -> dict:
        if contract_id is not None and contract_id not in self.index.contract_names:
            return {"error": f"unknown contract_id {contract_id!r}; use list_contracts"}
        k = max(1, min(k or self.cfg.agent.search_k, self.cfg.agent.max_k))
        hits = self.retriever.search(query, "rerank", k, contract_id)
        results = [{"chunk_id": h.chunk_id, "score": round(h.score, 3)} | self.passage(h.chunk_id) for h in hits]
        return {"results": results}

    def get_chunk(self, chunk_id: str) -> dict:
        if chunk_id not in self.index.by_id:
            return {"error": f"unknown chunk_id {chunk_id!r}"}
        before, after = self.neighbours(chunk_id)
        return {"chunk_id": chunk_id} | self.passage(chunk_id) | {"previous_chunk_id": before, "next_chunk_id": after}

    def answer(self, question: str, chunk_ids: list[str]) -> dict:
        if len(self.answers) >= self.cfg.agent.max_answer_calls:
            return {"error": "answer has already been called the maximum number of times for this message"}
        unknown = [c for c in chunk_ids if c not in self.index.by_id]
        if unknown or not chunk_ids:
            return {"error": f"unknown chunk ids: {unknown}" if unknown else "give at least one chunk id"}
        chunks = [self.index.by_id[c] for c in list(dict.fromkeys(chunk_ids))[: self.cfg.retrieval.final_k]]
        result, gone = self.checked_answer(question, chunks)
        self.answers.append(result)
        return observation(result, gone) | {"answer_calls_left": self.cfg.agent.max_answer_calls - len(self.answers)}

    def checked_answer(self, question: str, chunks: list[Chunk]) -> tuple[Answer, list[dict]]:
        """generate.py's cited answer from these chunks, put through V8's checks; also what the checks removed."""
        v = self.cfg.verify
        hits = self.retriever.rerank(question, [Hit(c.id, 0.0) for c in chunks], len(chunks))
        top = hits[0].score if hits else 0.0
        if pre_generation_abstain(top, v.rerank_threshold):
            return decline("low_retrieval_score"), []
        ranked = [self.index.by_id[h.chunk_id] for h in hits]  # best first, as the pipeline shows them
        gen = cited_answer(self.llm, self.cfg.llm.generator, question, ranked, self.index.contract_names)
        self.calls += gen.calls
        shown = {c.id: c.text for c in ranked}
        checked = [check_citations(s, shown) for s in gen.cited.sentences] if gen.cited else []
        add_entailment(checked, shown, self.nli, v.min_quote_chars)
        final = ladder(gen.cited, checked, top, v)["V8"]
        answered = gen.cited is not None and gen.cited.status == "answered"
        return final, removed(checked, final, v.entailment_threshold) if answered else []

    def passage(self, chunk_id: str) -> dict:
        chunk = self.index.by_id[chunk_id]
        return {"contract": self.index.contract_names[chunk.contract_id], "text": " ".join(chunk.text.split())}

    def neighbours(self, chunk_id: str) -> tuple[str | None, str | None]:
        contract = self.index.by_id[chunk_id].contract_id
        ids = [c.id for c in sorted((c for c in self.index.chunks if c.contract_id == contract), key=lambda c: c.start)]
        i = ids.index(chunk_id)
        return (ids[i - 1] if i > 0 else None), (ids[i + 1] if i + 1 < len(ids) else None)


def removed(checked: list[CheckedSentence], final: Answer, threshold: float) -> list[dict]:
    """The generated sentences that the checks took out, and why."""
    kept = {s["text"] for s in final.sentences} if final.status == "answered" else set()
    out = []
    for c in checked:
        if c.text in kept:
            continue
        if not c.chunk_ids:
            why = "no valid citation"
        elif (c.entailment or 0.0) < threshold:
            why = f"not entailed by its quotes (P = {c.entailment or 0.0:.2f})"
        else:
            why = f"the whole answer was declined ({final.reason})"
        out.append({"text": c.text, "why": why})
    return out


def observation(answer: Answer, gone: list[dict]) -> dict:
    """What the agent sees of a checked answer."""
    key = "sentences" if answer.status == "answered" else "explanation"
    sentences = [{"text": s["text"], "chunk_ids": s["chunk_ids"]} for s in answer.sentences]
    out = {"status": answer.status, "reason": answer.reason, key: sentences}
    return out | ({"removed": gone} if gone else {})


# --- one turn of the ReAct loop -------------------------------------------------------------


@dataclass
class Step:
    thought: str
    tool: str
    arguments: dict
    observation: dict


@dataclass
class Turn:
    message: str  # what the user asked
    reply: str  # what the user reads
    answer: Answer | None  # the last checked answer, if the agent called the answer tool
    note: str  # the agent's last text: "done", a direct reply, or a note on what is still unanswered
    stop: str  # finished, step_limit or token_budget
    steps: list[Step]
    calls: list[LLMResponse]  # the loop's LLM calls, then the answer tool's
    messages: list[dict]  # the whole conversation the model saw in this turn
    seconds: float


DECLINED = {
    "low_retrieval_score": "the passages do not look relevant enough to answer from",
    "not_in_document": "the contract does not appear to contain this",
    "insufficient_evidence": "the passages are not enough to answer",
    "no_valid_citation": "no sentence of the draft had a valid citation",
    "no_supported_sentence": "no sentence of the draft was supported by its quotes",
    "too_few_supported": "too few sentences of the draft were supported by their quotes",
    "invalid_output": "the answer could not be generated",
}


def describe(answer: Answer) -> str:
    """A checked answer as the user reads it: sentences with their citations, or why it was declined."""
    if answer.status == "answered":
        return render(answer)
    explanation = " ".join(s["text"] for s in answer.sentences)
    why = DECLINED.get(answer.reason or "", answer.reason or "declined")
    return f"I can't give a supported answer: {why}." + (f" {explanation}" if explanation else "")


def reply_text(answer: Answer | None, note: str, stop: str) -> str:
    note = "" if note.strip(" .!").lower() == "done" else note
    if answer is None:
        return note or f"I stopped ({stop.replace('_', ' ')}) before I could answer."
    return "\n\n".join(part for part in (describe(answer), note) if part)


def assistant_message(response: LLMResponse) -> dict:
    """The model's turn as it goes back into the conversation, tool calls included."""
    message: dict = {"role": "assistant", "content": response.content or None}
    if response.tool_calls:
        message["tool_calls"] = [
            {"id": t["id"], "type": "function", "function": {"name": t["name"], "arguments": t["arguments"]}}
            for t in response.tool_calls
        ]
    return message


def act(call: dict, thought: str, toolbox: Toolbox) -> Step:
    try:
        args = json.loads(call["arguments"] or "{}")
    except json.JSONDecodeError:
        return Step(thought, call["name"], {}, {"error": "the arguments are not valid JSON"})
    if not isinstance(args, dict):
        return Step(thought, call["name"], {}, {"error": "the arguments must be a JSON object"})
    return Step(thought, call["name"], args, toolbox.call(call["name"], args))


def run_turn(message: str, history: list[dict], toolbox: Toolbox, llm: LLM, cfg: Config) -> Turn:
    """Answer one user message, given the earlier messages and replies."""
    a, start = cfg.agent, perf_counter()
    toolbox.start_turn()
    messages = [{"role": "system", "content": system_prompt(cfg)}, *history, {"role": "user", "content": message}]
    tools = tool_specs(cfg)
    steps: list[Step] = []
    calls: list[LLMResponse] = []
    stop, note = "step_limit", ""
    while len(steps) < a.max_tool_calls:
        if sum(c.prompt_tokens for c in calls + toolbox.calls) >= a.max_prompt_tokens:
            stop = "token_budget"
            break
        response = llm.chat(a.model, messages, tools=tools)
        calls.append(response)
        messages.append(assistant_message(response))
        if not response.tool_calls:
            stop, note = "finished", response.content.strip()
            break
        for call in response.tool_calls:  # every call gets a reply, even past the step limit
            if len(steps) < a.max_tool_calls:
                steps.append(act(call, response.content.strip(), toolbox))
                result = steps[-1].observation
            else:
                result = {"error": "not run: the step limit is reached"}
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
    answer = toolbox.answers[-1] if toolbox.answers else None
    reply = reply_text(answer, note, stop)
    return Turn(message, reply, answer, note, stop, steps, calls + toolbox.calls, messages, perf_counter() - start)


@dataclass
class Chat:
    """A conversation with the agent: only the user's messages and the replies they read carry over."""

    toolbox: Toolbox
    llm: LLM
    cfg: Config
    history: list[dict] = field(default_factory=list)
    turns: list[Turn] = field(default_factory=list)

    def send(self, message: str) -> Turn:
        turn = run_turn(message, self.history, self.toolbox, self.llm, self.cfg)
        self.history += [{"role": "user", "content": message}, {"role": "assistant", "content": turn.reply}]
        self.turns.append(turn)
        return turn


# --- command line --------------------------------------------------------------------------


def summary(step: Step) -> str:
    """One line for a tool result in the printed trace."""
    o = step.observation
    if "error" in o:
        return f"error: {o['error']}"
    if step.tool == "list_contracts":
        ids = [m["contract_id"] for m in o["matches"]]
        return f"{len(ids)} contracts" + (f": {', '.join(ids[:5])}{' ...' if len(ids) > 5 else ''}" if ids else "")
    if step.tool == "search":
        return ", ".join(f"{r['chunk_id']} ({r['score']:.2f})" for r in o["results"]) or "no passages"
    if step.tool == "get_chunk":
        return f"{o['chunk_id']}: {o['text'][:100]}..."
    reason = f" ({o['reason']})" if o["reason"] else ""
    return f"{o['status']}{reason}, {len(o.get('sentences', []))} sentences kept, {len(o.get('removed', []))} removed"


def count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def usage_line(turns: list[Turn]) -> str:
    calls = [c for t in turns for c in t.calls]
    return (
        f"{count(sum(len(t.steps) for t in turns), 'tool call')} · {count(len(calls), 'LLM call')} "
        f"({sum(c.cached for c in calls)} cached) · "
        f"{sum(c.prompt_tokens for c in calls):,} tokens in, {sum(c.completion_tokens for c in calls):,} out · "
        f"${sum(c.cost_usd for c in calls):.4f} · {sum(t.seconds for t in turns):.1f} s"
    )


def print_turn(turn: Turn, console: Console, trace: bool) -> None:
    thought = None
    for n, step in enumerate(turn.steps if trace else [], 1):
        if step.thought and step.thought != thought:
            console.print(f"[dim italic]  Thought: {escape(step.thought)}[/]")
        thought = step.thought
        args = ", ".join(f"{k}={v!r}" for k, v in step.arguments.items())
        console.print(f"[dim]    {n}. {step.tool}({escape(args)})\n       → {escape(summary(step))}[/]")
    console.print(f"[bold green]Agent:[/] {escape(turn.reply)}")
    console.print(f"[dim]  {turn.stop} · {usage_line([turn])}[/]")


def make_chat(cfg: Config) -> Chat:
    index = load_index(cfg.paths.index)
    llm = LLM(cfg.llm, cfg.paths.cache)
    nli = EntailmentModel(cfg.models.nli, torch_device(cfg.models.device))
    return Chat(Toolbox(index, Retriever(index, cfg), nli, llm, cfg), llm, cfg)


def interact(chat: Chat, console: Console, trace: bool) -> None:
    import readline  # noqa: F401  (line editing and history for input())

    console.print("[dim]Ask about the contracts. Type exit or press Ctrl-D to leave.[/]")
    while True:
        try:
            message = console.input("\n[bold]You:[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() in {"exit", "quit"}:
            break
        if not message:
            continue
        try:
            print_turn(chat.send(message), console, trace)
        except KeyboardInterrupt:
            console.print("[dim](interrupted; that message was dropped)[/]")
    if chat.turns:
        console.print(f"\n[dim]Session: {count(len(chat.turns), 'message')} · {usage_line(chat.turns)}[/]")


@click.command()
@click.argument("question", required=False)
@click.option("--qid", help="Ask one test-set question by id, e.g. q19, and exit.")
@click.option("--quiet", is_flag=True, help="Hide the agent's thoughts and tool calls.")
def main(question: str | None, qid: str | None, quiet: bool) -> None:
    """Chat with the ReAct agent; with a QUESTION or --qid, answer that one question and exit."""
    cfg = load_config()
    if qid:
        by_id = {q.qid: q for q in load_testset(cfg.paths.testset)}
        if qid not in by_id:
            raise click.BadParameter(f"no question {qid!r}", param_hint="--qid")
        question = by_id[qid].question
    console = Console()
    console.print(
        f"[dim]Agent {cfg.llm.resolve(cfg.agent.model)} via OpenRouter · at most {cfg.agent.max_tool_calls} tool "
        f"calls and {cfg.agent.max_prompt_tokens:,} prompt tokens per message (about $0.001 a message)[/]"
    )
    chat = make_chat(cfg)
    if question:
        console.print(f"\n[bold]You:[/] {escape(question)}")
        print_turn(chat.send(question), console, not quiet)
    else:
        interact(chat, console, not quiet)
