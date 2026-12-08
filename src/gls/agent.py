"""gls-agent (P2): a ReAct agent that answers a question about the CUAD contracts with tools.

Each turn the model writes a one-line thought and calls tools; each tool's result goes back to it as an
observation. The loop ends when the model replies without calling a tool, or at the step limit or the
token budget. The `answer` tool writes the cited answer with generate.py's V5 prompt and runs V8's
checks on it (citation validator, entailment check, both abstention gates), so the agent's answer is
checked exactly as V8's is. The final answer is the last `answer` result; without one, the agent
declines.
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

SYSTEM = """You answer questions about commercial contracts. The contracts are a corpus of 80 CUAD contracts that you cannot see directly: use the tools to find the evidence.

Work in steps. In each step, first write one short sentence saying what you will do next and why, then call a tool. Read its result before the next step.

- If the question names a contract, find its id with list_contracts, then search within it (pass contract_id). Search with the wording a contract clause would use.
- If no contract in the corpus matches, or the question is not about these contracts, do not call answer: reply with "decline:" and the reason.
- Call answer with the passages that hold the evidence for every part of the question (at most {max_chunks}). It writes the final, cited answer and checks each sentence against its quotes, so it may remove sentences or decline.
- When answer returns a result you accept, reply "done". Call answer again only if it declined or removed sentences and other passages could fix that; you can call it at most {max_answers} times.
- You have at most {max_tools} tool calls in total."""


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
            "Write the final answer to the user's question from these passages, with a citation and quotes for "
            "every sentence, and check it. Returns the checked answer.",
            {"chunk_ids": {
                "type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": cfg.retrieval.final_k,
            }},
            ["chunk_ids"],
        ),
    ]


# --- the tools -----------------------------------------------------------------------------


@dataclass
class Toolbox:
    """The agent's tools for one question; `answers` and `calls` collect the answer tool's results and LLM calls."""

    question: str
    index: Index
    retriever: Retriever
    nli: EntailmentModel
    llm: LLM
    cfg: Config
    answers: list[Answer] = field(default_factory=list)
    calls: list[LLMResponse] = field(default_factory=list)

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

    def answer(self, chunk_ids: list[str]) -> dict:
        if len(self.answers) >= self.cfg.agent.max_answer_calls:
            return {"error": "answer has already been called the maximum number of times"}
        unknown = [c for c in chunk_ids if c not in self.index.by_id]
        if unknown or not chunk_ids:
            return {"error": f"unknown chunk ids: {unknown}" if unknown else "give at least one chunk id"}
        chunks = [self.index.by_id[c] for c in list(dict.fromkeys(chunk_ids))[: self.cfg.retrieval.final_k]]
        result, gone = self.checked_answer(chunks)
        self.answers.append(result)
        return observation(result, gone) | {"answer_calls_left": self.cfg.agent.max_answer_calls - len(self.answers)}

    def checked_answer(self, chunks: list[Chunk]) -> tuple[Answer, list[dict]]:
        """generate.py's cited answer from these chunks, put through V8's checks; also what the checks removed."""
        v = self.cfg.verify
        hits = self.retriever.rerank(self.question, [Hit(c.id, 0.0) for c in chunks], len(chunks))
        top = hits[0].score if hits else 0.0
        if pre_generation_abstain(top, v.rerank_threshold):
            return decline("low_retrieval_score"), []
        ranked = [self.index.by_id[h.chunk_id] for h in hits]  # best first, as the pipeline shows them
        gen = cited_answer(self.llm, self.cfg.llm.generator, self.question, ranked, self.index.contract_names)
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


# --- the ReAct loop ------------------------------------------------------------------------


@dataclass
class Step:
    thought: str
    tool: str
    arguments: dict
    observation: dict


@dataclass
class AgentResult:
    question: str
    answer: Answer
    stop: str  # finished, step_limit or token_budget
    message: str  # the agent's last reply, such as "done" or "decline: ..."
    steps: list[Step]
    calls: list[LLMResponse]  # the loop's LLM calls, then the answer tool's
    messages: list[dict]  # the whole conversation
    seconds: float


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


def final_answer(toolbox: Toolbox, stop: str, message: str) -> Answer:
    """The last answer the tool produced; without one, a decline that says why."""
    if toolbox.answers:
        return toolbox.answers[-1]
    explanation = [{"text": message, "chunk_ids": [], "quotes": []}] if message else []
    return decline("agent_declined" if stop == "finished" else stop, explanation)


def run_agent(question: str, toolbox: Toolbox, llm: LLM, cfg: Config) -> AgentResult:
    a, start = cfg.agent, perf_counter()
    messages = [{"role": "system", "content": system_prompt(cfg)}, {"role": "user", "content": question}]
    tools = tool_specs(cfg)
    steps: list[Step] = []
    calls: list[LLMResponse] = []
    stop, message = "step_limit", ""
    while len(steps) < a.max_tool_calls:
        if sum(c.prompt_tokens for c in calls + toolbox.calls) >= a.max_prompt_tokens:
            stop = "token_budget"
            break
        response = llm.chat(a.model, messages, tools=tools)
        calls.append(response)
        messages.append(assistant_message(response))
        if not response.tool_calls:
            stop, message = "finished", response.content.strip()
            break
        for call in response.tool_calls:  # every call gets a reply, even past the step limit
            if len(steps) < a.max_tool_calls:
                steps.append(act(call, response.content.strip(), toolbox))
                result = steps[-1].observation
            else:
                result = {"error": "not run: the step limit is reached"}
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
    answer = final_answer(toolbox, stop, message)
    return AgentResult(question, answer, stop, message, steps, calls + toolbox.calls, messages, perf_counter() - start)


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


def print_result(result: AgentResult, console: Console) -> None:
    console.print(f"[bold]Question:[/] {escape(result.question)}")
    thought = None
    for n, step in enumerate(result.steps, 1):
        if step.thought and step.thought != thought:
            console.print(f"\n[bold]Thought:[/] {escape(step.thought)}")
        thought = step.thought
        args = ", ".join(f"{k}={v!r}" for k, v in step.arguments.items())
        console.print(f"  [cyan]{n}. {step.tool}[/]({escape(args)})")
        console.print(f"     [green]→[/] {escape(summary(step))}")
    if result.message:
        console.print(f"\n[bold]Agent:[/] {escape(result.message)}")
    console.print(f"\n[bold]Answer:[/] {escape(render(result.answer))}")
    calls = result.calls
    console.print(
        f"\n[dim]Stopped: {result.stop} · {len(result.steps)} tool calls · {len(calls)} LLM calls "
        f"({sum(c.cached for c in calls)} cached) · {sum(c.prompt_tokens for c in calls):,} tokens in, "
        f"{sum(c.completion_tokens for c in calls):,} out · ${sum(c.cost_usd for c in calls):.4f} · "
        f"{result.seconds:.1f} s[/]"
    )


@click.command()
@click.argument("question", required=False)
@click.option("--qid", help="Ask a test-set question by id instead, e.g. q19.")
def main(question: str | None, qid: str | None) -> None:
    """Answer one question with the ReAct agent and print its trace."""
    cfg = load_config()
    if qid:
        by_id = {q.qid: q for q in load_testset(cfg.paths.testset)}
        if qid not in by_id:
            raise click.BadParameter(f"no question {qid!r}", param_hint="--qid")
        question = by_id[qid].question
    if not question:
        raise click.UsageError("give a QUESTION or --qid")
    index = load_index(cfg.paths.index)
    llm = LLM(cfg.llm, cfg.paths.cache)
    nli = EntailmentModel(cfg.models.nli, torch_device(cfg.models.device))
    toolbox = Toolbox(question, index, Retriever(index, cfg), nli, llm, cfg)
    console = Console()
    console.print(
        f"[dim]Agent {cfg.llm.resolve(cfg.agent.model)} via OpenRouter · "
        f"at most {cfg.agent.max_tool_calls} tool calls "
        f"and {cfg.agent.max_prompt_tokens:,} prompt tokens[/]\n"
    )
    print_result(run_agent(question, toolbox, llm, cfg), console)
