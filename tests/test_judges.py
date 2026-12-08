import json

import pytest

from gls.judges import OpenRouterJudge, answer_dag, dag_path, deepeval_tasks, entailment_verdict, estimate
from gls.config import load_config
from gls.items import Item
from gls.llm import LLM, LLMResponse

from deepeval.metrics import DAGMetric  # noqa: E402  (after gls.judges, which turns telemetry off)
from deepeval.metrics.dag import BinaryJudgementNode
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from pydantic import BaseModel


def criteria_labels() -> dict[str, str]:
    labels = {}

    def walk(node):
        if isinstance(node, BinaryJudgementNode):
            labels[node.criteria] = node.label
            for verdict in node.children:
                if verdict.child is not None:
                    walk(verdict.child)

    for root in answer_dag().root_nodes:
        walk(root)
    return labels


class FakeJudge(DeepEvalBaseLLM):
    """Answers each DAG question from a fixed dict, so every path can be checked without an API call."""

    def __init__(self, answers: dict[str, bool]):
        self.answers, self.labels = answers, criteria_labels()
        super().__init__("fake")

    def load_model(self):
        return self

    def get_model_name(self):
        return "fake"

    def generate(self, prompt, schema=None):
        label = next((lab for crit, lab in self.labels.items() if crit in prompt), None)
        if label is None:  # the verdict node's closing reason
            return schema(reason="fake reason")
        return schema(verdict=self.answers[label], reason=f"{label} reason")

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)


@pytest.mark.parametrize(
    "answers, score, path",
    [
        ({"refusal": True, "evidence": True}, 0.0, ["refusal", "evidence"]),
        ({"refusal": True, "evidence": False}, 1.0, ["refusal", "evidence"]),
        ({"refusal": False, "cited": False}, 0.2, ["refusal", "cited"]),
        ({"refusal": False, "cited": True, "supported": False}, 0.3, ["refusal", "cited", "supported"]),
        ({"refusal": False, "cited": True, "supported": True, "relevant": False}, 0.6, ["refusal", "cited", "supported", "relevant"]),
        ({"refusal": False, "cited": True, "supported": True, "relevant": True}, 1.0, ["refusal", "cited", "supported", "relevant"]),
    ],
)
def test_dag_scores_every_path_as_planned(answers, score, path):
    metric = DAGMetric(name="t", dag=answer_dag(), model=FakeJudge(answers), threshold=0.7, async_mode=False)
    metric.measure(LLMTestCase(input="q", actual_output="a", retrieval_context=["c"]), _show_indicator=False)
    assert metric.score == pytest.approx(score)
    assert [step["node"] for step in dag_path(metric)] == path


def item(status: str, sentences: list[dict], variant: str = "V8") -> Item:
    return Item("i01", "q01", variant, "answerable", "Q?", status, None, sentences, [])


def test_entailment_judge_passes_declines_and_takes_the_weakest_sentence():
    assert entailment_verdict(item("declined", []), "entailment_v7", 0.5).passed is True
    v8 = item("answered", [{"text": "a", "entailment": 0.9, "support": 0.2}, {"text": "b", "entailment": 0.6, "support": 0.9}])
    assert entailment_verdict(v8, "entailment_v7", 0.5).score == 0.6
    assert entailment_verdict(v8, "entailment_shown", 0.5).score == 0.2
    assert entailment_verdict(v8, "entailment_shown", 0.5).passed is False


def test_entailment_v7_falls_back_to_the_excerpts_for_plain_answers():
    v4 = item("answered", [{"text": "a", "support": 0.8}], variant="V4")
    assert entailment_verdict(v4, "entailment_v7", 0.5).score == 0.8


class Answer(BaseModel):
    verdict: bool
    reason: str


def cache(llm: LLM, prompt: str, content: str, run: int, max_tokens: int) -> None:
    path = llm.cache_path("pro", [{"role": "user", "content": prompt}], {"type": "json_object"}, None, max_tokens, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(LLMResponse(content, "m", "DeepInfra", 5, 5, 0, 0.001, 1.0).__dict__))


def test_judge_model_parses_its_schema_and_keeps_runs_apart(tmp_path):
    llm = LLM(load_config().llm, tmp_path)
    cache(llm, "p", '```json\n{"verdict": true, "reason": "r"}\n```', run=1, max_tokens=99)
    cache(llm, "p", "not json", run=2, max_tokens=99)
    first, second = OpenRouterJudge(llm, "pro", 99, run=1), OpenRouterJudge(llm, "pro", 99, run=2)
    assert first.generate("p", schema=Answer) == Answer(verdict=True, reason="r")
    assert second.generate("p", schema=Answer) == "not json"  # left to DeepEval's JSON repair
    assert first.calls[0].cached and first.calls[0].cost_usd == 0.001


def test_tasks_cover_every_metric_model_and_run_and_the_estimate_is_per_model():
    items = [item("answered", [])]
    tasks = deepeval_tasks(items, ["pro", "kimi"], runs=2)
    assert len(tasks) == 8 and {(n, m) for _, n, m, _ in tasks} == {
        ("faithfulness", "pro"), ("dag", "pro"), ("faithfulness", "kimi"), ("dag", "kimi")
    }
    measured = [
        {"judge": n, "model": m, "calls": 4, "cost_usd": cost, "error": None}
        for n, m, cost in [("faithfulness", "pro", 0.01), ("dag", "pro", 0.002), ("faithfulness", "kimi", 0.03), ("dag", "kimi", 0.01)]
    ]
    plan = estimate(tasks, load_config(), measured)
    assert plan["est_cost_usd_by_model"] == {"pro": 0.024, "kimi": 0.08}
    assert "none yet" in estimate(tasks, load_config(), measured[:2])["estimate"]


def test_each_model_gets_its_own_provider_routing(tmp_path):
    cfg = load_config().llm
    assert cfg.provider_for("kimi")["quantizations"] == ["mxfp4"]
    assert cfg.provider_for("pro") == cfg.provider_for("flash") == cfg.provider
    llm = LLM(cfg, tmp_path)
    msgs = [{"role": "user", "content": "hi"}]
    assert llm.params("kimi", None, None)["provider"] != llm.params("pro", None, None)["provider"]
    assert llm.cache_path("pro", msgs) != llm.cache_path("pro", msgs, run=2)
