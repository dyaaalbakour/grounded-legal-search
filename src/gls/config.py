"""Typed access to configs/default.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


class Paths(BaseModel):
    raw: Path
    index: Path
    cache: Path
    testset: Path
    labels: Path
    results: Path


class CorpusConfig(BaseModel):
    n_contracts: int
    chunk_tokens: int
    overlap_tokens: int
    min_section_tokens: int


class ModelsConfig(BaseModel):
    device: str
    embedder: str
    query_instruction: str
    reranker: str
    nli: str


class RetrievalConfig(BaseModel):
    first_stage_k: int
    rrf_k: int
    rerank_k: int
    final_k: int


class LLMConfig(BaseModel):
    base_url: str
    generator: str
    judges: list[str]
    models: dict[str, str]
    provider: dict
    providers: dict[str, dict] = {}
    temperature: float
    seed: int
    max_tokens: int
    reasoning_effort: str
    max_workers: int
    prices: dict[str, tuple[float, float]]

    def resolve(self, name: str) -> str:
        """Map a short name such as 'flash' to its OpenRouter model id."""
        return self.models.get(name, name)

    def provider_for(self, name: str) -> dict:
        """OpenRouter provider routing for a model: its own entry, or the default."""
        return self.providers.get(name, self.provider)


class VerifyConfig(BaseModel):
    entailment_threshold: float
    min_quote_chars: int
    rerank_threshold: float
    min_surviving_fraction: float


class JudgesConfig(BaseModel):
    variants: list[str]
    runs: int
    max_tokens: int
    faithfulness_threshold: float
    dag_threshold: float
    entailment_threshold: float


class AgentConfig(BaseModel):
    model: str
    max_tool_calls: int
    max_prompt_tokens: int
    max_answer_calls: int
    search_k: int
    max_k: int


class Config(BaseModel):
    seed: int
    paths: Paths
    corpus: CorpusConfig
    models: ModelsConfig
    retrieval: RetrievalConfig
    llm: LLMConfig
    verify: VerifyConfig
    judges: JudgesConfig
    agent: AgentConfig


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    cfg = Config.model_validate(yaml.safe_load(path.read_text()))
    for name in Paths.model_fields:
        setattr(cfg.paths, name, ROOT / getattr(cfg.paths, name))
    return cfg


def torch_device(setting: str) -> str:
    """'auto' picks Apple's MPS backend when present, otherwise CPU."""
    if setting != "auto":
        return setting
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"
