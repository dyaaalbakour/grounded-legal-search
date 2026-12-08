"""First-stage retrieval (BM25, dense), reciprocal rank fusion and cross-encoder reranking.

Every mode can be limited to one contract (`contract_id`), which the P2 agent uses; the V1 to V8
pipeline always searches the whole corpus.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np

from gls.config import Config, torch_device
from gls.index import Index, bm25_tokens

Mode = Literal["bm25", "dense", "hybrid", "rerank"]


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float


def top_k(ids: Sequence[str], scores: np.ndarray, k: int) -> list[Hit]:
    order = np.argsort(-scores, kind="stable")[:k]
    return [Hit(ids[i], float(scores[i])) for i in order]


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[Hit]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank of d), ranks from 1."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += 1.0 / (k + rank)
    return sorted((Hit(c, s) for c, s in scores.items()), key=lambda h: (-h.score, h.chunk_id))


class Retriever:
    """Runs every retrieval mode of the ablation over one index."""

    def __init__(self, index: Index, cfg: Config):
        self.index = index
        self.cfg = cfg
        self.ids = [c.id for c in index.chunks]

    @cached_property
    def rows(self) -> dict[str, np.ndarray]:
        """Contract id -> the positions of its chunks in the index."""
        rows: dict[str, list[int]] = defaultdict(list)
        for i, chunk in enumerate(self.index.chunks):
            rows[chunk.contract_id].append(i)
        return {contract: np.asarray(positions) for contract, positions in rows.items()}

    def best(self, scores: np.ndarray, k: int, contract_id: str | None) -> list[Hit]:
        """The top k chunks by score, over the whole corpus or one contract."""
        if contract_id is None:
            return top_k(self.ids, scores, k)
        rows = self.rows[contract_id]
        return top_k([self.ids[i] for i in rows], scores[rows], k)

    @cached_property
    def embedder(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.cfg.models.embedder, device=torch_device(self.cfg.models.device))

    @cached_property
    def reranker(self):
        from sentence_transformers import CrossEncoder

        return CrossEncoder(self.cfg.models.reranker, device=torch_device(self.cfg.models.device))

    def bm25(self, query: str, k: int, contract_id: str | None = None) -> list[Hit]:
        return self.best(np.asarray(self.index.bm25.get_scores(bm25_tokens(query))), k, contract_id)

    def dense(self, query: str, k: int, contract_id: str | None = None) -> list[Hit]:
        text = self.cfg.models.query_instruction + query
        vector = self.embedder.encode([text], normalize_embeddings=True)[0]
        return self.best(self.index.embeddings @ vector, k, contract_id)

    def hybrid(self, query: str, k: int, contract_id: str | None = None) -> list[Hit]:
        n = self.cfg.retrieval.first_stage_k
        lists = [
            [h.chunk_id for h in self.bm25(query, n, contract_id)],
            [h.chunk_id for h in self.dense(query, n, contract_id)],
        ]
        return rrf(lists, self.cfg.retrieval.rrf_k)[:k]

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        """Cross-encoder relevance in [0, 1] (sigmoid of the logit) for each (query, chunk) pair."""
        import torch

        chunks = [self.index.by_id[h.chunk_id] for h in hits]
        pairs = [(query, self.index.search_text(c)) for c in chunks]
        scores = self.reranker.predict(pairs, activation_fn=torch.nn.Sigmoid(), batch_size=16)
        return top_k([c.id for c in chunks], np.asarray(scores), k)

    def search(self, query: str, mode: Mode, k: int, contract_id: str | None = None) -> list[Hit]:
        if mode == "bm25":
            return self.bm25(query, k, contract_id)
        if mode == "dense":
            return self.dense(query, k, contract_id)
        if mode == "hybrid":
            return self.hybrid(query, k, contract_id)
        fused = self.hybrid(query, self.cfg.retrieval.rerank_k, contract_id)
        return self.rerank(query, fused, k)
