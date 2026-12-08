"""First-stage retrieval (BM25, dense), reciprocal rank fusion and cross-encoder reranking."""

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
    def embedder(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.cfg.models.embedder, device=torch_device(self.cfg.models.device))

    @cached_property
    def reranker(self):
        from sentence_transformers import CrossEncoder

        return CrossEncoder(self.cfg.models.reranker, device=torch_device(self.cfg.models.device))

    def bm25(self, query: str, k: int) -> list[Hit]:
        return top_k(self.ids, np.asarray(self.index.bm25.get_scores(bm25_tokens(query))), k)

    def dense(self, query: str, k: int) -> list[Hit]:
        text = self.cfg.models.query_instruction + query
        vector = self.embedder.encode([text], normalize_embeddings=True)[0]
        return top_k(self.ids, self.index.embeddings @ vector, k)

    def hybrid(self, query: str, k: int) -> list[Hit]:
        n = self.cfg.retrieval.first_stage_k
        lists = [[h.chunk_id for h in self.bm25(query, n)], [h.chunk_id for h in self.dense(query, n)]]
        return rrf(lists, self.cfg.retrieval.rrf_k)[:k]

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        """Cross-encoder relevance in [0, 1] (sigmoid of the logit) for each (query, chunk) pair."""
        import torch

        chunks = [self.index.by_id[h.chunk_id] for h in hits]
        pairs = [(query, self.index.search_text(c)) for c in chunks]
        scores = self.reranker.predict(pairs, activation_fn=torch.nn.Sigmoid(), batch_size=16)
        return top_k([c.id for c in chunks], np.asarray(scores), k)

    def search(self, query: str, mode: Mode, k: int) -> list[Hit]:
        if mode == "bm25":
            return self.bm25(query, k)
        if mode == "dense":
            return self.dense(query, k)
        if mode == "hybrid":
            return self.hybrid(query, k)
        fused = self.hybrid(query, self.cfg.retrieval.rerank_k)
        return self.rerank(query, fused, k)
