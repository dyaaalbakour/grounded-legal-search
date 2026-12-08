"""Build and load the search indexes: BM25 (rank_bm25) and dense embeddings (numpy)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import click
import numpy as np
from rank_bm25 import BM25Okapi

from gls.config import Config, load_config, torch_device
from gls.corpus import Chunk, chunk_contract, hf_token_spans, load_corpus

# Lowercased words and numbers; keeps "10.2", "2-year" and "30-day" as single tokens.
BM25_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-'][a-z0-9]+)*")


def bm25_tokens(text: str) -> list[str]:
    return BM25_TOKEN.findall(text.lower())


@dataclass
class Index:
    chunks: list[Chunk]
    contract_names: dict[str, str]  # contract id -> "the supply contract between A and B"
    embeddings: np.ndarray  # (n_chunks, dim), L2-normalised

    @cached_property
    def by_id(self) -> dict[str, Chunk]:
        return {c.id: c for c in self.chunks}

    @cached_property
    def bm25(self) -> BM25Okapi:
        return BM25Okapi([bm25_tokens(self.search_text(c)) for c in self.chunks])

    def search_text(self, chunk: Chunk) -> str:
        """Contextual chunk: the contract's name, then the raw chunk text."""
        return f"{self.contract_names[chunk.contract_id]}\n{chunk.text}"


def build_index(cfg: Config) -> Index:
    corpus, _ = load_corpus(cfg.paths.raw, cfg.corpus.n_contracts, cfg.seed)
    token_spans = hf_token_spans(cfg.models.embedder)
    chunks = [
        chunk
        for contract in corpus
        for chunk in chunk_contract(
            contract,
            token_spans,
            cfg.corpus.chunk_tokens,
            cfg.corpus.overlap_tokens,
            cfg.corpus.min_section_tokens,
        )
    ]
    names = {c.id: c.name for c in corpus}
    index = Index(chunks, names, np.empty((0, 0), dtype=np.float32))
    index.embeddings = embed_passages(cfg, [index.search_text(c) for c in chunks])
    return index


def embed_passages(cfg: Config, texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(cfg.models.embedder, device=torch_device(cfg.models.device))
    vectors = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    return np.asarray(vectors, dtype=np.float32)


def save_index(index: Index, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "chunks.jsonl").open("w") as f:
        for chunk in index.chunks:
            f.write(json.dumps(asdict(chunk)) + "\n")
    (directory / "contracts.json").write_text(json.dumps(index.contract_names, indent=1))
    np.save(directory / "embeddings.npy", index.embeddings)


def load_index(directory: Path) -> Index:
    with (directory / "chunks.jsonl").open() as f:
        chunks = [Chunk(**json.loads(line)) for line in f]
    names = json.loads((directory / "contracts.json").read_text())
    return Index(chunks, names, np.load(directory / "embeddings.npy"))


@click.command()
def main() -> None:
    """Chunk the corpus and build the BM25 and dense indexes under data/index/."""
    cfg = load_config()
    index = build_index(cfg)
    save_index(index, cfg.paths.index)
    sizes = [len(c.text) for c in index.chunks]
    click.echo(
        f"Indexed {len(index.chunks)} chunks from {len(index.contract_names)} contracts "
        f"(median {sorted(sizes)[len(sizes) // 2]} chars) into {cfg.paths.index}"
    )
