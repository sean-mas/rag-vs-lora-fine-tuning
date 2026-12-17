"""The shared retriever: embed chunks, store them in Qdrant, search, apply the evidence gate.

Every compared system uses this one retriever with the same top-k and threshold,
so a difference between systems can only come from the generator.
"""

import hashlib
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .config import KB_DIR, Settings
from .documents import Chunk, load_chunks


class HashEmbedder:
    """Deterministic bag-of-words hashing. Test stand-in only, never used for reported results."""

    name = "hash"
    revision = "-"
    dim = 256

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class STEmbedder:
    """Sentence Transformers model at a pinned revision, on CPU (fast enough for 15 chunks)."""

    def __init__(self, name: str, revision: str):
        from sentence_transformers import SentenceTransformer

        self.name, self.revision = name, revision
        self.model = SentenceTransformer(name, revision=revision or None, device="cpu")
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


@lru_cache(maxsize=4)
def get_embedder(name: str, revision: str = ""):
    return HashEmbedder() if name == "hash" else STEmbedder(name, revision)


@dataclass
class Hit:
    chunk: Chunk
    score: float  # cosine similarity
    rank: int  # 1-based


@dataclass
class Retrieval:
    question: str
    hits: list[Hit]
    top_score: float
    abstained: bool  # top score below the evidence threshold
    source_ids: list[str] = field(default_factory=list)  # distinct document IDs, in rank order

    def evidence(self) -> str:
        """Evidence block for the prompt: one `[source-id] text` line per chunk."""
        return "\n".join(f"[{h.chunk.document_id}] {h.chunk.text}" for h in self.hits)


class Retriever:
    def __init__(self, settings: Settings, kb_dir: Path = KB_DIR, embedder=None):
        self.settings = settings
        self.chunks = load_chunks(kb_dir)
        self.embedder = embedder or get_embedder(settings.embedding_model, settings.embedding_revision)
        vectors = self.embedder.encode([c.embed_text for c in self.chunks])
        # Qdrant local mode in memory: a real vector database, rebuilt on every run, never stale.
        self.db = QdrantClient(":memory:")
        self.db.create_collection("policies", VectorParams(size=vectors.shape[1], distance=Distance.COSINE))
        self.db.upsert(
            "policies",
            points=[
                PointStruct(id=i, vector=v.tolist(), payload=c.as_dict())
                for i, (c, v) in enumerate(zip(self.chunks, vectors, strict=True))
            ],
        )

    def search(self, question: str, k: int) -> list[Hit]:
        qvec = self.embedder.encode([question])[0]
        points = self.db.query_points("policies", query=qvec.tolist(), limit=k, with_payload=True).points
        return [Hit(Chunk(**p.payload), float(p.score), r) for r, p in enumerate(points, 1)]

    def retrieve(self, question: str, min_score: float | None = None) -> Retrieval:
        threshold = self.settings.min_score if min_score is None else min_score
        hits = self.search(question, self.settings.top_k)
        top = hits[0].score if hits else 0.0
        sources = list(dict.fromkeys(h.chunk.document_id for h in hits))
        return Retrieval(question, hits, top, top < threshold, sources)
