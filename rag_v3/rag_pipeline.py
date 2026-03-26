from pathlib import Path

import numpy as np

from chunk import chunk_text
from embedding import embed_texts, load_embed_model
from faiss_index import build_faiss_index
from rerank import load_rerank_model, rerank


_DOCS_PATH = Path(__file__).with_name("docs.txt")
_EMBED_MODEL = load_embed_model()
_RERANK_MODEL = load_rerank_model()


def retrieve(query: str, k_candidates: int = 5, top_n: int = 3) -> list[tuple[str, float]]:
    if not query:
        return []
    if not _DOCS_PATH.exists():
        return []

    text = _DOCS_PATH.read_text(encoding="utf-8")
    chunks = chunk_text(text)
    if not chunks:
        return []

    embeddings = embed_texts(_EMBED_MODEL, chunks)
    if embeddings.size == 0:
        return []

    index = build_faiss_index(embeddings)
    query_vector = _EMBED_MODEL.encode([query])
    query_vector = np.asarray(query_vector, dtype=np.float32)
    _, indices = index.search(query_vector, k_candidates)

    candidates = [chunks[i] for i in indices[0] if 0 <= i < len(chunks)]
    if not candidates:
        return []

    ranked = rerank(query, candidates, _RERANK_MODEL)
    return ranked[:top_n]


if __name__ == "__main__":
    print(retrieve("What is AI?"))
