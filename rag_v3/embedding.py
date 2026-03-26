import numpy as np
from sentence_transformers import SentenceTransformer


def load_embed_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed_texts(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    embeddings = model.encode(texts)
    return np.asarray(embeddings, dtype=np.float32)
