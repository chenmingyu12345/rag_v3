import numpy as np


def build_faiss_index(embeddings: np.ndarray):
    import faiss

    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError(f"embeddings 必须是二维数组，实际 shape={vectors.shape}")

    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return index
