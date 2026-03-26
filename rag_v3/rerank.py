import torch
from sentence_transformers import CrossEncoder


def load_rerank_model(
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> CrossEncoder:
    return CrossEncoder(model_name, activation_fn=torch.nn.Sigmoid())


def rerank(query: str, docs: list[str], model: CrossEncoder) -> list[tuple[str, float]]:
    if not query or not docs:
        return []
    pairs = [[query, doc] for doc in docs]
    scores = model.predict(pairs)
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [(doc, float(score)) for doc, score in ranked]
