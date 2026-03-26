def chunk_text(text: str, max_length: int = 200, overlap: int = 50) -> list[str]:
    if not text:
        return []
    text = " ".join(text.split())
    if max_length <= 0:
        return []
    if overlap < 0:
        overlap = 0

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_length, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(end - overlap, 0)
        if start >= len(text):
            break
    return chunks
