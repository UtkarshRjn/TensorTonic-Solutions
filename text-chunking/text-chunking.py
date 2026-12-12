import numpy as np

def text_chunking(tokens: list, chunk_size: int, overlap: int) -> list:
    """
    Returns fixed-size token chunks with the requested overlap.
    """
    # Write code here

    if len(tokens) == 0:
        return []
    
    if chunk_size > len(tokens):
        return [tokens]

    step = chunk_size - overlap
    tokens = np.asarray(tokens)

    chunks = []

    for i in range(0, len(tokens) - chunk_size + 1, step):
        chunks.append(tokens[i:i + chunk_size])

    return chunks
    