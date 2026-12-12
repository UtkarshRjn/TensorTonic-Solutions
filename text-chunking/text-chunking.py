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

    step_size = chunk_size - overlap

    tokens = np.asarray(tokens)

    windows =  np.lib.stride_tricks.sliding_window_view(tokens, chunk_size)

    chunks = windows[::step_size]

    return chunks
    