import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    # Your code here

    if len(seqs) == 0:
        return np.empty((0, 0), dtype=int)
        
    max_length = max(len(row) for row in seqs)

    if max_len is None:
        max_len = max_length
        
    seqs = np.array([
        np.pad(row[:max_len] , (0, max_len - len(row[:max_len])), constant_values=pad_value)
        for row in seqs
    ])

    return seqs.astype(int)