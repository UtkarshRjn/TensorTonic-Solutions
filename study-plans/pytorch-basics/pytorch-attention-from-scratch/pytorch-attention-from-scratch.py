import torch

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 attention tensor of shape (batch, seq_q, d_v).
    """

    d_k = Q.shape[-1]

    S = Q @ K.transpose(-2,-1)
    O = torch.softmax(S / math.sqrt(d_k), dim=-1) @ V

    
    return O
    