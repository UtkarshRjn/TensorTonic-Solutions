import torch

def softmax(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 probability tensor with the same shape as logits.
    """
    
    max_vals = torch.max(logits, dim=-1, keepdim=True).values
    zj = torch.exp(logits - max_vals)
    Sum = torch.sum(zj, dim=-1, keepdim=True)
    pj = zj / Sum
    
    return pj