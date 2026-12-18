import torch

def activate(x: torch.Tensor, method: str = "relu") -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as x.
    """
    
    if method == "relu":
        return torch.maximum(x, torch.tensor(0))
    elif method == "sigmoid":
        return 1 / (1 + torch.exp(-x))
    elif method == "tanh":
        exp_term = torch.exp(-2 * torch.abs(x))
        return torch.sign(x) * (1 - exp_term) / (1 + exp_term)
    elif method == "leaky_relu":
        return torch.where(x > 0, x , 0.01 * x)

    
    