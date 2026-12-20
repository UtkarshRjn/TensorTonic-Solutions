import torch

def batch_norm(X: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as X.
    """

    mean = torch.mean(X, dim=0)
    sigma = torch.mean((X - mean)**2, dim=0) # (N,D) - (D,) => (D,)

    Y = gamma * ((X - mean) / torch.sqrt(sigma + eps)) + beta

    return Y
