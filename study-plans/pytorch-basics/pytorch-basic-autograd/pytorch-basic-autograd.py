import torch

def compute_gradient(values: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 gradient tensor with the same shape as values.
    """

    x = torch.tensor(values, requires_grad=True)
    y = torch.sum(torch.pow(x,3) + 2 * x)

    y.backward()
    
    return x.grad
