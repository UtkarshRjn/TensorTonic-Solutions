import torch

def initialize_weights(fan_in: int, fan_out: int, method: str) -> torch.Tensor:
    """
    Returns a float32 weight tensor with shape (fan_out, fan_in).
    """

    v_xavier = 2.0 / (fan_in + fan_out)
    v_he = 2.0 / fan_in

    v_xavier = torch.tensor(v_xavier)
    v_he = torch.tensor(v_he)

    if method == "xavier_uniform":
        b = torch.sqrt(3 * v_xavier)
        weights = b * (2 * torch.rand((fan_out, fan_in)) - 1)
    elif method == "he_uniform":
        b = torch.sqrt(3 * v_he)
        weights = b * (2 * torch.rand((fan_out, fan_in)) - 1)
    elif method == "xavier_normal":
        b = torch.sqrt(v_xavier)
        weights = b * torch.randn((fan_out, fan_in))
    elif method == "he_normal":
        b = torch.sqrt(v_he)
        weights = b * torch.randn((fan_out, fan_in))
    
    return weights 
    
