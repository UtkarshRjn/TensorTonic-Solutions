import torch

def compute_loss(pred: torch.Tensor, target: torch.Tensor, method: str, delta: float = 1.0) -> torch.Tensor:
    """
    Returns a scalar float32 loss tensor connected to pred.
    """

    if method == "mse":
        
        return torch.mean((pred - target)**2)
    
    elif method == "cross_entropy":

        target_logits = pred[torch.arange(pred.shape[0]), target] # (N,C)
        Max = torch.max(pred, dim=-1).values # (N,)
        loss = torch.log(torch.sum(torch.exp(pred - Max.unsqueeze(-1)), dim=-1)) - target_logits + Max
        
        return torch.mean(loss)
        
    elif method == "huber":

        a = pred - target
        loss = torch.where(torch.abs(a) > delta, delta*(torch.abs(a) - (delta / 2)) , (a ** 2) / 2)

        return torch.mean(loss)

    