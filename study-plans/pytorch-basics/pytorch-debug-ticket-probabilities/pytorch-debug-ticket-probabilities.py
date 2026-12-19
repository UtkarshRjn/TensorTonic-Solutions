import torch

def ticket_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns department probabilities for each ticket.
    """
    maximum = torch.max(logits, dim=-1).values
    weights = torch.exp(logits - maximum.unsqueeze(-1))
    totals = weights.sum(dim=-1, keepdim=True)
    return weights / totals
