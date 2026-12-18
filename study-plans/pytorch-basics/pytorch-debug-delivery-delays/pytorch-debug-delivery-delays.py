import torch

def calculate_delays(actual_times: torch.Tensor, promised_times: torch.Tensor) -> torch.Tensor:
    """
    Returns one delay in minutes for each order.
    """
    
    promised_times = promised_times.unsqueeze(dim=-1)
    differences = actual_times - promised_times
    delays = torch.maximum(differences, torch.tensor(0))
    return delays

    