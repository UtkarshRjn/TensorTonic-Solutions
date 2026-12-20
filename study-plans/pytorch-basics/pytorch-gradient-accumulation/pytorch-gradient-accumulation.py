import torch

def gradient_accumulation(w_init: torch.Tensor, micro_batches: list, lr: float, accum_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (final_weights, last_mean_gradient) as float32 tensors.
    """

    for i in range(0,len(micro_batches),accum_steps):
        group = micro_batches[i : i + accum_steps]

        w_init.requires_grad_(True)
        for X, t in group:
            L = (w_init.T @ X - t)**2
            L.backward()

        mean_grad = w_init.grad / accum_steps
        
        w_init.grad = None
        w_init.requires_grad_(False)
        
        w_init = w_init - lr * mean_grad
    
    return (w_init, mean_grad)
