import math

def warmup_cosine_schedule(base_lr: float, warmup_steps: int, total_steps: int) -> list[float]:
    """
    Returns one Python float learning rate per step.
    """

    lrs = []
    lr = base_lr
    for t in range(total_steps):
        if t < warmup_steps:
            lr = base_lr * ((t + 1) / warmup_steps)
        else:
            lr = base_lr * (1 + math.cos( math.pi * ((t - warmup_steps) / (total_steps - warmup_steps))) ) / 2

        lrs.append(lr)
    
    return lrs
