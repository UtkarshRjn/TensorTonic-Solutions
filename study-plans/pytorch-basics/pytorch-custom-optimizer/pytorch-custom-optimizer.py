import torch

class CustomSGD(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.01, momentum: float = 0.0):

        defaults = {
            "lr": lr,
            "momentum": momentum
        }

        super().__init__(params, defaults)
        
    @torch.no_grad()
    def step(self, closure=None):
        """
        Returns the closure loss when provided, otherwise None.
        """

        loss = None
        if closure:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]

            for p in group["params"]:

                if p.grad is None:
                    continue

                if "v" not in self.state[p]:
                    self.state[p]["v"] = torch.zeros_like(p)
                
                v_new = momentum * self.state[p]["v"] + p.grad
                p.sub_(lr * v_new)

                self.state[p]["v"] = v_new

        return loss