import torch
import torch.nn as nn

def train_with_scheduler(model: nn.Module, dataloader: torch.utils.data.DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.StepLR, num_epochs: int) -> dict:
    """
    Returns losses and lrs as lists of Python floats in a dictionary.
    """

    model.train()
    losses = []
    lrs = []
    for epoch in range(num_epochs):
        total_loss = 0
        for X, y in dataloader:

            out = model(X)
            loss = criterion(out, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        total_loss /= len(dataloader)
        losses.append(total_loss)

        lr = scheduler.get_last_lr()[0]
        lrs.append(lr)
        
        scheduler.step()
        

    return {
        "losses": losses,
        "lrs": lrs
    }
        
