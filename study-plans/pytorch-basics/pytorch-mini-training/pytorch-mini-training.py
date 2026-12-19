import torch
import torch.nn as nn

def train_epoch(model: nn.Module, dataloader: torch.utils.data.DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer) -> float:
    """
    Returns the mean batch loss as a Python float.
    """

    model.train()
    losses = []
    for X_batch, y_batch in dataloader:

        out = model(X_batch)
        loss = criterion(out, y_batch)

        optimizer.zero_grad()

        loss.backward()
        optimizer.step()
        model.zero_grad()

        losses.append(loss.item())

    losses = torch.tensor(losses)
    mean_loss = torch.mean(losses)
    
    return mean_loss.item()
    
