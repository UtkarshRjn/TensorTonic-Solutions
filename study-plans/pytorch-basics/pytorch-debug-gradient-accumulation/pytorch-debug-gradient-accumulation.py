import torch
from torch import nn


def train_epoch(model, loader, optimizer, loss_fn, accumulation_steps: int) -> float:
    """
    Returns the mean batch loss after training for one epoch.
    """
    model.train()
    optimizer.zero_grad()
    total_loss = 0.0
    for index, (features, labels) in enumerate(loader, start=1):
        logits = model(features)
        loss = loss_fn(logits, labels)
        total_loss += loss.item()

        loss = loss / accumulation_steps
        loss.backward()
        if index % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
    
    return total_loss / len(loader)
