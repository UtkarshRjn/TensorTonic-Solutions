import torch
from torch import nn


class Classifier(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.head = nn.Linear(channels, 2)

    def forward(self, x):
        hidden = torch.relu(self.bn1(self.conv1(x)))
        residual = self.bn2(self.conv2(hidden))
        features = torch.relu(x + residual)
        return self.head(features.mean(dim=(2, 3)))


def train(model, x, labels, lr: float, steps: int) -> list[float]:
    """
    Returns the loss before each update.
    """
    layers = [model.conv1, model.bn1, model.conv2, model.bn2, model.head]
    params = [p for layer in layers for p in layer.parameters()]
    optimizer = torch.optim.SGD(params, lr=lr)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x), labels)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses
