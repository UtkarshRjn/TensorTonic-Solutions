import torch
from torch import nn


def validate(model, batches) -> torch.Tensor:
    """
    Returns the concatenated validation predictions.
    """

    to_train = model.training
    
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in batches:
            predictions.append(model(batch))

    if to_train:
        model.train()
    
    return torch.cat(predictions)
