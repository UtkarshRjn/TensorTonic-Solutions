import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

def create_balanced_loader(features: torch.Tensor, labels: torch.Tensor, batch_size: int) -> DataLoader:
    """
    Returns a DataLoader with inverse-frequency sampling and replacement.
    """

    wt = {}
    dataset = TensorDataset(features, labels)

    for feature, label in dataset:
        lb = label.item()
        if lb in wt:
            wt[lb] += 1
        else:
            wt[lb] = 1

    weights = []
    for i in range(0,len(labels)):
        weights.append(1.0 / wt[labels[i].item()])
    
    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=features.shape[0]
    )
    
    dataloader = DataLoader(dataset=dataset, batch_size=batch_size, sampler=sampler)

    return dataloader