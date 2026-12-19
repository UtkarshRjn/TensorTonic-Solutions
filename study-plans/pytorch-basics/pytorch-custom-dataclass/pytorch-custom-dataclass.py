import torch
from torch.utils.data import Dataset

class CSVDataset(Dataset):
    def __init__(self, data: list, label_col: int):

        self.data = torch.tensor(data, dtype=torch.float32)
        self.size = self.data.shape[0]
        
        self.label = self.data[torch.arange(self.size),label_col]
        self.feature = torch.cat(
            (self.data[:, :label_col], self.data[:, label_col+1:]),
            dim=1
        )


    def __len__(self) -> int:
        """
        Returns the number of rows.
        """
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (features, label) as float32 tensors of shapes (D,) and (1,).
        """

        return (self.feature[idx], self.label[idx].unsqueeze(0))
