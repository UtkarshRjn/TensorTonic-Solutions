import torch
import torch.nn as nn

def train_with_early_stopping(model: nn.Module, train_loader: torch.utils.data.DataLoader, val_loader: torch.utils.data.DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, max_epochs: int, patience: int) -> dict:
    """
    Returns train_losses and val_losses as float lists, and stopped_epoch as an int.
    """
    
    train_losses = []
    val_losses = []
    stopped_epoch = 0
    val_loss_min = float("inf")
    
    patience_cnt = 0
    for epoch in range(max_epochs):

        stopped_epoch = epoch + 1
        
        train_loss_epc = []
        model.train()        
        for X, y in train_loader:
            
            out = model(X)
            loss = criterion(out, y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss_epc.append(loss.item())

        train_loss_epc = torch.tensor(train_loss_epc, dtype=torch.float64)
        train_loss_epc = torch.mean(train_loss_epc).item()
        train_losses.append(train_loss_epc)

        
        model.eval()
        val_loss_epc = []
        for X, y in val_loader:
            with torch.no_grad():
                out = model(X)
                loss = criterion(out, y)
    
                val_loss_epc.append(loss.item())

        val_loss_epc = torch.tensor(val_loss_epc, dtype=torch.float64)
        val_loss_epc = torch.mean(val_loss_epc).item()

        if val_loss_epc >= val_loss_min:
            patience_cnt += 1
        else:
            patience_cnt = 0

        val_loss_min = min(val_loss_min , val_loss_epc)
        val_losses.append(val_loss_epc)
        
        if patience_cnt == patience:
            break

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "stopped_epoch": stopped_epoch
    }
