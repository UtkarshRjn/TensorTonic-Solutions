import torch

def rnn_forward(X: torch.Tensor, h_0: torch.Tensor, W_xh: torch.Tensor,
                W_hh: torch.Tensor, b_h: torch.Tensor) -> dict:
    """
    Returns a dictionary with hidden_states of shape (N, T, H) and final_hidden_state of shape (N, H), both with the dtype of X.
    """

    T = X.shape[1]

    h_t = torch.tanh(X[:,0,:] @ W_xh.T + h_0 @ W_hh.T + b_h)
    hidden_states = h_t.unsqueeze(1)
    h_prev = h_t
    
    for t in range(1,T):
        h_t = torch.tanh(X[:,t,:] @ W_xh.T + h_prev @ W_hh.T + b_h)
        hidden_states = torch.concat([hidden_states, h_t.unsqueeze(1)], dim=1)
        h_prev = h_t

    return {"hidden_states": hidden_states, "final_hidden_state": h_t}
