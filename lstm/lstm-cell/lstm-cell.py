import torch

def lstm_cell(x_t: torch.Tensor, h_prev: torch.Tensor, C_prev: torch.Tensor,
              W_f: torch.Tensor, W_i: torch.Tensor, W_c: torch.Tensor, W_o: torch.Tensor,
              b_f: torch.Tensor, b_i: torch.Tensor, b_c: torch.Tensor, b_o: torch.Tensor) -> dict:
    """
    Returns a dictionary with hidden_state and cell_state, both with the shape of h_prev and the dtype of x_t.
    """

    joined = torch.concat([h_prev, x_t], dim=-1)
    f_t = torch.sigmoid(joined @ W_f.T + b_f)
    i_t = torch.sigmoid(joined @ W_i.T + b_i)

    C_tilde =  torch.tanh(joined @ W_c.T + b_c)
    C_t = f_t * C_prev + i_t * C_tilde
    o_t =  torch.sigmoid(joined @ W_o.T + b_o)
    h_t = o_t * torch.tanh(C_t)

    return {
        "cell_state": C_t,
        "hidden_state": h_t
    }
    
