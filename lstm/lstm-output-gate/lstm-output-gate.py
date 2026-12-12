import torch

def output_gate(h_prev: torch.Tensor, x_t: torch.Tensor, C_t: torch.Tensor,
                W_o: torch.Tensor, b_o: torch.Tensor) -> dict:
    """
    Returns a dictionary with output_gate and hidden_state, both with the shape and dtype of h_prev.
    """

    joined = torch.concat([h_prev, x_t], dim=-1)
    o_t = torch.sigmoid(joined @ W_o.T + b_o)

    h_t = o_t * torch.tanh(C_t)

    return {"output_gate": o_t, "hidden_state": h_t}