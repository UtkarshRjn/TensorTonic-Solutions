import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()

        self.W_q = nn.Parameter(torch.randn(d_model, d_model))
        self.W_k = nn.Parameter(torch.randn(d_model, d_model))
        self.W_v = nn.Parameter(torch.randn(d_model, d_model))
        self.W_o = nn.Parameter(torch.randn(d_model, d_model))

        self.d_model = d_model
        self.num_heads = num_heads

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 tensor of shape (batch, seq_len, d_model).
        """

        d_k = int(self.d_model / self.num_heads)

        Q = Q @ self.W_q # (batch, seq_len, d_model)
        K = K @ self.W_k # (batch, seq_len, d_model)
        V = V @ self.W_v # (batch, seq_len, d_model)

        (batch, seq_len, d_model) = Q.shape

        Q = Q.reshape((batch, seq_len, self.num_heads, d_k)).permute((0,2,1,3))
        K = K.reshape((batch, seq_len, self.num_heads, d_k)).permute((0,2,1,3))
        V = V.reshape((batch, seq_len, self.num_heads, d_k)).permute((0,2,1,3))

        H = torch.softmax( (Q @ K.transpose(-2,-1)) / math.sqrt(d_k), dim=-1) @ V
        H = H.permute((0,2,1,3)).reshape(batch, seq_len, self.d_model)
        
        Y = H @ self.W_o

        return Y
