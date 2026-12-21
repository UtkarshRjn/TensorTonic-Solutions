import torch


def attention(q, k, v, heads: int) -> torch.Tensor:
    """
    Returns the concatenated attention outputs at each position.
    """
    batch, tokens, width = q.shape
    depth = width // heads

    def split(x):
        return x.reshape(batch, tokens, heads, depth).transpose(1,2)

    queries, keys, values = map(split, (q, k, v))
    scores = (queries @ keys.transpose(-2, -1)) / (depth ** 0.5)
    future = torch.ones(tokens, tokens, device=q.device, dtype=torch.bool).triu(1)
    weights = scores.masked_fill(future, -float("inf")).softmax(dim=-1)
    context = weights @ values
    return context.transpose(1, 2).reshape(batch, tokens, width)
