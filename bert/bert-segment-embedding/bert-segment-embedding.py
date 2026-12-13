import torch

def bert_embeddings(token_ids: torch.Tensor, segment_ids: torch.Tensor,
                    token_embeddings: torch.Tensor, position_embeddings: torch.Tensor,
                    segment_embeddings: torch.Tensor) -> torch.Tensor:
    """
    Returns the BERT input embeddings with shape (B, S, H) and the dtype of token_embeddings.
    """

    print(token_ids.shape)
    print(segment_ids.shape)
    print(token_embeddings.shape)
    print(position_embeddings.shape)
    print(segment_embeddings.shape)

    token_emb = token_embeddings[token_ids]
    
    seq_length = token_ids.shape[1]
    positions = torch.arange(seq_length)
    position_emb = position_embeddings[positions]

    segment_emb = segment_embeddings[segment_ids]

    embeddings = token_emb + position_emb + segment_emb

    return embeddings
    
    pass