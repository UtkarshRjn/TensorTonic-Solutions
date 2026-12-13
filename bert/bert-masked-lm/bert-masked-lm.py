import torch

def apply_mlm_mask(token_ids: torch.Tensor, mask_positions: torch.Tensor,
                   replace_probs: torch.Tensor, random_tokens: torch.Tensor,
                   mask_token_id: int = 103) -> dict:
    """
    Returns masked_ids and labels as int64 tensors with the shape of token_ids in a dictionary.
    """

    x = torch.where((replace_probs < 0.9) & mask_positions, random_tokens, token_ids)
    x = torch.where((replace_probs < 0.8) & mask_positions, mask_token_id, x)

    labels = torch.where(mask_positions , token_ids, -100)
    
    return {
        "masked_ids": x,
        "labels": labels
    }
    
