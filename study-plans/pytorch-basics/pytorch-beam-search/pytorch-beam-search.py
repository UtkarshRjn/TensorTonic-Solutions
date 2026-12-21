import torch

def beam_search(log_probs_fn, start_token: int, end_token: int, beam_width: int, max_len: int) -> list[int]:
    """
    Returns token IDs including the start token but excluding a terminal end token.
    """

    # beam_width x seq_len -> beam_width x vocab -> seq_len+=1

    if start_token == end_token:
            return []

    # Each beam contains a sequence and its cumulative score
    tokens = [[start_token]]
    scores = torch.tensor([0.0])

    completed = []

    for _ in range(max_len):

        candidates = []

        # Expand every unfinished beam
        for j, seq in enumerate(tokens):

            log_probs = log_probs_fn(seq)

            for tok, log_prob in enumerate(log_probs):
                new_seq = seq + [tok]
                new_score = scores[j].item() + float(log_prob)

                candidates.append((new_seq, new_score))

        if not candidates:
            break

        # Stable sorting preserves:
        # 1. Previous beam order
        # 2. Smaller token ID
        candidates.sort(key=lambda x: x[1], reverse=True)

        # Select globally best beam_width extensions
        selected = candidates[:beam_width]

        new_tokens = []
        new_scores = []

        # Only selected EOS extensions become completed
        for seq, score in selected:

            if seq[-1] == end_token:
                completed.append((seq, score))
            else:
                new_tokens.append(seq)
                new_scores.append(score)

        tokens = new_tokens
        scores = torch.tensor(new_scores, dtype=torch.float64)

        if not tokens:
            break

    # Completed sequences come first, so they win final ties.
    # Their insertion order preserves earliest completion
    # and within-round selection order.
    final_candidates = completed + [
        (seq, scores[j].item())
        for j, seq in enumerate(tokens)
    ]

    if not final_candidates:
        return [start_token]

    best_seq, _ = max(final_candidates, key=lambda x: x[1])

    # Exclude terminal EOS
    if best_seq[-1] == end_token:
        best_seq = best_seq[:-1]

    return best_seq

