import math
import numpy as np

def perplexity(prob_distributions: list, actual_tokens: list) -> float:
    """
    Returns the sequence perplexity.
    """
    # Write code here

    prob_distributions = np.asarray(prob_distributions)
    actual_tokens = np.asarray(actual_tokens)
    N = prob_distributions.shape[0]
    
    prob = prob_distributions[np.arange(N), actual_tokens]

    entropy = - np.sum(np.log(prob)) / N
    perplexity = np.exp(entropy)

    return perplexity

    