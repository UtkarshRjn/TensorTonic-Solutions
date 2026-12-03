import math

def he_initialization(W: list, fan_in: int) -> list:
    """
    Returns the weights mapped to the He uniform range.
    """
    # Write code here

    W = np.asarray(W)
    L = math.sqrt(6 / fan_in)
    
    W = W * 2 * L - L

    return W