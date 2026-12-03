import numpy as np

def batch_norm_forward(x: list, gamma: list, beta: list, eps: float = 1e-5) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """

    x = np.asarray(x)
    gamma = np.asarray(gamma)
    beta = np.asarray(beta)

    if x.ndim == 4:
        mu = np.mean(x, axis=(0,2,3), keepdims=True)
        sigma = np.mean((x - mu) * (x - mu), axis=(0,2,3), keepdims=True)
        gamma = gamma.reshape(1,-1,1,1)
        beta = beta.reshape(1,-1,1,1)
    elif x.ndim == 2:
        mu = np.mean(x, axis=0, keepdims=True)
        sigma = np.mean((x - mu) * (x - mu), axis=0, keepdims=True)
        gamma = gamma.reshape(1,-1)
        beta = beta.reshape(1,-1)
    
    x = (x - mu) / np.sqrt(sigma + eps)
    y = gamma * x + beta
    
    return y