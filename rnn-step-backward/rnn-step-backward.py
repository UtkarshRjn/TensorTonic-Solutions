import numpy as np

def rnn_step_backward(dh: list, cache: list) -> dict:
    """
    Returns a dictionary with dx_t, dh_prev, dW, dU, and db.
    """
    # Write code here

    [x_t, h_prev, h_t, W, U, b] = cache

    dh = np.asarray(dh)
    x_t = np.asarray(x_t)
    h_prev = np.asarray(h_prev)
    h_t = np.asarray(h_t)
    W = np.asarray(W)
    U = np.asarray(U)
    b = np.asarray(b)

    dz = np.multiply(dh , (1 - np.multiply(h_t , h_t)))
    dx_t = np.matmul(W.T , dz)
    dh_prev = np.matmul(U.T , dz)

    db = dz
    dW = np.matmul(dz[:,None], x_t[:,None].T)
    dU = np.matmul(dz[:,None], h_prev[:,None].T)

    return {
        "dx_t": dx_t, 
        "dh_prev": dh_prev, 
        "dW": dW, 
        "dU": dU, 
        "db": db
    }
    
    
    