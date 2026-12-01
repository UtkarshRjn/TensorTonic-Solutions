import numpy as np

def knn_distance(X_train: list, X_test: list, k: int) -> np.ndarray:
    """
    Returns a NumPy array with shape (n_test, k).
    """
    # Write code here

    X_train = np.asarray(X_train)
    X_test = np.asarray(X_test)

    if X_train.ndim == 1:
        X_train = X_train.reshape(-1, 1)

    if X_test.ndim == 1:
        X_test = X_test.reshape(-1, 1)

    # Calculate pairwise Euclidean distances
    diff = X_test[:, np.newaxis, :] - X_train[np.newaxis, :, :]

    distance = np.sqrt(np.sum(diff ** 2, axis=2))

    # Get indices sorted by distance
    indices = np.argsort(distance, axis=1)
    nearest_neighbors = indices[:, :k]

    # Select k nearest neighbors
    k_actual = min(k, X_train.shape[0])
    result = indices[:, :k_actual]

    # Pad with -1 if k exceeds training samples
    if k > k_actual:
        result = np.pad(
            result,
            ((0, 0), (0, k - k_actual)),
            constant_values=-1
        )

    return result.astype(int)

    
    
    