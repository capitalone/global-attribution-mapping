"""
Blockwise pairwise distances for dask arrays.

Small local replacement for ``dask_ml.metrics.pairwise.pairwise_distances`` so that
GAM does not need dask-ml (and the distributed/tornado stack it pulls in).
"""

from sklearn.metrics import pairwise_distances as sklearn_pairwise_distances


def dask_pairwise_distances(X, Y, metric="euclidean", **kwargs):
    """Lazily computes the distance matrix between a dask array and a numpy array

    Args:
        X (dask.array): shape (n_samples_x, n_features), chunked along the first axis
        Y (numpy.ndarray): shape (n_samples_y, n_features), held in memory
        metric (str or callable): passed through to sklearn's pairwise_distances
        **kwargs: additional arguments for sklearn's pairwise_distances

    Returns:
        dask.array: distance matrix of shape (n_samples_x, n_samples_y)
    """
    if hasattr(Y, "dask"):
        raise TypeError("`Y` must be a numpy array")
    chunks = (X.chunks[0], (len(Y),))
    return X.map_blocks(
        sklearn_pairwise_distances, Y, dtype=float, chunks=chunks, metric=metric, **kwargs
    )
