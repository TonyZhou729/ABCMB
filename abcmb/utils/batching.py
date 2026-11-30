import numpy as np
import jax
import equinox as eqx
from jax.sharding import Mesh, NamedSharding, PartitionSpec


def make_shardfn(shard=True):
    """
    Make a sharding function that places every array of a pytree on all
    visible GPUs.

    Parameters:
    -----------
    shard: bool, optional
        True splits the arrays across the visible GPUs when there is more than one
        (with a single GPU, or none, nothing is split); False keeps everything on one
        device.  Defaults to True.

    Returns:
    --------
    tuple (callable, int)
        (shardfn, n_dev). shardfn places every array of a pytree on all visible
        GPUs, split along its leading (batch) axis; shardfn is None if not sharding.
        n_dev is the number of GPUs visible to ABCMB.
    """
    try:
        gpus = jax.devices('gpu')
    except Exception:
        gpus = []
    if not shard or len(gpus) < 2:
        return None, len(gpus)
    mesh = Mesh(np.asarray(gpus), axis_names=('batch',))
    split, replicated = NamedSharding(mesh, PartitionSpec('batch')), NamedSharding(mesh, PartitionSpec())

    def shardfn(tree):
        return jax.tree_util.tree_map(
            lambda x: jax.device_put(x, split if x.ndim >= 1 else replicated) if eqx.is_array(x) else x, tree)
    return shardfn, len(gpus)
