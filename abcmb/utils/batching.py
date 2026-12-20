import re
import warnings

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from .type_helpers import _to_float


def make_shardfn(shard=True, axis=0):
    """
    Make a sharding function that places every array of a pytree on all
    visible GPUs.

    Parameters:
    -----------
    shard: bool, optional
        True splits the arrays across the visible GPUs when there is more than one
        (with a single GPU, or none, nothing is split); False keeps everything on one
        device.  Defaults to True.
    axis: int, optional
         Batch axis of the arrays.  Defaults to 0.

    Returns:
    --------
    tuple (callable, int)
        (shardfn, n_dev). shardfn places every array of a pytree on all visible
        GPUs, split along its batch axis; shardfn is None if not sharding.
        n_dev is the number of GPUs visible to ABCMB.
    """
    try:
        gpus = jax.devices('gpu')
    except Exception:
        gpus = []
    if not shard or len(gpus) < 2:
        return None, len(gpus)
    mesh = Mesh(np.asarray(gpus), axis_names=('batch',))
    split = NamedSharding(mesh, PartitionSpec(*([None] * axis), 'batch'))
    replicated = NamedSharding(mesh, PartitionSpec())
    def shardfn(tree):
        return jax.tree_util.tree_map(
            lambda x: jax.device_put(x, split if x.ndim > axis else replicated) if eqx.is_array(x) else x, tree)
    return shardfn, len(gpus)


def stack_batch(params_list, params_dots=None, shard=True):
    """
    Stack per-cosmology parameter dicts, and optionally tangent directions, along
    a leading batch axis for the different stages of computation.

    If sharding, the batch is padded to a multiple of the device count by repeating
    the last cosmology (ABCMB callers drop this padding from their output).

    Parameters:
    -----------
    params_list : list of dict
        Cosmological parameters (including derived parameters), one dict per cosmology
    params_dots : list of dict or None, optional
        One dict per tangent direction: tangents of entries in params_list, each a scalar
        or an array with a leading axis over the number of cosmologies evaluated in 
        parallel.  Missing entries are 0--defaults to None (no directions).
    shard : bool, optional
        As in make_shardfn: True splits the cosmologies across the visible GPUs when
        there is more than one; False keeps everything on one device.  Defaults to True.

    Returns:
    --------
    tuple
        (params_stack, params_dot_out, shardfn, dir_shardfn, n_dev):
        params_stack : dict, a single dict with a leading batch axis
        params_dot_out : dict or None, tangents with a leading direction axis, followed by 
            the batch axis.  None if no directions are provided.
        shardfn, dir_shardfn : callable or None, sharding function for cosmologies 
            (axis 0) and tangents (axis 1), respectively.  None when not sharding.  
            dir_shardfn is None if no directions are provided.
        n_dev : int, number of visible GPUs.
    """
    num_cosmologies = len(params_list)
    shardfn, n_dev = make_shardfn(shard)
    pad = (-num_cosmologies) % n_dev if shardfn is not None else 0

    if pad:
        warnings.warn(f"{num_cosmologies} cosmologies on {n_dev} GPUs: the batch is padded to "
                      f"{num_cosmologies + pad} to split it across the GPUs, and the outputs, trimmed back "
                      f"to {num_cosmologies}, are held as a full copy on every GPU.  Pass a multiple of "
                      f"{n_dev} cosmologies to avoid the extra computation and memory.", stacklevel=3)

    params_stack = _to_float(jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *(list(params_list) + [params_list[-1]] * pad)))

    params_dot_out = None
    dir_shardfn = None
    if params_dots is not None: # broadcast, pad, stack
        def tangent(d):
            t = {k: jnp.broadcast_to(jnp.asarray(0. if d.get(k) is None else d[k], v.dtype), (num_cosmologies,)+v.shape[1:])
                for k, v in params_stack.items()}
            return jax.tree_util.tree_map(lambda x: jnp.concatenate([x, jnp.repeat(x[-1:], pad, axis=0)]), t)
        params_dot_out = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *[tangent(d) for d in params_dots])
    if shardfn is not None:
        params_stack = shardfn(params_stack)
        if params_dot_out is not None:
            dir_shardfn = make_shardfn(shard, axis=1)[0]
            params_dot_out = dir_shardfn(params_dot_out)
    return params_stack, params_dot_out, shardfn, dir_shardfn, n_dev

@eqx.filter_jit
def jvp_stage(fn, primals, tangents=None):
    """
    Evaluate fn(*primals) and, given tangent directions, its forward-mode derivative 
    along a stack of directions.

    Parameters:
    -----------
    fn : callable
        Pipeline stage
    primals : tuple of pytrees
        Inputs of fn; their inexact-array (e.g. floats) leaves are differentiated
    tangents : tuple of pytrees or None, optional
        Tangents of the inexact-array leaves of primals, each with a leading direction 
        axis.  Defaults to None: fn is simply evaluated, no tangents are returned.

    Returns:
    --------
    tuple
        (fn(*primals), tangent of its inexact-array leaves with a leading direction 
            axis, or None without tangents)

    Notes:
    ------
    fn cannot be a lambda; fn must literally be the same callable from call to call
    (a function, a method of a Module, or an eqx.Partial of these), or else it will
    recompile on each call.
    """
    if tangents is None:
        return fn(*primals), None
    # the staging has to run inside jit, otherwise jvp/vmap of eager computation 
    # rewrites so many programs that it fills the LRU cache and you have to 
    # run a second time to save all of the outputs of the perturbations call
    diffs, statics = zip(*(eqx.partition(p, eqx.is_inexact_array) for p in primals))
    f = lambda *ds: fn(*(eqx.combine(d, s) for d, s in zip(ds, statics)))
    out, out_dot = jax.vmap(lambda *ts: jax.jvp(f, diffs, ts), out_axes=(None, 0))(*tangents)
    return out, eqx.filter(out_dot, eqx.is_inexact_array)

def jvp_stage_chunked(fn, primals, tangents, chunk=None, shardfn=None, dir_shardfn=None):
    """
    jvp_stage over consecutive chunks of the batch axis, with the outputs
    concatenated, to bound the memory of a stage that is independent per
    cosmology.

    Parameters:
    -----------
    fn : callable
        Pipeline stage, batched over the leading axis of its inputs
    primals : tuple of pytrees
        Inputs of fn; every array with a leading batch axis
    tangents : tuple of pytrees
        Tangents of the inexact-array leaves of primals, with a leading direction
        axis followed by the batch axis
    chunk : int or None, optional
        Batch entries per call of fn. A shorter last chunk is padded by repeating
        its last entry , so every call has the same shape and fn compiles once.  
        Defaults to None (the whole batch at once).
    shardfn, dir_shardfn : callable or None, optional
        As returned by stack_batch, applied to each chunk of primals and tangents.
        Defaults to None (no sharding).

    Returns:
    --------
    tuple
        (out, out_dot) as from jvp_stage, concatenated over the chunks
    """
    n = next(x.shape[0] for x in jax.tree_util.tree_leaves(primals) if eqx.is_array(x) and x.ndim > 0)
    chunk = n if chunk is None else chunk
    pad = (-n) % chunk
    parts = []
    # re-shard across all GPUs according to chunk
    for s in range(0, n, chunk):
        prim = jax.tree_util.tree_map(lambda x: x[s:s + chunk] if eqx.is_array(x) and x.ndim > 0 else x, primals)
        tang = jax.tree_util.tree_map(lambda x: x[:, s:s + chunk] if eqx.is_array(x) and x.ndim > 1 else x, tangents)
        if s + chunk > n:
            prim = jax.tree_util.tree_map(lambda x: jnp.concatenate([x, jnp.repeat(x[-1:], pad, axis=0)])
                                          if eqx.is_array(x) and x.ndim > 0 else x, prim)
            tang = jax.tree_util.tree_map(lambda x: jnp.concatenate([x, jnp.repeat(x[:, -1:], pad, axis=1)], axis=1)
                                          if eqx.is_array(x) and x.ndim > 1 else x, tang)
        if shardfn is not None:
            prim, tang = shardfn(prim), dir_shardfn(tang)
        parts.append(jvp_stage(fn, prim, tang))
    out = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs)[:n], *[p for p, _ in parts])
    out_dot = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=1)[:, :n], *[d for _, d in parts])
    return out, out_dot

def equal_chunk(n, per_device, n_dev=1):
    """
    Utility to compute chunk size that splits n entries into chunks of equal size.

    Parameters:
    -----------
    n : int
        Number of entries, a multiple of n_dev
    per_device : int or None
        Largest number of entries per device in one chunk
    n_dev : int, optional
        Number of devices the entries are split across.  Defaults to 1.

    Returns:
    --------
    int or None
        A multiple of n_dev, at most per_device * n_dev and n, for the fewest chunks of
        equal size, so that padding the last chunk adds less than one entry per device
        and chunk.  None if per_device is None.
    """
    if per_device is None:
        return None
    per = n // n_dev
    n_chunks = -(-per // per_device)
    return -(-per // n_chunks) * n_dev


def xla_safe_chunk(per_device, n_points):
    """
    Batch entries per device in one call of a stage that interpolates n_points points per
    entry, lowered where jax < 0.12.1 would return wrong results.

    Up to jax 0.12.0, XLA can compute the batch index of a gather fused into a transpose in
    32 bits scaled by the tile width, which wraps once the batch holds more than 2^27
    interpolated points, so that later entries silently read other entries' data (fixed in
    jax 0.12.1).  Below 2^27 points per call this cannot happen.  This is a fix for this
    issue.

    Parameters:
    -----------
    per_device : int or None
        Requested batch entries per device in one call; None for the whole batch
    n_points : int
        Points interpolated per batch entry, times the number of tangent directions

    Returns:
    --------
    int or None
        per_device, or the largest safe value (with a warning) if per_device is None or
        larger under jax < 0.12.1
    """
    version = tuple(int(v) for v in re.match(r"(\d+)\.(\d+)\.(\d+)", jax.__version__).groups())
    if version >= (0, 12, 1):
        return per_device
    cap = max(1, (2**27 - 1) // n_points)
    if per_device is None or per_device > cap:
        warnings.warn(f"spectra_chunk lowered from {per_device} to {cap} per device: jax {jax.__version__} "
                      "returns wrong results for larger chunks here (XLA index overflow, fixed in jax 0.12.1).")
        return cap
    return per_device


def drop_primordial(params, params_dot, keys):
    """
    Params inputs to the stages before the spectrum stage, stripped of parameters that 
    only enter the spectrum stage (e.g. the primordial amplitude and tilt in LCDM).

    Parameters:
    -----------
    params : dict
        Stacked cosmological parameters
    params_dot : dict
        Tangents of params, each with a leading direction axis
    keys : tuple of str
        Parameters read by the spectrum stage only

    Returns:
    --------
    tuple
        (params without keys, their tangents along the active directions only,
        active: numpy bool array with one entry per direction)
    """
    rest = {k: v for k, v in params.items() if k not in keys}
    rest_dot = {k: v for k, v in params_dot.items() if k not in keys}
    # bool mask to see if direction i has nonzero tangent in parameter p for any cosmology in the batch
    moving = [jnp.any(t.reshape(t.shape[0], -1) != 0, axis=1) for t in jax.tree_util.tree_leaves(rest_dot)]
    active = np.asarray(jnp.any(jnp.stack(moving), axis=0)) # active.any() == True only if remaining params_dot 
                                                            # has at least one nonzero direction
    idx = np.flatnonzero(active) # turn e.g. [T, F, T, T] into [0, 2, 3] to get indices of nonzero directions
    return rest, jax.tree_util.tree_map(lambda t: t[idx], rest_dot), active

def pad_directions(out_dot, active):
    """
    Padded dict of tangents along all directions, given tangents along the 
    active ones, and padded with zeros elsewhere.

    Parameters:
    -----------
    out_dot : pytree
        Tangents with a leading axis over the active directions
    active : numpy array of bool
        One entry per direction

    Returns:
    --------
    pytree
        out_dot with a leading axis over all directions
    """
    idx = np.flatnonzero(active)
    # make an array of shape (n_dirs, ...), where ... is whatever the entry had after the direction axis
    # then fill in nonzero entries
    return jax.tree_util.tree_map(lambda t: jnp.zeros((len(active),) + t.shape[1:], t.dtype).at[idx].set(t), out_dot)