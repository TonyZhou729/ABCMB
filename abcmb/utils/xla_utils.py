import jax
import jax.numpy as jnp
from jax.experimental.layout import Layout, with_layout_constraint
import numpy as np
from jax import vmap, lax
import diffrax

def row_major(x):
    """
    Constrain the array x to a row-major layout.

    Parameters:
    -----------
    x : array
        Array to constrain

    Returns:
    --------
    array
        x, constrained to a row-major layout

    Notes:
    ------
    This fixes a bug in XLA as of JAX 0.12 and will be removed if
    patched upstream.
    """
    return with_layout_constraint(x, Layout(major_to_minor=tuple(range(x.ndim))))
