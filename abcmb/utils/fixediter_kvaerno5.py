from typing import ClassVar

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def jacobian_structure(pattern, block=8):
    """
    Given a measured Jacobian pattern, find structure for structured_inverse.

    Identifies hubs (variables with a nonzero off the tridiagonal in their row
    or column), runs of tridiagonal blocks, and separator variables between
    runs of size `block` that will be treated as hubs to ensure no nonzero 
    components off the diagonal (but within the tridiagonal) are lost.

    Parameters:
    -----------
    pattern : array
        Boolean (n, n) sparsity pattern of the Jacobian
    block : int, optional
        Largest block size.  Defaults to 8.

    Returns:
    --------
    (hubs, blocks) : (tuple, tuple)
        Hub indices, and each block's indices padded with n to length
        `block` (nested tuples, so hashable)
    """
    nz = np.asarray(pattern, dtype=bool)
    n = len(nz)
    off = nz & ~np.eye(n, dtype=bool)
    far = off & (np.abs(np.subtract.outer(np.arange(n), np.arange(n))) != 1)
    hub = set(np.nonzero(far.any(0) | far.any(1))[0].tolist())
    blocks, cur = [], []
    for i in range(n):
        if i in hub or len(cur) == block:
            hub.add(i)
            if cur:
                blocks.append(cur)
            cur = []
        else:
            cur.append(i)
    if cur:
        blocks.append(cur)
    return tuple(sorted(hub)), tuple(tuple(v) + (n,) * (block - len(v)) for v in blocks)


def dropped_mask(structure, n):
    """
    Entries of an (n, n) matrix that structured_inverse ignores: those
    coupling two different blocks, tracked for checks of the structured
    inverse.

    Parameters:
    -----------
    structure : tuple
        Output of jacobian_structure
    n : int
        Matrix size

    Returns:
    --------
    np.ndarray
        Boolean (n, n) mask
    """
    which = np.full(n + 1, -1)
    for b, v in enumerate(structure[1]):
        which[list(v)] = b
    w = which[:n]
    return (w[:, None] >= 0) & (w[None, :] >= 0) & (w[:, None] != w[None, :])


def check_structure(x, violation):
    """
    Return x, or raise if a solve met a coupling its structure drops.

    Parameters:
    -----------
    x : array
        Any output of the solve
    violation : array
        The FixedIterKvaerno5 solver state at the end of the solve

    Returns:
    --------
    array
        x
    """
    return eqx.error_if(x, violation > 1e-10,
                        "fixediter_kvaerno5: the Jacobian couples variables that its structure treats as "
                        "independent. Use PE_solver='kvaerno5'.")


def structured_inverse(M, structure):
    """
    Inverse of a matrix `M` with the sparsity of `structure`, according to
    
    M^-1 = [[S^-1, -S^-1 U T^-1], [-T^-1 V S^-1, T^-1 + T^-1 V S^-1 U T^-1]],
    S = H - U T^-1 V.

    where H, U, T, and V are identifiable from `structure`.

    Parameters:
    -----------
    M : array
        (n, n) matrix
    structure : tuple
        Output of jacobian_structure

    Returns:
    --------
    array
        (n, n) inverse of M with its dropped_mask entries set to zero
    """
    hub, blk = (np.asarray(s, dtype=int) for s in structure)
    n = M.shape[0]
    if blk.size == 0:
        return jnp.linalg.inv(M)
    nb, b = blk.shape
    h = len(hub)
    pad = blk == n
    order = np.concatenate([hub, blk.reshape(-1)])
    pos = np.zeros(n, dtype=int)
    pos[order[order < n]] = np.nonzero(order < n)[0]
    Mx = jnp.zeros((n + 1, n + 1), M.dtype).at[:n, :n].set(M)
    T = jnp.where(pad[:, :, None] | pad[:, None, :], jnp.eye(b, dtype=M.dtype), Mx[blk[:, :, None], blk[:, None, :]])
    Ti = jnp.linalg.inv(T)                                            # (nb, b, b)
    U = Mx[hub[:, None, None], blk[None]]                             # (h, nb, b)
    V = Mx[blk[:, :, None], hub[None, None, :]]                       # (nb, b, h)
    W = jnp.einsum("nij,njg->nig", Ti, V).reshape(nb * b, h)          # T^-1 V
    Z = jnp.einsum("hni,nij->hnj", U, Ti).reshape(h, nb * b)          # U T^-1
    A = jnp.linalg.inv(M[hub[:, None], hub[None, :]] - U.reshape(h, nb * b) @ W)
    AZ = A @ Z
    D = (W @ AZ).reshape(nb, b, nb, b).at[np.arange(nb), :, np.arange(nb), :].add(Ti).reshape(nb * b, nb * b)
    return jnp.block([[A, -AZ], [-W @ A, D]])[pos[:, None], pos[None, :]]


class FixedIterKvaerno5(diffrax.AbstractSolver):
    """
    Kvaerno5 with a fixed number of chord iterations per implicit stage
    and a structured inverse.  y must be a 1-D array.

    The solver state is the largest entry of the chord-iteration matrix
    dropped by the structure so far; pass it to check_structure after the 
    solve.

    Attributes:
    -----------
    structure : tuple
        Output of jacobian_structure for the Jacobian of the vector field
    n_iter : int
        Chord iterations per implicit stage.  Defaults to 6.
    conv_weight : float
        Weight of each stage's last update in the error estimate.  Defaults
        to 100.

    """
    structure: tuple = eqx.field(static=True)
    n_iter: int = eqx.field(static=True, default=6)
    conv_weight: float = eqx.field(static=True, default=100.0)

    term_structure: ClassVar = diffrax.AbstractTerm
    interpolation_cls: ClassVar = diffrax.Kvaerno5.interpolation_cls

    def order(self, terms):
        return 5

    def error_order(self, terms):
        return 5

    def init(self, terms, t0, t1, y0, args):
        return jnp.zeros((), jnp.result_type(y0))

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        tab = diffrax.Kvaerno5.tableau
        dt = t1 - t0
        vf = eqx.filter_jit(terms.vf)          # traced once per step, not once per iteration
        gdt = tab.a_diagonal[1] * dt
        ts = [t0] + [t0 + c * dt for c in tab.c]
        f = [vf(t0, y0, args)]
        minv = None
        conv = 0.0
        for i in range(1, len(tab.c) + 1):
            ypart = y0 + dt * sum(a * fj for a, fj in zip(tab.a_lower[i - 1], f))
            fi = sum(p * fj for p, fj in zip(tab.a_predictor[i - 1], f))
            if minv is None:
                y_jac, a_jac = jax.lax.stop_gradient((ypart + gdt * fi, args))
                J = jax.jacfwd(lambda y: vf(ts[i], y, a_jac))(y_jac)
                idx = np.flatnonzero(dropped_mask(self.structure, y0.shape[0]))
                if idx.size:
                    dropped = jnp.abs(gdt) * jnp.max(jnp.abs(J.reshape(-1)[idx]))
                    solver_state = jax.lax.stop_gradient(jnp.maximum(solver_state, dropped))
                minv = jax.lax.stop_gradient(structured_inverse(jnp.eye(y0.shape[0]) - gdt * J, self.structure))
            dfi = jnp.zeros_like(fi)
            for _ in range(self.n_iter):
                dfi = minv @ (fi - vf(ts[i], ypart + gdt * fi, args))
                fi = fi - dfi
            conv = conv + jnp.abs(gdt * dfi)
            f.append(fi)
        y1 = ypart + gdt * fi
        y_error = jnp.abs(dt * sum(b * fj for b, fj in zip(tab.b_error, f))) + self.conv_weight * conv
        dense_info = dict(y0=y0, y1=y1, k=jnp.stack([dt * fj for fj in f]))
        return y1, y_error, dense_info, solver_state, diffrax.RESULTS.successful

    def func(self, terms, t0, y0, args):
        return terms.vf(t0, y0, args)
