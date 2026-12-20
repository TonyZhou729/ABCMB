import datetime
import hashlib
import json

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
from scipy.interpolate import CubicSpline

from . import knodes
from .knodes import KSet, KSets
from .batching import stack_batch, drop_primordial, pad_directions, jvp_stage_chunked
from ..version import __version__


def design_key(params, tol, dtol, directions, n_max, dense, user_species, specs):
    """
    Key of the inputs of design_ksets: the same for the same model, cosmology, settings and tolerances.

    Parameters:
    -----------
    params, tol, dtol, directions, n_max, dense, user_species, specs :
        As for design_ksets (k_grid and ksets in specs are ignored)

    Returns:
    --------
    str
        "kd-" and 16 hexadecimal digits
    """
    return "kd-" + hashlib.sha256(json.dumps(_inputs(params, tol, dtol, directions, n_max, dense, user_species, specs),
                                             sort_keys=True, default=str).encode()).hexdigest()[:16]


def _inputs(params, tol, dtol, directions, n_max, dense, user_species, specs):
    """
    The inputs of design_ksets that determine a design, as plain data: hashed by design_key and saved with the
    design's record.

    Parameters:
    -----------
    params : dict
        Cosmological parameters at which the design is made
    tol, dtol : float, float or None
        Tolerances on the C_l values and on their derivatives, in per cent
    directions : tuple of str
        Parameters differentiated with respect to; those not in params are dropped, and all are when dtol is None
    n_max : int
        Largest number of nodes of one kset
    dense : float
        Factor on the dense grid's steps for the reference solve
    user_species : tuple or None
        User-defined fluids of the model
    specs : dict
        Configuration options of the Model; k_grid and ksets are left out, since they do not change the design

    Returns:
    --------
    dict
        The inputs as floats, lists and strings, with fluids by their module and class name
    """
    return dict(params={key: float(v) for key, v in params.items()}, tol=float(tol), dtol=None if not dtol else float(dtol),
                directions=sorted(d for d in directions if d in params) if dtol else [], n_max=int(n_max),
                dense=float(dense), user_species=sorted(f"{c.__module__}.{c.__qualname__}" for c in (user_species or ())),
                specs={key: v for key, v in specs.items() if key not in ("k_grid", "ksets")})


def design_ksets(params, tol=0.01, dtol=0.1, directions=("omega_b", "omega_cdm", "h", "A_s", "n_s", "tau_reion"),
                 n_max=49, dense=0.25, user_species=None, verbose=False, name=None, overwrite=False, **specs):
    """
    The ksets of sparse k nodes for a model, such that interpolating its perturbations from the nodes changes none
    of its spectra, nor their derivatives, by more than a tolerance.

    Begin by solving perturbations+derivatives on the dense grid with its steps scaled by dense.  A kset [k_lo, k_hi] 
    with n Chebyshev points is accepted if replacing those dense tables by the kset's interpolant moves no C_l by 
    more than tol / 2, and no derivative of a C_l by more than dtol / 2 of that derivative's largest value over l.
    A kset that fails at n_max is split in two (recursive splitting as in Chebfun, Pachon, Platte & Trefethen 2010). 
    Neighbouring ksets are then merged into one wherever a single kset over both ranges, with fewer nodes than the 
    pair, passes the same test.  Nodes are finally removed one at a time while all spectra and derivatives, with 
    every kset in place, stay within tol and dtol.

    Pass the result as Model(k_grid="sparse", ksets=...), with the same specs and user_species. 

    The design is saved in knodes.design_dir() under name, with its inputs, the ABCMB version, and the date.  If a
    saved design has the same design_key, it is returned without designing again (it may be saved under an updated
    name).  A name already holding a design with other inputs is refused, unless overwrite.

    Parameters:
    -----------
    params : dict
        Cosmological parameters at which to design
    tol : float, optional
        Largest change of any C_l, in per cent (TE relative to sqrt(TT EE)).  Defaults to 0.01.
    dtol : float or None, optional
        Largest change of any derivative of a C_l, in per cent of its largest absolute value over l.  Defaults to
        0.1; None designs only on the values.
    directions : tuple of str, optional
        Parameter directions along which will be differentiated.  Defaults to the six LCDM parameters; add any other 
        params entry varied by the model of interest.
    n_max : int, optional
        Largest number of nodes of one kset.  Defaults to 49.
    dense : float, optional
        Factor on specs k_step_sub and k_step_super for the reference solve.  Defaults to 0.25.
    user_species : tuple or None, optional
        User-defined fluids of the model.  Defaults to None.
    verbose : bool, optional
        Print the ksets as they are found.  Defaults to False.
    name : str or None, optional
        Name to save the design under (letters, digits, "_", ".", "-").  Defaults to None: "auto-" and the key.
    overwrite : bool, optional
        Design again and replace whatever is saved under name.  Defaults to False.
    **specs : dict
        Configuration options of the Model the nodes are for (l_max, lensing, hierarchies, ...)

    Returns:
    --------
    KSets
        The ksets for specs["ksets"]
    """
    from ..main import Model
    from ..model_specs import load_specs

    key = design_key(params, tol, dtol, directions, n_max, dense, user_species, specs)
    saved = knodes.read_design(name) if name else None
    if saved is not None and saved.get("key") != key and not overwrite:
        raise ValueError(f"a design with other inputs is saved as {name!r} in {knodes.design_dir()}: pick another "
                         "name or pass overwrite=True")
    found = None if overwrite else knodes.find_design(key)
    if found is not None:
        if verbose:
            print(f"[design_ksets] reusing the design saved as {found[0]!r} in {knodes.design_dir()}", flush=True)
        if name and found[0] != name:
            knodes.save_design(name, found[1], knodes.read_design(found[0]))
        return found[1]
    name = name or "auto-" + key[3:]
    meta = dict(_inputs(params, tol, dtol, directions, n_max, dense, user_species, specs), key=key,
                abcmb_version=__version__, date=datetime.datetime.now().isoformat(timespec="seconds"))

    base = load_specs(dict(specs))
    dense_specs = dict(specs, k_grid="dense", k_step_sub=base["k_step_sub"] * dense, k_step_super=base["k_step_super"] * dense)
    model = Model(user_species=user_species, **dense_specs) if user_species else Model(**dense_specs)
    n_cmb = int(model.specs["k_size_cmb"])
    n_spectra = 4 if model.specs["lensing"] else 3
    p_in = {key: jnp.asarray(v, jnp.float64) for key, v in params.items()}
    directions = [d for d in directions if d in p_in] if dtol else []

    if directions:     
        unit = lambda d: {key: jnp.ones_like(v) if key == d else jnp.zeros_like(v) for key, v in p_in.items()}
        dots = [jax.jvp(model.add_derived_parameters, (p_in,), (unit(d),))[1] for d in directions]
        dots = [{key: t for key, t in dot.items() if jnp.issubdtype(t.dtype, jnp.inexact)} for dot in dots]   # no integers
        batch, batch_dot, _, _, _ = stack_batch([model.add_derived_parameters(p_in)], dots, False)
        BGPT, BGPT_dot, active = drop_primordial(batch, batch_dot, model.SS.spectrum_only_params)
        if active.any():
            BG, BG_dot = model.get_BG_batched(BGPT, BGPT_dot, None, None)
            PT, PT_dot = model.PE.full_evolution_batched((BG, BGPT), args_dot=(BG_dot, BGPT_dot))
            BG_dot, PT_dot = pad_directions((BG_dot, PT_dot), active)
        else:                               # only spectrum parameters: the perturbations have zero tangents
            BG, _ = model.get_BG_batched(BGPT, shardfn=None)
            PT = model.PE.full_evolution_batched((BG, BGPT))
            zeros = lambda x: jnp.zeros((len(active),) + x.shape, x.dtype)
            BG_dot, PT_dot = jax.tree_util.tree_map(zeros, eqx.filter((BG, PT), eqx.is_inexact_array))

        def spectra(pt, pt_dot):
            C, Cd = jvp_stage_chunked(model._cls_vmapped, (pt, BG, batch), (pt_dot, BG_dot, batch_dot), 1, None, None)
            return (np.stack([np.asarray(x)[0] for x in C[:n_spectra]]),            # (spectra, l)
                    np.stack([np.asarray(x)[:, 0] for x in Cd[:n_spectra]]))        # (spectra, directions, l)
    else:
        out = model.run_one_cosmology(p_in)
        PT, PT_dot, BG = out.PT, None, out.BG
        get_cl = eqx.filter_jit(lambda pt: jnp.stack(model.SS.get_Cl(pt, BG, out.params)[:n_spectra]))

        def spectra(pt, pt_dot):
            return np.asarray(get_cl(pt)), None

    C0, Cd0 = spectra(PT, PT_dot)
    k = np.asarray(PT.k).reshape(-1, PT.k.shape[-1])[0, :n_cmb]
    table = (PT.lna.shape[-1], PT.k.shape[-1])
    at_nodes = CubicSpline(np.log(k), np.eye(n_cmb), axis=0)          # the dense tables' spline, as a matrix

    def interpolated(tree, R):
        # Every (lna, k) table of tree, over the CMB range, replaced by R @ its values.
        # jnp.einsum("...k,qk->...q" ... does x[..., :n_cmb] @ R.T for every time and every leading index at 
        # once
        f = lambda x: (x.at[..., :n_cmb].set(jnp.einsum("...k,qk->...q", x[..., :n_cmb], R))
                       if eqx.is_array(x) and x.ndim >= 2 and x.shape[-2:] == table else x)
        return jax.tree_util.tree_map(f, tree)

    def errors(ksets):
        # Largest change (%) of the spectra, and of their derivatives, with the dense tables replaced by the
        # ksets' interpolants on their range.
        R = np.eye(n_cmb)
        for one_kset in ksets:
            q = np.flatnonzero((k >= one_kset.k_lo) & (k <= one_kset.k_hi))
            alone = KSets((one_kset,)) # this is a little silly, it could in principle be fixed by giving KSet methods as well
            R[q] = alone.matrix(k[q]) @ at_nodes(np.log(alone.nodes()))
        R = jnp.asarray(R)
        C, Cd = spectra(interpolated(PT, R), None if PT_dot is None else interpolated(PT_dot, R))
        d = [np.abs(C[0] / C0[0] - 1.), np.abs(C[2] / C0[2] - 1.), np.abs(C[1] - C0[1]) / np.sqrt(C0[0] * C0[2])]
        if n_spectra == 4:
            d.append(np.abs(C[3] / C0[3] - 1.))
        val = 100. * max(float(x.max()) for x in d)
        if Cd is None:
            return val, 0.
        scale = np.max(np.abs(Cd0), axis=-1)                              # (spectra, directions)
        rel = np.where(scale > 0., np.max(np.abs(Cd - Cd0), axis=-1) / np.where(scale > 0., scale, 1.), 0.)
        return val, 100. * float(rel.max())

    def change(ksets):
        val, der = errors(ksets)
        return max(val, der * tol / dtol) if dtol else val

    # split does a binary search on this array, up to n_max
    ladder = [n for n in (5, 7, 9, 11, 13, 17, 21, 25, 33, 41, 49, 65, 81, 97, 129) if n <= n_max]

    def smallest(make, ns):
        # The smallest n of ns (ascending) for which the kset make(n) passes alone: None if the largest fails,
        # otherwise found by bisection
        if not ns or change([make(ns[-1])]) >= 0.5 * tol:
            return None
        lo, hi = 0, len(ns) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if change([make(ns[mid])]) < 0.5 * tol:
                hi = mid
            else:
                lo = mid + 1
        return ns[hi]

    def split(lo, hi):
        best = None
        for coord in ("log", "lin"):     # "log" is kept if these end up being equivalent
            n = smallest(lambda n: KSet(lo, hi, n, coord), ladder)
            if n is not None and (best is None or n < best.n):
                best = KSet(lo, hi, n, coord)
        if best is not None:
            if verbose:
                print(f"[design_ksets] [{lo:.3e}, {hi:.3e}] {best.n} {best.coord}", flush=True)
            return [best]
        if np.count_nonzero((k > lo) & (k < hi)) < 2:
            raise ValueError(f"no kset of up to n_max = {n_max} nodes meets tol = {tol} % / dtol = {dtol} % on "
                             f"[{lo:.4e}, {hi:.4e}] / Mpc, which holds fewer than two reference modes: loosen tol or "
                             "dtol, or raise n_max")
        mid = np.sqrt(lo * hi) if hi / lo > 3. else 0.5 * (lo + hi)
        return split(lo, mid) + split(mid, hi)

    ksets = split(float(k[0]), float(k[-1]))
    for i, s in enumerate(ksets): # reduce from ladder entry down to the fewest nodes per kset that give results within tolerance
        n = s.n
        while n > 5 and change([KSet(s.k_lo, s.k_hi, n - 1, s.coord)]) < 0.5 * tol:
            n -= 1
        ksets[i] = KSet(s.k_lo, s.k_hi, n, s.coord)
    i = 0
    while i < len(ksets) - 1:  # merge neighbours
        a, b = ksets[i], ksets[i + 1]
        ns = [n for n in range(max(a.n, b.n), a.n + b.n - 1) if n <= n_max]
        merged = None
        for coord in ("log", "lin"):
            n = smallest(lambda n: KSet(a.k_lo, b.k_hi, n, coord), ns)
            if n is not None:
                merged = KSet(a.k_lo, b.k_hi, n, coord)
                break
        if merged is None:
            i += 1
        else:
            ksets[i:i + 2] = [merged]
    changed = True
    while changed:  # try pruning global set; drop one node at a time from the densest ksets with everything else
                    # in place
        changed = False
        for i in np.argsort([-s.n for s in ksets]):
            s = ksets[i]
            trial = ksets[:i] + [KSet(s.k_lo, s.k_hi, s.n - 1, s.coord)] + ksets[i + 1:]
            if s.n > 5 and change(trial) < tol:
                ksets, changed = trial, True
    result = KSets(ksets)
    val, der = errors(ksets)
    meta.update(n_nodes=result.n_nodes, max_change_percent=val, max_derivative_change_percent=der if directions else None)
    path = knodes.save_design(name, result, meta, overwrite=overwrite)
    if verbose:
        print(f"[design_ksets] {result.n_nodes} nodes in {len(ksets)} ksets, spectra within {val:.4f} %"
              + (f", derivatives within {der:.3f} %" if directions else "") + f", saved as {name!r} ({path})", flush=True)
    return result
