import hashlib
import json
import os
import re

import numpy as np
import equinox as eqx


class KSet(eqx.Module):
    """
    One kset of nodes: n Chebyshev points of the second kind in coord(k) from k_lo to k_hi.

    Attributes:
    -----------
    k_lo, k_hi : float
        Edges (Mpc^{-1}), both of them nodes
    n : int
        Number of nodes, at least 2
    coord : str
        "log" for points in ln k, "lin" for points in k
    """
    k_lo: float
    k_hi: float
    n: int
    coord: str

    def __init__(self, k_lo, k_hi, n, coord):
        """
        Initialize one kset of nodes, converting the inputs to float, int and str.

        Parameters:
        -----------
        k_lo, k_hi : float
            Edges (Mpc^{-1}), 0 < k_lo < k_hi
        n : int
            Number of nodes, at least 2
        coord : str
            "log" or "lin"
        """
        self.k_lo, self.k_hi, self.n, self.coord = float(k_lo), float(k_hi), int(n), str(coord)
        if self.coord not in ("log", "lin") or self.n < 2 or not 0. < self.k_lo < self.k_hi:
            raise ValueError(f"invalid kset {self}: need 0 < k_lo < k_hi, n >= 2 and coord 'log' or 'lin'")


def _coord(k, coord):
    """
    Wavenumbers in a kset's own coordinate (log or linear), in which 
    its nodes are Chebyshev points.

    Parameters:
    -----------
    k : float or array
        Wavenumbers (Mpc^{-1})
    coord : str
        "log" for ln k, "lin" for k itself

    Returns:
    --------
    float or array
        ln k if coord is "log", k if coord is "lin", as floats
    """
    if coord.lower() not in ("log","lin"):
        raise ValueError(f"coord must be 'log' or 'lin', got {coord}.")
    return np.log(k) if coord == "log" else np.asarray(k, float)


def _kset_nodes_x(one_kset):
    """
    Nodes of one kset in its own coordinate (log ot linear): Chebyshev points of the 
    second kind (the extrema of the Chebyshev polynomial of degree n - 1), which 
    include both edges and cluster towards them.

    Parameters:
    -----------
    one_kset : KSet
        The kset (k_lo, k_hi, n, coord)

    Returns:
    --------
    array
        The n nodes in ascending order, from coord(k_lo) to coord(k_hi)
    """
    a, b = _coord(one_kset.k_lo, one_kset.coord), _coord(one_kset.k_hi, one_kset.coord)
    # cos(\theta) projects points equally-spaced on a semicircle down to the diameter
    # of the circle, giving the bunching we need for smooth interpolation of high-
    # degree polynomials
    return a + (1. - np.cos(np.pi * np.arange(one_kset.n) / (one_kset.n - 1))) / 2. * (b - a)


class KSets(eqx.Module):
    """
    The ksets of a sparse k grid, in ascending k; neighbouring ksets share their edge node.

    Shipped designs are in DESIGNS; others are saved by name in design_dir().

    Attributes:
    -----------
    ksets : tuple of KSet
        The ksets

    Methods:
    --------
    n_nodes : Number of nodes of all ksets (property)
    nodes : Wavenumbers of the nodes of all ksets
    matrix : Matrix that interpolates values on the nodes to other wavenumbers
    fit : The ksets cut to cover [k_min, k_max]

    Notes:
    ------
    Perturbations sampled on the nodes are interpolated to other wavenumbers by one 
    constant matrix (barycentric interpolation, Berrut & Trefethen 2004).

    Follows on the demonstration of spectral sampling in k from GRAVITAX 
    (arXiv:2612.06208).
    """
    ksets: tuple

    def __init__(self, ksets):
        """
        Initialize the ksets of a grid, converting (k_lo, k_hi, n, coord) entries to KSet.

        Parameters:
        -----------
        ksets : sequence of KSet or of (k_lo, k_hi, n, coord)
            The ksets in ascending k, each ending where the next begins
        """
        self.ksets = tuple(s if isinstance(s, KSet) else KSet(*s) for s in ksets)
        if not self.ksets:
            raise ValueError("KSets needs at least one kset")
        for a, b in zip(self.ksets[:-1], self.ksets[1:]):
            if a.k_hi != b.k_lo:
                raise ValueError(f"neighbouring ksets must share their edge: {a} and {b}")

    @property
    def n_nodes(self):
        """
        Number of nodes of all ksets.

        Returns:
        --------
        int
            Sum of the ksets' n, counting each shared edge once
        """
        return sum(s.n for s in self.ksets) - len(self.ksets) + 1

    def nodes(self):
        """
        Wavenumbers of the nodes of all ksets.

        Returns:
        --------
        array
            Ascending wavenumbers (Mpc^{-1}), shared edges once
        """
        out = []
        for p, one_kset in enumerate(self.ksets):
            x = _kset_nodes_x(one_kset)
            k = np.exp(x) if one_kset.coord == "log" else x
            k[0], k[-1] = one_kset.k_lo, one_kset.k_hi
            out.append(k if p == 0 else k[1:]) # no overlap
        return np.concatenate(out)

    def matrix(self, kq):
        """
        Matrix that interpolates values on the nodes to other wavenumbers.

        Parameters:
        -----------
        kq : array
            Wavenumbers to interpolate to.  Those outside the nodes use the first or last
            kset's polynomial.

        Returns:
        --------
        array
            M of shape (len(kq), n_nodes): values at kq = M @ values at nodes()
        """
        # this is only ever called while spectrum is initializing so we can fall
        # back to pure python
        kq = np.asarray(kq, float)
        starts = np.cumsum([0] + [s.n - 1 for s in self.ksets]) # get the indices of the columns for each kset
        M = np.zeros((kq.size, int(starts[-1]) + 1)) # one row per query point, one column per node
        which = np.searchsorted(np.array([s.k_hi for s in self.ksets[:-1]]), kq, side="left")   # an edge belongs to the lower kset
        for p, one_kset in enumerate(self.ksets):
            q = np.flatnonzero(which == p)
            if q.size == 0:
                continue
            x = _kset_nodes_x(one_kset)
            w = np.power(-1., np.arange(x.size))
            w[0] *= 0.5
            w[-1] *= 0.5
            d = _coord(kq[q], one_kset.coord)[:, None] - x[None, :]
            hit = np.abs(d) < 1.e-13 * max(1., np.abs(x).max())
            c = w[None, :] / np.where(hit, 1., d)
            rows = c / c.sum(axis=1, keepdims=True) # rows = (w/d) / sum(w/d) is the barycentric formula
            on_node = hit.any(axis=1)
            rows[on_node] = hit[on_node].astype(float) # set anything exactly on a node to 1 in the interpolation matrix
            # M is block-structured: each row is nonzero only in one kset's columns, which gives a piecewise polynomial, 
            # continuous at the shared edges.
            M[q, int(starts[p]):int(starts[p + 1]) + 1] = rows
        return M

    def fit(self, k_min, k_max):
        """
        Extended ksets cut down to cover a smaller range [k_min, k_max].

        Ksets outside [k_min, k_max] are dropped, and those across k_min or k_max are cut there, keeping
        their density of nodes in their own coordinate.

        Parameters:
        -----------
        k_min, k_max : float
            Range to cover (Mpc^{-1}), inside the ksets' range

        Returns:
        --------
        KSets
            The ksets covering [k_min, k_max]
        """
        if k_min < self.ksets[0].k_lo or k_max > self.ksets[-1].k_hi:
            raise ValueError(f"k range [{k_min:.6g}, {k_max:.6g}] / Mpc reaches outside the ksets "
                             f"[{self.ksets[0].k_lo:.6g}, {self.ksets[-1].k_hi:.6g}]: design ksets for this range")
        ksets = []
        for s in self.ksets:
            if s.k_hi <= k_min or s.k_lo >= k_max:
                continue
            lo, hi = max(s.k_lo, float(k_min)), min(s.k_hi, float(k_max))
            frac = (_coord(hi, s.coord) - _coord(lo, s.coord)) / (_coord(s.k_hi, s.coord) - _coord(s.k_lo, s.coord))
            n = s.n if (lo, hi) == (s.k_lo, s.k_hi) else max(5, int(np.ceil((s.n - 1) * frac - 1.e-9)) + 1)
            ksets.append(KSet(lo, hi, n, s.coord))
        return KSets(tuple(ksets))


# Designs shipped with ABCMB, by name.
DESIGNS = {
    # LCDM, massless neutrinos: utils.kdesign.design_ksets(tol=0.01, dtol=0.1, the six LCDM directions, n_max=49,
    # dense=0.25) at the Planck 2018 means with lensing, l_max = 6325, delta_l_max = 1800, l_max_g = 40,
    # l_max_pol_g = 60, lna_grid_mode = "recomb", max_steps_PE = 8000 (key kd-1ce68afd37dd8a98).  211 nodes to
    # k = 1.03 / Mpc; spectra within 0.0097 %, derivatives within 0.072 %.
    "lcdm_act_2026_12": KSets((
        KSet(7.048865555577486e-06, 0.005668854564030295, 45, "lin"),
        KSet(0.005668854564030295, 0.011921060183508395, 40, "lin"),
        KSet(0.011921060183508395, 0.025068851968887761, 40, "log"),
        KSet(0.025068851968887761, 0.23312730427428063, 35, "log"),
        KSet(0.23312730427428063, 0.49024447413181538, 29, "log"),
        KSet(0.49024447413181538, 1.030937346292196, 27, "log"),
    )),
}
DEFAULT_DESIGN = "lcdm_act_2026_12"

def design_dir():
    """
    Directory of the saved designs: $ABCMB_KGRID_DIR, else ~/.cache/abcmb/k_grids.

    Returns:
    --------
    str
        Directory path
    """
    return os.environ.get("ABCMB_KGRID_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "abcmb", "k_grids")

def read_design(name):
    """
    A design saved in design_dir().

    Parameters:
    -----------
    name : str
        Name of the design

    Returns:
    --------
    dict or None
        Its record ("name", "ksets" as [k_lo, k_hi, n, coord] lists, and the inputs that produced it), or None if
        no design has this name
    """
    path = os.path.join(design_dir(), name + ".json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)

def save_design(name, ksets, meta=None, overwrite=False):
    """
    Save ksets under a name, as <name>.json in design_dir().  A name holds one design: saving other ksets under
    a name in use is refused unless overwrite.

    Parameters:
    -----------
    name : str
        Name: letters, digits, "_", "." and "-", not one of DESIGNS
    ksets : KSets
        The ksets
    meta : dict or None, optional
        What produced them, saved alongside.  Defaults to None.
    overwrite : bool, optional
        Replace a design saved under the same name.  Defaults to False.

    Returns:
    --------
    str
        Path of the saved design
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in DESIGNS:
        raise ValueError(f"cannot save a design as {name!r}: use letters, digits, '_', '.', '-', and not a name in DESIGNS")
    path = os.path.join(design_dir(), name + ".json")
    old = read_design(name)
    if old is not None and not overwrite:
        if not bool(KSets(old["ksets"]) == ksets):
            raise ValueError(f"a different design is saved as {name!r} in {design_dir()}: pick another name or pass "
                             "overwrite=True")
        return path
    os.makedirs(design_dir(), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(dict(meta or {}, name=name, ksets=[[s.k_lo, s.k_hi, s.n, s.coord] for s in ksets.ksets]), f,
                  indent=1, sort_keys=True, default=str)
    os.replace(tmp, path)
    return path

def find_design(key):
    """
    The saved design made from given inputs.

    Parameters:
    -----------
    key : str
        Key of the inputs (utils.kdesign.design_key), saved with each design

    Returns:
    --------
    tuple or None
        (name, KSets), or None if no saved design has this key
    """
    d = design_dir()
    if not os.path.isdir(d):
        return None
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".json"):
            try:
                with open(os.path.join(d, fn)) as f:
                    rec = json.load(f)
            except (OSError, ValueError):
                continue
            if rec.get("key") == key:
                return rec["name"], KSets(rec["ksets"])
    return None


def list_designs():
    """
    Names of the designs shipped with ABCMB, then of those saved in design_dir().

    Returns:
    --------
    list
        Names
    """
    d = design_dir()
    saved = sorted(fn[:-5] for fn in os.listdir(d) if fn.endswith(".json")) if os.path.isdir(d) else []
    return list(DESIGNS) + saved


def resolve_ksets(ksets):
    """
    The ksets from a value of specs["ksets"].

    Parameters:
    -----------
    ksets : str or KSets
        The name of a design in DESIGNS or saved in design_dir(), the path of a saved design (.json), or the ksets
        themselves

    Returns:
    --------
    KSets
        The ksets of that design (not yet fitted to a k range)
    """
    if isinstance(ksets, KSets):
        return ksets
    if isinstance(ksets, str):
        if ksets in DESIGNS:
            return DESIGNS[ksets]
        if ksets.endswith(".json") and os.path.isfile(ksets):
            with open(ksets) as f:
                return KSets(json.load(f)["ksets"])
        rec = read_design(ksets)
        if rec is not None:
            return KSets(rec["ksets"])
    raise ValueError(f"ksets must be a knodes.KSets, the name of a design in knodes.DESIGNS {sorted(DESIGNS)} or saved "
                     f"in {design_dir()}, or the path of a saved design, not {ksets!r}")
