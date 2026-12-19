import numpy as np
import equinox as eqx


class KSet(eqx.Module):
    """
    One set of nodes: n Chebyshev points of the second kind in coord(k) from k_lo to k_hi.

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
        Initialize one set of nodes, converting the inputs to float, int and str.

        Parameters:
        -----------
        k_lo, k_hi : float
            Edges (Mpc^{-1}), 0 < k_lo < k_hi
        n : int
            Number of nodes, at least 2
        coord : str
            "log" or "lin"

        Raises:
        -------
        ValueError
            If the edges are not 0 < k_lo < k_hi, n < 2, or coord is neither "log" nor "lin"
        """
        self.k_lo, self.k_hi, self.n, self.coord = float(k_lo), float(k_hi), int(n), str(coord)
        if self.coord not in ("log", "lin") or self.n < 2 or not 0. < self.k_lo < self.k_hi:
            raise ValueError(f"invalid set {self}: need 0 < k_lo < k_hi, n >= 2 and coord 'log' or 'lin'")


def _coord(k, coord):
    """
    Wavenumbers in a set's own coordinate (log or linear), in which 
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


def _set_nodes_x(one_set):
    """
    Nodes of one set in its own coordinate (log ot linear): Chebyshev points of the 
    second kind (the extrema of the Chebyshev polynomial of degree n - 1), which 
    include both edges and cluster towards them.

    Parameters:
    -----------
    one_set : KSet
        Set (k_lo, k_hi, n, coord)

    Returns:
    --------
    array
        The n nodes in ascending order, from coord(k_lo) to coord(k_hi)
    """
    a, b = _coord(one_set.k_lo, one_set.coord), _coord(one_set.k_hi, one_set.coord)
    # cos(\theta) projects points equally-spaced on a semicircle down to the diameter
    # of the circle, giving the bunching we need for smooth interpolation of high-
    # degree polynomials
    return a + (1. - np.cos(np.pi * np.arange(one_set.n) / (one_set.n - 1))) / 2. * (b - a)


class KSets(eqx.Module):
    """
    Sets of nodes of a sparse k grid, in ascending k; neighbouring sets share their edge node.

    Shipped designs are in DESIGNS.

    Attributes:
    -----------
    sets : tuple of KSet
        The sets

    Methods:
    --------
    n_nodes : Number of nodes of all sets (property)
    nodes : Wavenumbers of the nodes of all sets
    matrix : Matrix that interpolates values on the nodes to other wavenumbers
    fit : Sets cut or stretched to cover [k_min, k_max]

    Notes:
    ------
    Perturbations sampled on the nodes are interpolated to other wavenumbers by one 
    constant matrix (barycentric interpolation, Berrut & Trefethen 2004).

    Follows on the demonstration of spectral sampling in k from GRAVITAX 
    (arXiv:2612.06208).
    """
    sets: tuple

    def __init__(self, sets):
        """
        Initialize the sets of a grid, converting (k_lo, k_hi, n, coord) entries to KSet.

        Parameters:
        -----------
        sets : sequence of KSet or of (k_lo, k_hi, n, coord)
            The sets in ascending k, each ending where the next begins

        Raises:
        -------
        ValueError
            If there are no sets, a set is invalid (see KSet), or neighbouring sets do not
            share their edge
        """
        self.sets = tuple(s if isinstance(s, KSet) else KSet(*s) for s in sets)
        if not self.sets:
            raise ValueError("KSets needs at least one set")
        for a, b in zip(self.sets[:-1], self.sets[1:]):
            if a.k_hi != b.k_lo:
                raise ValueError(f"neighbouring sets must share their edge: {a} and {b}")

    @property
    def n_nodes(self):
        """
        Number of nodes of all sets.

        Returns:
        --------
        int
            Sum of the sets' n, counting each shared edge once
        """
        return sum(s.n for s in self.sets) - len(self.sets) + 1

    def nodes(self):
        """
        Wavenumbers of the nodes of all sets.

        Returns:
        --------
        array
            Ascending wavenumbers (Mpc^{-1}), shared edges once
        """
        out = []
        for p, one_set in enumerate(self.sets):
            x = _set_nodes_x(one_set)
            k = np.exp(x) if one_set.coord == "log" else x
            k[0], k[-1] = one_set.k_lo, one_set.k_hi
            out.append(k if p == 0 else k[1:]) # no overlap
        return np.concatenate(out)

    def matrix(self, kq):
        """
        Matrix that interpolates values on the nodes to other wavenumbers.

        Parameters:
        -----------
        kq : array
            Wavenumbers to interpolate to.  Those outside the nodes use the first or last
            set's polynomial.

        Returns:
        --------
        array
            M of shape (len(kq), n_nodes): values at kq = M @ values at nodes()
        """
        # this is only ever called while spectrum is initializing so we can fall
        # back to pure python
        kq = np.asarray(kq, float)
        starts = np.cumsum([0] + [s.n - 1 for s in self.sets]) # get the indices of the columns for each set
        M = np.zeros((kq.size, int(starts[-1]) + 1)) # one row per query point, one column per node
        which = np.searchsorted(np.array([s.k_hi for s in self.sets[:-1]]), kq, side="left")   # an edge belongs to the lower set
        for p, one_set in enumerate(self.sets):
            q = np.flatnonzero(which == p)
            if q.size == 0:
                continue
            x = _set_nodes_x(one_set)
            w = np.power(-1., np.arange(x.size))
            w[0] *= 0.5
            w[-1] *= 0.5
            d = _coord(kq[q], one_set.coord)[:, None] - x[None, :]
            hit = np.abs(d) < 1.e-13 * max(1., np.abs(x).max())
            c = w[None, :] / np.where(hit, 1., d)
            rows = c / c.sum(axis=1, keepdims=True) # rows = (w/d) / sum(w/d) is the barycentric formula
            on_node = hit.any(axis=1)
            rows[on_node] = hit[on_node].astype(float) # set anything exactly on a node to 1 in the interpolation matrix
            # M is block-structured: each row is nonzero only in one set's columns, which gives a piecewise polynomial, 
            # continuous at the shared edges.
            M[q, int(starts[p]):int(starts[p + 1]) + 1] = rows
        return M

    def fit(self, k_min, k_max):
        """
        Extended sets cut down to cover a smaller range [k_min, k_max].

        The first set is made to start at k_min.  Sets above k_max are dropped and the last one left ends at
        k_max, keeping its density of nodes in its own coordinate.

        Parameters:
        -----------
        k_min, k_max : float
            Range to cover (Mpc^{-1}), inside the sets' range

        Returns:
        --------
        KSets
            Sets covering [k_min, k_max]

        Raises:
        -------
        ValueError
            If [k_min, k_max] reaches outside the sets, which would extrapolate the design
        """
        if k_min < self.sets[0].k_lo or k_max > self.sets[-1].k_hi:
            raise ValueError(f"k range [{k_min:.6g}, {k_max:.6g}] / Mpc reaches outside the sets "
                             f"[{self.sets[0].k_lo:.6g}, {self.sets[-1].k_hi:.6g}]: design sets for this range")
        sets = [s for s in self.sets if s.k_lo < k_max]
        last = sets[-1]
        frac = ((_coord(k_max, last.coord) - _coord(last.k_lo, last.coord))
                / (_coord(last.k_hi, last.coord) - _coord(last.k_lo, last.coord)))
        sets[-1] = KSet(last.k_lo, float(k_max), max(5, int(np.ceil((last.n - 1) * frac - 1.e-9)) + 1), last.coord)
        sets[0] = KSet(float(k_min), sets[0].k_hi, sets[0].n, sets[0].coord)
        return KSets(tuple(sets))


# Designs shipped with ABCMB, by name.
DESIGNS = {
    # Designed at tol = 0.01 % for LCDM (Planck 2018 means, massless neutrinos) with l_max = 6325,
    # delta_l_max = 1800, l_max_g = 40, l_max_pol_g = 60: 183 nodes to k = 1.03 / Mpc.
    "lcdm_act_2026_12": KSets((
        KSet(7.048865555577486e-06, 0.0056688545640302948, 36, "lin"),
        KSet(0.0056688545640302948, 0.011921060183508395, 30, "log"),
        KSet(0.011921060183508395, 0.025068851968887761, 31, "log"),
        KSet(0.025068851968887761, 0.23312730427428063, 35, "log"),
        KSet(0.23312730427428063, 0.49024447413181538, 29, "log"),
        KSet(0.49024447413181538, 1.030937346292196, 27, "log"),
    )),
}
DEFAULT_DESIGN = "lcdm_act_2026_12"


def resolve_sets(k_sets):
    """
    Sets of nodes from a value of specs["k_sets"].

    Parameters:
    -----------
    k_sets : str or KSets
        The name of a design in DESIGNS, or the sets themselves

    Returns:
    --------
    KSets
        The sets of that design (not yet fitted to a k range)

    Raises:
    -------
    ValueError
        If k_sets is neither a KSets nor the name of a design in DESIGNS
    """
    if isinstance(k_sets, KSets):
        return k_sets
    if isinstance(k_sets, str) and k_sets in DESIGNS:
        return DESIGNS[k_sets]
    raise ValueError(f"k_sets must be a knodes.KSets or the name of a design in knodes.DESIGNS {sorted(DESIGNS)}, "
                     f"not {k_sets!r}")
