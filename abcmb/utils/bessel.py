import numpy as np
import jax
from jax import config
import jax.numpy as jnp
import os
from . import interpolators
from .deprecation import deprecated
file_dir = os.path.dirname(__file__)

config.update("jax_enable_x64", True)

# 2D arrays of tabulated spherical functions over l and x axes.
bessel_l_tab = jnp.array(np.loadtxt(file_dir+"/bessel_tab/l.txt"), dtype="int")
xphi0_tab = jnp.array(np.loadtxt(file_dir+"/bessel_tab/xphi0.txt"))
phi0_tab = jnp.array(np.loadtxt(file_dir+"/bessel_tab/phi0.txt"))
xphi1_tab = jnp.array(np.loadtxt(file_dir+"/bessel_tab/xphi1.txt"))
phi1_tab = jnp.array(np.loadtxt(file_dir+"/bessel_tab/phi1.txt"))
xphi2_tab = jnp.array(np.loadtxt(file_dir+"/bessel_tab/xphi2.txt"))
phi2_tab = jnp.array(np.loadtxt(file_dir+"/bessel_tab/phi2.txt"))

try:
    gpus = jax.devices('gpu')
    bessel_l_tab = jax.device_put(
        bessel_l_tab, device=gpus[0])
    xphi0_tab = jax.device_put(
        xphi0_tab, device=gpus[0])
    phi0_tab = jax.device_put(
        phi0_tab, device=gpus[0])
    xphi1_tab = jax.device_put(
        xphi1_tab, device=gpus[0])
    phi1_tab = jax.device_put(
        phi1_tab, device=gpus[0])
    xphi2_tab = jax.device_put(
        xphi2_tab, device=gpus[0])
    phi2_tab = jax.device_put(
        phi2_tab, device=gpus[0])
except:
    pass

# More accurate large-x asymptotic expansion of spherical Bessel functions.  Debye's expansion of
# J_{l+1/2}(x), DLMF 10.19.6 https://dlmf.nist.gov/10.19.
def j(l, x):
    """
    Large-x asymptotic spherical Bessel function j_l(x).

    Debye's expansion of J_{l+1/2}(x), used beyond the
    end of the tabulated x range.

    Parameters:
    -----------
    l : int or array
        Multipole
    x : float or array
        Argument, x > l + 1/2

    Returns:
    --------
    float or array
        j_l(x)

    Notes:
    ------
    DLMF 10.19.6 https://dlmf.nist.gov/10.19
    """
    nu = l + 0.5
    s = jnp.sqrt(x**2 - nu**2)                      # nu tan(beta), x = nu sec(beta)
    c = nu / s                                      # cot(beta)
    c2 = c * c
    xi = s - nu*jnp.pi/2 + nu*jnp.arcsin(nu/x) - jnp.pi/4
    cos_t = 1. - c2*(81. + c2*(462. + 385.*c2))/1152./nu**2
    sin_t = c*(3. + 5.*c2)/24./nu - c**3*(30375. + c2*(369603. + c2*(765765. + 425425.*c2)))/414720./nu**3
    return jnp.sqrt(1./(x*s)) * (jnp.cos(xi)*cos_t + jnp.sin(xi)*sin_t)

def j1(x):
    """
    Spherical Bessel function j_1(x) = (sin(x) - x cos(x))/x^2.

    Parameters:
    -----------
    x : float or array
        Argument

    Returns:
    --------
    float or array
        j_1(x)

    Notes:
    ------
    Uses small x series for x^2 < 1e-2.
    """
    # for small x
    series = x/3. * (1 - x**2/10. + x**4/280. - x**6/15120. + x**8/1330560.)
    return jnp.where(x**2 < 1.e-2, series, (jnp.sin(x) - x * jnp.cos(x))/x**2)

def table_indices(l_min, l_max):
    """
    Indices of the tabulated multipoles covering [l_min, l_max].

    Parameters:
    -----------
    l_min : int
        Lowest multipole required
    l_max : int
        Highest multipole required

    Returns:
    --------
    jnp.array
        Consecutive indices into the tables, from the last tabulated l <= l_min
        to the first tabulated l >= l_max
    """
    idx_min = jnp.where(bessel_l_tab<=l_min)[0][-1]
    idx_max = jnp.where(bessel_l_tab>=l_max)[0][0]
    return jnp.arange(idx_min, idx_max+1)

def table_ells(idx):
    """
    Multipoles of the tables at the given indices.

    Parameters:
    -----------
    idx : int or array
        Indices into the tables

    Returns:
    --------
    int or array
        Tabulated multipoles l
    """
    return bessel_l_tab[idx]

@deprecated(since="1.0.0", removed_in="1.2.0", alternative="abcmb.utils.bessel.phi_all")
def phi_functions(idx):
    """
    Multipole and radial functions for one tabulated multipole.

    Each function is tabulated between its smallest value (~1.e-10) out to the
    fifth local maximum.  Inside his interval fast_interp_cubic is used; below 
    it the function is set to 0, and above it the large-x expansion j is used.

    Parameters:
    -----------
    idx : int
        Index into the tables

    Returns:
    --------
    tuple
        (l, phi0, phi1, phi2), the multipole and the radial functions of x:
        phi0 = j_l, phi1 = j_l', phi2 = (3 j_l'' + j_l)/2

    """
    l = bessel_l_tab[idx]
    x0_min = xphi0_tab[0, idx]
    x0_max = xphi0_tab[-1, idx]
    x1_min = xphi1_tab[0, idx]
    x1_max = xphi1_tab[-1, idx]
    x2_min = xphi2_tab[0, idx]
    x2_max = xphi2_tab[-1, idx]
    col_phi0_l = phi0_tab[:, idx]
    col_phi1_l = phi1_tab[:, idx]
    col_phi2_l = phi2_tab[:, idx]

    def phi0(x):
        x_safe = jnp.where(x >= x0_max, x, x0_max)
        return jnp.where(
            x < x0_min,
            0.,
            jnp.where(
                x >= x0_max,
                j(l, x_safe),
                interpolators.fast_interp_cubic(x, x0_min, x0_max, col_phi0_l)
            )
        )

    def phi1(x):
        x_safe = jnp.where(x >= x1_max, x, x1_max)
        return jnp.where(
            x < x1_min,
            0.,
            jnp.where(
                x >= x1_max,
                l/x_safe*j(l, x_safe) - j(l+1, x_safe),
                interpolators.fast_interp_cubic(x, x1_min, x1_max, col_phi1_l)
            )
        )

    def phi2(x):
        x_safe = jnp.where(x >= x2_max, x, x2_max)
        return jnp.where(
            x < x2_min,
            0.,
            jnp.where(
                x >= x2_max,
                ((3*l*(l-1)-2*x_safe**2)*j(l, x_safe)+6*x_safe*j(l+1, x_safe))/2/x_safe**2,
                interpolators.fast_interp_cubic(x, x2_min, x2_max, col_phi2_l)
            )
        )

    return l, phi0, phi1, phi2


@jax.custom_jvp
def _phi_all(x, l, limits, columns):
    """
    Radial functions phi0, phi1 and phi2 of one tabulated multipole, evaluated together,
    with a custom jvp.

    Parameters:
    -----------
    x : float or jnp.array
        Argument of the radial functions
    l : float
        Multipole
    limits : tuple
        (x0_min, x0_max, x1_min, x1_max, x2_min, x2_max), the tabulated x ranges of
        phi0, phi1 and phi2 for this multipole
    columns : tuple
        (col0, col1, col2), the tabulated values of phi0, phi1 and phi2 for this
        multipole

    Returns:
    --------
    tuple
        (phi0, phi1, phi2) at x: j_l, j_l', (3 j_l'' + j_l)/2
    """
    (x0_min, x0_max, x1_min, x1_max, x2_min, x2_max), (col0, col1, col2) = limits, columns
    x_safe = jnp.where(x >= x0_max, x, x0_max)
    phi0 = jnp.where(x < x0_min, 0., jnp.where(
        x >= x0_max, j(l, x_safe), interpolators.fast_interp_cubic(x, x0_min, x0_max, col0)))
    x_safe = jnp.where(x >= x1_max, x, x1_max)
    phi1 = jnp.where(x < x1_min, 0., jnp.where(
        x >= x1_max, l/x_safe*j(l, x_safe) - j(l+1, x_safe), interpolators.fast_interp_cubic(x, x1_min, x1_max, col1)))
    x_safe = jnp.where(x >= x2_max, x, x2_max)
    phi2 = jnp.where(x < x2_min, 0., jnp.where(
        x >= x2_max, ((3*l*(l-1)-2*x_safe**2)*j(l, x_safe)+6*x_safe*j(l+1, x_safe))/2/x_safe**2,
        interpolators.fast_interp_cubic(x, x2_min, x2_max, col2)))
    return phi0, phi1, phi2


@_phi_all.defjvp
def _phi_all_jvp(primals, tangents):
    """
    Forward-mode derivative rule of _phi_all (registered with _phi_all.defjvp).

    The derivatives in x follow algebraically (avoids re-reading tables): 

    phi0' = phi1, 
    phi1' = j_l'' = (2 phi2 - phi0)/3
    phi2' = (3 j_l''' + j_l')/2, with j_l''' 
    
    from differentiating the spherical Bessel equation 
    j'' = -2 j'/x - (1 - l(l+1)/x^2) j.

    Parameters:
    -----------
    primals : tuple
        (x, l, limits, columns), as for _phi_all
    tangents : tuple
        Tangents of primals.  Only the tangent of x is used: l and the tables are
        constants.

    Returns:
    --------
    tuple
        ((phi0, phi1, phi2), (phi0', phi1', phi2') times the tangent of x)

    Notes:
    ------
    phi2' is set to 0 at x <= 0.
    """
    x, l = primals[0], primals[1]
    phi0, phi1, phi2 = _phi_all(*primals)
    x_safe = jnp.where(x > 0., x, 1.)
    ll = l*(l + 1.)
    j2 = (2.*phi2 - phi0)/3.
    j3 = -2.*j2/x_safe + 2.*phi1/x_safe**2 - (1. - ll/x_safe**2)*phi1 - 2.*ll/x_safe**3*phi0
    dphi2 = jnp.where(x > 0., (3.*j3 + phi1)/2., 0.)
    return (phi0, phi1, phi2), (phi1*tangents[0], j2*tangents[0], dphi2*tangents[0])


def phi_all(idx):
    """
    Multipole and radial functions for one tabulated multipole, as a single 
    function with an analytic derivative rule.

    Radial functions are
    
    phi(x) = (phi0(x), phi1(x), phi2(x)), 
    phi0 = j_l, 
    phi1 = j_l', 
    phi2 = (3 j_l'' + j_l)/2

    Parameters:
    -----------
    idx : int
        Index into the tables

    Returns:
    --------
    tuple
        (l, phi): (int, callable)
        
    """
    l = bessel_l_tab[idx]
    limits = (xphi0_tab[0, idx], xphi0_tab[-1, idx], xphi1_tab[0, idx], xphi1_tab[-1, idx],
              xphi2_tab[0, idx], xphi2_tab[-1, idx])
    columns = (phi0_tab[:, idx], phi1_tab[:, idx], phi2_tab[:, idx])
    # convert l to float before passing to _phi_all
    return l, lambda x: _phi_all(x, 1.*l, limits, columns)