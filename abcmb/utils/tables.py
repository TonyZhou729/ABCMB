"""
Output wrapper objects for ABCMB.

PerturbationTable contains the linear perturbation evolutions.
Output contains observables such as power spectra.
"""

import jax.numpy as jnp
import equinox as eqx

from ..background import Background


class PerturbationTable(eqx.Module):
    """
    Interpolatable table of perturbation evolution.

    Stores perturbation modes as 2D arrays over wavenumber and time
    for efficient interpolation. Per-species perturbations in physically
    meaningful form are accessible via species_perturbations.

    Attributes:
    -----------
    k : array
        Wavenumber grid (units: Mpc^{-1})
    lna : array
        Logarithm of scale factor grid
    delta_m : array
        Total matter density perturbation, weighted sum over all matter species
    delta_cb : array
        Density perturbation weighted over all matter species except massive neutrinos
    theta_b_prime : array
        Baryon velocity derivative (backward-calculated from Boltzmann equations)
    metric_eta : array
        Metric perturbation η
    metric_h_prime : array
        Time derivative of metric h
    metric_eta_prime : array
        Time derivative of metric η
    metric_alpha : array
        Derived metric perturbation α
    metric_alpha_prime : array
        Time derivative of metric α
    species_perturbations : dict
        Named perturbation arrays for each species, keyed by species name.
        Each value is a dict {quantity: array(Nlna, Nk)}.
        Species with no perturbations (e.g. dark energy) map to {}.
    """
    k             : jnp.array
    lna           : jnp.array
    delta_m       : jnp.array
    delta_cb      : jnp.array
    theta_b_prime : jnp.array

    metric_eta         : jnp.array
    metric_h_prime     : jnp.array
    metric_eta_prime   : jnp.array
    metric_alpha       : jnp.array
    metric_alpha_prime : jnp.array

    species_perturbations : dict


class Output(eqx.Module):
    """
    Object containing final and intermediate results from one cosmological simulation.

    Attributes:
    -----------
    ClTT : jnp.array
        Temperature-temperature power spectrum
    ClTE : jnp.array
        Temperature-polarization power spectrum
    ClEE : jnp.array
        Polarization-polarization power spectrum
    Clpp : jnp.array or None
        Lensing potential power spectrum.  None if specs["lensing"]=False.
    ClBB : jnp.array or None
        Lensed B-mode power spectrum (induced from scalar perturbations).  None if specs["lensing"]=False.
    Pk : jnp.array
        Linear matter power spectrum at z=0
    l : jnp.array
        Multipoles l at which ClTT/ClTE/ClEE are output
    k : jnp.array
        Wavenumbers k at with Pk is output
    BG  : background.Background
        Background object containing functions like Hubble, recombination history, etc
    PT : PerturbationTable
        Perturbation table including perturbations for all fluids
    params : dict
        Complete parameter dictionary including derived parameters
    Pk_nl : jnp.array or None
        HALOFIT non-linear matter power spectrum at z=0 on the same k-grid,
        or None if the model was built without ``nonlinear="halofit"``
    z_bao : tuple
        Redshifts of D_M and D_H, as given to the Model (``z_bao=...``); the DESI DR2
        effective redshifts by default.

        Note: These redshifts are static fields, set at compile time by specs. They are
        not intended to change for a given BAO likelihood function. 
    D_M : jnp.array or None
        Comoving angular-diameter distance at z_bao (Mpc, flat universe).
        None from run_parallel_cosmologies
    D_H : jnp.array or None
        Hubble distance c / H(z) at z_bao (Mpc). None from run_parallel_cosmologies
    rs_d : jnp.array or None
        Sound horizon at baryon drag (Mpc). None from run_parallel_cosmologies
    """

    # Power spectra
    ClTT : jnp.array
    ClTE : jnp.array
    ClEE : jnp.array
    Clpp : jnp.array
    ClBB : jnp.array
    Pk   : jnp.array

    l  : jnp.array
    k  : jnp.array
    BG : Background
    PT : PerturbationTable
    params : dict

    Pk_nl : jnp.array = None

    z_bao : tuple = eqx.field(static=True, default=())
    D_M  : jnp.array = None
    D_H  : jnp.array = None
    rs_d : jnp.array = None
