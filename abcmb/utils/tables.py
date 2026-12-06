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
    Pk : jnp.array or None
        Linear matter power spectrum at z=0.  None from Model.run_parallel_cosmologies_jvp.
    l : jnp.array
        Multipoles l at which ClTT/ClTE/ClEE are output
    k : jnp.array or None
        Wavenumbers k at with Pk is output.  None from Model.run_parallel_cosmologies_jvp.
    BG  : background.Background
        Background object containing functions like Hubble, recombination history, etc
    PT : perturbations.PerturbationTable
        Perturbation table including perturbations for all fluids
    params : dict
        Complete parameter dictionary including derived parameters
    Pk_nl : jnp.array or None
        HALOFIT non-linear matter power spectrum at z=0 on the same k-grid,
        or None if the model was built without ``nonlinear="halofit"``
    ClTT_batched_dot, ClTE_batched_dot, ClEE_batched_dot, Clpp_batched_dot, ClBB_batched_dot : jnp.array or None
        Forward-mode derivatives of the Cls along the directions given to
        Model.run_parallel_cosmologies_jvp, of shape (n_directions, n_cosmologies, n_l);
        Clpp_batched_dot and ClBB_batched_dot are None if specs["lensing"]=False.  
    BG_batched_dot : background.Background or None
        Forward-mode derivatives of the floating-point arrays of BG along the directions
        given to Model.run_parallel_cosmologies_jvp, each with a leading direction axis
        followed by the batch axis; its other fields are None.  For Derivatives of a 
        function of BG use utils.batching.jvp_stage, with BG and BG_batched_dot as primal 
        and tangent (plus params and its tangents if the function also takes params).
    params_batched_dot : dict or None
        The directions given to Model.run_parallel_cosmologies_jvp, as tangents of
        params, with a leading direction axis followed by the batch axis. 

    Notes:
    ------
    Some fields are only filled by Model.run_parallel_cosmologies_jvp.

    For outputs related to the batched methods, every array has a leading batch axis. 
    Call methods of BG after batched evaluation with eqx.filter_vmap, or take one 
    cosmology with jax.tree_util.tree_map(lambda x: x[i], BG).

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
    BG : background.Background
    PT : perturbations.PerturbationTable
    params : dict

    Pk_nl : jnp.array = None

    # Tangents, only filled by Model.run_parallel_cosmologies_jvp
    ClTT_batched_dot : jnp.array = None
    ClTE_batched_dot : jnp.array = None
    ClEE_batched_dot : jnp.array = None
    Clpp_batched_dot : jnp.array = None
    ClBB_batched_dot : jnp.array = None
    BG_batched_dot : background.Background = None
    params_batched_dot : dict = None
