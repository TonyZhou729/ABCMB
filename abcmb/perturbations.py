import jax
import jax.numpy as jnp
import numpy as np
from jax import vmap, lax
import diffrax
import equinox as eqx
from linx.root_finder import chord_root_finder

from .utils import constants as cnst
from .utils.fixediter_kvaerno5 import FixedIterKvaerno5, check_structure, jacobian_structure
from .utils import quadrature
from .utils import tables
from .utils.batching import jvp_stage, equal_chunk
from .utils.deprecation import _REGISTRY
from .utils.xla_utils import row_major

import os
import warnings
file_dir = os.path.dirname(__file__)
jax.config.update("jax_enable_x64", True)

"""
Cosmological perturbation evolution module.

Integrates linear perturbation equations for scalar modes across
cosmic time using background cosmology and species interactions.
"""


class PerturbationEvolver(eqx.Module):
    """
    Linear scalar perturbation evolution solver.

    Evolves perturbations for all fluid species using Einstein-Boltzmann
    equations in synchronous gauge.

    Attributes:
    -----------
    species_list : tuple  
        A list of all fluids in the cosmology
    species_dict : dict 
        A dictionary containing the names of all fluids, in the same order as 
        they appear in species_list.
    k_axis_perturbations : jnp.array
        A list of wavenumbers k at which to compute perturbations
    specs : dict 
        A dictionary containing run options
    adjoint : diffrax.adjoint
        Adjoint mode for diffrax solves.  Default is ForwardMode.
    jac_structure : tuple or None
        Jacobian structure for PE_solver="fixediter_kvaerno5", set per call by
        probe_structure.  None otherwise.

    Methods:
    --------
    evolution_one_k : Evolve perturbations for single k mode
    full_evolution : Evolve perturbations for multiple k modes
    full_evolution_batched : Evolve perturbations for multiple k modes, for multiple cosmologies
    probe_structure : Make a copy of PE with the Jacobian structure of given cosmologies
    get_starting_time : Determine superhorizon initial condition start time
    get_rsa_switch : Determine Radiation streaming approximation switch time
    initial_conditions_one_k : Compute initial perturbation conditions
    lna_grid : compute lna grid values ("uniform" or "recomb" (faster))
    recomb_grid_base : Nodes and weights of "recomb" lna_grid (utils.quadrature.peaked_grid with the recomb_grid_* specs)
    get_derivatives : Assemble all derivatives, including metric and all species
    get_metric_derivatives : Specific for metric perturbation derivatives, handles RSA case
    make_output_table : Create interpolatable perturbation table
    """

    species_list : tuple
    species_dict : dict
    k_axis_perturbations : jnp.array
    specs : dict
    jac_structure : tuple

    adjoint : "diffrax.adjoint" = eqx.field(static=True)

    def __init__(
        self,
        species_list,
        species_dict,
        k_axis_perturbations=jnp.geomspace(1.e-4, 0.4, 600),
        specs = {},
        adjoint = diffrax.ForwardMode,
    ):
        self.species_list = species_list
        self.species_dict = species_dict
        self.k_axis_perturbations = k_axis_perturbations
        self.specs = specs
        self.adjoint = adjoint
        self.jac_structure = None

    def full_evolution(self, args):
        """
        Evolve perturbations for multiple wavenumber modes.

        Integrates perturbation equations for a range of k modes,
        then interpolates results onto common time grid.

        Parameters:
        -----------
        k    : jnp.array
            1D axis of wavenumbers k. Perturbations are computed and stored at these values.  
            (units: Mpc^{-1})
        args : tuple
            Background cosmology and cosmological parameters (BG, params)

        Returns:
        --------
        utils.tables.PerturbationTable
            Interpolatable table of perturbation evolution

        Notes:
        ------
        Uses logarithmic k spacing from 10^-4 to ~0.5 Mpc^-1 with 100 points.
        Time integration runs from early times to z=1 (lna=-ln(2)).
        """
        BG, params = args
        lna = self.lna_grid(BG, params)

        # This scan function is only used if on CPU.
        # For GPUs we vmap over the wavenumbers instead
        def scan_fun(_, ki):
            # evolution_one_k returns shape (Nlna, Ny)
            y = self.evolution_one_k(ki, lna, args) 
            return None, y

        if jax.default_backend() =='gpu':
            res = vmap(self.evolution_one_k,in_axes=[0,None,None])(self.k_axis_perturbations, lna, args)
        else: 
            _, res = lax.scan(scan_fun, None, self.k_axis_perturbations)      # res has shape (Nk, Nlna, Ny)

        res = row_major(res).transpose(2, 1, 0) # Transpose so the shape is (Ny, Nlna, Nk), easier for vmapping over in PT

        PT = self.make_output_table(lna, res, args)
        return PT

    def full_evolution_batched(self, args, k_chunk_size=100, args_dot=None):
        """
        Evolve perturbations for multiple wavenumber modes, for multiple cosmologies at once.

        Refactored so that a chunk of k is evaluated in parallel across all cosmologies,
        saving time (chunks with larger k finish quickly, expensive small k modes only
        evaluated once per batch).

        Parameters:
        -----------
        args : tuple
            Background cosmology and cosmological parameters (BG, params)
        k_chunk_size : int, optional
            Max number of wavenumbers per compiled kernel.  Defaults to 100.
        args_dot : tuple or None, optional
            Tangents of args with a leading direction axis, as in
            utils.batching.jvp_stage, which runs each k chunk.  Defaults to None
            (values only).

        Returns:
        --------
        utils.tables.PerturbationTable, or tuple
            Interpolatable table of perturbation evolution, with a leading 
            batch axis on every field.  If args_dot is not None, (table, its
            tangent with a leading direction axis).

        Notes:
        ------
        Thanks to the anonymous reviewer of https://arxiv.org/abs/2602.15104 for
        this suggestion.
        """
        if self.specs["PE_solver"] == "fixediter_kvaerno5":
            self = self.probe_structure(args, batched=True)
        lna, lna_dot = jvp_stage(self._lna_grid_vmapped, args, args_dot)
        # equal chunks (just one compiled kernel)
        n_k = len(self.k_axis_perturbations)
        k_chunk_size = equal_chunk(n_k, k_chunk_size)
        k_axis = jnp.concatenate([self.k_axis_perturbations, jnp.repeat(self.k_axis_perturbations[-1:], -n_k % k_chunk_size)])
        chunks = [jvp_stage(eqx.Partial(self._table_chunk, k_axis[i:i + k_chunk_size]), (lna, args),
                            None if args_dot is None else (lna_dot, args_dot))
                  for i in range(0, len(k_axis), k_chunk_size)]
        # concatenate and then just rewrite lna since it's shared across all chunks
        def concat(tables):
            PT = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=-1)[..., :n_k], *tables) # remove any padding
            return eqx.tree_at(lambda t: t.lna, PT, tables[0].lna)
        PT = concat([c[0] for c in chunks])
        return PT if args_dot is None else (PT, concat([c[1] for c in chunks]))

    def _lna_grid_vmapped(self, BG, params):
        """
        Output lna grid of the perturbation evolution for a batch of cosmologies.

        Parameters:
        -----------
        BG : background.Background
            Background cosmology, with a leading batch axis
        params : dict
            Cosmological parameters, with a leading batch axis

        Returns:
        --------
        jnp.array
            lna_grid of each cosmology, shape (num_cosmologies, specs["n_lna_PE"])
        """
        return vmap(self.lna_grid)(BG, params)
        
    @eqx.filter_jit
    def _evolve_chunk(self, k, lna, args):
        """
        Modes for the wavenumbers k and a batch of cosmologies, shape (len(k), B, Nlna, Ny).
        
        Parameters:
        -----------
        k : jnp.array
            1D axis of wavenumbers k for one chunk (units: Mpc^{-1})
        lna : array
            Logarithm of scale factor grid for output
        args : tuple
            Background cosmology and cosmological parameters (BG, params)

        Returns:
        --------
        array
            (len(k), num_cosmologies, Nlna, Ny) array of saved modes
        """
        BG, params = args
        per_k = lambda ki: vmap(self.evolution_one_k, in_axes=(None, 0, (0, 0)))(ki, lna, (BG, params))
        return vmap(per_k)(k)

    @eqx.filter_jit
    def _table_chunk(self, k, lna, args):
        """
        Output table for the wavenumbers k, batched over cosmologies.
        
        Parameters:
        -----------
        k : jnp.array
            1D axis of wavenumbers k for one chunk (units: Mpc^{-1})
        lna : array
            Logarithm of scale factor grid for output
        args : tuple
            Background cosmology and cosmological parameters (BG, params)

        Returns:
        --------
        array of utils.tables.PerturbationTable
            Organized perturbation data for interpolation for k chunk
        """
        modes = row_major(self._evolve_chunk(k, lna, args))
        return vmap(lambda l, m, a: self.make_output_table(l, m, a, k=k))(lna, modes.transpose(1, 3, 2, 0), args)

    def get_starting_time(self, k, args):
        """
        Determine superhorizon initial condition start time.

        Uses CLASS convention, which finds start and end times for tight coupling 
        between photons and baryons by computing when Thomson scattering becomes ineffective 
        relative to Hubble and horizon crossing time scales.

        Parameters:
        -----------
        args : tuple
            Background cosmology and cosmological parameters (BG, params)

        Returns:
        --------
        tuple
            (lna_start, lna_end) for tight coupling period

        Notes:
        ------
        Uses thresholds: τc/τh < 0.0015 (start), τh/τk < 0.07 (start),
        τc/τh > 0.015 (end), τc/τk > 0.01 (end).
        """
        BG, params = args

        # 1) Starting lna
        lna_start_range = jnp.linspace(-20.0, -10.0, 10000)

        # a) τc/τh  →  f1(lna) = BG.tau_c * BG.aH
        f1 = BG.tau_c(lna_start_range, params) * BG.aH(lna_start_range, params)
        # invert f1(lna) = thr1  →  lna = interp(thr1, f1, lna_range)
        lna1 = jnp.interp(self.specs["R_tc"], f1, lna_start_range)    # jnp.interp ends up being 
                                                        # faster than fast_interp through here
        # b) τh/τk  →  f2(lna) = k / BG.aH
        f2 = k / BG.aH(lna_start_range, params)
        # invert f2(lna) = thr2
        lna2 = jnp.interp(self.specs["R_large"], f2, lna_start_range)

        lna_ini = jnp.minimum(lna1, lna2)

        return lna_ini

    def initial_conditions_one_k(self, k, lna_ini, args):
        """
        Compute initial conditions for perturbation evolution.

        Sets up initial values for metric and fluid perturbations at early times
        using adiabatic initial conditions.

        Parameters:
        -----------
        k : float
            Wavenumber (units: Mpc^{-1})
        lna_ini : float
            Initial logarithm of scale factor
        args : tuple
            Background cosmology and cosmological parameters (BG, params)

        Returns:
        --------
        array
            Initial perturbation state vector

        Notes:
        ------
        Uses CLASS-style initial conditions with metric perturbations h and η.
        Assumes adiabatic initial conditions with vanishing isocurvature modes.
        """
        BG, params = args
        ### CLASS Initial Conditions ###
        a = jnp.exp(lna_ini)
        tau_ini = BG.tau(lna_ini)
        
        om = params["om"]

        metric_eta_ini = (1.-k**2*tau_ini**2/12./(15.+4.*params['R_nu'])*(5.+4.*params['R_nu'] - (16.*params['R_nu']*params['R_nu']+280.*params['R_nu']+325)/10./(2.*params['R_nu']+15.)*tau_ini*om))

        all_fluid_ini = jnp.concatenate([p.y_ini(k, tau_ini, params) for p in self.species_list])
        y_ini = jnp.concatenate((jnp.array([metric_eta_ini]), all_fluid_ini))
        
        return y_ini

    def recomb_grid_base(self, n):
        """
        Cosmology-independent base of the "recomb" lna grid. Node density is

        recomb_grid_density_floor + exp(-(lna - recomb_grid_lna_center)^2 / 2 recomb_grid_width^2)

        on [recomb_grid_lna_start, 0].

        Parameters:
        -----------
        n : int
            Number of grid points

        Returns:
        --------
        tuple
            (t0, w0, b, bp, jc):
            t0 : array, base nodes in lna, increasing from recomb_grid_lna_start to 0
            w0 : array, line-of-sight weights of the base nodes (trapezoid rule
                in the cumulative-density coordinate)
            b : array, shift window at t0: 1 from recomb_grid_lna_center - recomb_grid_core_below
                to recomb_grid_lna_center + recomb_grid_core_above, cosine tapers to 0 at
                recomb_grid_lna_start and at recomb_grid_lna_center + recomb_grid_taper_above
            bp : array, db/dlna at t0
            jc : int, index of a node where b = 1
        """
        return quadrature.peaked_grid(
            n,
            self.specs["recomb_grid_lna_start"],
            self.specs["recomb_grid_lna_center"],
            self.specs["recomb_grid_width"],
            self.specs["recomb_grid_density_floor"],
            self.specs["recomb_grid_core_below"],
            self.specs["recomb_grid_core_above"],
            self.specs["recomb_grid_taper_above"],
        )

    def lna_grid(self, BG, params):
        """
        Grid in lna with specs["n_lna_PE"] points.  If specs["lna_grid_mode"]
        is "uniform", returns a uniform grid from BG.lna_transfer_start to today
        with self.specs["n_lna_PE"] points (default 500).  

        If specs["lna_grid_mode"] is "recomb", self.specs["n_lna_PE"] defaults 
        to 300 and the grid is tighter around recombination, estimated from
        the visibility function by moving each node by recomb_grid_base's b(t0) times 
        the offset of the cosmology's visibility mean from specs["recomb_grid_lna_center"].

        Parameters:
        -----------
        BG : background.Background
            Background cosmology
        params : dict
            Cosmological parameters

        Returns:
        --------
        array
            Increasing lna nodes ending at 0
        """
        n = self.specs["n_lna_PE"]
        if self.specs["lna_grid_mode"] == "recomb":
            t0, _, b, _, _ = self.recomb_grid_base(n)
            u = jnp.linspace(self.specs["recomb_grid_vis_lna_min"], self.specs["recomb_grid_vis_lna_max"], 1800)
            g = vmap(lambda l: BG.visibility(l, params) / BG.aH(l, params))(u)   # visibility per unit lna
            mu = jnp.sum(u * g) / jnp.sum(g)
            return quadrature.shift_peaked_grid(t0, b, mu - self.specs["recomb_grid_lna_center"])
        return jnp.linspace(BG.lna_transfer_start,  0., n)

    def get_metric_derivatives(self, k, lna, y, BG, params, rsa_on):
        """
        Compute the metric perturbations derivatives.
        h' and eta' (with respect to lna).

        If RSA is off, simply solves full M&B equations.

        A bit more work is required when RSA is on. The following is the CLASS strategy.
        Computing metric_h_prime requires all fluid delta's, while computing delta requires metric_h_prime.
        The RSA strategy is to approximate photon and massless neutrino delta analytically, so we can't
        just solve the simultaneous coupled diff EQ. 
        Instead, we will use the fact that rho_delta_nu and rho_delta_g << rho_delta_m in matter domination.
        Their contributions are hence ignored in computing metric_h_prime, and we obtain a pretty accurate metric
        perturbation that then gets fed to the RSA species. 

        Parameters:
        -----------
        k : float
            Wavenumber (units: Mpc^{-1})
        lna : float
            Logarithm of scale factor
        y : array
            Current perturbation state vector, contains metric eta and all species
        BG : background.Background
            Background cosmology
        params : dict
            Cosmological parameters
        rsa_on : bool
            Whether the radiation streaming approximation is on

        Returns:
        --------
        tuple
            (metric_h_prime, metric_eta_prime, y)
        """
        a  = jnp.exp(lna)
        aH = BG.aH(lna, params)
        metric_eta = y[0]
        rsa_species = self.rsa_species() # False if tuple is empty. Otherwise rsa_species is a tuple ocntaining RSA species objects.

        sum_rho_delta = 0.
        sum_rho_plus_P_theta = 0.

        # A loop to get metric_h_prime first.
        for s in self.species_list:
            # If species has density perturbation, add to total.
            sum_rho_delta += jnp.where(
                rsa_on & s.use_rsa,
                0, # RSA species delta are ignored when RSA is on.
                s.rho_delta(lna, y, params)
            )
        metric_h_prime = 2./aH**2 * (k**2*metric_eta + 4.*jnp.pi*cnst.G*a**2/cnst.c_Mpc_over_s**2 * sum_rho_delta)

        # If RSA is on, the RSA species entries in y are bogus from the ODE solver.
        # Go through them and substitude for the analytic expressions.
        # y then has all corrected entries at this time step.
        species_args = (BG, params, self.species_list, self.species_dict)
        for s in rsa_species:
            y = jnp.where(
                rsa_on,
                s.rsa_substitute(k, lna, metric_h_prime, metric_eta, y, species_args),
                y
            )

        # Now even if RSA is on, the velocity perturbations theta of the RSA species are correctly recorded in y.
        # We can then obtain an accurate metric_eta_prime to move on.
        sum_rho_plus_P_theta = sum(s.rho_plus_P_theta(lna, y, params) for s in self.species_list)
        metric_eta_prime = 4.*jnp.pi*cnst.G*a**2/aH/k**2 * sum_rho_plus_P_theta / cnst.c_Mpc_over_s**2

        # Also return the substituted array y, so e.g. Baryon can access the corrected Photon velocity if RSA is on
        return metric_h_prime, metric_eta_prime, y

    def get_derivatives(self, lna, y, args):
        """
        Compute time derivatives for perturbation evolution.

        Assembles the full system of Einstein-Boltzmann equations for
        metric and fluid perturbations in synchronous gauge.

        Parameters:
        -----------
        lna : float
            Logarithm of scale factor
        y : array
            Current perturbation state vector
        args : tuple
            Wavenumber k and background cosmology (k, BG, params), plus the
            RSA switch lna_rsa as a fourth entry if any species has an RSA

        Returns:
        --------
        array
            Time derivatives of perturbation state
        """
        k, BG, params = args[:3]
        rsa_species = self.rsa_species() # Check for RSA species. Tuple is non-empty if so.
        rsa_on = lna > args[3] if rsa_species else False

        # In this step, obtain metric perturbations at the current time step.
        # We get a returned y state vector. It is identical to the one passed in if RSA is off.
        # Otherwise, this function also updates RSA entries with the correct analytic expressions in place
        # and returns it for other species to use (e.g. Baryon need Photon's theta_g, definition changes w/ RSA).
        metric_h_prime, metric_eta_prime, y = self.get_metric_derivatives(k, lna, y, BG, params, rsa_on)

        # Now loop over all species and assemble their respective y_primes
        args = (BG, params, self.species_list, self.species_dict)
        y_prime = jnp.array([metric_eta_prime])
        for i in range(len(self.species_list)):
            species = self.species_list[i]
            species_y_prime = species.y_prime(k, lna, metric_h_prime, metric_eta_prime, y, args)
            if species.use_rsa:
                species_y_prime = jnp.where(rsa_on, 0., species_y_prime) # Mask out RSA species derivaties after approximation kicks in.
            y_prime = jnp.concatenate((y_prime, species_y_prime))

        return y_prime

    def get_rsa_switch(self, k, args):
        """
        Determine when the radiation streaming approximation switches on.
        CLASS conditions: k*tau > specs["rsa_ktau_trigger"] and
        tau_c/tau > specs["rsa_tau_c_over_tau"]. The first lna at which both hold is
        used and RSA stays on afterwards.
        
        Parameters:
        -----------
        k : float
            Wavenumber (units: Mpc^{-1})
        args : tuple
            Background cosmology and cosmological parameters (BG, params)

        Returns:
        --------
        float
            lna_rsa: RSA is on for lna > lna_rsa. 1 (never) if the conditions are never met.
        """
        BG, params = args
        lna_range = jnp.linspace(-10., 0., 5000)
        tau = BG.tau(lna_range)
        on = (k*tau > self.specs["rsa_ktau_trigger"]) \
            & (BG.tau_c(lna_range, params)/tau > self.specs["rsa_tau_c_over_tau"])
        return jnp.where(jnp.any(on), lna_range[jnp.argmax(on)], 1.)

    def rsa_species(self):
        """
        Species with a radiation streaming approximation.

        Returns:
        --------
        tuple
            The species in species_list with use_rsa = True (empty unless specs["rsa"])
        """
        return tuple(s for s in self.species_list if s.use_rsa)

    @eqx.filter_jit
    def jacobian_pattern(self, args, batched, n_k=12, n_lna=64, n_probe=2):
        """
        Sparsity pattern of the Jacobian of get_derivatives with respect to
        the state; entry (i, j) of the output is True if dy_i'/dy_j != 0, 
        i.e. equation i's right-hand side depends on variable j. Checks for
        dependence at every input cosmology, n_k random wavenumbers, n_lna 
        random lna values, n_probe random state vectors y, and before and 
        after the RSA switch.

        Parameters:
        -----------
        args : tuple
            Background cosmology and cosmological parameters (BG, params),
            with a leading batch axis if batched
        batched : bool
            Whether args holds a batch of cosmologies
        n_k : int, optional
            Number of wavenumbers at which to probe.  Defaults to 12
        n_lna : int, optional
            Number of integration times lna spanning each mode's integration
            range at which to probe.  Defaults to 64.
        n_probe : int, optional
            Number of random state vectors y in J = partial f/partial y to probe.
            Defaults to 2 (one is sufficient for fully linear solves).

        Returns:
        --------
        array
            Boolean (Ny, Ny) pattern
        """
        n = 1 + sum(int(s.num_equations) for s in self.species_list)
        ks = jnp.geomspace(self.k_axis_perturbations[0], self.k_axis_perturbations[-1], n_k)
        ys = jax.random.normal(jax.random.PRNGKey(0), (n_probe, n))
        rsa = ((1.,), (-jnp.inf,)) if self.rsa_species() else ((),)   # RSA switch never / always on

        def one(args):
            def at_k(k):
                lna_start = jnp.minimum(self.get_starting_time(k, args), -10.)   # as in evolution_one_k
                def probe(acc, s):
                    for r in rsa:
                        jac = jax.jacfwd(lambda z: self.get_derivatives(lna_start * (1. - s), z, (k, *args, *r)))
                        acc = jnp.logical_or(acc, (vmap(jac)(ys) != 0).any(0))
                    return acc, None
                return lax.scan(probe, jnp.zeros((n, n), bool), jnp.linspace(0., 1., n_lna))[0]
            return vmap(at_k)(ks).any(0)

        return vmap(one)(args).any(0) if batched else one(args)    

    def probe_structure(self, args, batched):
        """
        Make a copy of this evolver whose solver (PE_solver="fixediter_kvaerno5") 
        uses the Jacobian structure of the cosmologies in args.

        Parameters:
        -----------
        args : tuple
            Background cosmology and cosmological parameters (BG, params),
            with a leading batch axis if batched
        batched : bool
            Whether args holds a batch of cosmologies

        Returns:
        --------
        PerturbationEvolver

        Notes:
        ------
        Requires concretized values, will not work under an outer jax.jit.
        """
        primal = jax.tree_util.tree_map(lambda x: lax.stop_gradient(x) if eqx.is_array(x) else x, args)
        pattern = jax._src.core.concrete_or_error(
            np.asarray, self.jacobian_pattern(primal, batched),
            "fixediter_kvaerno5 finds its Jacobian structure from concrete cosmologies, so it does not run "
            "under an outer jax.jit; use PE_solver='kvaerno5' there.")
        return eqx.tree_at(lambda pe: pe.jac_structure, self, jacobian_structure(pattern), is_leaf=lambda x: x is None)

    def evolution_one_k(self, k, lna, args):
        """
        Evolve perturbations for single wavenumber mode.

        Integrates Einstein-Boltzmann equations from early times through
        recombination to late times using adaptive time stepping.

        Parameters:
        -----------
        k : float
            Wavenumber (units: Mpc^{-1})
        lna : array
            Logarithm of scale factor grid for output
        args : tuple
            Background cosmology and cosmological parameters (BG, params)

        Returns:
        --------
        diffrax.Solution
            Dense solution object for interpolation

        """
        ### DIFFRAX INTEGRATION ###

        lna_start = self.get_starting_time(k, args) # Start and end times from tight coupling settings
        lna_end = 0.0

        # For small k's the superhorizon time can be set relatively late, but we impose a cutoff of z~20000 for all modes
        # at the very least.
        lna_start = jnp.minimum(lna_start, -10.)
    
        # Initial conditions for tight coupling
        y_ini = self.initial_conditions_one_k(k, lna_start, args)

        # Settings for post-tight coupling
        term = diffrax.ODETerm(self.get_derivatives)
        fixediter = self.specs["PE_solver"] == "fixediter_kvaerno5"
        if fixediter and self.jac_structure is None:
            raise ValueError("fixediter_kvaerno5 needs a Jacobian structure: see probe_structure.")
        solver = FixedIterKvaerno5(structure=self.jac_structure) if fixediter else diffrax.Kvaerno5(root_finder=chord_root_finder())

        # Three tiers: small k, large k, and the lensing-only extension above
        # specs["k_limber_start"] (inf unless the k-grid was extended for the
        # lensing potential -- see model_specs.get_k_axis_perturbations).
        rtol=jnp.where(
            k > self.specs["k_limber_start"],
            self.specs["rtol_limber_k_PE"],
            jnp.where(
                k > self.specs["k_split_PE"],
                self.specs["rtol_large_k_PE"],
                self.specs["rtol_small_k_PE"]
            )
        )

        atol=jnp.where(
            k > self.specs["k_limber_start"],
            self.specs["atol_limber_k_PE"],
            jnp.where(
                k > self.specs["k_split_PE"],
                self.specs["atol_large_k_PE"],
                self.specs["atol_small_k_PE"]
            )
        )

        stepsize_controller = diffrax.PIDController(pcoeff=self.specs["pcoeff_PE"], icoeff=self.specs["icoeff_PE"], dcoeff=self.specs["dcoeff_PE"], rtol=rtol, atol=atol, dtmax=self.specs["dtmax_PE"])
        solver_args = (k, *args)
        if self.rsa_species():
            # The derivatives jump at the RSA switch: step exactly onto it.
            lna_rsa = self.get_rsa_switch(k, args)
            stepsize_controller = diffrax.ClipStepSizeController(stepsize_controller, jump_ts=jnp.atleast_1d(lna_rsa))
            solver_args = (k, *args, lna_rsa)
        saveat = diffrax.SaveAt(ts=lna, solver_state=fixediter) # need to save the state so we can double check our inverses were good
        adjoint=self.adjoint()

        sol = diffrax.diffeqsolve(
            term, solver,
            t0=lna_start, t1=lna_end, dt0=1.e-2, y0=y_ini,
            stepsize_controller=stepsize_controller,
            max_steps=self.specs["max_steps_PE"],
            saveat=saveat,
            args=solver_args,
            adjoint=adjoint
        )

        ### END OF DIFFRAX INTEGRATION ###

        return check_structure(sol.ys, sol.solver_state) if fixediter else sol.ys

    def make_output_table(self, lna, modes, args, k=None):
        """
        Create interpolatable perturbation table from evolution results.

        Extracts key perturbation modes and computes derived quantities.

        Parameters:
        -----------
        lna : array
            Logarithm of scale factor grid
        modes : array
            Perturbation evolution results
        args : tuple
            Background cosmology and cosmological parameters (BG, params)
        k : array, optional
            Wavenumbers of the modes, if not the full k_axis_perturbations

        Returns:
        --------
        utils.tables.PerturbationTable
            Organized perturbation data for interpolation

        """
        k = self.k_axis_perturbations if k is None else k
        BG, params = args

        if self.rsa_species():
            # After the switch the saved RSA modes are frozen; replace them by their RSA values
            # (with the matching h') at every (lna, k) before deriving anything from them.
            lna_rsa = vmap(self.get_rsa_switch, in_axes=(0, None))(k, args)
            def substitute(lna_i, y, k_j, lna_rsa_j):
                return self.get_metric_derivatives(k_j, lna_i, y, BG, params, lna_i > lna_rsa_j)[2]
            modes = vmap(vmap(substitute, in_axes=(None, 1, 0, 0), out_axes=1),
                         in_axes=(0, 1, None, None), out_axes=1)(lna, modes, k, lna_rsa)

        metric_eta = modes[0]

        # Build per-species perturbation dicts first; theta_b_prime draws from them.
        species_perturbations = {
            s.name: s.output_perturbations(lna, modes, (BG, params))
            for s in self.species_list
        }

        # Baryon velocity derivative — backward-calculated from the Boltzmann equations.
        # Requires Baryon and Photon objects for cs2 and the photon-baryon coupling R.
        Baryon = self.species_list[self.species_dict["Baryon"]]
        Photon = self.species_list[self.species_dict["Photon"]]
        delta_b = species_perturbations["Baryon"]["delta"]
        theta_b = species_perturbations["Baryon"]["theta"]
        theta_g = species_perturbations["Photon"]["theta"]

        karr  = k[None, :]
        a     = jnp.exp(lna)[:, None]
        aH    = BG.aH(lna, params)[:, None]
        cs2   = Baryon.cs2(lna, (BG, params, self.species_list, self.species_dict))[:, None]
        R     = 4.*Photon.rho(lna, params)[:, None]/3./Baryon.rho(lna, params)[:, None]
        tau_c = BG.tau_c(lna, params)[:, None]

        theta_b_prime = -theta_b + cs2/aH*(karr**2*delta_b) + R/aH/tau_c*(theta_g-theta_b)

        # Sum density/velocity/shear over all species for metric derivatives and delta_m.
        sum_rho_delta        = jnp.zeros_like(modes[0])
        sum_rho_plus_P_theta = jnp.zeros_like(modes[0])
        sum_rho_plus_P_sigma = jnp.zeros_like(modes[0])
        sum_rho_delta_m      = jnp.zeros_like(modes[0])
        sum_rho_delta_cb     = jnp.zeros_like(modes[0])
        sum_rho_m            = 0.
        sum_rho_cb           = 0.

        for s in self.species_list:
            if s.num_equations > 0:
                rho_delta = vmap(s.rho_delta, in_axes=(0, 1, None))(lna, modes, params)
                sum_rho_delta        += rho_delta
                sum_rho_plus_P_theta += vmap(s.rho_plus_P_theta, in_axes=(0, 1, None))(lna, modes, params)
                sum_rho_plus_P_sigma += vmap(s.rho_plus_P_sigma, in_axes=(0, 1, None))(lna, modes, params)

                if s.is_matter:
                    sum_rho_delta_m += rho_delta
                    sum_rho_m       += s.rho(lna, params)
                    if "neutrino" not in s.name.lower():
                        sum_rho_delta_cb += rho_delta
                        sum_rho_cb       += s.rho(lna, params)

        delta_m = sum_rho_delta_m / sum_rho_m[:, None]
        delta_cb = sum_rho_delta_cb / sum_rho_cb[:, None]

        metric_h_prime     = 2./aH**2 * (karr**2*metric_eta + 4.*jnp.pi*cnst.G*a**2/cnst.c_Mpc_over_s**2 * sum_rho_delta)
        metric_eta_prime   = 4.*jnp.pi*cnst.G*a**2/aH * sum_rho_plus_P_theta / cnst.c_Mpc_over_s**2 / karr**2
        metric_alpha       = aH*(metric_h_prime + 6.*metric_eta_prime)/2./karr**2
        metric_alpha_prime = metric_eta/aH - 2.*metric_alpha \
                           - 12.*jnp.pi*cnst.G*a**2/aH * sum_rho_plus_P_sigma / cnst.c_Mpc_over_s**2 / karr**2

        return tables.PerturbationTable(
            k,
            lna,
            delta_m,
            delta_cb,
            theta_b_prime,
            metric_eta,
            metric_h_prime,
            metric_eta_prime,
            metric_alpha,
            metric_alpha_prime,
            species_perturbations,
        )


# PerturbationTable has moved to abcmb.utils.tables; abcmb.perturbations.PerturbationTable still works,
# with a warning.
_REGISTRY.append(("abcmb.perturbations.PerturbationTable", "1.2.0"))

def __getattr__(name):
    if name == "PerturbationTable":
        warnings.warn("abcmb.perturbations.PerturbationTable is deprecated since ABCMB 1.0.0 and will be "
                      "removed in 1.2.0. Use abcmb.utils.tables.PerturbationTable instead.",
                      FutureWarning, stacklevel=2)
        return tables.PerturbationTable
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
