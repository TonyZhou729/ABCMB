from jax import config
import jax.numpy as jnp
from jaxtyping import Array
import numpy as np
import equinox as eqx

import diffrax
import jax

import os
import warnings
file_dir = os.path.dirname(__file__)

from hyrex import hyrex
from . import background, perturbations, spectrum, model_specs
from .utils.deprecation import deprecated, _REGISTRY
from .utils.batching import stack_batch, jvp_stage_chunked, equal_chunk, xla_safe_chunk, drop_primordial, pad_directions
from .utils import tables
from .utils import knodes

from linx import BackgroundModel, AbundanceModel
from linx.nuclear import NuclearRates
from . import model_helpers

config.update("jax_enable_x64", True)


class Model(eqx.Module):
    """
    Model configuration and computation manager.

    Creates instances of fluid species based on user input and organizes
    them for computation. Manages the full pipeline from background
    evolution through CMB power spectrum computation.

    Attributes:
    -----------
    PE : perturbations.PerturbationEvolver
        ABCMB perturbations module
    SS : spectrum.SpectrumSolver
        ABCMB spectrum module
    RecModel : hyrex.recomb_model
        HyRex recombination module
    specs : dict
        A dictionary of run options (expected to be static)
    species_list : tuple 
        A list of all fluids in the user cosmology
    species_dict : dict 
        A dictionary containing the names of all fluids, in the same order as 
        they appear in species_list.
    PArthENoPE_CLASS_table  : Array 
        A 2D table for interpolation of the helium-4 mass fraction based
        on the user's input baryon density and Neff
    thermo_model_DNeff : linx.BackgroundModel
        A LINX background model for BBN thermodynamics
    abundanceModel : linx.AbundanceModel
        A LINX abundance model used for computing the helium-4 mass fraction
        given the user's input baryon density, Neff, neutron lifetime, and
        nuclear reaction rates.
    adjoint : diffrax.adjoint
        Adjoint mode for diffrax solves.  Default is ForwardMode.

    Methods:
    --------
    run_one_cosmology : Compute CMB angular and matter power spectra for one cosmology
    run_parallel_cosmologies : Compute the same spectra for several cosmologies at once (batched)
    run_parallel_cosmologies_jvp : Compute batched TT, TE, and EE spectra, with forward-mode derivatives
    __call__ : Deprecated alias of run_one_cosmology, to be removed in 1.2.0
    add_derived_parameters : Compute derived parameters
    run_cosmology_abbr : Run the pipeline on parameters that already include derived keys
    get_BG_pre_recomb : Get pre-recombination background and HyRex inputs
    run_post_recomb : Run the post-recombination stage (background, perturbations, spectra)
    get_PTBG : Get perturbation table and background cosmology
    get_BG : Get background cosmology
    get_BG_batched : Get background cosmology for several cosmologies at once, optionally with tangents
    """

    PE : perturbations.PerturbationEvolver
    SS : spectrum.SpectrumSolver
    RecModel : hyrex.recomb_model
    specs : dict

    species_list : tuple = ()
    species_dict : dict

    PArthENoPE_CLASS_table  : Array
    thermo_model_DNeff : BackgroundModel
    abundanceModel : AbundanceModel

    adjoint : "diffrax.adjoint" = eqx.field(static=True)

    ### ADDING SPECIES: add has_ parameter and add condition to append to tuple.
    # In the init, all species that are present within the model should be set to True.
    # All couplings present between species should be set to true. 
    def __init__(self,
                 user_species=None,
                 **kwargs
                 ):
        """
        Initialize Model instance.

        Sets up fluid species, recombination model, and spectrum solver
        based on configuration parameters.

        Parameters:
        -----------
        user_species : tuple
            A tuple of user-defined fluids to be included in the cosmology
        **kwargs : dict
            Configuration options passed as keyword arguments.
            Any unknown keys will be preserved for custom species extensibility.
        """

        # Pull adjoint out of kwargs before load_specs — it must NOT end up
        # inside self.specs (a non-JAX pytree leaf breaks lax.cond / filter_jit
        # tracing).
        adjoint = kwargs.pop("adjoint", diffrax.ForwardMode)

        # Fill in all user defined and missing specs parameters
        specs = model_specs.load_specs(kwargs)
        self.specs = specs

        # Populate all species
        self.species_list, self.species_dict = model_specs.populate_species(
            user_species,
            specs,
        )   

        # Initialize perturbation evolver
        k_axis_perturbations, k_axis_Pk_output = model_specs.get_k_axis_perturbations(specs)
        self.PE = perturbations.PerturbationEvolver(
            self.species_list,
            self.species_dict,
            k_axis_perturbations,
            specs,
            adjoint=adjoint,
        )

        # Intialize spectrum solver
        k_axis_transfer = model_specs.get_k_axis_transfer(specs)
        # ksets for the sparse grid 
        ksets = (knodes.resolve_ksets(specs["ksets"]).fit(float(specs["k_min"]), float(specs["k_max_cmb"]))
                  if specs["k_grid"] == "sparse" else None)
        self.SS = spectrum.SpectrumSolver(
            specs["l_min"],
            specs["l_max"],
            specs["lensing"],
            k_axis_transfer,
            k_axis_Pk_output,
            k_pivot=specs["k_pivot"],
            scale_sw=specs["scale_sw"],
            scale_isw=specs["scale_isw"],
            scale_dop=specs["scale_dop"],
            scale_pol=specs["scale_pol"],
            use_bessel_tables=specs["use_bessel_tables"],
            delta_l_max=specs["delta_l_max"],
            n_k_cmb=specs["k_size_cmb"],
            ksets=ksets,
            recomb_lna_grid=self.PE.recomb_grid_base(specs["n_lna_PE"]) if specs["lna_grid_mode"] == "recomb" else None,
            nonlinear=specs["nonlinear"],
            halofit_prescription=specs["halofit_prescription"],
            # use only k that were computed for Pk_lin
            halofit_k_min=float(k_axis_perturbations[0]),
            halofit_k_max=float(k_axis_perturbations[-1]),
            halofit_k_per_decade=specs["halofit_k_per_decade"],
        )

        # Initialize recombination model.
        self.RecModel = hyrex.recomb_model(adjoint=adjoint) # DO NOT CHANGE z1 FROM 0

        # Initialize BBN model
        self.PArthENoPE_CLASS_table = jnp.asarray(np.loadtxt(file_dir+'/sBBN_2025_CLASS.txt'))
        # initialize LINX
        if self.specs["bbn_type"].lower() == "linx":
            self.thermo_model_DNeff = BackgroundModel(adjoint=adjoint)
            self.abundanceModel = AbundanceModel(NuclearRates(nuclear_net=self.specs["linx_reaction_net"]), adjoint=adjoint)
        else:
            self.thermo_model_DNeff = None
            self.abundanceModel = None

        self.adjoint = adjoint

    # need this outside of the main jit context
    # since we want LINX/HyRex to run on CPU
    @deprecated(since="1.0.0", removed_in="1.2.0", alternative="Model.run_one_cosmology")
    def __call__(self, params : dict = {}):
        """
        Runs the full pipeline from background evolution through
        perturbation integration to CMB power spectrum computation.

        Parameters:
        -----------
        params : dict
            Cosmological parameters

        Returns:
        --------
        utils.tables.Output
            Bundle of CMB power spectra (ClTT, ClTE, ClEE) and their
            multipole grid l, linear matter power spectrum Pk (and the
            non-linear Pk_nl when ``nonlinear="halofit"``) and its k-grid,
            the Background and utils.tables.PerturbationTable objects, and the
            full parameter dict including derived keys.
        """
        full_params = self.add_derived_parameters(params)
        return self.run_cosmology_abbr(full_params)

    # need this outside of the main jit context
    # since we want LINX/HyRex to run on CPU
    def run_one_cosmology(self, params : dict = {}):
        """
        Runs the full pipeline from background evolution through
        perturbation integration to CMB power spectrum computation.

        Parameters:
        -----------
        params : dict
            Cosmological parameters

        Returns:
        --------
        utils.tables.Output
            Bundle of CMB power spectra (ClTT, ClTE, ClEE) and their
            multipole grid l, linear matter power spectrum Pk (and the
            non-linear Pk_nl when ``nonlinear="halofit"``) and its k-grid,
            the Background and utils.tables.PerturbationTable objects, and the
            full parameter dict including derived keys.
        """
        full_params = self.add_derived_parameters(params)
        return self.run_cosmology_abbr(full_params)

    def run_parallel_cosmologies(self, params_list, k_chunk_size=100, shard=True, spectra_chunk=32):
        """
        Batched evaluation of several cosmologies at once (uses a refactored pipeline
        for performance).

        Parameters:
        -----------
        params_list : list of dict
            Cosmological parameters, one dict per cosmology
        k_chunk_size : int, optional
            Number of wavenumbers per compiled perturbation kernel.  Defaults
            to 100.
        shard : bool, optional
            If True, split the cosmologies across the visible GPUs when there is more
            than one, padding the batch to a multiple of the GPU count by repeating the
            last cosmology (the padding is removed from the output).  With a single GPU,
            or none, nothing is split.  False keeps everything on one device.  Defaults
            to True.  Note the outputs of a padded batch, trimmed back to len(params_list),
            are held as a full copy on every GPU rather than split across them: pass a number
            of cosmologies that are multiple of the GPU count to avoid this.
        spectra_chunk : int or None, optional
            Largest number of cosmologies per device in each call of the spectrum stage 
            (smaller values reduce max memory).  The batch is automatically split into 
            equal-size chunks, padding to reach the input if necessary.  None runs the 
            whole batch at once.  Defaults to 32.

        Returns:
        --------
        utils.tables.Output
            Spectra, Background, and parameters with a leading batch axis; PT is None

        """
        num_cosmologies = len(params_list)
        params, _, shardfn, _, n_dev = stack_batch([self.add_derived_parameters(p) for p in params_list], shard=shard)
        BG, _ = self.get_BG_batched(params, shardfn=shardfn)
        
        PT = self.PE.full_evolution_batched((BG, params), k_chunk_size=k_chunk_size)

        # points interpolated per cosmology.  In JAX < 0.12.1, an XLA bug triggers on a single batched spline lookup with 
        # more than 2^27 entries.  So we will make sure we cap the chunk at 2^27 / (directions × n_points)
        n_points = max((self.specs["n_lna_PE"] - 1) * self.SS.k_axis_transfer.shape[0],
                       self.SS.n_lna_lensing * (self.SS.l_top - 1) if self.specs["lensing"] else 0)
        spectra_chunk = xla_safe_chunk(spectra_chunk, n_points)        
        chunk = equal_chunk(jax.tree_util.tree_leaves(params)[0].shape[0], spectra_chunk, n_dev if shardfn is not None else 1) 
        (Cls, Pk, Pk_nl), _ = jvp_stage_chunked(self._spectra_vmapped, (PT, BG, params), None, chunk, shardfn, lambda t: t)     
        # params may have been augmented by stack_batch, so trim x here to num_cosmologies
        if jax.tree_util.tree_leaves(params)[0].shape[0] > num_cosmologies:
            Cls, Pk, Pk_nl, params, BG = jax.tree_util.tree_map(lambda x: x[:num_cosmologies], (Cls, Pk, Pk_nl, params, BG))
        lensed = self.specs["lensing"]
        return tables.Output(Cls[0], Cls[1], Cls[2], Cls[3] if lensed else None, Cls[4] if lensed else None,
                      Pk, self.SS.ells, self.SS.k_axis_Pk_output, BG, None, params, Pk_nl=Pk_nl)

    def run_parallel_cosmologies_jvp(self, params_list, params_dots, k_chunk_size=100, shard=True, spectra_chunk="auto"):
        """
        Batched Cls and their forward-mode derivatives along several directions.

        Runs the stages of run_parallel_cosmologies one at a time under jax.jvp, with
        all directions pushed through each stage together, so the pipeline is solved
        once per call and keeps run_parallel_cosmologies' batching, k-chunking and
        sharding.

        Parameters:
        -----------
        params_list : list of dict
            Cosmological parameters including the derived ones (add_derived_parameters),
            one dict per cosmology
        params_dots : list of dict
            One dict per direction: tangents of entries of params_list, each a scalar
            or an array with a leading axis over the cosmologies; missing entries are
            zero. For a direction in the input parameters, take jax.jvp of
            add_derived_parameters for each cosmology.
        k_chunk_size : int, optional
            Number of wavenumbers per compiled perturbation kernel.  Defaults to 100.
        shard : bool, optional
            If True, split the cosmologies across the visible GPUs when there is more
            than one, padding the batch to a multiple of the GPU count by repeating the
            last cosmology (the padding is removed from the output).  With a single GPU,
            or none, nothing is split.  False keeps everything on one device.  Defaults
            to True.  Note the outputs of a padded batch, trimmed back to len(params_list),
            are held as a full copy on every GPU rather than split across them: pass a number
            of cosmologies that are multiple of the GPU count to avoid this.
        spectra_chunk : int, "auto", or None, optional
            Largest number of cosmologies per device in each call of the spectrum stage 
            (smaller values reduce max memory).  The batch is automatically split into 
            equal-size chunks, padding to reach the input if necessary.  Defaults to 
            "auto", which scales with the number of directions (4 for 6 directions).
            None runs the whole batch at once.

        Returns:
        --------
        utils.tables.Output
            Cls, background, and parameters with a leading batch axis, as in 
            run_parallel_cosmologies (Pk, Pk_nl, k, and PT are None), and derivatives along 
            params_dots in BG_batched_dot, params_batched_dot, ClTT_batched_dot, 
            ClTE_batched_dot, ClEE_batched_dot, plus Clpp_batched_dot and ClBB_batched_dot if 
            specs["lensing"], each of shape (n_directions, n_cosmologies) (for BG, params) or
            (n_directions, n_cosmologies, n_l) (for Cls).
        """
        num_cosmologies = len(params_list)
        params, params_dot, shardfn, dir_shardfn, n_dev = stack_batch(params_list, params_dots, shard)
        
        # strip out parameters of the primordial power spectrum that don't impact
        # BG, PT for faster gradients
        BGPT_params, BGPT_params_dot, active = drop_primordial(params, params_dot, self.SS.spectrum_only_params)
        if active.any():
            BG, BG_dot = self.get_BG_batched(BGPT_params, BGPT_params_dot, shardfn, dir_shardfn)
            PT, PT_dot = self.PE.full_evolution_batched((BG, BGPT_params), k_chunk_size=k_chunk_size,args_dot=(BG_dot, BGPT_params_dot))
            BG_dot, PT_dot = pad_directions((BG_dot, PT_dot), active)
        else: # if e.g. only A_s and n_s derivatives were requested
            BG, _ = self.get_BG_batched(BGPT_params, shardfn=shardfn)
            PT = self.PE.full_evolution_batched((BG, BGPT_params), k_chunk_size=k_chunk_size)
            zeros = lambda x: jnp.zeros((len(active),) + x.shape, x.dtype)
            # build all-zero tangents
            BG_dot, PT_dot = jax.tree_util.tree_map(zeros, eqx.filter((BG, PT), eqx.is_inexact_array))

        # need additional chunking for memory management through e.g. spectra
        if spectra_chunk == "auto":
            spectra_chunk = max(1, 28 // (1 + len(params_dots)))
        n_points = max((self.specs["n_lna_PE"] - 1) * self.SS.k_axis_transfer.shape[0],
                       self.SS.n_lna_lensing * (self.SS.l_top - 1) if self.specs["lensing"] else 0)
        spectra_chunk = xla_safe_chunk(spectra_chunk, max(1, len(params_dots)) * n_points) # needed for JAX < 0.12.1
        chunk = equal_chunk(jax.tree_util.tree_leaves(params)[0].shape[0], spectra_chunk, n_dev if shardfn is not None else 1)
        Cls, Cls_dot = jvp_stage_chunked(self._cls_vmapped, (PT, BG, params), (PT_dot, BG_dot, params_dot),
                                         chunk, shardfn, dir_shardfn)        
        # remove any padding that may have been added to fill the GPU
        if jax.tree_util.tree_leaves(params)[0].shape[0] > num_cosmologies:
            Cls, params, BG = jax.tree_util.tree_map(lambda x: x[:num_cosmologies], (Cls, params, BG))
            Cls_dot, BG_dot, params_dot = jax.tree_util.tree_map(lambda x: x[:, :num_cosmologies],
                                                                 (Cls_dot, BG_dot, params_dot))
        lensed = self.specs["lensing"]
        return tables.Output(Cls[0], Cls[1], Cls[2], Cls[3] if lensed else None, Cls[4] if lensed else None,
                      None, self.SS.ells, None, BG, None, params,
                      ClTT_batched_dot=Cls_dot[0], ClTE_batched_dot=Cls_dot[1], ClEE_batched_dot=Cls_dot[2],
                      Clpp_batched_dot=Cls_dot[3] if lensed else None, ClBB_batched_dot=Cls_dot[4] if lensed else None,
                      BG_batched_dot=BG_dot, params_batched_dot=params_dot)

    run_cosmology_abbr     = model_helpers.run_cosmology_abbr
    get_BG_pre_recomb      = model_helpers.get_BG_pre_recomb
    run_post_recomb       = model_helpers.run_post_recomb
    get_PTBG               = model_helpers.get_PTBG
    get_BG                 = model_helpers.get_BG
    add_derived_parameters = model_helpers.add_derived_parameters

    get_BG_batched             = model_helpers.get_BG_batched
    _get_BG_pre_recomb_vmapped = model_helpers._get_BG_pre_recomb_vmapped
    _get_BG_vmapped            = model_helpers._get_BG_vmapped
    _spectra_vmapped           = model_helpers._spectra_vmapped
    _cls_vmapped               = model_helpers._cls_vmapped


# Output has moved to abcmb.utils.tables; abcmb.main.Output still works, with a warning.
_REGISTRY.append(("abcmb.main.Output", "1.2.0"))

def __getattr__(name):
    if name == "Output":
        warnings.warn("abcmb.main.Output is deprecated since ABCMB 1.0.0 and will be removed in 1.2.0. "
                      "Use abcmb.utils.tables.Output instead.", FutureWarning, stacklevel=2)
        return tables.Output
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
