import numpy as np
import jax.numpy as jnp

from . import species
from .utils imoprt knodes

def load_specs(input_specs):

    specs = {}

    specs["use_LCDM_species"] = input_specs.get("use_LCDM_species", True)

    ### INPUT RELATED specs PARAMS ###
    # For reionization, input tau_reion the optical depth, or z_reion the hydrogen redshift?
    # WARNING: If the following parameter is set to True (by default) and the user inputs z_reion instead of tau_reion,
    # the default tau_reion will be used irrespective of the user input. The same is true if the user inputs tau_reion when
    # this is set to False. 
    specs["input_tau_reion"] = input_specs.get("input_tau_reion", True) 

    ### OUTPUT RELATED specs PARAMS ###
    specs["l_min"]     = input_specs.get("l_min", 2)
    specs["l_max"]     = input_specs.get("l_max", 2500)
    specs["lensing"]   = input_specs.get("lensing", False)
    specs["k_max"] = input_specs.get("k_max", 0.5)

    ### NON-LINEAR MATTER POWER SPECTRUM ###
    # "" for linear only, "halofit" to apply HALOFIT (abcmb.external.halofit) to the
    # P(k) output (Output.Pk_nl) and to the lensing potential.  HALOFIT's
    # sigma(R) integrals need P_lin(k) out to k ~ 100 Mpc^-1.
    # Rather than extrapolating, they run over the perturbation k-grid, so 
    # log-spaced high-k extension (k_tail_max; off by default) is switched 
    # on by "halofit".
    nonlinear = input_specs.get("nonlinear", "")
    if nonlinear in (None, False):
        nonlinear = ""
    elif nonlinear is True:
        nonlinear = "halofit"
    specs["nonlinear"]            = str(nonlinear).lower()
    specs["halofit_prescription"] = input_specs.get("halofit_prescription", "takahashi2012")
    specs["halofit_k_per_decade"] = input_specs.get("halofit_k_per_decade", 80)  # sampling of the sigma(R) integrands

    ### BBN ###
    specs["bbn_type"] = input_specs.get("bbn_type", "")
    specs["linx_reaction_net"] = input_specs.get("linx_reaction_net", "key_PRIMAT_2023")

    ### Boltzmann Hierarchy Cutoffs ###
    specs["l_max_g"]     = input_specs.get("l_max_g", 12)
    specs["l_max_pol_g"] = input_specs.get("l_max_pol_g", 10)
    specs["l_max_massless_nu"]    = input_specs.get("l_max_massless_nu", 17)
    specs["l_max_massive_nu"]  = input_specs.get("l_max_massive_nu", 17)

    ### CLASS Fluid Approximations ###

    # Massless Neutrino UFA.
    specs["ufa_ktau_trigger"] = input_specs.get("ufa_ktau_trigger", 30) # CLASS default k*tau above which UFA kicks in.  
                                                                        # 0 or None to turn off.

    # Massive Neutrion 3EFA
    specs["3efa_ktau_trigger"] = input_specs.get("3efa_ktau_trigger", 31.) # CLASS default k*tau above which 3-equation fluid approx kicks in.  

    # Photon and Massless Neutrino RSA
    specs["rsa"]                = input_specs.get("rsa", True) # Explicit flag to turn RSA on or off. 
    specs["rsa_ktau_trigger"]   = input_specs.get("rsa_ktau_trigger", 240.) # Higher than CLASS default, much more accuracy at almost no additional cost
    specs["rsa_tau_c_over_tau"] = input_specs.get("rsa_tau_c_over_tau", 5.)

    ### Perturbation k-grid resolution ###
    specs["k_grid"]                 = input_specs.get("k_grid", "sparse")
        if specs["k_grid"] not in ("sparse", "dense"):
            raise ValueError(f"k_grifd must be 'sparse' or 'dense', not {specs['k_grid']!r}")
    specs["k_sets"]                 = input_specs.get("k_sets","") # falls back to LCDM sets
    # for dense k grid
    specs["k_step_sub"]             = input_specs.get("k_step_sub", 5.e-2)
    specs["k_step_super"]           = input_specs.get("k_step_super", 2.e-3)
    specs["k_step_transition"]      = input_specs.get("k_step_transition", 2.e-1)
    specs["k_step_super_reduction"] = input_specs.get("k_step_super_reduction", 1.e-1)


    specs["k_min_tau0"]             = input_specs.get("k_min_tau0", 1.e-1)
    specs["k_max_tau0_over_l_max"]  = input_specs.get("k_max_tau0_over_l_max", 1.8)
    # Extra multipoles computed beyond l_max so that the lensed spectra are
    # accurate up to l_max. Mirrors CLASS's precision parameter of the same
    # name (precisions.h, default 500), which CLASS folds into l_scalar_max
    # before deriving k_max (input.c: ppt->l_scalar_max += ppr->delta_l_max).
    specs["delta_l_max"]            = input_specs.get("delta_l_max", specs["l_max"]//2)
    # Sampling of the k-grid above the CMB ceiling, used only for the CMB lensing potential and HALOFIT.
    specs["k_per_decade_for_pk"]    = input_specs.get("k_per_decade_for_pk", 20. if specs["nonlinear"] == "halofit" else 10.)
    specs["k_per_decade_for_bao"]   = input_specs.get("k_per_decade_for_bao", 70.)
    specs["k_bao_center"]           = input_specs.get("k_bao_center", 3.)
    specs["k_bao_width"]            = input_specs.get("k_bao_width", 4.)
    # CLASS's "full Limber" k_max for C_l^phiphi. Set to 0 to disable the extension.
    specs["k_max_limber_over_l_max"] = input_specs.get("k_max_limber_over_l_max", 1.e-3)
    # k_tail_max > 0 continues the same log-spaced extension at least up to k_tail_max (Mpc^-1), with or
    # without lensing, e.g. for P(k) beyond the CMB range.
    # HALOFIT is only accurate while k_tail_max is well above the non-linear scale k_sigma(z), 
    # and so using HALOFIT automatically sets this parameter to 100 Mpc^-1.
    specs["k_tail_max"]             = input_specs.get("k_tail_max", 100. if specs["nonlinear"] == "halofit" else 0.)
    specs["H0_fid"]                 = input_specs.get("H0_fid", 2.255560e-04)
    specs["tau0_fid"]               = input_specs.get("tau0_fid",1.418668e+04)
    specs["rs_rec_fid"]             = input_specs.get("rs_rec_fid", 1.446279e+02)

    ### Transfer integration k-grid resolution ###
    specs["k_transfer_linstep"] = input_specs.get("k_transfer_linstep", 4.5e-1)
    specs["k_transfer_logstep"] = input_specs.get("k_transfer_logstep", 170.)
    specs["tau_rec_fid"]        = input_specs.get("tau_rec_fid", 281.040565)

    ### Pivot scale ###
    specs["k_pivot"]            = input_specs.get("k_pivot", 0.05)

    ### lna grid settings ###
    # "uniform" for a uniform grid of n_lna_PE lna values from the start of the transfer functions
    # to today, or "recomb" for grid whose density increases near the peak of the visibility 
    # function, allowing a smaller n_lna_PE (faster, less memory).  Slightly worse accuracy 
    # (e.g. errors of 5e-4 vs 1e-4), so "uniform" is used by default.  "recomb" recommended for
    # batched evaluation.
    specs["lna_grid_mode"] = input_specs.get("lna_grid_mode", "uniform")
    if specs["lna_grid_mode"] not in ("uniform", "recomb"):
        raise ValueError(f"lna_grid_mode must be 'uniform' or 'recomb', not {specs['lna_grid_mode']!r}")
    specs["n_lna_PE"] = input_specs.get("n_lna_PE", 300 if specs["lna_grid_mode"]=="recomb" else 500)
    
    # Base nodes are on [lna_start, 0] with density [density_floor + exp(-(lna - lna_center)^2 / 2 width^2)].
    # Denser spacing is needed around the peak of the visibility function, from lna_center - core_below to 
    # lna_center + core_above.  Center moves according to input parameters by mu - lna_center, where mu is
    # the mean lna of the visibility over [vis_lna_min, vis_lna_max]. The shift tapers to 0 at lna_start
    # and at lna_center + taper_above.
    specs["recomb_grid_lna_start"]     = input_specs.get("recomb_grid_lna_start", -7.7)
    specs["recomb_grid_lna_center"]    = input_specs.get("recomb_grid_lna_center", -6.99)
    specs["recomb_grid_width"]         = input_specs.get("recomb_grid_width", 0.4)
    specs["recomb_grid_density_floor"] = input_specs.get("recomb_grid_density_floor", 0.4)
    specs["recomb_grid_core_below"]    = input_specs.get("recomb_grid_core_below", 0.3)
    specs["recomb_grid_core_above"]    = input_specs.get("recomb_grid_core_above", 0.6)
    specs["recomb_grid_taper_above"]   = input_specs.get("recomb_grid_taper_above", 1.6)
    specs["recomb_grid_vis_lna_min"]   = input_specs.get("recomb_grid_vis_lna_min", -7.7)
    specs["recomb_grid_vis_lna_max"]   = input_specs.get("recomb_grid_vis_lna_max", -5.9)


    ### Set perturbations initial condition time ###
    specs["R_tc"] = input_specs.get("R_tc", 0.0015)
    specs["R_large"] = input_specs.get("R_large", 0.07)

    ### Perturbation Evolver Diffrax Settings ###
    specs["max_steps_PE"]    = input_specs.get("max_steps_PE", 2048)
    specs["PE_solver"]       = input_specs.get("PE_solver", "fixediter_kvaerno5")
    if specs["PE_solver"] not in ("kvaerno5", "fixediter_kvaerno5"):
        raise ValueError(f"PE_solver must be 'kvaerno5' or 'fixediter_kvaerno5', not {specs['PE_solver']!r}")
    # Step size controller
    specs["k_split_PE"]      = input_specs.get("k_split_PE", 0.01)
    specs["rtol_small_k_PE"] = input_specs.get("rtol_small_k_PE", 1.e-5)
    specs["rtol_large_k_PE"] = input_specs.get("rtol_large_k_PE", 1.e-4)
    specs["atol_small_k_PE"] = input_specs.get("atol_small_k_PE", 1.e-10)
    specs["atol_large_k_PE"] = input_specs.get("atol_large_k_PE", 1.e-6)
    # The lensing potential needs k modes above the CMB power spectrum 
    # These modes only need phi+psi at late times, which is
    # smooth; resolving their photon oscillations to rtol_large_k_PE costs more
    # solver steps than every CMB mode combined, so we split this solve:
    specs["rtol_limber_k_PE"] = input_specs.get("rtol_limber_k_PE", 1.e-3)
    specs["atol_limber_k_PE"] = input_specs.get("atol_limber_k_PE", 1.e-5)
    specs["pcoeff_PE"]       = input_specs.get("pcoeff_PE", 0.25)
    specs["icoeff_PE"]       = input_specs.get("icoeff_PE", 0.8)
    specs["dcoeff_PE"]       = input_specs.get("dcoeff_PE", 0.)
    specs["dtmax_PE"]        = input_specs.get("dtmax_PE", 0.03)

    ### Physical contributions to CMB temperature transfer function ###
    specs["scale_sw"]  = input_specs.get("scale_sw", 1)
    specs["scale_isw"] = input_specs.get("scale_isw", 1)
    specs["scale_dop"] = input_specs.get("scale_dop", 1)
    specs["scale_pol"] = input_specs.get("scale_pol", 1)

    ### BESSEL FUNCTION OPTIONS ###
    # Switch between "True" to interpolate from Bessel table or "False" to compute recurrence relations.
    # Table tabulation stops at l=5000, but is slightly faster. User has the freedom to opt not to use tables
    # below the limit. As default, automatically set to use table as long as requested l_max (base+lensing) 
    # is below that limit, else automatically set to compute. 
    l_max_eff = specs["l_max"] + (specs["delta_l_max"] if specs["lensing"] else 0)
    can_use_table = l_max_eff <= 5000
    if not can_use_table:
        specs["use_bessel_tables"] = False
    else:
        specs["use_bessel_tables"] = input_specs.get("use_bessel_tables", can_use_table)

    # Preserve any unknown keys for custom species extensibility
    for key, value in input_specs.items():
        if key not in specs:
            specs[key] = value

    return specs

def populate_species(user_species, specs):
    species_list = ()
    species_dict = {}

    lcdm_species = (
        species.DarkEnergy,
        species.ColdDarkMatter,
        species.Baryon,
        species.Photon,
        species.MasslessNeutrino
    )

    i = 0
    diffrax_vector_idx = 1

    # Add baseline LCDM species if needed.
    if specs["use_LCDM_species"]:
        for s in lcdm_species:
            instance = s(diffrax_vector_idx, specs) # Creates an instance of s. init is now consistent across all species
            species_list = species_list + (instance,)
            species_dict[instance.name] = i

            i += 1
            diffrax_vector_idx += instance.num_equations

    if user_species is not None:
        for s in user_species:
            instance = s(diffrax_vector_idx, specs)
            species_list = species_list + (instance,)
            species_dict[instance.name] = i

            i += 1
            diffrax_vector_idx += instance.num_equations

    return species_list, species_dict

def get_k_axis_perturbations(specs):
    ks = []   # grown dynamically; k_max now scales with delta_l_max

    H0_fid     = specs["H0_fid"]
    tau0_fid   = specs["tau0_fid"]
    rs_rec_fid = specs["rs_rec_fid"]
    k_rec_fid  = 2.*jnp.pi/rs_rec_fid

    k_min = specs["k_min_tau0"] / tau0_fid
    # CLASS raises l_scalar_max by delta_l_max when lensing is on *before*
    # computing k_max, so the transfer integral stays accurate over the whole
    # buffered range. Do the same here.
    l_max_eff = specs["l_max"] + (specs["delta_l_max"] if specs["lensing"] else 0)
    k_max = specs["k_max_tau0_over_l_max"] / tau0_fid * l_max_eff

    if specs["k_grid"] == "sparse":
        sets = knodes.fit_sets(knodes.parse_sets(specs["k_sets"] or knodes.LCDM_PANELS), float(k_min), float(k_max))
        specs["k_sets"] = knodes.format_sets(sets)
        ks.extend(float(x) for x in knodes.sets_nodes(sets))
        k = k_max = ks[-1] # skip the grid setting logic below for dense grids
    else:
        k = k_min
        ks.append(k)
    while k < k_max: # dense setup
        step = (specs["k_step_super"]
                + 0.5 * (jnp.tanh((k-k_rec_fid)/k_rec_fid/specs["k_step_transition"])+1.)
                * (specs["k_step_sub"]-specs["k_step_super"])) * k_rec_fid

        scale2 = H0_fid**2

        step *= (k**2/scale2+1.)/(k**2/scale2+1./specs["k_step_super_reduction"])

        k += step
        ks.append(k)

    specs["k_min"]     = k_min
    specs["k_max_cmb"] = k

    # If the user specified a k_max above the current, we should add these as well.
    if k < specs["k_max"]:
        k_max = specs["k_max"]
        
        while k < k_max:
            step = 0.005

            k += step
            ks.append(k)

    # --- CMB lensing potential extension ------------------------------------
    # CLASS's "full Limber" scheme for C_l^phiphi. The Limber integral samples
    # k = (l+1/2)/chi and therefore runs far past the ceiling the line-of-sight
    # transfer functions need.
    #
    # Only the lensing k-integral sees these modes: the transfer grid still stops
    # at k_max_cmb.
    
    specs["k_limber_start"] = np.inf
    k_max_limber = specs["k_max_limber_over_l_max"] * l_max_eff if specs["lensing"] else 0.
    k_max_limber = max(k_max_limber, specs["k_tail_max"])
    if k < k_max_limber:
        specs["k_limber_start"] = float(k)
        ln_bao_center = np.log(specs["k_bao_center"] * k_rec_fid)
        ln_bao_width  = np.log(specs["k_bao_width"])
        while k < k_max_limber:
            k_per_decade = (
                specs["k_per_decade_for_pk"]
                + (specs["k_per_decade_for_bao"] - specs["k_per_decade_for_pk"])
                * (1. - np.tanh(((np.log(k) - ln_bao_center)/ln_bao_width)**4))
            )
            k = k * 10.**(1./k_per_decade)
            ks.append(k)

    ks = np.asarray(ks)
    # Number of leading nodes that cover the CMB range -- CLASS's k_size_cl. 
    specs["k_size_cmb"] = int(np.searchsorted(ks, specs["k_max_cmb"], side="right"))
    # CLASS takes the transfer q_max straight off the top of that slice
    # (transfer.c: q_max = ppt->k[...k_size_cl-1]). Record it so the transfer
    # grid cannot run past the range the source spline was built on.
    specs["k_max_pert"] = float(ks[specs["k_size_cmb"]-1])
    k_axis_Pk_output = ks[np.where(ks<=specs["k_max"])]

    return jnp.array(ks), jnp.array(k_axis_Pk_output)

def get_k_axis_transfer(specs):
    ks = [] 

    k_period = 2*jnp.pi/(specs["tau0_fid"] - specs["tau_rec_fid"])

    k = specs["k_min"]
    ks.append(k)
    while k < specs["k_max_cmb"]:
        k = k \
            + k_period * specs["k_transfer_linstep"] * k \
            / (k + specs["k_transfer_linstep"]/specs["k_transfer_logstep"])
        ks.append(k)

    ks = np.asarray(ks)
    # The loop above exits one step *past* k_max_cmb, which would put the final
    # node beyond PT.k[-1] and make the source interpolation in spectrum.py
    # extrapolate (interpax CubicSpline does not clamp). CLASS discards the
    # overshooting node for the same reason (transfer.c: "also checking if we
    # overshot the last point").
    ks = ks[ks <= specs["k_max_pert"]]
    return jnp.array(ks)
