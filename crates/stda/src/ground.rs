use mctc::data::covalent_radius_full;
use mctc::env::Real;
use mctc::io::{Lattice, PeriodicBoundary, Structure};
use ndarray::{Array1, Array2};

use tb::error::{Error, Result};
use tb::integral::{compute_overlap, dipole::compute_dipole, kinetic::compute_kinetic};
use tb::lapack::solve_generalized_eigenvalue_sygvd;
use tb::properties::ExcitationMethod;
use tb::scf::spin::{validate_spin_occupation_model, SpinOccupation};
use tb::solvation::{Cm5Correction, Solvent};
use tb::wavefunction::get_fermi_filling;

use super::basis::{StdaBasis, StdaShell};
use super::parameters::{
    element, hardness, load, total_valence_electrons, valence_electrons, ParameterKind,
    StdaParameterSet, StdaParams, EV_PER_HARTREE, HARTREE_PER_EV,
};

const K_B_EV_PER_K: Real = 3.166_808_578_545_117e-6 * EV_PER_HARTREE;
const XTB4STDA_ETEMP_K: Real = 300.0;
const XTB4STDA_XTEMP_K: Real = 0.0;

#[derive(Debug, Clone, Copy)]
struct Xtb4StdaTemperatureSchedule {
    vtb_charge_kt_ev: Real,
    final_xtb_kt_ev: Real,
}

fn xtb4stda_temperature_schedule() -> Xtb4StdaTemperatureSchedule {
    // xtb4stda keeps VTB charge generation and final xTB at separate Fermi temperatures.
    Xtb4StdaTemperatureSchedule {
        vtb_charge_kt_ev: XTB4STDA_ETEMP_K * K_B_EV_PER_K,
        final_xtb_kt_ev: XTB4STDA_XTEMP_K * K_B_EV_PER_K,
    }
}

#[derive(Debug, Clone)]
pub(crate) struct StdaGroundState {
    pub(crate) method: ExcitationMethod,
    pub(crate) basis: StdaBasis,
    pub(crate) orbitals: StdaSpinState,
    pub(crate) dipole: [Array2<Real>; 3],
}

#[derive(Debug, Clone)]
pub(crate) enum StdaSpinState {
    Closed(StdaOrbitals),
    Open {
        alpha: StdaOrbitals,
        beta: StdaOrbitals,
        nuhf: usize,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct StdaOrbitals {
    pub(crate) coeff: Array2<Real>,
    pub(crate) energies_ha: Array1<Real>,
    pub(crate) occ: Array1<Real>,
}

pub(crate) fn compute_ground_state(structure: &Structure) -> Result<StdaGroundState> {
    let vtb_params = load(ParameterKind::Vtb)?;
    let xtb_params = load(ParameterKind::Xtb)?;
    compute_ground_state_for_pair(structure, vtb_params, xtb_params)
}

pub(crate) fn compute_ground_state_with_parameters(
    structure: &Structure,
    params: &StdaParameterSet,
) -> Result<StdaGroundState> {
    compute_ground_state_for_pair(structure, &params.vtb, &params.xtb)
}

fn compute_ground_state_for_pair(
    structure: &Structure,
    vtb_params: &StdaParams,
    xtb_params: &StdaParams,
) -> Result<StdaGroundState> {
    let cn = stda_coordination_numbers(structure);
    let temperatures = xtb4stda_temperature_schedule();
    let spin =
        validate_spin_occupation_model(structure, total_valence_electrons(structure)?, true)?;

    if spin.nuhf != 0 {
        return compute_open_shell_ground_state(
            structure,
            &cn,
            vtb_params,
            xtb_params,
            spin,
            temperatures,
        );
    }

    let initial_charges = electronegativity_charges(structure, vtb_params, &cn)?;
    let vtb_first = solve_model(
        structure,
        vtb_params,
        &initial_charges,
        &cn,
        false,
        SpinMode::Closed,
        None,
        temperatures.vtb_charge_kt_ev,
    )?;
    let mulliken = mulliken_charges(
        structure,
        &vtb_first.core.basis,
        &vtb_first.core.overlap,
        &vtb_first.density,
    )?;
    let cm5 = cm5_charges(structure, &mulliken);
    let vtb_second_core = core_with_charges(structure, vtb_params, &cm5, &cn, &vtb_first.core)?;
    let vtb_second = solve_model_orbitals(
        structure,
        vtb_params,
        &cm5,
        &vtb_second_core,
        false,
        SpinMode::Closed,
        None,
        temperatures.vtb_charge_kt_ev,
    )?;
    let mulliken = mulliken_charges(
        structure,
        &vtb_second_core.basis,
        &vtb_second_core.overlap,
        &vtb_second.density,
    )?;
    let cm5 = cm5_charges(structure, &mulliken);
    let xtb = solve_model(
        structure,
        xtb_params,
        &cm5,
        &cn,
        true,
        SpinMode::Closed,
        None,
        temperatures.final_xtb_kt_ev,
    )?;
    let lattice = stda_lattice(structure)?;
    let mut dipole = compute_dipole(&xtb.core.basis, structure, lattice)
        .map_err(|err| Error::Integral(err.to_string()))?;
    convert_to_electric_dipole(&mut dipole, &xtb.core.overlap, &xtb.core.basis, structure);

    Ok(StdaGroundState {
        method: ExcitationMethod::StdaXtb,
        basis: xtb.core.basis,
        orbitals: xtb.orbitals,
        dipole,
    })
}

fn compute_open_shell_ground_state(
    structure: &Structure,
    cn: &[Real],
    vtb_params: &StdaParams,
    xtb_params: &StdaParams,
    spin: SpinOccupation,
    temperatures: Xtb4StdaTemperatureSchedule,
) -> Result<StdaGroundState> {
    compute_open_shell_ground_state_with_observer(
        structure,
        cn,
        vtb_params,
        xtb_params,
        spin,
        temperatures,
        &mut || {},
    )
}

fn compute_open_shell_ground_state_with_observer(
    structure: &Structure,
    cn: &[Real],
    vtb_params: &StdaParams,
    xtb_params: &StdaParams,
    spin: SpinOccupation,
    temperatures: Xtb4StdaTemperatureSchedule,
    on_core_build: &mut impl FnMut(),
) -> Result<StdaGroundState> {
    let initial_charges = electronegativity_charges(structure, vtb_params, cn)?;
    let initial_core =
        build_model_core_counted(structure, vtb_params, &initial_charges, cn, on_core_build)?;
    let vtb_first = solve_model_orbitals(
        structure,
        vtb_params,
        &initial_charges,
        &initial_core,
        false,
        SpinMode::Open(spin),
        None,
        temperatures.vtb_charge_kt_ev,
    )?;
    let vtb_second = solve_model_orbitals(
        structure,
        vtb_params,
        &initial_charges,
        &initial_core,
        false,
        SpinMode::Open(spin),
        Some(&vtb_first.valence_spin),
        temperatures.vtb_charge_kt_ev,
    )?;
    let mulliken_second = mulliken_charges(
        structure,
        &initial_core.basis,
        &initial_core.overlap,
        &vtb_second.density,
    )?;
    let cm5 = cm5_charges(structure, &mulliken_second);
    let vtb_final_core = core_with_charges(structure, vtb_params, &cm5, cn, &initial_core)?;
    let vtb_final = solve_model_orbitals(
        structure,
        vtb_params,
        &cm5,
        &vtb_final_core,
        false,
        SpinMode::Open(spin),
        Some(&vtb_second.valence_spin),
        temperatures.vtb_charge_kt_ev,
    )?;
    let mulliken_final = mulliken_charges(
        structure,
        &vtb_final_core.basis,
        &vtb_final_core.overlap,
        &vtb_final.density,
    )?;
    let cm5_final = cm5_charges(structure, &mulliken_final);
    let xtb = solve_model_counted(
        structure,
        xtb_params,
        &cm5_final,
        cn,
        true,
        SpinMode::Open(spin),
        Some(&vtb_final.valence_spin),
        temperatures.final_xtb_kt_ev,
        on_core_build,
    )?;
    let lattice = stda_lattice(structure)?;
    let mut dipole = compute_dipole(&xtb.core.basis, structure, lattice)
        .map_err(|err| Error::Integral(err.to_string()))?;
    convert_to_electric_dipole(&mut dipole, &xtb.core.overlap, &xtb.core.basis, structure);

    Ok(StdaGroundState {
        method: ExcitationMethod::StdaXtb,
        basis: xtb.core.basis,
        orbitals: xtb.orbitals,
        dipole,
    })
}

#[cfg(test)]
fn count_open_shell_model_core_builds(structure: &Structure) -> Result<usize> {
    let cn = stda_coordination_numbers(structure);
    let vtb_params = load(ParameterKind::Vtb)?;
    let xtb_params = load(ParameterKind::Xtb)?;
    let temperatures = xtb4stda_temperature_schedule();
    let spin =
        validate_spin_occupation_model(structure, total_valence_electrons(structure)?, true)?;
    let mut builds = 0;
    compute_open_shell_ground_state_with_observer(
        structure,
        &cn,
        vtb_params,
        xtb_params,
        spin,
        temperatures,
        &mut || builds += 1,
    )?;
    Ok(builds)
}

struct ModelCore {
    basis: StdaBasis,
    overlap: Array2<Real>,
    kinetic: Array2<Real>,
    hamiltonian: Array2<Real>,
}

struct ModelResult {
    core: ModelCore,
    orbitals: StdaSpinState,
    density: Array2<Real>,
}

struct ModelOrbitals {
    orbitals: StdaSpinState,
    density: Array2<Real>,
    valence_spin: Vec<Real>,
}

pub(crate) fn stda_lattice(structure: &Structure) -> Result<Option<&Lattice>> {
    if structure.periodic == PeriodicBoundary::None {
        return Ok(None);
    }

    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("sTDA-xTB PBC requires a lattice".to_string()))?;
    if !lattice.volume.is_finite() || lattice.volume <= 0.0 {
        return Err(Error::InvalidInput(
            "sTDA-xTB PBC requires a finite non-singular lattice".to_string(),
        ));
    }
    Ok(Some(lattice))
}

#[derive(Debug, Clone, Copy)]
enum SpinMode {
    Closed,
    Open(SpinOccupation),
}

fn solve_model(
    structure: &Structure,
    params: &StdaParams,
    charges: &[Real],
    cn: &[Real],
    shift_virtuals: bool,
    spin_mode: SpinMode,
    valence_spin: Option<&[Real]>,
    fermi_kt_ev: Real,
) -> Result<ModelResult> {
    solve_model_counted(
        structure,
        params,
        charges,
        cn,
        shift_virtuals,
        spin_mode,
        valence_spin,
        fermi_kt_ev,
        &mut || {},
    )
}

fn solve_model_counted(
    structure: &Structure,
    params: &StdaParams,
    charges: &[Real],
    cn: &[Real],
    shift_virtuals: bool,
    spin_mode: SpinMode,
    valence_spin: Option<&[Real]>,
    fermi_kt_ev: Real,
    on_core_build: &mut impl FnMut(),
) -> Result<ModelResult> {
    let core = build_model_core_counted(structure, params, charges, cn, on_core_build)?;
    let result = solve_model_orbitals(
        structure,
        params,
        charges,
        &core,
        shift_virtuals,
        spin_mode,
        valence_spin,
        fermi_kt_ev,
    )?;
    Ok(ModelResult {
        core,
        orbitals: result.orbitals,
        density: result.density,
    })
}

fn build_model_core_counted(
    structure: &Structure,
    params: &StdaParams,
    charges: &[Real],
    cn: &[Real],
    on_core_build: &mut impl FnMut(),
) -> Result<ModelCore> {
    on_core_build();
    build_model_core(structure, params, charges, cn)
}

fn build_model_core(
    structure: &Structure,
    params: &StdaParams,
    charges: &[Real],
    cn: &[Real],
) -> Result<ModelCore> {
    let basis = StdaBasis::new(structure, params, charges, cn)?;
    let lattice = stda_lattice(structure)?;
    let overlap = compute_overlap(&basis, structure, lattice)
        .map_err(|err| Error::Integral(err.to_string()))?;
    let kinetic = compute_kinetic(&basis, structure, lattice)
        .map_err(|err| Error::Integral(err.to_string()))?;
    let hamiltonian =
        build_hamiltonian(structure, params, charges, cn, &basis, &overlap, &kinetic)?;
    Ok(ModelCore {
        basis,
        overlap,
        kinetic,
        hamiltonian,
    })
}

fn core_with_charges(
    structure: &Structure,
    params: &StdaParams,
    charges: &[Real],
    cn: &[Real],
    core: &ModelCore,
) -> Result<ModelCore> {
    let hamiltonian = build_hamiltonian(
        structure,
        params,
        charges,
        cn,
        &core.basis,
        &core.overlap,
        &core.kinetic,
    )?;
    Ok(ModelCore {
        basis: core.basis.clone(),
        overlap: core.overlap.clone(),
        kinetic: core.kinetic.clone(),
        hamiltonian,
    })
}

fn solve_model_orbitals(
    structure: &Structure,
    params: &StdaParams,
    charges: &[Real],
    core: &ModelCore,
    shift_virtuals: bool,
    spin_mode: SpinMode,
    valence_spin: Option<&[Real]>,
    fermi_kt_ev: Real,
) -> Result<ModelOrbitals> {
    let (orbitals, density, spin_density) = match spin_mode {
        SpinMode::Closed => {
            let (energies_ev, coeff) =
                solve_generalized_eigenvalue_sygvd(&core.hamiltonian, &core.overlap)?;
            let occ = closed_occupations(structure, &energies_ev, fermi_kt_ev)?;
            let energies_ha =
                shifted_restricted_energies(params, energies_ev, &occ, shift_virtuals);
            let density = density_matrix(&coeff, &occ);
            (
                StdaSpinState::Closed(StdaOrbitals {
                    coeff,
                    energies_ha,
                    occ,
                }),
                density,
                Vec::new(),
            )
        }
        SpinMode::Open(spin) => {
            let ao_spin = map_valence_spin_to_basis(&core.basis, valence_spin)?;
            let (ham_alpha, ham_beta) = spin_hamiltonians(
                structure,
                params,
                charges,
                &core.basis,
                &core.overlap,
                &core.hamiltonian,
                &ao_spin,
            );
            let (alpha_ev, alpha_coeff) =
                solve_generalized_eigenvalue_sygvd(&ham_alpha, &core.overlap)?;
            let (beta_ev, beta_coeff) =
                solve_generalized_eigenvalue_sygvd(&ham_beta, &core.overlap)?;
            let (alpha_occ, beta_occ) = open_occupations(spin, fermi_kt_ev, &alpha_ev, &beta_ev)?;
            let alpha_ha = shifted_unrestricted_energies(
                params,
                alpha_ev,
                &alpha_occ,
                &beta_occ,
                shift_virtuals,
                true,
            );
            let beta_ha = shifted_unrestricted_energies(
                params,
                beta_ev,
                &beta_occ,
                &alpha_occ,
                shift_virtuals,
                false,
            );
            let alpha_density = density_matrix(&alpha_coeff, &alpha_occ);
            let beta_density = density_matrix(&beta_coeff, &beta_occ);
            let density = &alpha_density + &beta_density;
            let spin_density =
                valence_spin_from_densities(&core.basis, &alpha_density, &beta_density);
            (
                StdaSpinState::Open {
                    alpha: StdaOrbitals {
                        coeff: alpha_coeff,
                        energies_ha: alpha_ha,
                        occ: alpha_occ,
                    },
                    beta: StdaOrbitals {
                        coeff: beta_coeff,
                        energies_ha: beta_ha,
                        occ: beta_occ,
                    },
                    nuhf: spin.nuhf,
                },
                density,
                spin_density,
            )
        }
    };

    Ok(ModelOrbitals {
        orbitals,
        density,
        valence_spin: spin_density,
    })
}

fn build_hamiltonian(
    structure: &Structure,
    params: &StdaParams,
    charges: &[Real],
    cn: &[Real],
    basis: &StdaBasis,
    overlap: &Array2<Real>,
    kinetic: &Array2<Real>,
) -> Result<Array2<Real>> {
    let nao = basis.nao();
    let mut hamiltonian = Array2::zeros((nao, nao));
    let hdiag = diagonal_levels(params, basis, cn);
    let jab = atom_gamma_matrix(structure, params)?;

    for i in 0..nao {
        hamiltonian[[i, i]] = hdiag[i];
        for j in 0..i {
            let shell_i = basis.shell_for_ao(i);
            let shell_j = basis.shell_for_ao(j);
            let scale = h0_scale(params, shell_i, shell_j);
            let hav = 0.5 * (hdiag[i] + hdiag[j]);
            let value = if shell_i.shell_type == Some(super::parameters::ShellType::Diffuse)
                || shell_j.shell_type == Some(super::parameters::ShellType::Diffuse)
            {
                overlap[[j, i]] * scale * hav
            } else {
                -2.0 * kinetic[[j, i]] * EV_PER_HARTREE * params.global.tscal
                    + overlap[[j, i]] * scale * hav
            };
            hamiltonian[[j, i]] = value;
            hamiltonian[[i, j]] = value;
        }
    }

    for i in 0..nao {
        let atom_i = basis.ao_atom()[i];
        for j in 0..=i {
            let atom_j = basis.ao_atom()[j];
            let mut eh1 = 0.0;
            for atom_k in 0..structure.natoms {
                eh1 += charges[atom_k] * (jab[[atom_k, atom_i]] + jab[[atom_k, atom_j]]);
            }
            let value = hamiltonian[[j, i]] - overlap[[j, i]] * eh1 * params.global.gscal;
            hamiltonian[[j, i]] = value;
            hamiltonian[[i, j]] = value;
        }
    }

    Ok(hamiltonian)
}

fn diagonal_levels(params: &StdaParams, basis: &StdaBasis, cn: &[Real]) -> Vec<Real> {
    let mut values = vec![0.0; basis.nao()];
    for (ish, shell) in basis.shells().iter().enumerate() {
        let start = <StdaBasis as tb::integral::overlap::Basis>::iao_sh(basis, ish);
        let nfunc = tb::integral::overlap::MSAO[shell.angular];
        let level = shell
            .level_ev
            .expect("legacy sTDA ground-state shells carry an orbital level")
            * (1.0 + 0.01 * params.global.kcn * cn[shell.atom]);
        for iao in start..start + nfunc {
            values[iao] = level;
        }
    }
    values
}

fn h0_scale(params: &StdaParams, left: &StdaShell, right: &StdaShell) -> Real {
    if left.shell_type == Some(super::parameters::ShellType::Diffuse)
        && right.shell_type == Some(super::parameters::ShellType::Diffuse)
    {
        params.global.kdiffa
    } else if left.shell_type == Some(super::parameters::ShellType::Diffuse)
        || right.shell_type == Some(super::parameters::ShellType::Diffuse)
    {
        params.global.kdiffb
    } else {
        0.5 * (k_shell(params, left.angular) + k_shell(params, right.angular))
    }
}

fn k_shell(params: &StdaParams, angular: usize) -> Real {
    match angular {
        0 => params.global.ks,
        1 => params.global.kp,
        2 => params.global.kd,
        3 => params.global.kf,
        _ => params.global.kf,
    }
}

fn atom_gamma_matrix(structure: &Structure, params: &StdaParams) -> Result<Array2<Real>> {
    let n = structure.natoms;
    let gammas = structure
        .elements
        .iter()
        .map(|element| atom_gamma(params, element.atomic_number() as usize))
        .collect::<Result<Vec<_>>>()?;
    let mut matrix = Array2::zeros((n, n));
    for i in 0..n {
        let gi = gammas[i];
        for j in 0..=i {
            let gj = gammas[j];
            let r = super::geometry::pair_distance(structure, i, j)?;
            let value = 0.5 * EV_PER_HARTREE / (r + 1.0 / (gi * gj).sqrt());
            matrix[[i, j]] = value;
            matrix[[j, i]] = value;
        }
    }
    Ok(matrix)
}

fn atom_gamma(params: &StdaParams, z: usize) -> Result<Real> {
    Ok(element(params, z)?.gamma.unwrap_or(hardness(z)?))
}

fn closed_occupations(
    structure: &Structure,
    energies_ev: &Array1<Real>,
    fermi_kt_ev: Real,
) -> Result<Array1<Real>> {
    let electrons = total_valence_electrons(structure)?;
    if electrons % 2 != 0 {
        return Err(Error::UnsupportedProperty(format!(
            "sTDA-xTB closed-shell occupations require an even valence electron count, got {electrons}"
        )));
    }
    let nmo = energies_ev.len();
    let nocc = electrons / 2;
    if nocc > nmo {
        return Err(Error::InvalidInput(format!(
            "sTDA-xTB basis has {nmo} orbitals but needs {nocc} occupied orbitals"
        )));
    }
    if fermi_kt_ev > 0.0 {
        let (_, spin_occ, _) = get_fermi_filling(nocc as Real, fermi_kt_ev, energies_ev);
        return Ok(spin_occ.mapv(|occ| 2.0 * occ));
    }
    let mut occ = Array1::zeros(nmo);
    for i in 0..nocc {
        occ[i] = 2.0;
    }
    Ok(occ)
}

fn open_occupations(
    spin: SpinOccupation,
    fermi_kt_ev: Real,
    alpha_ev: &Array1<Real>,
    beta_ev: &Array1<Real>,
) -> Result<(Array1<Real>, Array1<Real>)> {
    let nmo = alpha_ev.len();
    if beta_ev.len() != nmo {
        return Err(Error::Numerical(format!(
            "sTDA-xTB alpha/beta orbital counts differ: alpha={} beta={}",
            alpha_ev.len(),
            beta_ev.len()
        )));
    }
    if spin.nalpha > nmo || spin.nbeta > nmo {
        return Err(Error::InvalidInput(format!(
            "sTDA-xTB basis has {nmo} orbitals but open-shell occupations need nalpha={} nbeta={}",
            spin.nalpha, spin.nbeta
        )));
    }
    if fermi_kt_ev > 0.0 {
        let (_, alpha, _) = get_fermi_filling(spin.nalpha as Real, fermi_kt_ev, alpha_ev);
        let (_, beta, _) = get_fermi_filling(spin.nbeta as Real, fermi_kt_ev, beta_ev);
        return Ok((alpha, beta));
    }
    let mut alpha = Array1::zeros(nmo);
    let mut beta = Array1::zeros(nmo);
    for i in 0..spin.nalpha {
        alpha[i] = 1.0;
    }
    for i in 0..spin.nbeta {
        beta[i] = 1.0;
    }
    Ok((alpha, beta))
}

fn shifted_restricted_energies(
    params: &StdaParams,
    energies_ev: Array1<Real>,
    occ: &Array1<Real>,
    shift_virtuals: bool,
) -> Array1<Real> {
    let mut energies_ha = energies_ev.mapv(|value| value * HARTREE_PER_EV);
    if shift_virtuals {
        for i in 0..energies_ha.len() {
            if occ[i] < 1.0e-8 {
                energies_ha[i] += params.global.lshift * HARTREE_PER_EV;
            }
        }
    }
    energies_ha
}

fn shifted_unrestricted_energies(
    params: &StdaParams,
    energies_ev: Array1<Real>,
    own_occ: &Array1<Real>,
    other_occ: &Array1<Real>,
    shift_virtuals: bool,
    alpha_channel: bool,
) -> Array1<Real> {
    let mut energies_ha = energies_ev.mapv(|value| value * HARTREE_PER_EV);
    if shift_virtuals {
        for i in 0..energies_ha.len() {
            if own_occ[i] < 1.0e-8 {
                energies_ha[i] += params.global.lshift * HARTREE_PER_EV;
            }
            if (own_occ[i] + other_occ[i] - 1.0).abs() < 1.0e-8 {
                let shift = params.global.lshifta * HARTREE_PER_EV;
                if alpha_channel {
                    energies_ha[i] -= shift;
                } else {
                    energies_ha[i] += shift;
                }
            }
        }
    }
    energies_ha
}

fn density_matrix(coeff: &Array2<Real>, occ: &Array1<Real>) -> Array2<Real> {
    let nao = coeff.nrows();
    let nmo = coeff.ncols();
    let mut density = Array2::zeros((nao, nao));
    for mo in 0..nmo {
        let occ_mo = occ[mo];
        if occ_mo.abs() < 1.0e-14 {
            continue;
        }
        for mu in 0..nao {
            let c_mu = coeff[[mu, mo]];
            for nu in 0..=mu {
                density[[mu, nu]] += occ_mo * c_mu * coeff[[nu, mo]];
            }
        }
    }
    for mu in 0..nao {
        for nu in 0..mu {
            density[[nu, mu]] = density[[mu, nu]];
        }
    }
    density
}

fn map_valence_spin_to_basis(
    basis: &StdaBasis,
    valence_spin: Option<&[Real]>,
) -> Result<Vec<Real>> {
    let nval = basis
        .shells()
        .iter()
        .map(|shell| {
            if shell.shell_type == Some(super::parameters::ShellType::Valence) {
                tb::integral::overlap::MSAO[shell.angular]
            } else {
                0
            }
        })
        .sum::<usize>();
    let mut ao_spin = vec![0.0; basis.nao()];
    let Some(input) = valence_spin else {
        return Ok(ao_spin);
    };
    if input.len() != nval {
        return Err(Error::InvalidInput(format!(
            "sTDA-xTB valence spin map expected {nval} entries for this basis but got {}",
            input.len()
        )));
    }
    let mut idx = 0;
    for ao in 0..basis.nao() {
        let shell = basis.shell_for_ao(ao);
        if shell.shell_type == Some(super::parameters::ShellType::Valence) {
            ao_spin[ao] = input[idx];
            idx += 1;
        }
    }
    Ok(ao_spin)
}

fn valence_spin_from_densities(
    basis: &StdaBasis,
    alpha_density: &Array2<Real>,
    beta_density: &Array2<Real>,
) -> Vec<Real> {
    let mut spin = Vec::new();
    for ao in 0..basis.nao() {
        let shell = basis.shell_for_ao(ao);
        if shell.shell_type == Some(super::parameters::ShellType::Valence) {
            spin.push(alpha_density[[ao, ao]] - beta_density[[ao, ao]]);
        }
    }
    spin
}

fn spin_hamiltonians(
    structure: &Structure,
    params: &StdaParams,
    charges: &[Real],
    basis: &StdaBasis,
    overlap: &Array2<Real>,
    base: &Array2<Real>,
    ao_spin: &[Real],
) -> (Array2<Real>, Array2<Real>) {
    let mut alpha = base.clone();
    let mut beta = base.clone();
    for i in 0..basis.nao() {
        let atom_i = basis.ao_atom()[i];
        let shell_i = basis.shell_for_ao(i).angular;
        let factor = 1.0 + charges[atom_i] * 0.400;
        for j in 0..=i {
            if atom_i != basis.ao_atom()[j] {
                continue;
            }
            let half_overlap = 0.5 * overlap[[j, i]];
            if half_overlap.abs() <= 1.0e-6 {
                continue;
            }
            let shell_j = basis.shell_for_ao(j).angular;
            let mut eh1 = 0.0;
            for k in 0..basis.nao() {
                if basis.ao_atom()[k] != atom_i || ao_spin[k].abs() < 1.0e-14 {
                    continue;
                }
                let shell_k = basis.shell_for_ao(k).angular;
                eh1 += ao_spin[k]
                    * factor
                    * (spin_constant_ev(
                        structure.elements[atom_i].atomic_number() as usize,
                        shell_k,
                        shell_i,
                        params.global.wllscal,
                    ) + spin_constant_ev(
                        structure.elements[atom_i].atomic_number() as usize,
                        shell_k,
                        shell_j,
                        params.global.wllscal,
                    ));
            }
            let delta = half_overlap * eh1;
            alpha[[j, i]] += delta;
            alpha[[i, j]] = alpha[[j, i]];
            beta[[j, i]] -= delta;
            beta[[i, j]] = beta[[j, i]];
        }
    }
    (alpha, beta)
}

fn spin_constant_ev(z: usize, left_angular: usize, right_angular: usize, scale: Real) -> Real {
    let idx = triangular_pair_index(left_angular + 1, right_angular + 1);
    base_spin_constant_ha(z, idx) * EV_PER_HARTREE * scale
}

fn triangular_pair_index(left_shell: usize, right_shell: usize) -> usize {
    let hi = left_shell.max(right_shell);
    let lo = left_shell.min(right_shell);
    lo + hi * (hi - 1) / 2
}

fn base_spin_constant_ha(z: usize, idx: usize) -> Real {
    match (z, idx) {
        (1, 1) => -0.12427000,
        (2, 1) => -0.08653250,
        (3, 1) => -0.02672500,
        (4, 1) => -0.02292750,
        (5, 1) => -0.02767000,
        (5, 2) => -0.02232000,
        (5, 3) => -0.02008500,
        (6, 1) => -0.03189750,
        (6, 2) => -0.02583750,
        (6, 3) => -0.02334500,
        (7, 1) => -0.03551000,
        (7, 2) => -0.02866000,
        (7, 3) => -0.02598000,
        (8, 1) => -0.03646750,
        (8, 2) => -0.03025250,
        (8, 3) => -0.02802750,
        (9, 1) => -0.03716000,
        (9, 2) => -0.03138250,
        (9, 3) => -0.02996750,
        (10, 1) => -0.03835000,
        (10, 2) => -0.03263500,
        (10, 3) => -0.03166500,
        (11, 1) => -0.02015000,
        (12, 1) => -0.01656500,
        (13, 1) => -0.01847500,
        (13, 2) => -0.01425000,
        (13, 3) => -0.01485000,
        (14, 1) => -0.02031500,
        (14, 2) => -0.01603750,
        (14, 3) => -0.01592000,
        (15, 1) => -0.02173250,
        (15, 2) => -0.01757500,
        (15, 3) => -0.01704500,
        (16, 1) => -0.02189750,
        (16, 2) => -0.01759875,
        (16, 3) => -0.01615750,
        (17, 1) => -0.02196250,
        (17, 2) => -0.01785750,
        (17, 3) => -0.01619750,
        (18, 1) => -0.02221000,
        (18, 2) => -0.01834250,
        (18, 3) => -0.01659000,
        (19, 1) => -0.01433750,
        (20, 1) => -0.01181250,
        (31, 1) => -0.01731250,
        (31, 2) => -0.01298375,
        (31, 3) => -0.01434500,
        (32, 1) => -0.01780000,
        (32, 2) => -0.01384625,
        (32, 3) => -0.01463250,
        (33, 1) => -0.01821500,
        (33, 2) => -0.01452625,
        (33, 3) => -0.01500000,
        (34, 1) => -0.01831000,
        (34, 2) => -0.01455000,
        (34, 3) => -0.01416000,
        (35, 1) => -0.01816750,
        (35, 2) => -0.01447875,
        (35, 3) => -0.01381000,
        (36, 1) => -0.01812750,
        (36, 2) => -0.01460250,
        (36, 3) => -0.01377000,
        (37, 1) => -0.01383000,
        (38, 1) => -0.01065000,
        (49, 1) => -0.01414250,
        (49, 2) => -0.01062750,
        (49, 3) => -0.01257750,
        (50, 1) => -0.01429750,
        (50, 2) => -0.01102625,
        (50, 3) => -0.01247500,
        (51, 1) => -0.01447000,
        (51, 2) => -0.01136875,
        (51, 3) => -0.01247250,
        (52, 1) => -0.01471500,
        (52, 2) => -0.01152500,
        (52, 3) => -0.01189250,
        (53, 1) => -0.01466250,
        (53, 2) => -0.01143250,
        (53, 3) => -0.01156250,
        (54, 1) => -0.01463500,
        (54, 2) => -0.01144625,
        (54, 3) => -0.01141500,
        (55, 1) => -0.01214500,
        (56, 1) => -0.00928750,
        (81, 1) => -0.01328500,
        (81, 2) => -0.00916250,
        (81, 3) => -0.01248000,
        (82, 1) => -0.01347250,
        (82, 2) => -0.00942750,
        (82, 3) => -0.01219250,
        (83, 1) => -0.01359750,
        (83, 2) => -0.00963125,
        (83, 3) => -0.01200500,
        (84, 1) => -0.01383000,
        (84, 2) => -0.00984125,
        (84, 3) => -0.01104250,
        (85, 1) => -0.01384250,
        (85, 2) => -0.00976125,
        (85, 3) => -0.01079500,
        (86, 1) => -0.01387250,
        (86, 2) => -0.00974500,
        (86, 3) => -0.01062000,
        (21..=30, 1) | (39..=48, 1) | (57, 1) | (72..=80, 1) => {
            transition_metal_spin_constant_ha(z, idx)
        }
        (21..=30, 6) | (39..=48, 6) | (57, 6) | (72..=80, 6) => {
            transition_metal_spin_constant_ha(z, idx)
        }
        (58..=71, 1) | (58..=71, 10) | (90..=94, 1) | (90..=94, 10) => -0.01000000,
        _ => 0.0,
    }
}

fn transition_metal_spin_constant_ha(z: usize, idx: usize) -> Real {
    match (z, idx) {
        (21, 1) => -0.01275750,
        (21, 6) => -0.01238500,
        (22, 1) => -0.01342500,
        (22, 6) => -0.01354250,
        (23, 1) => -0.01396250,
        (23, 6) => -0.01436000,
        (24, 1) => -0.01442250,
        (24, 6) => -0.01499750,
        (25, 1) => -0.01485750,
        (25, 6) => -0.01552250,
        (26, 1) => -0.01540000,
        (26, 6) => -0.01679000,
        (27, 1) => -0.01580000,
        (27, 6) => -0.01762500,
        (28, 1) => -0.01616000,
        (28, 6) => -0.01825500,
        (29, 1) => -0.01656000,
        (29, 6) => -0.01880000,
        (30, 1) => -0.01684000,
        (30, 6) => -0.01926000,
        (39, 1) => -0.01140750,
        (39, 6) => -0.00966500,
        (40, 1) => -0.01194000,
        (40, 6) => -0.01054750,
        (41, 1) => -0.01233750,
        (41, 6) => -0.01115750,
        (42, 1) => -0.01265250,
        (42, 6) => -0.01167250,
        (43, 1) => -0.01291750,
        (43, 6) => -0.01217250,
        (44, 1) => -0.01322250,
        (44, 6) => -0.01274000,
        (45, 1) => -0.01332750,
        (45, 6) => -0.01286750,
        (46, 1) => -0.01346750,
        (46, 6) => -0.01302500,
        (47, 1) => -0.01370500,
        (47, 6) => -0.01319750,
        (48, 1) => -0.01388500,
        (48, 6) => -0.01340000,
        (57, 1) => -0.00992750,
        (57, 6) => -0.00896250,
        (72, 1) => -0.01228500,
        (72, 6) => -0.01025500,
        (73, 1) => -0.01252500,
        (73, 6) => -0.01075000,
        (74, 1) => -0.01271750,
        (74, 6) => -0.01110750,
        (75, 1) => -0.01287250,
        (75, 6) => -0.01142250,
        (76, 1) => -0.01299000,
        (76, 6) => -0.01184750,
        (77, 1) => -0.01292000,
        (77, 6) => -0.01185500,
        (78, 1) => -0.01285750,
        (78, 6) => -0.01180000,
        (79, 1) => -0.01291000,
        (79, 6) => -0.01179250,
        (80, 1) => -0.01292500,
        (80, 6) => -0.01184000,
        _ => 0.0,
    }
}

pub(crate) fn convert_to_electric_dipole(
    dipole: &mut [Array2<Real>; 3],
    overlap: &Array2<Real>,
    basis: &StdaBasis,
    structure: &Structure,
) {
    for col in 0..basis.nao() {
        let atom = basis.ao_atom()[col];
        let center = &structure.positions[atom];
        for row in 0..basis.nao() {
            dipole[0][[row, col]] = -(dipole[0][[row, col]] + center.x * overlap[[row, col]]);
            dipole[1][[row, col]] = -(dipole[1][[row, col]] + center.y * overlap[[row, col]]);
            dipole[2][[row, col]] = -(dipole[2][[row, col]] + center.z * overlap[[row, col]]);
        }
    }
}

fn mulliken_charges(
    structure: &Structure,
    basis: &StdaBasis,
    overlap: &Array2<Real>,
    density: &Array2<Real>,
) -> Result<Vec<Real>> {
    let mut population = vec![0.0; structure.natoms];
    for mu in 0..basis.nao() {
        let atom = basis.ao_atom()[mu];
        for nu in 0..basis.nao() {
            population[atom] += density[[mu, nu]] * overlap[[mu, nu]];
        }
    }

    let mut charges = Vec::with_capacity(structure.natoms);
    for (iat, element) in structure.elements.iter().enumerate() {
        let z = element.atomic_number() as usize;
        charges.push(valence_electrons(z)? as Real - population[iat]);
    }
    Ok(charges)
}

fn cm5_charges(structure: &Structure, charges: &[Real]) -> Vec<Real> {
    let cm5 = Cm5Correction::new(Solvent::water(), structure.natoms);
    let (correction, _) = cm5.get_cm5_charges(structure);
    charges
        .iter()
        .zip(correction.iter())
        .map(|(&charge, &delta)| charge + delta)
        .collect()
}

fn electronegativity_charges(
    structure: &Structure,
    params: &StdaParams,
    cn: &[Real],
) -> Result<Vec<Real>> {
    let nat = structure.natoms;
    let mut electrons = vec![0.0; nat];
    let mut en = vec![0.0; nat];
    let mut zval = vec![0.0; nat];
    for i in 0..nat {
        let z = structure.elements[i].atomic_number() as usize;
        zval[i] = valence_electrons(z)? as Real;
        en[i] = element(params, z)?
            .en
            .ok_or_else(|| Error::Parameter(format!("VTB parameter EN is missing for Z={z}")))?
            - params.global.ken * cn[i].sqrt();
        electrons[i] = zval[i];
    }

    if nat == 1 {
        return Ok(vec![structure.total_charge]);
    }

    for i in 0..nat {
        let mut shift = 0.0;
        for j in 0..nat {
            if i == j {
                continue;
            }
            let dx = structure.positions[i].x - structure.positions[j].x;
            let dy = structure.positions[i].y - structure.positions[j].y;
            let dz = structure.positions[i].z - structure.positions[j].z;
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            let ri = d3_covalent_radius(structure.elements[i].atomic_number() as usize);
            let rj = d3_covalent_radius(structure.elements[j].atomic_number() as usize);
            let scaled = r / (0.5 * (ri + rj));
            shift += (en[i] - en[j]) / scaled.powi(6);
        }
        electrons[i] += shift;
    }

    let target_electrons = zval.iter().sum::<Real>() - structure.total_charge;
    let current = electrons.iter().sum::<Real>();
    if current.abs() < 1.0e-12 {
        return Err(Error::Numerical(
            "sTDA EN charge normalization encountered zero electron sum".to_string(),
        ));
    }
    let scale = target_electrons / current;
    Ok(electrons
        .iter()
        .zip(zval.iter())
        .map(|(&nel, &z)| z - nel * scale)
        .collect())
}

fn d3_covalent_radius(z: usize) -> Real {
    (4.0 / 3.0) * covalent_radius_full(z)
}

fn stda_coordination_numbers(structure: &Structure) -> Vec<Real> {
    const K_CN: Real = 16.0;
    const CUTOFF2: Real = 4000.0;

    let mut cn = vec![0.0; structure.natoms];
    for i in 0..structure.natoms {
        let ri = d3_covalent_radius(structure.elements[i].atomic_number() as usize);
        for j in 0..structure.natoms {
            if i == j {
                continue;
            }
            let dx = structure.positions[j].x - structure.positions[i].x;
            let dy = structure.positions[j].y - structure.positions[i].y;
            let dz = structure.positions[j].z - structure.positions[i].z;
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 > CUTOFF2 {
                continue;
            }
            let rj = d3_covalent_radius(structure.elements[j].atomic_number() as usize);
            let rr = (ri + rj) / r2.sqrt();
            cn[i] += 1.0 / (1.0 + (-K_CN * (rr - 1.0)).exp());
        }
    }
    cn
}

#[cfg(test)]
mod tests {
    use mctc::env::Real;
    use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
    use nalgebra::Matrix3;
    use ndarray::Array1;

    use super::{
        atom_gamma_matrix, base_spin_constant_ha, compute_ground_state,
        count_open_shell_model_core_builds, open_occupations, stda_coordination_numbers,
        xtb4stda_temperature_schedule, StdaSpinState, K_B_EV_PER_K,
    };
    use crate::parameters::{load, ParameterKind, EV_PER_HARTREE};
    use tb::scf::spin::SpinOccupation;

    fn water_cation() -> Structure {
        let mut structure = Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![
                [0.000000, 0.000000, 0.000000].into(),
                [0.000000, 1.432336, 1.107152].into(),
                [0.000000, -1.432336, 1.107152].into(),
            ],
        )
        .unwrap();
        structure.total_charge = 1.0;
        structure.num_unpaired = 1;
        structure
    }

    fn iron_dichloride_high_spin() -> Structure {
        let mut structure = Structure::new(
            vec![Element::Iron, Element::Chlorine, Element::Chlorine],
            vec![
                [0.0, 0.0, 0.0].into(),
                [0.0, 0.0, 4.0].into(),
                [0.0, 0.0, -4.0].into(),
            ],
        )
        .unwrap();
        structure.num_unpaired = 4;
        structure
    }

    fn hydrogen_pair(distance: Real) -> Structure {
        Structure::new(
            vec![Element::H, Element::H],
            vec![[0.0, 0.0, 0.0].into(), [distance, 0.0, 0.0].into()],
        )
        .unwrap()
    }

    #[test]
    fn xtb4stda_temperature_schedule_matches_fortran_defaults() {
        let schedule = xtb4stda_temperature_schedule();

        assert!((schedule.vtb_charge_kt_ev / K_B_EV_PER_K - 300.0).abs() < 1.0e-12);
        assert_eq!(schedule.final_xtb_kt_ev, 0.0);
    }

    #[test]
    fn atom_gamma_uses_periodic_minimum_image_distance() {
        let params = load(ParameterKind::Xtb).unwrap();
        let molecular = atom_gamma_matrix(&hydrogen_pair(1.0), params).unwrap();
        let direct_long = atom_gamma_matrix(&hydrogen_pair(9.0), params).unwrap();
        let periodic = hydrogen_pair(9.0).with_lattice(
            Lattice::new(Matrix3::new(10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0)),
            PeriodicBoundary::Bulk,
        );
        let periodic_gamma = atom_gamma_matrix(&periodic, params).unwrap();

        assert!((periodic_gamma[[0, 1]] - molecular[[0, 1]]).abs() < 1.0e-12);
        assert!((periodic_gamma[[0, 1]] - direct_long[[0, 1]]).abs() > 1.0e-3);
    }

    #[test]
    fn stda_coordination_matches_xtb4stda_ncoord2_for_fecl2() {
        let cn = stda_coordination_numbers(&iron_dichloride_high_spin());

        assert!((cn[0] - 1.977).abs() < 5.0e-4, "Fe CN was {}", cn[0]);
        assert!((cn[1] - 0.991).abs() < 5.0e-4, "Cl CN was {}", cn[1]);
        assert!((cn[2] - 0.991).abs() < 5.0e-4, "Cl CN was {}", cn[2]);
    }

    #[test]
    fn open_shell_ground_reuses_initial_vtb_core() {
        let builds = count_open_shell_model_core_builds(&iron_dichloride_high_spin()).unwrap();

        assert_eq!(builds, 2);
    }

    #[test]
    fn vtb_open_shell_temperature_splits_degenerate_beta_frontier() {
        let spin = SpinOccupation {
            nspin: 2,
            nuhf: 4,
            nalpha: 13,
            nbeta: 9,
        };
        let beta_ev = Array1::from_vec(vec![
            -23.032, -21.903, -19.270, -18.533, -18.533, -18.207, -17.525, -17.525, -11.297,
            -11.297, -11.151, -11.151, -11.069, -2.887, -2.887,
        ]);
        let alpha_ev = beta_ev.clone();
        let schedule = xtb4stda_temperature_schedule();

        let (_, beta) =
            open_occupations(spin, schedule.vtb_charge_kt_ev, &alpha_ev, &beta_ev).unwrap();

        assert!((beta.sum() - 9.0).abs() < 1.0e-9);
        assert!((beta[8] - 0.496).abs() < 0.01);
        assert!((beta[9] - 0.496).abs() < 0.01);
        assert!((beta[10] - 0.003).abs() < 0.01);
        assert!((beta[11] - 0.003).abs() < 0.01);
    }

    #[test]
    fn open_shell_water_cation_beta_frontier_gap_tracks_xtb4stda() {
        let ground = compute_ground_state(&water_cation()).unwrap();
        let StdaSpinState::Open { beta, .. } = ground.orbitals else {
            panic!("water cation ground state should be unrestricted");
        };

        let homo = beta
            .occ
            .iter()
            .rposition(|&occ| occ > 0.99)
            .expect("beta occupied orbital");
        let lumo = beta
            .occ
            .iter()
            .position(|&occ| occ < 0.01)
            .expect("beta virtual orbital");
        let gap_ev = (beta.energies_ha[lumo] - beta.energies_ha[homo]) * EV_PER_HARTREE;

        assert!(
            (gap_ev - 6.135).abs() < 0.12,
            "beta frontier gap should track xtb4stda: got {gap_ev:.6} eV"
        );
    }

    #[test]
    fn open_shell_fecl2_beta_frontier_gap_tracks_xtb4stda() {
        let ground = compute_ground_state(&iron_dichloride_high_spin()).unwrap();
        let StdaSpinState::Open { beta, .. } = ground.orbitals else {
            panic!("FeCl2 ground state should be unrestricted");
        };

        let homo = beta
            .occ
            .iter()
            .rposition(|&occ| occ > 0.99)
            .expect("beta occupied orbital");
        let lumo = beta
            .occ
            .iter()
            .position(|&occ| occ < 0.01)
            .expect("beta virtual orbital");
        let homo_ev = beta.energies_ha[homo] * EV_PER_HARTREE;
        let lumo_ev = beta.energies_ha[lumo] * EV_PER_HARTREE;
        let gap_ev = lumo_ev - homo_ev;

        assert!(
            (gap_ev - 5.493).abs() < 1.0e-3,
            "beta frontier gap should track xtb4stda: got {gap_ev:.6} eV"
        );
        assert!(
            (homo_ev + 11.635).abs() < 1.0e-3,
            "beta HOMO should track xtb4stda: got {homo_ev:.6} eV"
        );
        assert!(
            (lumo_ev + 6.142).abs() < 1.0e-3,
            "beta LUMO should track xtb4stda: got {lumo_ev:.6} eV"
        );
    }

    #[test]
    fn transition_metal_sd_spin_constants_match_effective_xtb4stda_table() {
        assert!(
            base_spin_constant_ha(26, 4).abs() < 1.0e-12,
            "xtb4stda setwll.f overwrites the symbolic Fe sd slot with pp=0"
        );
    }
}
