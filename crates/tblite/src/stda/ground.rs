use mctc::data::covalent_radius_full;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use crate::error::{Error, Result};
use crate::integral::{compute_overlap, dipole::compute_dipole, kinetic::compute_kinetic};
use crate::lapack::solve_generalized_eigenvalue_sygvd;
use crate::ncoord::{Gfn2NCoord, NCoordType};
use crate::solvation::{Cm5Correction, Solvent};

use super::basis::{StdaBasis, StdaShell};
use super::parameters::{
    element, hardness, load, total_valence_electrons, valence_electrons, ParameterKind, StdaParams,
    EV_PER_HARTREE, HARTREE_PER_EV,
};

#[derive(Debug, Clone)]
pub(crate) struct StdaGroundState {
    pub(crate) basis: StdaBasis,
    pub(crate) overlap: Array2<Real>,
    pub(crate) coeff: Array2<Real>,
    pub(crate) energies_ha: Array1<Real>,
    pub(crate) occ: Array1<Real>,
    pub(crate) dipole: [Array2<Real>; 3],
}

pub(crate) fn compute_ground_state(structure: &Structure) -> Result<StdaGroundState> {
    let cn = Gfn2NCoord::new(structure).get_cn(structure);
    let vtb_params = load(ParameterKind::Vtb)?;
    let xtb_params = load(ParameterKind::Xtb)?;

    let initial_charges = electronegativity_charges(structure, vtb_params, &cn)?;
    let vtb_first = solve_model(structure, vtb_params, &initial_charges, &cn, false)?;
    let mulliken = mulliken_charges(
        structure,
        &vtb_first.basis,
        &vtb_first.overlap,
        &vtb_first.density,
    )?;
    let cm5 = cm5_charges(structure, &mulliken);
    let vtb_second = solve_model(structure, vtb_params, &cm5, &cn, false)?;
    let mulliken = mulliken_charges(
        structure,
        &vtb_second.basis,
        &vtb_second.overlap,
        &vtb_second.density,
    )?;
    let cm5 = cm5_charges(structure, &mulliken);
    let xtb = solve_model(structure, xtb_params, &cm5, &cn, true)?;
    let mut dipole = compute_dipole(&xtb.basis, structure, None)
        .map_err(|err| Error::Integral(err.to_string()))?;
    convert_to_electric_dipole(&mut dipole, &xtb.overlap, &xtb.basis, structure);

    Ok(StdaGroundState {
        basis: xtb.basis,
        overlap: xtb.overlap,
        coeff: xtb.coeff,
        energies_ha: xtb.energies_ha,
        occ: xtb.occ,
        dipole,
    })
}

struct ModelResult {
    basis: StdaBasis,
    overlap: Array2<Real>,
    coeff: Array2<Real>,
    energies_ha: Array1<Real>,
    occ: Array1<Real>,
    density: Array2<Real>,
}

fn solve_model(
    structure: &Structure,
    params: &StdaParams,
    charges: &[Real],
    cn: &[Real],
    shift_virtuals: bool,
) -> Result<ModelResult> {
    let basis = StdaBasis::new(structure, params, charges, cn)?;
    let overlap =
        compute_overlap(&basis, structure, None).map_err(|err| Error::Integral(err.to_string()))?;
    let kinetic =
        compute_kinetic(&basis, structure, None).map_err(|err| Error::Integral(err.to_string()))?;
    let hamiltonian =
        build_hamiltonian(structure, params, charges, cn, &basis, &overlap, &kinetic)?;
    let (energies_ev, coeff) = solve_generalized_eigenvalue_sygvd(&hamiltonian, &overlap)?;
    let occ = occupations(structure, energies_ev.len())?;
    let mut energies_ha = energies_ev.mapv(|value| value * HARTREE_PER_EV);
    if shift_virtuals {
        for i in 0..energies_ha.len() {
            if occ[i] < 1.0e-8 {
                energies_ha[i] += params.global.lshift * HARTREE_PER_EV;
            }
        }
    }
    let density = density_matrix(&coeff, &occ);

    Ok(ModelResult {
        basis,
        overlap,
        coeff,
        energies_ha,
        occ,
        density,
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
    let jab = atom_gamma_matrix(structure)?;

    for i in 0..nao {
        hamiltonian[[i, i]] = hdiag[i];
        for j in 0..i {
            let shell_i = basis.shell_for_ao(i);
            let shell_j = basis.shell_for_ao(j);
            let scale = h0_scale(params, shell_i, shell_j);
            let hav = 0.5 * (hdiag[i] + hdiag[j]);
            let value = if shell_i.shell_type == super::parameters::ShellType::Diffuse
                || shell_j.shell_type == super::parameters::ShellType::Diffuse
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
        let start = <StdaBasis as crate::integral::overlap::Basis>::iao_sh(basis, ish);
        let nfunc = crate::integral::overlap::MSAO[shell.angular];
        let level = shell.level_ev * (1.0 + 0.01 * params.global.kcn * cn[shell.atom]);
        for iao in start..start + nfunc {
            values[iao] = level;
        }
    }
    values
}

fn h0_scale(params: &StdaParams, left: &StdaShell, right: &StdaShell) -> Real {
    if left.shell_type == super::parameters::ShellType::Diffuse
        && right.shell_type == super::parameters::ShellType::Diffuse
    {
        params.global.kdiffa
    } else if left.shell_type == super::parameters::ShellType::Diffuse
        || right.shell_type == super::parameters::ShellType::Diffuse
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

fn atom_gamma_matrix(structure: &Structure) -> Result<Array2<Real>> {
    let n = structure.natoms;
    let mut matrix = Array2::zeros((n, n));
    for i in 0..n {
        let zi = structure.elements[i].atomic_number() as usize;
        let gi = hardness(zi)?;
        for j in 0..=i {
            let zj = structure.elements[j].atomic_number() as usize;
            let gj = hardness(zj)?;
            let dx = structure.positions[i].x - structure.positions[j].x;
            let dy = structure.positions[i].y - structure.positions[j].y;
            let dz = structure.positions[i].z - structure.positions[j].z;
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            let value = 0.5 * EV_PER_HARTREE / (r + 1.0 / (gi * gj).sqrt());
            matrix[[i, j]] = value;
            matrix[[j, i]] = value;
        }
    }
    Ok(matrix)
}

fn occupations(structure: &Structure, nmo: usize) -> Result<Array1<Real>> {
    let electrons = total_valence_electrons(structure)?;
    if electrons % 2 != 0 {
        return Err(Error::UnsupportedProperty(format!(
            "sTDA-xTB closed-shell occupations require an even valence electron count, got {electrons}"
        )));
    }
    let nocc = electrons / 2;
    if nocc > nmo {
        return Err(Error::InvalidInput(format!(
            "sTDA-xTB basis has {nmo} orbitals but needs {nocc} occupied orbitals"
        )));
    }
    let mut occ = Array1::zeros(nmo);
    for i in 0..nocc {
        occ[i] = 2.0;
    }
    Ok(occ)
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

fn convert_to_electric_dipole(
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
