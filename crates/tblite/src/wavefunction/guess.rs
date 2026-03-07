//! Initial guess helper routines
//!
//! Reference: tblite/src/tblite/wavefunction/guess.f90

use crate::error::{Error, Result};
use dftd4::charges::solve_eeq_charges;
use dftd4::model::D4Model;
use dftd4::ncoord::get_coordination_number_d4;
use mctc::io::Structure;
use ndarray::Array1;

/// SAD guess for atom-resolved charges.
///
/// Fortran parity (`sad_guess_qat`):
/// each atom gets an equal share of the total molecular charge.
pub fn sad_guess_atomic_charges(nat: usize, total_charge: f64) -> Array1<f64> {
    if nat == 0 {
        return Array1::zeros(0);
    }
    Array1::from_elem(nat, total_charge / nat as f64)
}

/// EEQ guess for atom-resolved charges.
///
/// Uses the D4 EEQ backend and enforces total-charge conservation by applying
/// a uniform correction if numerical drift is present.
pub fn eeq_guess_atomic_charges(structure: &Structure) -> Result<Array1<f64>> {
    if structure.natoms == 0 {
        return Ok(Array1::zeros(0));
    }

    let model = D4Model::new(structure, Some(dftd4::model::D4QMod::Eeq));
    let cn = get_coordination_number_d4(structure, &model, 30.0);
    let mut charges = solve_eeq_charges(structure, &cn, structure.total_charge)
        .ok_or_else(|| Error::External("EEQ charge solver failed".to_string()))?
        .charges;

    enforce_total_charge(&mut charges, structure.total_charge);
    Ok(Array1::from(charges))
}

/// Partition atom charges to shell charges using reference occupations.
///
/// Fortran parity (`shell_partition`):
/// `qsh(ii+ish) = (n0sh(ii+ish) / n0at(iat)) * qat(iat)`.
pub fn shell_partition(
    n0at: &[f64],
    n0sh: &[f64],
    ish_at: &[usize],
    nsh_at: &[usize],
    qat: &Array1<f64>,
) -> Array1<f64> {
    let mut qsh = Array1::zeros(n0sh.len());

    let nat = n0at
        .len()
        .min(qat.len())
        .min(ish_at.len())
        .min(nsh_at.len());
    for iat in 0..nat {
        let is = ish_at[iat];
        let nsh = nsh_at[iat];
        if n0at[iat] == 0.0 {
            continue;
        }
        for ish_local in 0..nsh {
            let ish = is + ish_local;
            if ish < qsh.len() {
                qsh[ish] = (n0sh[ish] / n0at[iat]) * qat[iat];
            }
        }
    }

    qsh
}

/// EEQ guess for shell-resolved charges via Fortran-equivalent shell partitioning.
pub fn eeq_guess_shell_charges(
    structure: &Structure,
    n0at: &[f64],
    n0sh: &[f64],
    ish_at: &[usize],
    nsh_at: &[usize],
) -> Result<(Array1<f64>, Array1<f64>)> {
    let qat = eeq_guess_atomic_charges(structure)?;
    let qsh = shell_partition(n0at, n0sh, ish_at, nsh_at, &qat);
    Ok((qat, qsh))
}

fn enforce_total_charge(charges: &mut [f64], total_charge: f64) {
    if charges.is_empty() {
        return;
    }
    let drift = charges.iter().sum::<f64>() - total_charge;
    if drift.abs() <= 1e-12 {
        return;
    }
    let correction = drift / charges.len() as f64;
    for q in charges.iter_mut() {
        *q -= correction;
    }
}
