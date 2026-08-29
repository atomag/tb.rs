use super::super::charge::{Expansion, GxtbThirdOrderGatingMode};
use super::super::multipole::Electrostatics;
use super::super::spin::Polarization;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::error::{Error, Result};
use crate::scf::f32_native::{
    GxtbAesAtomF32, GxtbAesDampingF32, GxtbAesWeightsF32, GxtbFirstOrderSwitchF32, WebGpuContext,
};
use crate::scf::model::{ScfMethodFockInput, ScfMethodInput};
use crate::scf::potential::ScfPotentialScratch;
use crate::wavefunction::Wavefunction;
use ndarray::Array2;

fn f32_vec(values: impl IntoIterator<Item = f64>) -> Vec<f32> {
    values.into_iter().map(|value| value as f32).collect()
}

fn u32_vec(values: impl IntoIterator<Item = usize>, label: &str) -> Result<Vec<u32>> {
    values
        .into_iter()
        .map(|value| {
            u32::try_from(value)
                .map_err(|_| Error::InvalidInput(format!("{label} index exceeds u32")))
        })
        .collect()
}

pub(crate) fn add_potential(
    context: &WebGpuContext,
    aes: &Electrostatics,
    shell_tb: &mut Expansion,
    spin: &Polarization,
    input: ScfMethodInput<'_>,
    potential: &mut ScfPotentialScratch,
    multipole_input: &mut MultipoleInputScratch,
) -> Result<()> {
    if input.structure.periodic != mctc::io::PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "native-f32 WebGPU g-xTB potential currently supports finite structures only"
                .to_string(),
        ));
    }
    let qsh = input
        .wavefunction
        .qsh
        .first()
        .and_then(|values| values.as_slice())
        .ok_or_else(|| {
            Error::InvalidInput("WebGPU g-xTB needs contiguous shell charges".to_string())
        })?;
    let qat = input
        .wavefunction
        .qat
        .first()
        .and_then(|values| values.as_slice())
        .ok_or_else(|| {
            Error::InvalidInput("WebGPU g-xTB needs contiguous atom charges".to_string())
        })?;
    let qsh32 = f32_vec(qsh.iter().copied());
    let qat32 = f32_vec(qat.iter().copied());
    let shell_to_atom = u32_vec(input.basis.sh2at.iter().copied(), "shell-to-atom")?;

    let offsite = shell_tb
        .retained_first_order_offsite_potential(input.basis)?
        .iter()
        .map(|&value| value as f32)
        .collect::<Vec<_>>();
    let onsite = shell_tb
        .first_order()
        .onsite_chemical_potential()
        .iter()
        .map(|&value| value as f32)
        .collect::<Vec<_>>();
    let tb1 = context.gxtb_first_order_energy_potential_f32(
        &qsh32,
        &qat32,
        &shell_to_atom,
        &onsite,
        &offsite,
        GxtbFirstOrderSwitchF32::default(),
    )?;
    for (ish, &value) in tb1.local_shell_potential.iter().enumerate() {
        potential.vsh[[ish, 0]] += f64::from(value);
    }
    for (iat, &value) in tb1.atom_potential.iter().enumerate() {
        potential.vat[[iat, 0]] += f64::from(value);
    }

    let kernel = f32_vec(shell_tb.second_order_cache().amat().iter().copied());
    let tb2 = context.gxtb_second_order_energy_potential_f32(&qsh32, &kernel)?;
    for (ish, &value) in tb2.potential.iter().enumerate() {
        potential.vsh[[ish, 0]] += f64::from(value);
    }

    if shell_tb.third_order().binary_gating_mode() == GxtbThirdOrderGatingMode::PaperActive {
        let gamma = f32_vec(
            shell_tb
                .third_order()
                .shell_hubbard_derivatives()
                .iter()
                .copied(),
        );
        let tau = f32_vec(shell_tb.third_order().tau_matrix().iter().copied());
        let tb3 = context.gxtb_third_order_energy_potential_f32(&qsh32, &gamma, &tau)?;
        for (ish, &value) in tb3.potential.iter().enumerate() {
            potential.vsh[[ish, 0]] += f64::from(value);
        }
    }

    let fourth = shell_tb
        .fourth_order()
        .binary_shell_hubbard_derivatives(input.basis)?;
    let fourth32 = f32_vec(fourth.iter().copied());
    let tb4 = context.gxtb_fourth_order_shell_energy_potential_f32(&qsh32, &fourth32)?;
    for (ish, &value) in tb4.potential.iter().enumerate() {
        potential.vsh[[ish, 0]] += f64::from(value);
    }

    if input.wavefunction.nspin > 1 && input.wavefunction.qsh.len() > 1 {
        let magnetization = f32_vec(input.wavefunction.qsh[1].iter().copied());
        let nsh = input.basis.nsh;
        let mut matrix = vec![0.0_f32; nsh * nsh];
        for atom in 0..input.structure.natoms {
            let Some(wll) = spin.atom_wll(atom) else {
                continue;
            };
            let start = input.basis.ish_at[atom];
            for row in 0..wll.nrows() {
                for col in 0..wll.ncols() {
                    matrix[(start + row) * nsh + start + col] = wll[[row, col]] as f32;
                }
            }
        }
        let spin_output =
            context.gxtb_spin_energy_potential_f32(&magnetization, &shell_to_atom, &matrix)?;
        for (ish, &value) in spin_output.potential.iter().enumerate() {
            potential.vsh[[ish, 1]] += f64::from(value);
        }
    }

    let nat = input.structure.natoms;
    if nat > 0 {
        let multipoles = multipole_input.prepare(input.wavefunction, nat, 0)?;
        let response = aes.dipole_response_scales();
        let atoms = (0..nat)
            .map(|atom| GxtbAesAtomF32 {
                charge: multipoles.charges[atom] as f32,
                dipole: [
                    multipoles.dipoles[[0, atom]] as f32,
                    multipoles.dipoles[[1, atom]] as f32,
                    multipoles.dipoles[[2, atom]] as f32,
                ],
                quadrupole: [
                    multipoles.quadrupoles_fortran[[0, atom]] as f32,
                    multipoles.quadrupoles_fortran[[1, atom]] as f32,
                    multipoles.quadrupoles_fortran[[2, atom]] as f32,
                    multipoles.quadrupoles_fortran[[3, atom]] as f32,
                    multipoles.quadrupoles_fortran[[4, atom]] as f32,
                    multipoles.quadrupoles_fortran[[5, atom]] as f32,
                ],
                dipole_response: response[atom] as f32,
            })
            .collect::<Vec<_>>();
        let positions = input
            .structure
            .positions
            .iter()
            .map(|position| [position.x as f32, position.y as f32, position.z as f32])
            .collect::<Vec<_>>();
        let d = aes.damping_parameters();
        let w = aes.fock_term_weights();
        let output = context.gxtb_aes_atom_potential_f32(
            &positions,
            &atoms,
            &f32_vec(aes.reference_distances().iter().copied()),
            GxtbAesDampingF32 {
                amplitudes: [d.k3 as f32, d.k5 as f32, d.k7 as f32, d.k9 as f32],
                slopes: [d.k3s as f32, d.k5s as f32, d.k7s as f32, d.k9s as f32],
            },
            GxtbAesWeightsF32 {
                charge_dipole: w.charge_dipole as f32,
                dipole_dipole: w.dipole_dipole as f32,
                charge_quadrupole: w.charge_quadrupole as f32,
                dipole_quadrupole: w.dipole_quadrupole as f32,
                quadrupole_quadrupole: w.quadrupole_quadrupole as f32,
            },
        )?;
        for atom in 0..nat {
            potential.vat[[atom, 0]] += f64::from(output.atom_scalar[atom]);
            for component in 0..3 {
                potential.vdp[[component, atom, 0]] +=
                    f64::from(output.atom_dipole[atom][component]);
            }
            for component in 0..6 {
                potential.vqp[[component, atom, 0]] +=
                    f64::from(output.atom_quadrupole[atom][component]);
            }
        }
    }
    Ok(())
}

pub(crate) fn build_fock_channels(
    context: &WebGpuContext,
    input: ScfMethodFockInput<'_>,
    channels: &mut [Array2<f64>],
) -> Result<()> {
    let n = input.basis.nao();
    let square = n * n;
    let dipole = input.integrals.materialize_dipole_dense(n);
    let quadrupole = input.integrals.materialize_quadrupole_dense(n);
    let dipole_flat = dipole
        .iter()
        .flat_map(|matrix| matrix.iter().map(|&value| value as f32))
        .collect::<Vec<_>>();
    let quadrupole_flat = quadrupole
        .iter()
        .flat_map(|matrix| matrix.iter().map(|&value| value as f32))
        .collect::<Vec<_>>();
    let mut shell = vec![[0.0_f32; 2]; input.basis.nsh];
    // `update_scc_potential_for_fock_with_method_hooks` has already spread
    // every atom-scalar contribution into the shell channel through
    // `prepare_shell_potential_for_fock`.  Consume that prepared shell value
    // directly; adding `vat` here would count the atom potential twice.
    for ish in 0..input.basis.nsh {
        for spin in 0..input.nspin.min(2) {
            shell[ish][spin] = input.potential.vsh[[ish, spin]] as f32;
        }
    }
    let nat = input.structure.natoms;
    let mut vdp = vec![[[0.0_f32; 3]; 2]; nat];
    let mut vqp = vec![[[0.0_f32; 6]; 2]; nat];
    for atom in 0..nat {
        for spin in 0..input.nspin.min(2) {
            for component in 0..3 {
                vdp[atom][spin][component] = input.potential.vdp[[component, atom, spin]] as f32;
            }
            for component in 0..6 {
                vqp[atom][spin][component] = input.potential.vqp[[component, atom, spin]] as f32;
            }
        }
    }
    let output = context.gxtb_scf_fock_f32(
        &f32_vec(input.h0.iter().copied()),
        &f32_vec(input.integrals.overlap.iter().copied()),
        &dipole_flat,
        &quadrupole_flat,
        &u32_vec(input.basis.ao2at.iter().copied(), "AO-to-atom")?,
        &u32_vec(input.basis.ao2sh.iter().copied(), "AO-to-shell")?,
        &shell,
        &vdp,
        &vqp,
        input.nspin,
        n,
    )?;
    if channels.len() < input.nspin || output.alpha.len() != square {
        return Err(Error::InvalidInput(
            "WebGPU SCF Fock channel extent mismatch".to_string(),
        ));
    }
    channels[0] = Array2::from_shape_vec((n, n), output.alpha.into_iter().map(f64::from).collect())
        .map_err(|error| Error::InvalidInput(format!("reshape WebGPU alpha Fock: {error}")))?;
    if input.nspin > 1 {
        channels[1] = Array2::from_shape_vec(
            (n, n),
            output
                .beta
                .ok_or_else(|| Error::InvalidInput("WebGPU beta Fock is absent".to_string()))?
                .into_iter()
                .map(f64::from)
                .collect(),
        )
        .map_err(|error| Error::InvalidInput(format!("reshape WebGPU beta Fock: {error}")))?;
    }
    Ok(())
}

pub(crate) fn update_density(
    context: &WebGpuContext,
    wavefunction: &mut Wavefunction,
) -> Result<()> {
    let nspin = wavefunction.nspin;
    let n = wavefunction.coeff.first().map(Array2::nrows).unwrap_or(0);
    if n == 0
        || !matches!(nspin, 1 | 2)
        || wavefunction.coeff.len() < nspin
        || wavefunction.density.len() < nspin
        || wavefunction.focc.len() < nspin.max(2)
    {
        return Err(Error::InvalidInput(
            "WebGPU density received inconsistent wavefunction channels".to_string(),
        ));
    }
    for spin in 0..nspin {
        let m = wavefunction.coeff[spin].ncols();
        let occupations = if nspin == 1 {
            if wavefunction.focc[0].len() != m || wavefunction.focc[1].len() != m {
                return Err(Error::InvalidInput(format!(
                    "restricted WebGPU density needs two {m}-orbital occupation channels"
                )));
            }
            wavefunction.focc[0]
                .iter()
                .zip(&wavefunction.focc[1])
                .map(|(&alpha, &beta)| {
                    let occupation = alpha + beta;
                    if occupation.is_finite()
                        && occupation.abs() > crate::wavefunction::OCC_TAIL_CUTOFF
                    {
                        occupation as f32
                    } else {
                        0.0
                    }
                })
                .collect::<Vec<_>>()
        } else {
            if wavefunction.focc[spin].len() != m {
                return Err(Error::InvalidInput(format!(
                    "unrestricted WebGPU density spin {spin} needs {m} occupations, got {}",
                    wavefunction.focc[spin].len()
                )));
            }
            wavefunction.focc[spin]
                .iter()
                .map(|&occupation| {
                    if occupation.is_finite()
                        && occupation.abs() > crate::wavefunction::OCC_TAIL_CUTOFF
                    {
                        occupation as f32
                    } else {
                        0.0
                    }
                })
                .collect::<Vec<_>>()
        };
        let density = context.density_from_subspace_f32(
            &f32_vec(wavefunction.coeff[spin].iter().copied()),
            &occupations,
            n,
            m,
        )?;
        wavefunction.density[spin] =
            Array2::from_shape_vec((n, n), density.into_iter().map(f64::from).collect())
                .map_err(|error| Error::InvalidInput(format!("reshape WebGPU density: {error}")))?;
    }
    Ok(())
}

/// Build the analytical-gradient energy-weighted density matrix on WebGPU.
///
/// This is the AO-space Lagrangian multiplier
/// `W = C diag(f_i * epsilon_i) C^T` consumed by the Pulay overlap derivative.
pub(crate) fn update_energy_weighted_density(
    context: &WebGpuContext,
    wavefunction: &mut Wavefunction,
) -> Result<()> {
    let nspin = wavefunction.nspin;
    let n = wavefunction.coeff.first().map(Array2::nrows).unwrap_or(0);
    if n == 0
        || !matches!(nspin, 1 | 2)
        || wavefunction.coeff.len() < nspin
        || wavefunction.emo.len() < nspin
        || wavefunction.xmat.len() < nspin
        || wavefunction.focc.len() < nspin.max(2)
    {
        return Err(Error::InvalidInput(
            "WebGPU energy-weighted density received inconsistent wavefunction channels"
                .to_string(),
        ));
    }

    for spin in 0..nspin {
        let coeff = &wavefunction.coeff[spin];
        let m = coeff.ncols();
        if coeff.nrows() != n || wavefunction.emo[spin].len() != m {
            return Err(Error::InvalidInput(format!(
                "WebGPU energy-weighted density spin {spin} has inconsistent coefficient or orbital-energy dimensions"
            )));
        }
        let occupations = if nspin == 1 {
            if wavefunction.focc[0].len() != m || wavefunction.focc[1].len() != m {
                return Err(Error::InvalidInput(format!(
                    "restricted WebGPU energy-weighted density needs two {m}-orbital occupation channels"
                )));
            }
            wavefunction.focc[0]
                .iter()
                .zip(&wavefunction.focc[1])
                .map(|(&alpha, &beta)| {
                    let occupation = alpha + beta;
                    if occupation.is_finite()
                        && occupation.abs() > crate::wavefunction::OCC_TAIL_CUTOFF
                    {
                        occupation as f32
                    } else {
                        0.0
                    }
                })
                .collect::<Vec<_>>()
        } else {
            if wavefunction.focc[spin].len() != m {
                return Err(Error::InvalidInput(format!(
                    "unrestricted WebGPU energy-weighted density spin {spin} needs {m} occupations, got {}",
                    wavefunction.focc[spin].len()
                )));
            }
            wavefunction.focc[spin]
                .iter()
                .map(|&occupation| {
                    if occupation.is_finite()
                        && occupation.abs() > crate::wavefunction::OCC_TAIL_CUTOFF
                    {
                        occupation as f32
                    } else {
                        0.0
                    }
                })
                .collect::<Vec<_>>()
        };
        let orbital_energies = f32_vec(wavefunction.emo[spin].iter().copied());
        let weighted = context.energy_weighted_density_from_subspace_f32(
            &f32_vec(coeff.iter().copied()),
            &occupations,
            &orbital_energies,
            n,
            m,
        )?;
        wavefunction.xmat[spin] =
            Array2::from_shape_vec((n, n), weighted.into_iter().map(f64::from).collect()).map_err(
                |error| {
                    Error::InvalidInput(format!(
                        "reshape WebGPU energy-weighted density spin {spin}: {error}"
                    ))
                },
            )?;
    }
    Ok(())
}
