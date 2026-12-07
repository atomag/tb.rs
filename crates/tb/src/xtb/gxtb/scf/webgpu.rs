use super::super::charge::Expansion;
use super::super::multipole::Electrostatics;
use super::super::spin::Polarization;
use crate::error::{Error, Result};
use crate::scf::f32_native::{
    GxtbAesDampingF32, GxtbAesWeightsF32, GxtbFirstOrderSwitchF32, WebGpuContext,
};
use crate::scf::model::ScfMethodInput;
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

fn ensure_finite_structure(input: ScfMethodInput<'_>) -> Result<()> {
    if input.structure.periodic != mctc::io::PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "native-f32 WebGPU g-xTB potential currently supports finite structures only"
                .to_string(),
        ));
    }
    Ok(())
}

fn hash_structure_and_slice(
    structure: &mctc::io::Structure,
    extra_f64: &[f64],
    extra_u64: &[u64],
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    structure.natoms.hash(&mut hasher);
    structure.elements.hash(&mut hasher);
    for position in &structure.positions {
        position.x.to_bits().hash(&mut hasher);
        position.y.to_bits().hash(&mut hasher);
        position.z.to_bits().hash(&mut hasher);
    }
    if let Some(lattice) = structure.lattice.as_ref() {
        for value in lattice.vectors.iter() {
            value.to_bits().hash(&mut hasher);
        }
    }
    for &value in extra_f64 {
        value.to_bits().hash(&mut hasher);
    }
    for &value in extra_u64 {
        value.hash(&mut hasher);
    }
    hasher.finish()
}

/// Lift E = 1/2 Q^T G Q to the existing resident shell-charge quadratic.
/// Q_A = sum_{s on A} q_s, so this changes neither its energy nor AO potential.
pub(crate) fn ensure_potential_resident_with_quadratic(
    context: &WebGpuContext,
    aes: &Electrostatics,
    shell_tb: &mut Expansion,
    spin: &Polarization,
    input: ScfMethodInput<'_>,
    one:Option<&crate::scf::f32_native::GxtbOneElectronResident>,
    quadratic: Option<&Array2<f64>>,
) -> Result<bool> {
    let periodic = input.structure.periodic == mctc::io::PeriodicBoundary::Bulk;
    if !periodic {
        ensure_finite_structure(input)?;
    }
    let third_active = true;
    let spin_active = input.wavefunction.nspin > 1 && input.wavefunction.qsh.len() > 1;
    let nat = input.structure.natoms;
    if let Some(kernel) = quadratic {
        if periodic || kernel.dim() != (nat, nat) || kernel.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput(
                "resident atomic charge quadratics require a finite molecule and a finite (natoms,natoms) kernel".into(),
            ));
        }
    }
    let signature = hash_structure_and_slice(
        input.structure,
        shell_tb
            .first_order()
            .onsite_chemical_potential()
            .as_slice()
            .unwrap_or(&[]),
        &[
            input.basis.nsh as u64,
            u64::from(third_active),
            u64::from(spin_active),
        ],
    );
    if context.gxtb_potential_resident_matches(
        signature,
        input.basis.nsh,
        nat,
        third_active,
        spin_active,
    ) && context.gxtb_potential_quadratic_matches(quadratic) {
        return Ok(spin_active);
    }

    let shell_to_atom = u32_vec(input.basis.sh2at.iter().copied(), "shell-to-atom")?;
    let onsite = shell_tb
        .first_order()
        .onsite_chemical_potential()
        .iter()
        .map(|&value| value as f32)
        .collect::<Vec<_>>();
    let periodic_shell_hardness = periodic.then(|| {
        let hardness_table = shell_tb.second_order().shell_hardness();
        (0..input.basis.nsh)
            .map(|shell| {
                let atom = input.basis.sh2at[shell];
                let local = shell - input.basis.ish_at[atom];
                hardness_table[[local, atom]] as f32
            })
            .collect::<Vec<_>>()
    });
    let (offsite, mut second_kernel, periodic_tb_static) = if periodic {
        let shell_hardness = periodic_shell_hardness
            .as_deref()
            .expect("periodic shell hardness was prepared");
        let reference_shell_charge = shell_tb
            .first_order()
            .reference_shell_charge()
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>();
        let charge = &shell_tb.second_order().effective_coulomb().charge;
        let generated = context.resident_tb_plan(
            input.structure,
            input.basis,
            shell_hardness,
            &reference_shell_charge,
            charge.rcut as f32,
            charge.hubbard_screening.unwrap_or(0.0) as f32,
            shell_tb.translations(),
            one.ok_or_else(||Error::InvalidInput("resident bulk TB needs one-electron buffers".into()))?,
        )?;
        (Vec::new(), Vec::new(), Some(generated))
    } else {
        (
            shell_tb
                .retained_first_order_offsite_potential(input.basis)?
                .iter()
                .map(|&value| value as f32)
                .collect::<Vec<_>>(),
            f32_vec(shell_tb.second_order_cache().amat().iter().copied()),
            None,
        )
    };
    if let Some(kernel) = quadratic {
        let base = shell_tb.second_order_cache().amat();
        let nsh = input.basis.nsh;
        for row in 0..nsh {
            let atom_row = input.basis.sh2at[row];
            for col in 0..nsh {
                let value = (base[[row,col]] + kernel[[atom_row,input.basis.sh2at[col]]]) as f32;
                if !value.is_finite() {
                    return Err(Error::InvalidInput("resident quadratic kernel exceeds finite f32 range".into()));
                }
                second_kernel[row*nsh+col] = value;
            }
        }
    }
    let third_gamma = third_active.then(|| {
        f32_vec(
            shell_tb
                .third_order()
                .shell_hubbard_derivatives()
                .iter()
                .copied(),
        )
    });
    let third_tau = if third_active && !periodic {
        Some(f32_vec(shell_tb.third_order().tau_matrix().iter().copied()))
    } else {
        None
    };
    let fourth_derivative = f32_vec(
        shell_tb
            .fourth_order()
            .shell_hubbard_derivatives(input.basis)?
            .iter()
            .copied(),
    );
    let spin_matrix = if spin_active {
        let nsh = input.basis.nsh;
        let mut matrix = vec![0.0_f32; nsh * nsh];
        for atom in 0..nat {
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
        Some(matrix)
    } else {
        None
    };
    let positions = input
        .structure
        .positions
        .iter()
        .map(|position| [position.x as f32, position.y as f32, position.z as f32])
        .collect::<Vec<_>>();
    let dipole_response = f32_vec(aes.dipole_response_scales().iter().copied());
    let reference_distances = f32_vec(aes.reference_distances().iter().copied());
    let d = aes.damping_parameters();
    let w = aes.fock_term_weights();
    let damping_f32 = GxtbAesDampingF32 {
        amplitudes: [d.k3 as f32, d.k5 as f32, d.k7 as f32, d.k9 as f32],
        slopes: [d.k3s as f32, d.k5s as f32, d.k7s as f32, d.k9s as f32],
    };
    let weights_f32 = GxtbAesWeightsF32 {
        charge_dipole: w.charge_dipole as f32,
        dipole_dipole: w.dipole_dipole as f32,
        charge_quadrupole: w.charge_quadrupole as f32,
        dipole_quadrupole: w.dipole_quadrupole as f32,
        quadrupole_quadrupole: w.quadrupole_quadrupole as f32,
    };
    context.prepare_gxtb_potential_resident_f32(
        signature,
        &shell_to_atom,
        &onsite,
        &offsite,
        GxtbFirstOrderSwitchF32::default(),
        &second_kernel,
        periodic_tb_static
            .as_ref()
            .map(|plan|(&plan.output,plan.offsets[0],plan.offsets[1],plan.offsets[2])),
        third_gamma.as_deref(),
        third_tau.as_deref(),
        &fourth_derivative,
        spin_matrix.as_deref(),
        &positions,
        &dipole_response,
        &reference_distances,
        damping_f32,
        weights_f32,
    )?;
    context.retain_gxtb_potential_quadratic(quadratic)?;
    if let Some(tb)=periodic_tb_static {
        context.install_periodic_potential(
            input.structure,
            &reference_distances,
            &dipole_response,
            damping_f32,
            weights_f32,input.basis,one.expect("validated periodic geometry"),tb,
        )?;
    }
    Ok(spin_active)
}
