use super::super::charge::Expansion;
use super::super::exchange::GxtbKfockDirectPreparedF32;
use super::super::multipole::Electrostatics;
use super::super::spin::Polarization;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::scf::dense_fock::DenseFockContribution;
use crate::scf::execution::{
    PendingScfFockChannels, ScfExecutionFockInput, SettledScfFockChannels,
};
use crate::scf::f32_native::{
    GxtbAesAtomF32, GxtbAesDampingF32, GxtbAesWeightsF32, GxtbFirstOrderSwitchF32,
    GxtbKfockDynamicInputF32, GxtbKfockResidentCoefficientInputF32, GxtbKfockShellMetaF32,
    WebGpuContext,
};
use crate::scf::model::ScfMethodInput;
use crate::scf::potential::ScfPotentialScratch;
use crate::xtb::gxtb;
use ndarray::{Array1, Array2};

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

#[derive(Default)]
pub(crate) struct GxtbFusedDynamicInputs {
    shell_charge: Vec<f32>,
    atomic_charge: Vec<f32>,
    magnetization: Vec<f32>,
    spin_active: bool,
    aes_atoms: Vec<GxtbAesAtomF32>,
}

impl GxtbFusedDynamicInputs {
    #[inline]
    pub(crate) fn magnetization(&self) -> Option<&[f32]> {
        self.spin_active.then_some(self.magnetization.as_slice())
    }
}

#[derive(Default)]
pub(crate) struct GxtbFockDynamicScratch {
    shell: Vec<[f32; 2]>,
    dipole: Vec<[[f32; 3]; 2]>,
    quadrupole: Vec<[[f32; 6]; 2]>,
}

#[derive(Default)]
pub(crate) struct GxtbKfockDynamicScratch {
    prepared: GxtbKfockDirectPreparedF32,
    density: Vec<f32>,
    shell_meta: Vec<GxtbKfockShellMetaF32>,
    ao_to_shell: Vec<u32>,
    static_prepared: bool,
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

pub(crate) fn ensure_potential_resident(
    context: &WebGpuContext,
    aes: &Electrostatics,
    shell_tb: &mut Expansion,
    spin: &Polarization,
    input: ScfMethodInput<'_>,
    one:Option<&crate::scf::f32_native::GxtbOneElectronResident>,
) -> Result<bool> {
    ensure_potential_resident_with_quadratic(context, aes, shell_tb, spin, input, one, None)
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

pub(crate) fn prepare_fused_dynamic_inputs_into(
    context: &WebGpuContext,
    aes: &Electrostatics,
    shell_tb: &mut Expansion,
    spin: &Polarization,
    input: ScfMethodInput<'_>,
    multipole_input: &mut MultipoleInputScratch,
    output: &mut GxtbFusedDynamicInputs,
) -> Result<()> {
    // Only the resident recurrence consumes the periodic Ewald dispatch.
    // Legacy/fused pipelines retain their explicit finite-only boundary.
    ensure_finite_structure(input)?;
    let spin_active = ensure_potential_resident(context, aes, shell_tb, spin, input,None)?;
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
    let nat = input.structure.natoms;
    let multipoles = multipole_input.prepare(input.wavefunction, nat, 0)?;
    let response = aes.dipole_response_scales();

    output.shell_charge.resize(qsh.len(), 0.0);
    for (target, &value) in output.shell_charge.iter_mut().zip(qsh) {
        *target = value as f32;
    }
    output.atomic_charge.resize(qat.len(), 0.0);
    for (target, &value) in output.atomic_charge.iter_mut().zip(qat) {
        *target = value as f32;
    }
    output.spin_active = spin_active;
    if spin_active {
        output.magnetization.resize(qsh.len(), 0.0);
        for (target, &value) in output
            .magnetization
            .iter_mut()
            .zip(input.wavefunction.qsh[1].iter())
        {
            *target = value as f32;
        }
    }
    output.aes_atoms.resize(
        nat,
        GxtbAesAtomF32 {
            charge: 0.0,
            dipole: [0.0; 3],
            quadrupole: [0.0; 6],
            dipole_response: 0.0,
        },
    );
    for atom in 0..nat {
        output.aes_atoms[atom] = GxtbAesAtomF32 {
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
        };
    }
    Ok(())
}

pub(crate) fn prepare_fused_dynamic_inputs(
    context: &WebGpuContext,
    aes: &Electrostatics,
    shell_tb: &mut Expansion,
    spin: &Polarization,
    input: ScfMethodInput<'_>,
    multipole_input: &mut MultipoleInputScratch,
) -> Result<GxtbFusedDynamicInputs> {
    let mut output = GxtbFusedDynamicInputs::default();
    prepare_fused_dynamic_inputs_into(
        context,
        aes,
        shell_tb,
        spin,
        input,
        multipole_input,
        &mut output,
    )?;
    Ok(output)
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
    let dynamic =
        prepare_fused_dynamic_inputs(context, aes, shell_tb, spin, input, multipole_input)?;
    let output = context.gxtb_potential_resident_f32(
        &dynamic.shell_charge,
        &dynamic.atomic_charge,
        dynamic.magnetization(),
        &dynamic.aes_atoms,
    )?;
    for (ish, value) in output.tb1_shell.iter().enumerate() {
        potential.vsh[[ish, 0]] += f64::from(value[1]);
    }
    for (iat, &value) in output.tb1_atom.iter().enumerate() {
        potential.vat[[iat, 0]] += f64::from(value);
    }
    for (ish, value) in output.tb2.iter().enumerate() {
        potential.vsh[[ish, 0]] += f64::from(value[1]);
    }
    if let Some(third) = output.tb3 {
        for (ish, value) in third.iter().enumerate() {
            potential.vsh[[ish, 0]] += f64::from(value[1]);
        }
    }
    for (ish, value) in output.tb4.iter().enumerate() {
        potential.vsh[[ish, 0]] += f64::from(value[1]);
    }
    if let Some(spin_output) = output.spin {
        for (ish, value) in spin_output.iter().enumerate() {
            potential.vsh[[ish, 1]] += f64::from(value[1]);
        }
    }
    for atom in 0..input.structure.natoms {
        potential.vat[[atom, 0]] += f64::from(output.aes.atom_scalar[atom]);
        for component in 0..3 {
            potential.vdp[[component, atom, 0]] +=
                f64::from(output.aes.atom_dipole[atom][component]);
        }
        for component in 0..6 {
            potential.vqp[[component, atom, 0]] +=
                f64::from(output.aes.atom_quadrupole[atom][component]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod completion_tests {
    use super::complete_fock_channel;

    #[test]
    fn complete_fock_overwrites_dirty_storage_and_partial_fock_adds() {
        let source = [1.25_f32, -2.5, 0.0];
        let mut overwritten = [f64::NAN, 9.0, -7.0];
        complete_fock_channel(&mut overwritten, &source, true);
        assert_eq!(overwritten, [1.25, -2.5, 0.0]);
        let mut partial = [0.75, 2.0, -7.0];
        complete_fock_channel(&mut partial, &source, false);
        assert_eq!(partial, [2.0, -0.5, -7.0]);
    }
}

#[inline]
fn complete_fock_channel(destination: &mut [f64], source: &[f32], overwrite: bool) {
    debug_assert_eq!(destination.len(), source.len());
    if overwrite {
        for (slot, &value) in destination.iter_mut().zip(source) {
            *slot = f64::from(value);
        }
    } else {
        for (slot, &value) in destination.iter_mut().zip(source) {
            *slot += f64::from(value);
        }
    }
}

pub(crate) struct GxtbPendingFockBuild {
    ticket: crate::scf::f32_native::GxtbScfFockTicket,
    n: usize,
    nspin: usize,
}

impl GxtbPendingFockBuild {
    fn peek_into_channels(&mut self, channels: &mut [Array2<f64>], overwrite: bool) -> Result<()> {
        if channels.len() < self.nspin {
            return Err(Error::InvalidInput(format!(
                "pending WebGPU Fock needs {} channels, got {}",
                self.nspin,
                channels.len()
            )));
        }
        let square = self.n * self.n;
        if self.nspin == 1 {
            let alpha_output = channels[0].as_slice_mut().ok_or_else(|| {
                Error::InvalidInput(
                    "pending WebGPU alpha Fock channel is not contiguous".to_string(),
                )
            })?;
            if alpha_output.len() != square {
                return Err(Error::InvalidInput(
                    "pending WebGPU alpha Fock extent changed".to_string(),
                ));
            }
            return self.ticket.settle_with(|alpha, beta| {
                debug_assert!(beta.is_none());
                complete_fock_channel(alpha_output, alpha, overwrite);
                Ok(())
            });
        }

        let (alpha_channels, beta_channels) = channels.split_at_mut(1);
        let alpha_output = alpha_channels[0].as_slice_mut().ok_or_else(|| {
            Error::InvalidInput("pending WebGPU alpha Fock channel is not contiguous".to_string())
        })?;
        let beta_output = beta_channels[0].as_slice_mut().ok_or_else(|| {
            Error::InvalidInput("pending WebGPU beta Fock channel is not contiguous".to_string())
        })?;
        if alpha_output.len() != square || beta_output.len() != square {
            return Err(Error::InvalidInput(
                "pending WebGPU unrestricted Fock extent changed".to_string(),
            ));
        }
        self.ticket.settle_with(|alpha, beta| {
            let beta = beta.ok_or_else(|| {
                Error::InvalidInput("pending WebGPU beta Fock is absent".to_string())
            })?;
            complete_fock_channel(alpha_output, alpha, overwrite);
            complete_fock_channel(beta_output, beta, overwrite);
            Ok(())
        })
    }

    fn finish_into_channels(self, channels: &mut [Array2<f64>], overwrite: bool) -> Result<()> {
        if channels.len() < self.nspin {
            return Err(Error::InvalidInput(format!(
                "pending WebGPU Fock needs {} channels, got {}",
                self.nspin,
                channels.len()
            )));
        }
        let square = self.n * self.n;
        if self.nspin == 1 {
            let alpha_output = channels[0].as_slice_mut().ok_or_else(|| {
                Error::InvalidInput(
                    "pending WebGPU alpha Fock channel is not contiguous".to_string(),
                )
            })?;
            if alpha_output.len() != square {
                return Err(Error::InvalidInput(
                    "pending WebGPU alpha Fock extent changed".to_string(),
                ));
            }
            return self.ticket.finish_with(|alpha, beta| {
                debug_assert!(beta.is_none());
                complete_fock_channel(alpha_output, alpha, overwrite);
                Ok(())
            });
        }

        let (alpha_channels, beta_channels) = channels.split_at_mut(1);
        let alpha_output = alpha_channels[0].as_slice_mut().ok_or_else(|| {
            Error::InvalidInput("pending WebGPU alpha Fock channel is not contiguous".to_string())
        })?;
        let beta_output = beta_channels[0].as_slice_mut().ok_or_else(|| {
            Error::InvalidInput("pending WebGPU beta Fock channel is not contiguous".to_string())
        })?;
        if alpha_output.len() != square || beta_output.len() != square {
            return Err(Error::InvalidInput(
                "pending WebGPU unrestricted Fock extent changed".to_string(),
            ));
        }
        self.ticket.finish_with(|alpha, beta| {
            let beta = beta.ok_or_else(|| {
                Error::InvalidInput("pending WebGPU beta Fock is absent".to_string())
            })?;
            complete_fock_channel(alpha_output, alpha, overwrite);
            complete_fock_channel(beta_output, beta, overwrite);
            Ok(())
        })
    }
}

impl PendingScfFockChannels for GxtbPendingFockBuild {
    fn owns_dense_exchange(&self) -> bool {
        self.ticket.owns_dense_exchange()
    }

    fn finish_into(self: Box<Self>, channels: &mut [Array2<f64>]) -> Result<()> {
        let overwrite = self.ticket.owns_dense_exchange();
        (*self).finish_into_channels(channels, overwrite)
    }

    fn settle_for_energy(self: Box<Self>) -> Result<SettledScfFockChannels> {
        let mut pending = *self;
        if !pending.ticket.owns_dense_exchange() {
            return Ok(SettledScfFockChannels {
                pending: Box::new(pending),
                dense_exchange_energy: None,
                shell_potential_handoff: None,
            });
        }
        let (energy, response) = pending.ticket.settle_restricted_generation()?;
        Ok(SettledScfFockChannels {
            pending: Box::new(pending),
            dense_exchange_energy: Some(energy),
            shell_potential_handoff: Some(Array1::from_vec(response)),
        })
    }

    fn peek_into(&mut self, channels: &mut [Array2<f64>]) -> Result<bool> {
        let overwrite = self.ticket.owns_dense_exchange();
        self.peek_into_channels(channels, overwrite)?;
        Ok(true)
    }

    fn finish_discard(self: Box<Self>) -> Result<()> {
        let this = *self;
        this.ticket.finish_discard()?;
        Ok(())
    }
}

fn pack_cpu_fock_potential_into(
    input: ScfExecutionFockInput<'_>,
    scratch: &mut GxtbFockDynamicScratch,
) {
    scratch.shell.resize(input.basis.nsh, [0.0; 2]);
    for value in &mut scratch.shell {
        *value = [0.0; 2];
    }
    for ish in 0..input.basis.nsh {
        for spin in 0..input.nspin.min(2) {
            scratch.shell[ish][spin] = input.potential.vsh[[ish, spin]] as f32;
        }
    }
    let nat = input.structure.natoms;
    scratch.dipole.resize(nat, [[0.0; 3]; 2]);
    scratch.quadrupole.resize(nat, [[0.0; 6]; 2]);
    for value in &mut scratch.dipole {
        *value = [[0.0; 3]; 2];
    }
    for value in &mut scratch.quadrupole {
        *value = [[0.0; 6]; 2];
    }
    for atom in 0..nat {
        for spin in 0..input.nspin.min(2) {
            for component in 0..3 {
                scratch.dipole[atom][spin][component] =
                    input.potential.vdp[[component, atom, spin]] as f32;
            }
            for component in 0..6 {
                scratch.quadrupole[atom][spin][component] =
                    input.potential.vqp[[component, atom, spin]] as f32;
            }
        }
    }
}

fn pack_cpu_fock_potential(
    input: ScfExecutionFockInput<'_>,
) -> (Vec<[f32; 2]>, Vec<[[f32; 3]; 2]>, Vec<[[f32; 6]; 2]>) {
    let mut scratch = GxtbFockDynamicScratch::default();
    pack_cpu_fock_potential_into(input, &mut scratch);
    (scratch.shell, scratch.dipole, scratch.quadrupole)
}

fn ensure_fock_resident(context: &WebGpuContext, input: ScfExecutionFockInput<'_>) -> Result<()> {
    let layout = input.basis.layout();
    debug_assert!(layout.is_consistent());
    let n = layout.nao;
    let nat = input.structure.natoms;
    let diag_sample: Vec<f64> = (0..n.min(32)).map(|i| input.h0[[i, i]]).collect();
    let signature = hash_structure_and_slice(
        input.structure,
        &diag_sample,
        &[
            n as u64,
            layout.nshell as u64,
            input.nspin as u64,
            input.h0.as_ptr() as u64,
            input.integrals.overlap.as_ptr() as u64,
        ],
    );
    if context.gxtb_scf_fock_resident_matches(signature, n, input.nspin, layout.nshell, nat) {
        return Ok(());
    }
    context.prepare_gxtb_scf_fock_from_hamiltonian_integrals_f32(
        input.h0,
        input.integrals,
        &u32_vec(layout.ao_to_atom.iter().copied(), "AO-to-atom")?,
        &u32_vec(layout.ao_to_shell.iter().copied(), "AO-to-shell")?,
        signature,
        input.nspin,
        n,
        layout.nshell,
        nat,
    )
}

pub(crate) fn begin_build_fock_channels(
    context: &WebGpuContext,
    input: ScfExecutionFockInput<'_>,
    _channels: &mut [Array2<f64>],
) -> Result<GxtbPendingFockBuild> {
    ensure_fock_resident(context, input)?;
    let (shell, vdp, vqp) = pack_cpu_fock_potential(input);
    let ticket = context.begin_gxtb_scf_fock_resident_f32(&shell, &vdp, &vqp)?;
    Ok(GxtbPendingFockBuild {
        ticket,
        n: input.basis.nao(),
        nspin: input.nspin,
    })
}

fn prepare_generation_kfock_scratch(
    context: &WebGpuContext,
    input: ScfExecutionFockInput<'_>,
    dense_fock: &mut dyn DenseFockContribution,
    scratch: &mut GxtbKfockDynamicScratch,
) -> Result<()> {
    if input.nspin != 1 || input.density.len() != 1 {
        return Err(Error::InvalidInput(
            "resident generation KFOCK currently requires one restricted density channel"
                .to_string(),
        ));
    }

    let layout = input.basis.layout();
    debug_assert!(layout.is_consistent());
    let n = layout.nao;
    let square = n.checked_mul(n).ok_or_else(|| {
        Error::InvalidInput("resident generation KFOCK AO-square overflows usize".to_string())
    })?;

    if !scratch.static_prepared {
        let owner = dense_fock
            .as_any_mut()
            .downcast_mut::<gxtb::exchange::Fock>()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "resident generation KFOCK requires the released g-xTB dense-exchange owner"
                        .to_string(),
                )
            })?;
        scratch.prepared = owner.prepare_resident_webgpu_metadata_f32(input.structure, input.basis)?;
        if scratch.prepared.n != n
            || scratch.prepared.atom_count != input.structure.natoms
            || scratch.prepared.shell_owner_local.len() != layout.nshell
            || scratch.prepared.shell_ao_range.len() != layout.nshell
        {
            return Err(Error::InvalidInput(
                "resident generation KFOCK prepared metadata disagrees with the SCF basis"
                    .to_string(),
            ));
        }

        scratch.shell_meta.resize(
            layout.nshell,
            GxtbKfockShellMetaF32 {
                owner_local: [0; 2],
                ao_range: [0; 2],
                angular_pad: [0; 2],
                reserved: [0; 2],
            },
        );
        for shell in 0..layout.nshell {
            scratch.shell_meta[shell] = GxtbKfockShellMetaF32 {
                owner_local: scratch.prepared.shell_owner_local[shell],
                ao_range: scratch.prepared.shell_ao_range[shell],
                angular_pad: [0; 2],
                reserved: [0; 2],
            };
        }
        scratch.ao_to_shell.resize(n, 0);
        for (target, &shell) in scratch.ao_to_shell.iter_mut().zip(layout.ao_to_shell) {
            *target = u32::try_from(shell).map_err(|_| {
                Error::InvalidInput(
                    "resident generation KFOCK AO-to-shell index exceeds u32".to_string(),
                )
            })?;
        }
        scratch.static_prepared = true;
    }
    context.prepare_gxtb_fused_generation_kfock_resident_f32(
        &[],
        &scratch.shell_meta,
        &scratch.ao_to_shell,
        GxtbKfockResidentCoefficientInputF32 {
            pair_base_sp: crate::scf::f32_native::KfockPairBase::Host(&scratch.prepared.resident_pair_base_sp),
            pair_prefactor: &scratch.prepared.resident_pair_prefactor,
            ao_shell: &scratch.prepared.resident_ao_shell,
            ao_coefficients: &scratch.prepared.resident_ao_coefficients,
            charge_derivative: &scratch.prepared.charge_derivative,
            rotational_derivative: &scratch.prepared.rotational_derivative,
        },
        scratch.prepared.atom_count,
        scratch.prepared.max_local_shells,
        n,
    )?;

    scratch.density.resize(square, 0.0);
    for (target, &value) in scratch.density.iter_mut().zip(input.density[0].iter()) {
        *target = value as f32;
    }
    Ok(())
}

pub(crate) fn begin_fused_generation_fock_channels(
    context: &WebGpuContext,
    dynamic: &GxtbFusedDynamicInputs,
    input: ScfExecutionFockInput<'_>,
    _channels: &mut [Array2<f64>],
    fock_scratch: &mut GxtbFockDynamicScratch,
    kfock_scratch: &mut GxtbKfockDynamicScratch,
    dense_fock: &mut dyn DenseFockContribution,
) -> Result<GxtbPendingFockBuild> {
    ensure_fock_resident(context, input)?;
    context.prepare_gxtb_fused_potential_fock_resident()?;
    prepare_generation_kfock_scratch(context, input, dense_fock, kfock_scratch)?;
    pack_cpu_fock_potential_into(input, fock_scratch);
    let ticket = context.begin_gxtb_fused_generation_fock_resident_f32(
        &dynamic.shell_charge,
        &dynamic.atomic_charge,
        &dynamic.aes_atoms,
        &fock_scratch.shell,
        &fock_scratch.dipole,
        &fock_scratch.quadrupole,
        GxtbKfockDynamicInputF32 {
            density: &kfock_scratch.density,
        },
    )?;
    Ok(GxtbPendingFockBuild {
        ticket,
        n: input.basis.nao(),
        nspin: input.nspin,
    })
}

pub(crate) fn begin_fused_fock_channels(
    context: &WebGpuContext,
    dynamic: &GxtbFusedDynamicInputs,
    input: ScfExecutionFockInput<'_>,
    _channels: &mut [Array2<f64>],
    scratch: &mut GxtbFockDynamicScratch,
) -> Result<GxtbPendingFockBuild> {
    ensure_fock_resident(context, input)?;
    context.prepare_gxtb_fused_potential_fock_resident()?;
    pack_cpu_fock_potential_into(input, scratch);
    let ticket = context.begin_gxtb_fused_potential_fock_resident_f32(
        &dynamic.shell_charge,
        &dynamic.atomic_charge,
        dynamic.magnetization(),
        &dynamic.aes_atoms,
        &scratch.shell,
        &scratch.dipole,
        &scratch.quadrupole,
    )?;
    Ok(GxtbPendingFockBuild {
        ticket,
        n: input.basis.nao(),
        nspin: input.nspin,
    })
}

pub(crate) fn build_fock_channels(
    context: &WebGpuContext,
    input: ScfExecutionFockInput<'_>,
    channels: &mut [Array2<f64>],
) -> Result<()> {
    let pending = begin_build_fock_channels(context, input, channels)?;
    pending.finish_into_channels(channels, true)
}

pub(crate) fn build_fused_fock_channels(
    context: &WebGpuContext,
    dynamic: &GxtbFusedDynamicInputs,
    input: ScfExecutionFockInput<'_>,
    channels: &mut [Array2<f64>],
    scratch: &mut GxtbFockDynamicScratch,
) -> Result<()> {
    let pending = begin_fused_fock_channels(context, dynamic, input, channels, scratch)?;
    pending.finish_into_channels(channels, true)
}

pub(crate) fn update_density(
    context: &WebGpuContext,
    wavefunction: &mut ElectronicState,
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
    let m = wavefunction.coeff[0].ncols();
    let mut coefficients = Vec::with_capacity(nspin);
    let mut occupations: Vec<Vec<f32>> = Vec::with_capacity(nspin);
    for spin in 0..nspin {
        if wavefunction.coeff[spin].nrows() != n || wavefunction.coeff[spin].ncols() != m {
            return Err(Error::InvalidInput(
                "WebGPU density requires equal coefficient dimensions across spin channels"
                    .to_string(),
            ));
        }
        coefficients.push(f32_vec(wavefunction.coeff[spin].iter().copied()));
        let values = if nspin == 1 {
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
                        && occupation.abs() > crate::electronic::OCC_TAIL_CUTOFF
                    {
                        occupation as f32
                    } else {
                        0.0
                    }
                })
                .collect()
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
                        && occupation.abs() > crate::electronic::OCC_TAIL_CUTOFF
                    {
                        occupation as f32
                    } else {
                        0.0
                    }
                })
                .collect()
        };
        occupations.push(values);
    }
    let channel_refs = (0..nspin)
        .map(|spin| (coefficients[spin].as_slice(), occupations[spin].as_slice()))
        .collect::<Vec<_>>();
    let densities = context.density_channels_from_subspaces_f32(&channel_refs, n, m)?;
    for (spin, density) in densities.into_iter().enumerate() {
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
    wavefunction: &mut ElectronicState,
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
                        && occupation.abs() > crate::electronic::OCC_TAIL_CUTOFF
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
                        && occupation.abs() > crate::electronic::OCC_TAIL_CUTOFF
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
