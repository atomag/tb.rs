use super::super::{
    GxtbAesAtomF32, GxtbAesDampingF32, GxtbAesPotentialF32, GxtbAesWeightsF32,
    GxtbFirstOrderSwitchF32,
};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};
use super::gxtb_periodic::PeriodicResponseGeometry;
use super::gxtb_resident_response::Step;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PotentialChargeParamsGpu {
    shell_count: u32,
    atom_count: u32,
    reserved0: u32,
    reserved1: u32,
    erf_scale: f32,
    charge_offset: f32,
    damping_strength: f32,
    discontinuity_weight: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PotentialTheoryParamsGpu {
    shell_count: u32,
    atom_count: u32,
    reserved0: u32,
    reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PotentialAesParamsGpu {
    atom_count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
    amplitudes: [f32; 4],
    slopes: [f32; 4],
    weights0: [f32; 4],
    weights1: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(super) struct PotentialAesAtomGpu {
    pub(super) charge_response: [f32; 4],
    pub(super) dipole: [f32; 4],
    pub(super) quadrupole0: [f32; 4],
    pub(super) quadrupole1: [f32; 4],
}

pub(super) struct PotentialPass {
    pub(super) pipeline: wgpu::ComputePipeline,
    pub(super) bind_group: wgpu::BindGroup,
    pub(super) workgroups: [u32; 3],
}

pub(super) struct GxtbPotentialResident {
    pub(super) quadratic_charge_kernel: Option<ndarray::Array2<mctc::env::Real>>,
    pub(super) signature: u64,
    pub(super) shell_count: usize,
    pub(super) atom_count: usize,
    pub(super) has_third: bool,
    pub(super) has_spin: bool,
    pub(super) shell_to_atom: wgpu::Buffer,
    pub(super) first_order_switch: [f32; 4],
    pub(super) fused_shell_offsets0: [u32; 4],
    pub(super) fused_shell_offsets1: [u32; 4],
    pub(super) fused_shell_static: wgpu::Buffer,
    pub(super) aes_params: wgpu::Buffer,
    pub(super) positions: wgpu::Buffer,
    pub(super) dipole_response: wgpu::Buffer,
    pub(super) reference_distances: wgpu::Buffer,
    pub(super) periodic_aes: Option<wgpu::Buffer>,
    pub(super) periodic_plan: Option<super::gxtb_periodic::PeriodicPotential>,
    pub(super) finite_plan: Option<FinitePotential>,
    pub(super) aes_scalar_output: wgpu::Buffer,
    standalone: Option<StandalonePotential>,
}

// The fused molecular graph reads Mulliken buffers directly.
struct StandalonePotential {
    shell_charge: wgpu::Buffer,
    atomic_charge: wgpu::Buffer,
    magnetization: Option<wgpu::Buffer>,
    aes_atoms: wgpu::Buffer,
    pub(super) tb1_shell_output: wgpu::Buffer,
    pub(super) _tb1_atom_output: wgpu::Buffer,
    pub(super) tb2_output: wgpu::Buffer,
    pub(super) tb3_output: Option<wgpu::Buffer>,
    pub(super) tb4_output: wgpu::Buffer,
    pub(super) _spin_output: Option<wgpu::Buffer>,
    pub(super) aes_dipole_output: wgpu::Buffer,
    pub(super) aes_quadrupole0_output: wgpu::Buffer,
    pub(super) aes_quadrupole1_output: wgpu::Buffer,
    pub(super) passes: Vec<PotentialPass>,
    _static_buffers: Vec<wgpu::Buffer>,
}

impl StandalonePotential {
    pub(super) fn encode_in_pass(&self, context: &WebGpuContext, pass: &mut wgpu::ComputePass<'_>) {
        for resident_pass in &self.passes {
            pass.set_pipeline(&resident_pass.pipeline);
            pass.set_bind_group(0, &resident_pass.bind_group, &[]);
            pass.dispatch_workgroups(
                resident_pass.workgroups[0],
                resident_pass.workgroups[1],
                resident_pass.workgroups[2],
            );
            context.telemetry.record_dispatch();
        }
    }

    pub(super) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("g-xTB resident potential graph"),
            ..Default::default()
        });
        self.encode_in_pass(context, &mut pass);
    }
}

pub(crate) struct GxtbPotentialBundleF32 {
    pub(crate) tb1_shell: Vec<[f32; 2]>,
    pub(crate) tb2: Vec<[f32; 2]>,
    pub(crate) tb3: Option<Vec<[f32; 2]>>,
    pub(crate) tb4: Vec<[f32; 2]>,
    pub(crate) aes: GxtbAesPotentialF32,
}

fn append_static_block(
    target: &mut Vec<f32>,
    values: &[f32],
    label: &str,
    alignment_bytes: usize,
) -> Result<u32> {
    let alignment = alignment_bytes.div_ceil(size_of::<f32>()).max(1);
    let remainder = target.len() % alignment;
    if remainder != 0 {
        target.resize(target.len() + alignment - remainder, 0.0);
    }
    let offset = to_u32(target.len(), label)?;
    target.extend_from_slice(values);
    Ok(offset)
}

fn resident_pass(
    context: &WebGpuContext,
    entry_point: &str,
    bindings: &[(u32, &wgpu::Buffer, u64)],
    workgroups: [u32; 3],
) -> Result<PotentialPass> {
    let kernel = find_kernel(entry_point)?;
    let pipeline = context.pipeline(kernel);
    let layout = pipeline.get_bind_group_layout(0);
    let entries = bindings
        .iter()
        .map(|&(binding, buffer, offset)| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset,
                size: None,
            }),
        })
        .collect::<Vec<_>>();
    let bind_group = context
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(kernel.entry_point),
            layout: &layout,
            entries: &entries,
        });
    Ok(PotentialPass {
        pipeline,
        bind_group,
        workgroups,
    })
}

pub(super) struct FinitePotential {
    pub(super) geometry: std::sync::Weak<PeriodicResponseGeometry>,
    pub(super) params: wgpu::Buffer,
    pub(super) laws: wgpu::Buffer,
    steps: [Step; 3],
}

impl FinitePotential {
    pub(super) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        for step in &self.steps {
            step.encode(context, encoder);
        }
    }
}

impl WebGpuContext {
    pub(crate) fn finite_potential_matches(
        &self, one: &GxtbOneElectronResident, n: usize, s: usize, spin: bool,
        quadratic: Option<&ndarray::Array2<f64>>,
    ) -> bool {
        let Some(geometry) = one.periodic_geometry.as_ref() else { return false };
        self.gxtb_potential.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref().is_some_and(|p| {
                p.atom_count == n && p.shell_count == s && p.has_spin == spin
                    && p.finite_plan.as_ref().is_some_and(|plan| {
                        std::ptr::eq(plan.geometry.as_ptr(), geometry.as_ref())
                    })
                    && p.quadratic_charge_kernel.as_ref() == quadratic
            })
    }

    pub(crate) fn prepare_finite_potential(
        &self, one: &GxtbOneElectronResident, n: usize, owners: &[u32], spin: bool,
        laws: &[[u32; 4]], values: &[f32], radii: u32, extra: u32,
        quadratic: Option<&ndarray::Array2<f64>>,
    ) -> Result<()> {
        use crate::xtb::gxtb::charge::*;
        use crate::xtb::gxtb::multipole::electrostatics::DampingParameters;
        let geometry = one.periodic_geometry.as_ref().ok_or_else(|| {
            Error::InvalidInput("molecular potential requires the forward geometry".into())
        })?;
        let s = owners.len();
        let index = |v| to_u32(v, "molecular potential extent");
        let square = index(s.checked_mul(s).ok_or_else(|| {
            Error::InvalidInput("molecular shell extent overflow".into())
        })?)? as usize;
        let pairs = index(n.checked_mul(n + 1).ok_or_else(|| {
            Error::InvalidInput("molecular pair extent overflow".into())
        })?)? as usize / 2;
        if geometry.finite_ranges.is_none() || geometry.descriptor_images.count != 1
            || laws.len() != 2 * n + 3 * s
            || geometry.data.size() < (1 + 3 * n) as u64 * 16
        {
            return Err(Error::InvalidInput("inconsistent molecular potential geometry".into()));
        }
        // The optional standalone parity passes bind subranges of the same device operators.
        let align = (self.device.limits().min_storage_buffer_offset_alignment as usize / 4).max(1);
        let vector = s.div_ceil(align) * align;
        let matrix = square.div_ceil(align) * align;
        let second = 4 * vector;
        let tau = second + matrix;
        let magnet = tau + matrix;
        let aux = magnet + usize::from(spin) * square;
        let offsets0 = [0, index(vector)?, index(second)?, index(2 * vector)?];
        let offsets1 = [index(tau)?, index(3 * vector)?, if spin { index(magnet)? } else { 0 }, 0];
        let shell_words = index(aux + 4 * s)? as usize;
        let radial_words = index(5 * (pairs - n))?.max(1) as usize;
        let d = DampingParameters::gxtb_2025_defaults();
        let amplitudes = [d.k3, d.k5, d.k7, d.k9].map(|v| v as f32);
        let slopes = [d.k3s, d.k5s, d.k7s, d.k9s].map(|v| v as f32);
        if slopes[1] != slopes[2] || slopes[1] != slopes[3] {
            return Err(Error::InvalidInput("finite AES requires the common g-xTB higher damping slope".into()));
        }
        let params = self.create_uniform("finite potential dimensions", &[
            [index(n)?, index(s)?, index(pairs)?, u32::from(spin)],
            offsets0, offsets1, [radii, if quadratic.is_some() { extra } else { 0 }, index(aux)?, 0],
            [GXTB_TB2_SCREENING_KX, GXTB_TB3_KERNEL_STRENGTH, GXTB_TB3_CONSTRUCTOR_RANGE,
             GXTB_TB3_SCREENING_EXPONENT].map(|v| (v as f32).to_bits()),
            amplitudes.map(f32::to_bits), slopes.map(f32::to_bits),
            [(GXTB_TB4_GLOBAL_SECOND_DERIVATIVE as f32).to_bits(), 0, 0, 0],
        ]);
        let aes_params = self.create_uniform("finite potential AES factors", &PotentialAesParamsGpu {
            atom_count: index(n)?, reserved0: 1, reserved1: 0, reserved2: 0,
            amplitudes, slopes, weights0: [1.0; 4], weights1: [1.0, 0.0, 0.0, 0.0],
        });
        let laws = self.create_storage("finite shell and atom laws", laws)?;
        let values = self.create_storage("finite species and spin constants", values)?;
        let map = self.create_storage("finite shell owners", owners)?;
        let positions = self.create_output::<[f32; 4]>("finite potential coordinates", 2 * n)?;
        let scales = self.create_output::<f32>("finite dipole and repulsion CN laws", 4 * n)?;
        let factors = self.create_output::<f32>("finite AES pair factors", radial_words)?;
        let shells = self.create_output::<f32>("finite fused shell operators", shell_words)?;
        let scalar = self.create_output::<f32>("finite AES scalar potential", n)?;
        let status = &geometry.descriptors.status;
        let groups = |count: usize| -> Result<_> {
            Ok(linear_workgroups_2d(index(count.div_ceil(64))?))
        };
        let steps = [
            Step::new(self, "gxtb_finite_potential_inputs_main", &[
                (0, &params), (1, &geometry.data), (2, &laws), (3, &values),
                (4, &shells), (5, &positions), (6, &scales), (8, status),
                (12, &geometry.repulsion_tables[2]),
            ], groups(n)?)?,
            Step::new(self, "gxtb_finite_potential_pairs_main", &[
                (0, &params), (1, &geometry.data), (2, &laws), (3, &values),
                (4, &shells), (7, &factors), (8, status),
            ], groups(pairs)?)?,
            Step::new(self, "gxtb_finite_potential_offsite_main", &[
                (0, &params), (3, &values), (4, &shells), (8, status), (9, &map),
            ], groups(s)?)?,
        ];
        let switch = GxtbFirstOrderSwitchF32::default();
        self.invalidate_gxtb_resident_potential_graph();
        self.clear_gxtb_resident_density_fock();
        let mut retained = self.gxtb_potential.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let signature = retained.as_ref().map_or(1, |p| p.signature.wrapping_add(1));
        *retained = Some(GxtbPotentialResident {
            signature, atom_count: n, shell_count: s, has_third: true, has_spin: spin,
            quadratic_charge_kernel: quadratic.cloned(), shell_to_atom: map,
            first_order_switch: [switch.erf_scale, switch.charge_offset, switch.damping_strength,
                                 switch.discontinuity_weight],
            fused_shell_offsets0: offsets0, fused_shell_offsets1: offsets1, fused_shell_static: shells,
            aes_params, positions, dipole_response: scales, reference_distances: factors,
            periodic_aes: None, periodic_plan: None, aes_scalar_output: scalar, standalone: None,
            finite_plan: Some(FinitePotential {
                geometry: std::sync::Arc::downgrade(geometry), params, laws, steps,
            }),
        });
        Ok(())
    }

    pub(crate) fn gxtb_potential_quadratic_matches(
        &self, kernel: Option<&ndarray::Array2<mctc::env::Real>>,
    ) -> bool {
        self.gxtb_potential.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref().is_some_and(|resident| resident.quadratic_charge_kernel.as_ref() == kernel)
    }

    pub(crate) fn retain_gxtb_potential_quadratic(
        &self, kernel: Option<&ndarray::Array2<mctc::env::Real>>,
    ) -> Result<()> {
        let mut resident = self.gxtb_potential.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let resident = resident.as_mut().ok_or_else(|| Error::InvalidInput(
            "quadratic charge descriptor requires a prepared resident potential".into(),
        ))?;
        resident.quadratic_charge_kernel = kernel.cloned();
        Ok(())
    }

    pub(crate) fn gxtb_potential_resident_matches(
        &self,
        signature: u64,
        shell_count: usize,
        atom_count: usize,
        has_third: bool,
        has_spin: bool,
    ) -> bool {
        self.gxtb_potential
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|resident| {
                resident.finite_plan.is_none() && resident.signature == signature
                    && resident.shell_count == shell_count
                    && resident.atom_count == atom_count
                    && resident.has_third == has_third
                    && resident.has_spin == has_spin
            })
            .unwrap_or(false)
    }

    /// Retain all geometry/model-static potential resources and bind groups.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_gxtb_potential_resident_f32(
        &self,
        signature: u64,
        shell_to_atom: &[u32],
        onsite_chemical_potential: &[f32],
        fixed_offsite_potential: &[f32],
        switch_parameters: GxtbFirstOrderSwitchF32,
        second_order_kernel: &[f32],
        periodic_tb_static: Option<(&wgpu::Buffer, u64, u64, u64)>,
        third_order_gamma: Option<&[f32]>,
        third_order_tau: Option<&[f32]>,
        fourth_order_derivative: &[f32],
        spin_matrix: Option<&[f32]>,
        positions: &[[f32; 3]],
        dipole_response: &[f32],
        reference_distances: &[f32],
        damping: GxtbAesDampingF32,
        weights: GxtbAesWeightsF32,
    ) -> Result<()> {
        self.invalidate_gxtb_resident_potential_graph();
        self.clear_gxtb_resident_density_fock();
        let shell_count = shell_to_atom.len();
        let atom_count = positions.len();
        let shell_square = shell_count.checked_mul(shell_count).ok_or_else(|| {
            Error::InvalidInput("WebGPU resident potential shell extent overflows".to_string())
        })?;
        let atom_square = atom_count.checked_mul(atom_count).ok_or_else(|| {
            Error::InvalidInput("WebGPU resident potential atom extent overflows".to_string())
        })?;
        let has_third = match (third_order_gamma, third_order_tau, periodic_tb_static) {
            (None, None, _) => false,
            (Some(gamma), Some(tau), None) => {
                if gamma.len() != shell_count || tau.len() != shell_square {
                    return Err(Error::InvalidInput(
                        "WebGPU resident potential TB3 extents are inconsistent".to_string(),
                    ));
                }
                true
            }
            (Some(gamma), None, Some(_)) => {
                if gamma.len() != shell_count {
                    return Err(Error::InvalidInput(
                        "WebGPU resident potential TB3 Gamma extent is inconsistent".to_string(),
                    ));
                }
                true
            }
            _ => {
                return Err(Error::InvalidInput(
                    "WebGPU resident potential TB3 needs Gamma and exactly one tau source"
                        .to_string(),
                ));
            }
        };
        let has_spin = spin_matrix.is_some();
        let device_tb_static = periodic_tb_static.is_some();
        if device_tb_static
            && (!fixed_offsite_potential.is_empty() || !second_order_kernel.is_empty())
        {
            return Err(Error::InvalidInput(
                "device periodic TB static input requires empty host TB1/TB2 payloads".to_string(),
            ));
        }
        if shell_count == 0
            || atom_count == 0
            || onsite_chemical_potential.len() != shell_count
            || (!device_tb_static && fixed_offsite_potential.len() != shell_count)
            || (!device_tb_static && second_order_kernel.len() != shell_square)
            || fourth_order_derivative.len() != shell_count
            || dipole_response.len() != atom_count
            || reference_distances.len() != atom_square
            || spin_matrix
                .map(|matrix| matrix.len() != shell_square)
                .unwrap_or(false)
            || !onsite_chemical_potential
                .iter()
                .chain(fixed_offsite_potential)
                .chain(second_order_kernel)
                .chain(fourth_order_derivative)
                .chain(dipole_response)
                .chain(reference_distances)
                .all(|value| value.is_finite())
            || !positions.iter().flatten().all(|value| value.is_finite())
            || !third_order_gamma
                .into_iter()
                .flatten()
                .chain(third_order_tau.into_iter().flatten())
                .chain(spin_matrix.into_iter().flatten())
                .all(|value| value.is_finite())
            || ![
                switch_parameters.erf_scale,
                switch_parameters.charge_offset,
                switch_parameters.damping_strength,
                switch_parameters.discontinuity_weight,
            ]
            .into_iter()
            .chain(damping.amplitudes)
            .chain(damping.slopes)
            .chain([
                weights.charge_dipole,
                weights.dipole_dipole,
                weights.charge_quadrupole,
                weights.dipole_quadrupole,
                weights.quadrupole_quadrupole,
            ])
            .all(f32::is_finite)
            || switch_parameters.erf_scale <= 0.0
            || switch_parameters.charge_offset < 0.0
            || switch_parameters.damping_strength < 0.0
            || switch_parameters.discontinuity_weight < 0.0
        {
            return Err(Error::InvalidInput(
                "WebGPU resident potential static inputs are inconsistent".to_string(),
            ));
        }
        for (shell, &atom) in shell_to_atom.iter().enumerate() {
            if atom as usize >= atom_count {
                return Err(Error::InvalidInput(format!(
                    "WebGPU resident potential shell {shell} maps outside {atom_count} atoms"
                )));
            }
        }

        let aes_params = PotentialAesParamsGpu {
            atom_count: to_u32(atom_count, "resident potential atom count")?,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
            amplitudes: damping.amplitudes,
            slopes: damping.slopes,
            weights0: [
                weights.charge_dipole,
                weights.dipole_dipole,
                weights.charge_quadrupole,
                weights.dipole_quadrupole,
            ],
            weights1: [weights.quadrupole_quadrupole, 0.0, 0.0, 0.0],
        };
        let packed_positions = positions
            .iter()
            .map(|position| [position[0], position[1], position[2], 0.0])
            .collect::<Vec<_>>();
        let first_order_switch = [
            switch_parameters.erf_scale,
            switch_parameters.charge_offset,
            switch_parameters.damping_strength,
            switch_parameters.discontinuity_weight,
        ];
        let static_alignment = self.device.limits().min_storage_buffer_offset_alignment as usize;
        let mut fused_shell_static = Vec::new();
        let onsite_offset = append_static_block(
            &mut fused_shell_static,
            onsite_chemical_potential,
            "fused onsite offset",
            static_alignment,
        )?;
        let offsite_offset = if device_tb_static {
            0
        } else {
            append_static_block(
                &mut fused_shell_static,
                fixed_offsite_potential,
                "fused offsite offset",
                static_alignment,
            )?
        };
        let second_offset = if device_tb_static {
            0
        } else {
            append_static_block(
                &mut fused_shell_static,
                second_order_kernel,
                "fused second-order offset",
                static_alignment,
            )?
        };
        let third_gamma_offset = if let Some(gamma) = third_order_gamma {
            append_static_block(
                &mut fused_shell_static,
                gamma,
                "fused third-order Gamma offset",
                static_alignment,
            )?
        } else {
            0
        };
        let third_tau_offset = if let Some(tau) = third_order_tau {
            append_static_block(
                &mut fused_shell_static,
                tau,
                "fused third-order tau offset",
                static_alignment,
            )?
        } else {
            0
        };
        let fourth_offset = append_static_block(
            &mut fused_shell_static,
            fourth_order_derivative,
            "fused fourth-order offset",
            static_alignment,
        )?;
        let spin_offset = if let Some(matrix) = spin_matrix {
            append_static_block(
                &mut fused_shell_static,
                matrix,
                "fused spin-matrix offset",
                static_alignment,
            )?
        } else {
            0
        };
        let mut fused_shell_offsets0 = [
            onsite_offset,
            offsite_offset,
            second_offset,
            third_gamma_offset,
        ];
        let mut fused_shell_offsets1 = [third_tau_offset, fourth_offset, spin_offset, 0];

        let shell_map_buffer =
            self.create_storage("g-xTB resident potential shell-to-atom", shell_to_atom)?;
        let aes_params_buffer =
            self.create_uniform("g-xTB resident potential AES params", &aes_params);
        let positions_buffer =
            self.create_storage("g-xTB resident potential positions", &packed_positions)?;
        let dipole_response_buffer =
            self.create_storage("g-xTB resident potential dipole response", dipole_response)?;
        let reference_buffer = self.create_geometry_static_storage_with(
            "g-xTB resident potential AES reference distances",
            bytemuck::cast_slice(reference_distances),
            reference_distances.len(),
            || Ok(reference_distances.to_vec()),
        )?;
        let fused_shell_static_buffer = if let Some((source, offsite, second, tau)) =
            periodic_tb_static
        {
            // Fused Fock and energy kernels share one packed static binding.
            // Append device TB planes there, retaining only compact parameters
            // on the host. No dense zero staging or matrix readback is needed.
            let alignment = static_alignment as u64;
            let scalar_bytes = size_of::<f32>() as u64;
            let shell_bytes = (shell_count as u64)
                .checked_mul(scalar_bytes)
                .ok_or_else(|| {
                    Error::InvalidInput("periodic TB shell byte extent overflows".into())
                })?;
            let matrix_bytes =
                (shell_square as u64)
                    .checked_mul(scalar_bytes)
                    .ok_or_else(|| {
                        Error::InvalidInput("periodic TB matrix byte extent overflows".into())
                    })?;
            let mut source_bytes = 0_u64;
            for (offset, bytes) in [
                (offsite, shell_bytes),
                (second, matrix_bytes),
                (tau, matrix_bytes),
            ] {
                let end = offset.checked_add(bytes).ok_or_else(|| {
                    Error::InvalidInput("periodic TB static range overflows".into())
                })?;
                if offset % alignment != 0 || end > source.size() {
                    return Err(Error::InvalidInput(
                        "periodic TB static range violates alignment or source extent".into(),
                    ));
                }
                source_bytes = source_bytes.max(end);
            }
            let float_alignment = static_alignment.div_ceil(size_of::<f32>()).max(1);
            let padding =
                (float_alignment - fused_shell_static.len() % float_alignment) % float_alignment;
            fused_shell_static.resize(fused_shell_static.len() + padding, 0.0);
            let prefix = fused_shell_static.len();
            let rebase = |offset: u64| -> Result<u32> {
                let index = (prefix as u64)
                    .checked_add(offset / scalar_bytes)
                    .ok_or_else(|| {
                        Error::InvalidInput("periodic TB fused offset overflows".into())
                    })?;
                u32::try_from(index)
                    .map_err(|_| Error::InvalidInput("periodic TB fused offset exceeds u32".into()))
            };
            fused_shell_offsets0[1] = rebase(offsite)?;
            fused_shell_offsets0[2] = rebase(second)?;
            fused_shell_offsets1[0] = rebase(tau)?;
            let count = rebase(source_bytes)? as usize;
            let output = self
                .create_output::<f32>("g-xTB resident potential fused shell static data", count)?;
            self.write_buffer(&output, 0, bytemuck::cast_slice(&fused_shell_static));
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("periodic TB static owner assembly"),
                });
            encoder.copy_buffer_to_buffer(
                source,
                0,
                &output,
                prefix as u64 * scalar_bytes,
                source_bytes,
            );
            self.submit(encoder.finish());
            output
        } else {
            self.create_storage(
                "g-xTB resident potential fused shell static data",
                &fused_shell_static,
            )?
        };

        let mut resident = GxtbPotentialResident {
            quadratic_charge_kernel: None,
            signature,
            shell_count,
            atom_count,
            has_third,
            has_spin,
            shell_to_atom: shell_map_buffer,
            first_order_switch,
            fused_shell_offsets0,
            fused_shell_offsets1,
            fused_shell_static: fused_shell_static_buffer,
            aes_params: aes_params_buffer,
            positions: positions_buffer,
            dipole_response: dipole_response_buffer,
            reference_distances: reference_buffer,
            periodic_aes: None,
            periodic_plan: None,
            finite_plan: None,
            aes_scalar_output: self.create_output::<f32>("g-xTB resident potential AES scalar output", atom_count)?,
            standalone: None,
        };
        resident.standalone = Some(self.standalone_passes(&resident)?);
        *self.gxtb_potential.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(resident);
        Ok(())
    }

    fn standalone_passes(&self, resident: &GxtbPotentialResident) -> Result<StandalonePotential> {
        let shell_count = resident.shell_count;
        let atom_count = resident.atom_count;
        let has_third = resident.has_third;
        let has_spin = resident.has_spin;
        let fused_shell_offsets0 = resident.fused_shell_offsets0;
        let fused_shell_offsets1 = resident.fused_shell_offsets1;
        let [onsite_offset, _, _, third_gamma_offset] = fused_shell_offsets0;
        let [_, fourth_offset, spin_offset, _] = fused_shell_offsets1;
        let [erf_scale, charge_offset, damping_strength, discontinuity_weight] = resident.first_order_switch;
        let charge_params = PotentialChargeParamsGpu {
            shell_count: to_u32(shell_count, "resident potential shell count")?,
            atom_count: to_u32(atom_count, "resident potential atom count")?,
            reserved0: 0, reserved1: 0, erf_scale, charge_offset, damping_strength, discontinuity_weight,
        };
        let theory_params = PotentialTheoryParamsGpu {
            shell_count: charge_params.shell_count, atom_count: charge_params.atom_count,
            reserved0: 0, reserved1: 0,
        };
        let charge_params_buffer =
            self.create_uniform("g-xTB resident potential charge params", &charge_params);
        let theory_params_buffer = has_spin
            .then(|| self.create_uniform("g-xTB resident potential spin params", &theory_params));
        let shell_charge = self.create_output::<f32>("g-xTB resident potential shell charge", shell_count)?;
        let atomic_charge = self.create_output::<f32>("g-xTB resident potential atomic charge", atom_count)?;
        let magnetization = has_spin.then(|| {
            self.create_output::<f32>("g-xTB resident potential magnetization", shell_count)
        }).transpose()?;
        let aes_atoms = self.create_output::<PotentialAesAtomGpu>("g-xTB resident potential AES atoms", atom_count)?;
        let tb1_shell_output = self
            .create_output::<[f32; 2]>("g-xTB resident potential TB1 shell output", shell_count)?;
        let tb1_atom_output =
            self.create_output::<f32>("g-xTB resident potential TB1 atom output", atom_count)?;
        let tb2_output =
            self.create_output::<[f32; 2]>("g-xTB resident potential TB2 output", shell_count)?;
        let tb3_output = has_third
            .then(|| {
                self.create_output::<[f32; 2]>("g-xTB resident potential TB3 output", shell_count)
            })
            .transpose()?;
        let tb4_output =
            self.create_output::<[f32; 2]>("g-xTB resident potential TB4 output", shell_count)?;
        let spin_output = has_spin
            .then(|| {
                self.create_output::<[f32; 2]>("g-xTB resident potential spin output", shell_count)
            })
            .transpose()?;
        let aes_dipole_output = self
            .create_output::<[f32; 4]>("g-xTB resident potential AES dipole output", atom_count)?;
        let aes_quadrupole0_output = self.create_output::<[f32; 4]>(
            "g-xTB resident potential AES quadrupole0 output",
            atom_count,
        )?;
        let aes_quadrupole1_output = self.create_output::<[f32; 4]>(
            "g-xTB resident potential AES quadrupole1 output",
            atom_count,
        )?;

        let static_offset_bytes = |offset: u32| u64::from(offset) * size_of::<f32>() as u64;
        let tb_static_buffer = &resident.fused_shell_static;
        let tb1_offset_bytes = static_offset_bytes(fused_shell_offsets0[1]);
        let tb2_offset_bytes = static_offset_bytes(fused_shell_offsets0[2]);
        let tb3_offset_bytes = static_offset_bytes(fused_shell_offsets1[0]);
        let third_tau_buffer = tb_static_buffer;
        let third_tau_offset_bytes = tb3_offset_bytes;
        let mut passes = Vec::with_capacity(6);
        passes.push(resident_pass(
            self,
            "gxtb_first_order_energy_potential_main",
            &[
                (0, &charge_params_buffer, 0),
                (1, &shell_charge, 0),
                (2, &atomic_charge, 0),
                (3, &resident.shell_to_atom, 0),
                (
                    4,
                    tb_static_buffer,
                    static_offset_bytes(onsite_offset),
                ),
                (5, tb_static_buffer, tb1_offset_bytes),
                (6, &tb1_shell_output, 0),
                (7, &tb1_atom_output, 0),
            ],
            [
                div_ceil(charge_params.shell_count.max(charge_params.atom_count), 64),
                1,
                1,
            ],
        )?);
        passes.push(resident_pass(
            self,
            "gxtb_second_order_energy_potential_main",
            &[
                (0, &charge_params_buffer, 0),
                (1, &shell_charge, 0),
                (8, tb_static_buffer, tb2_offset_bytes),
                (9, &tb2_output, 0),
            ],
            [div_ceil(charge_params.shell_count, 64), 1, 1],
        )?);
        if let Some(output) = tb3_output.as_ref() {
            passes.push(resident_pass(
                self,
                "gxtb_third_order_energy_potential_main",
                &[
                    (0, &charge_params_buffer, 0),
                    (1, &shell_charge, 0),
                    (
                        10,
                        tb_static_buffer,
                        static_offset_bytes(third_gamma_offset),
                    ),
                    (11, third_tau_buffer, third_tau_offset_bytes),
                    (12, output, 0),
                ],
                [div_ceil(charge_params.shell_count, 64), 1, 1],
            )?);
        }
        passes.push(resident_pass(
            self,
            "gxtb_fourth_order_shell_energy_potential_main",
            &[
                (0, &charge_params_buffer, 0),
                (1, &shell_charge, 0),
                (
                    13,
                    tb_static_buffer,
                    static_offset_bytes(fourth_offset),
                ),
                (14, &tb4_output, 0),
            ],
            [div_ceil(charge_params.shell_count, 64), 1, 1],
        )?);
        if let (Some(params), Some(magnet), Some(output)) = (
            theory_params_buffer.as_ref(),
            magnetization.as_ref(),
            spin_output.as_ref(),
        ) {
            passes.push(resident_pass(
                self,
                "gxtb_spin_energy_potential_main",
                &[
                    (0, params, 0),
                    (1, magnet, 0),
                    (2, &resident.shell_to_atom, 0),
                    (
                        3,
                        tb_static_buffer,
                        static_offset_bytes(spin_offset),
                    ),
                    (4, output, 0),
                ],
                [div_ceil(theory_params.shell_count, 64), 1, 1],
            )?);
        }
        passes.push(resident_pass(
            self,
            "gxtb_aes_atom_potential_main",
            &[
                (0, &resident.aes_params, 0),
                (1, &resident.positions, 0),
                (2, &aes_atoms, 0),
                (3, &resident.reference_distances, 0),
                (4, &resident.aes_scalar_output, 0),
                (5, &aes_dipole_output, 0),
                (6, &aes_quadrupole0_output, 0),
                (7, &aes_quadrupole1_output, 0),
            ],
            [div_ceil(charge_params.atom_count, 64), 1, 1],
        )?);

        let mut static_buffers = vec![charge_params_buffer];
        if let Some(buffer) = theory_params_buffer {
            static_buffers.push(buffer);
        }
        Ok(StandalonePotential {
            shell_charge, atomic_charge, magnetization, aes_atoms, tb1_shell_output,
            _tb1_atom_output: tb1_atom_output, tb2_output, tb3_output, tb4_output,
            _spin_output: spin_output, aes_dipole_output, aes_quadrupole0_output,
            aes_quadrupole1_output, passes, _static_buffers: static_buffers,
        })
    }

    /// Update SCF-dependent state, execute all potential passes once, and map all outputs once.
    pub(crate) fn gxtb_potential_resident_f32(
        &self,
        shell_charge: &[f32],
        atomic_charge: &[f32],
        magnetization: Option<&[f32]>,
        aes_atoms: &[GxtbAesAtomF32],
    ) -> Result<GxtbPotentialBundleF32> {
        let packed_aes_atoms = aes_atoms
            .iter()
            .map(|atom| PotentialAesAtomGpu {
                charge_response: [atom.charge, atom.dipole_response, 0.0, 0.0],
                dipole: [atom.dipole[0], atom.dipole[1], atom.dipole[2], 0.0],
                quadrupole0: [
                    atom.quadrupole[0],
                    atom.quadrupole[1],
                    atom.quadrupole[2],
                    atom.quadrupole[3],
                ],
                quadrupole1: [atom.quadrupole[4], atom.quadrupole[5], 0.0, 0.0],
            })
            .collect::<Vec<_>>();
        if !shell_charge.iter().all(|value| value.is_finite())
            || !atomic_charge.iter().all(|value| value.is_finite())
            || !magnetization
                .into_iter()
                .flatten()
                .all(|value| value.is_finite())
            || !aes_atoms.iter().all(|atom| {
                atom.charge.is_finite()
                    && atom.dipole_response.is_finite()
                    && atom
                        .dipole
                        .iter()
                        .chain(&atom.quadrupole)
                        .all(|value| value.is_finite())
            })
        {
            return Err(Error::InvalidInput(
                "WebGPU resident potential dynamic inputs contain non-finite values".to_string(),
            ));
        }
        let mut resident_guard = self
            .gxtb_potential
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let resident = resident_guard.as_mut().ok_or_else(|| {
            Error::InvalidInput("WebGPU resident potential graph is not prepared".to_string())
        })?;
        if shell_charge.len() != resident.shell_count
            || atomic_charge.len() != resident.atom_count
            || packed_aes_atoms.len() != resident.atom_count
            || resident.has_spin != magnetization.is_some()
            || magnetization
                .map(|values| values.len() != resident.shell_count)
                .unwrap_or(false)
        {
            return Err(Error::InvalidInput(
                "WebGPU resident potential dynamic extents changed after preparation".to_string(),
            ));
        }
        if resident.standalone.is_none() {
            resident.standalone = Some(self.standalone_passes(resident)?);
        }
        let pass = resident.standalone.as_ref().ok_or_else(|| {
            Error::InvalidInput("missing standalone passes".into())
        })?;
        self.write_buffer(
            &pass.shell_charge,
            0,
            bytemuck::cast_slice(shell_charge),
        );
        self.write_buffer(
            &pass.atomic_charge,
            0,
            bytemuck::cast_slice(atomic_charge),
        );
        if let (Some(buffer), Some(values)) = (pass.magnetization.as_ref(), magnetization) {
            self.write_buffer(buffer, 0, bytemuck::cast_slice(values));
        }
        self.write_buffer(
            &pass.aes_atoms,
            0,
            bytemuck::cast_slice(&packed_aes_atoms),
        );

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("g-xTB resident potential graph"),
            });
        pass.encode(self, &mut encoder);
        self.submit(encoder.finish());

        let shell_bytes = resident.shell_count * size_of::<[f32; 2]>();
        let atom_bytes = resident.atom_count * size_of::<f32>();
        let vec4_atom_bytes = resident.atom_count * size_of::<[f32; 4]>();
        let mut sources = vec![
            (&pass.tb1_shell_output, shell_bytes),
            (&pass.tb2_output, shell_bytes),
        ];
        if let Some(output) = pass.tb3_output.as_ref() {
            sources.push((output, shell_bytes));
        }
        sources.push((&pass.tb4_output, shell_bytes));
        sources.extend([
            (&resident.aes_scalar_output, atom_bytes),
            (&pass.aes_dipole_output, vec4_atom_bytes),
            (&pass.aes_quadrupole0_output, vec4_atom_bytes),
            (&pass.aes_quadrupole1_output, vec4_atom_bytes),
        ]);
        self.readback_many(&sources, "g-xTB resident potential outputs", |slices| {
            let mut cursor = 0usize;
            let tb1_shell = pod_vec_from_bytes::<[f32; 2]>(
                slices[cursor],
                resident.shell_count,
                "g-xTB resident TB1 shell output",
            )?;
            cursor += 1;
            let tb2 = pod_vec_from_bytes::<[f32; 2]>(
                slices[cursor],
                resident.shell_count,
                "g-xTB resident TB2 output",
            )?;
            cursor += 1;
            let tb3 = if resident.has_third {
                let output = pod_vec_from_bytes::<[f32; 2]>(
                    slices[cursor],
                    resident.shell_count,
                    "g-xTB resident TB3 output",
                )?;
                cursor += 1;
                Some(output)
            } else {
                None
            };
            let tb4 = pod_vec_from_bytes::<[f32; 2]>(
                slices[cursor],
                resident.shell_count,
                "g-xTB resident TB4 output",
            )?;
            cursor += 1;
            let scalar = pod_vec_from_bytes::<f32>(
                slices[cursor],
                resident.atom_count,
                "g-xTB resident AES scalar output",
            )?;
            cursor += 1;
            let dipole = pod_vec_from_bytes::<[f32; 4]>(
                slices[cursor],
                resident.atom_count,
                "g-xTB resident AES dipole output",
            )?;
            cursor += 1;
            let quadrupole0 = pod_vec_from_bytes::<[f32; 4]>(
                slices[cursor],
                resident.atom_count,
                "g-xTB resident AES quadrupole0 output",
            )?;
            cursor += 1;
            let quadrupole1 = pod_vec_from_bytes::<[f32; 4]>(
                slices[cursor],
                resident.atom_count,
                "g-xTB resident AES quadrupole1 output",
            )?;
            cursor += 1;
            debug_assert_eq!(cursor, slices.len());
            let aes = GxtbAesPotentialF32 {
                atom_scalar: scalar,
                atom_dipole: dipole
                    .into_iter()
                    .map(|value| [value[0], value[1], value[2]])
                    .collect(),
                atom_quadrupole: quadrupole0
                    .into_iter()
                    .zip(quadrupole1)
                    .map(|(first, second)| {
                        [first[0], first[1], first[2], first[3], second[0], second[1]]
                    })
                    .collect(),
            };
            Ok(GxtbPotentialBundleF32 {
                tb1_shell,
                tb2,
                tb3,
                tb4,
                aes,
            })
        })
    }
}
