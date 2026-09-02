use super::diis::ResidentFockDiisGraph;
use super::eigensolver::ScfSpectralResident;
use super::gxtb_kfock::{
    GxtbKfockCoefficientResident, GxtbKfockResident, GxtbKfockResidentCoefficientInputF32,
    GxtbKfockShellMetaF32,
};
use super::gxtb_mulliken::AtomMullikenStateGpu;
use super::gxtb_potential::GxtbPotentialResident;
use super::gxtb_resident_d4::GxtbResidentD4InputF32;
use super::gxtb_resident_fock::GxtbResidentDensityFockGraph;
use super::gxtb_resident_repulsion::GxtbResidentRepulsionInputF32;
use super::gxtb_scf::GxtbScfFockResident;
#[cfg(not(target_arch = "wasm32"))]
use super::stage_timing::GpuStageTimestampQueries;
use super::*;
use crate::error::{Error, Result};
use crate::scf::f32_native::GxtbMullikenInputF32;
use crate::scf::fock_diis::{
    FockDiisSettings, GxtbScfPolicy, GXTB_DEFAULT_DENSITY_CONVERGENCE,
    GXTB_DEFAULT_ENERGY_CONVERGENCE,
};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const RESIDENT_EXTRA_ENERGY_SLOTS: usize = 4;
const RESIDENT_REPULSION_ENERGY_SLOT: usize = 0;
const RESIDENT_D4_ENERGY_SLOT: usize = 1;
#[cfg(not(target_arch = "wasm32"))]
const RESIDENT_SCF_TIMESTAMP_STAGES: &[&str] = &[
    "diis",
    "canonical_eigensolve_and_density",
    "mulliken_potential_and_base_fock",
    "kfock_coefficients",
    "kfock",
    "energy_and_convergence_reductions",
];

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbResidentEnergyParamsGpu {
    n: u32,
    shell_count: u32,
    extra_count: u32,
    reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbResidentPotentialEnergyParamsGpu {
    counts: [u32; 4],
    offsets0: [u32; 4],
    offsets1: [u32; 4],
    switch_values: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbResidentControlParamsGpu {
    limits: [u32; 4],
    thresholds: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(super) struct GxtbResidentScfControlGpu {
    /// `[active, one_based_cycle, converged, error_code]`.
    pub(super) flags: [u32; 4],
    /// `[energy_passed, density_passed, accepted_cycle, reserved]`.
    pub(super) latch: [u32; 4],
    /// `[current_hi, current_lo, prior_hi, prior_lo]`.
    pub(super) energy: [f32; 4],
    /// `[delta_energy, full_fock_rmsd, current_hi, current_lo]`.
    pub(super) diagnostics: [f32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct GxtbResidentConvergenceSettings {
    pub(super) max_cycles: usize,
    pub(super) energy_threshold: f32,
    pub(super) density_threshold: f32,
}

impl Default for GxtbResidentConvergenceSettings {
    fn default() -> Self {
        Self {
            max_cycles: 250,
            energy_threshold: GXTB_DEFAULT_ENERGY_CONVERGENCE as f32,
            density_threshold: GXTB_DEFAULT_DENSITY_CONVERGENCE as f32,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct GxtbResidentScfControl {
    _energy_params: wgpu::Buffer,
    _potential_energy_params: wgpu::Buffer,
    _control_params: wgpu::Buffer,
    extra_energy: wgpu::Buffer,
    external_status: wgpu::Buffer,
    potential_energy: wgpu::Buffer,
    total_energy: wgpu::Buffer,
    control: wgpu::Buffer,
    potential_pipeline: wgpu::ComputePipeline,
    potential_bind_group: wgpu::BindGroup,
    total_pipeline: wgpu::ComputePipeline,
    total_bind_group: wgpu::BindGroup,
    control_pipeline: wgpu::ComputePipeline,
    control_bind_group: wgpu::BindGroup,
}

#[cfg(not(target_arch = "wasm32"))]
impl GxtbResidentScfControl {
    #[allow(clippy::too_many_arguments)]
    fn new(
        context: &WebGpuContext,
        potential: &GxtbPotentialResident,
        fock: &GxtbScfFockResident,
        density: &wgpu::Buffer,
        shell_state: &wgpu::Buffer,
        atom_state: &wgpu::Buffer,
        exchange_energy: &wgpu::Buffer,
        extra_energy: &wgpu::Buffer,
        diis_state: &wgpu::Buffer,
        indirect_dispatches: &wgpu::Buffer,
        dispatches_per_cycle: usize,
        settings: GxtbResidentConvergenceSettings,
    ) -> Result<Self> {
        if settings.max_cycles == 0
            || !settings.energy_threshold.is_finite()
            || settings.energy_threshold <= 0.0
            || !settings.density_threshold.is_finite()
            || settings.density_threshold <= 0.0
            || extra_energy.size() < (RESIDENT_EXTRA_ENERGY_SLOTS * size_of::<[f32; 2]>()) as u64
        {
            return Err(Error::InvalidInput(
                "resident g-xTB convergence settings must be finite and positive".to_string(),
            ));
        }
        let params = GxtbResidentEnergyParamsGpu {
            n: to_u32(fock.n, "resident energy AO dimension")?,
            shell_count: to_u32(potential.shell_count, "resident energy shell count")?,
            extra_count: to_u32(
                RESIDENT_EXTRA_ENERGY_SLOTS,
                "resident extra-energy slot count",
            )?,
            reserved0: 0,
        };
        let potential_energy_params = GxtbResidentPotentialEnergyParamsGpu {
            counts: [
                to_u32(potential.shell_count, "resident energy shell count")?,
                to_u32(potential.atom_count, "resident energy atom count")?,
                u32::from(potential.has_third),
                u32::from(potential.has_spin),
            ],
            offsets0: potential.fused_shell_offsets0,
            offsets1: potential.fused_shell_offsets1,
            switch_values: potential.first_order_switch,
        };
        let control_params = GxtbResidentControlParamsGpu {
            limits: [
                to_u32(settings.max_cycles, "resident SCF maximum cycle count")?,
                to_u32(fock.n * fock.n, "resident Fock vector length")?,
                to_u32(
                    dispatches_per_cycle,
                    "resident SCF indirect dispatches per cycle",
                )?,
                0,
            ],
            thresholds: [
                settings.energy_threshold,
                settings.density_threshold,
                0.0,
                0.0,
            ],
        };
        let initial_control = GxtbResidentScfControlGpu {
            flags: [1, 0, 0, 0],
            latch: [0; 4],
            energy: [0.0; 4],
            diagnostics: [0.0; 4],
        };
        let energy_params = context.create_uniform("resident SCF energy params", &params);
        let potential_energy_params_buffer = context.create_uniform(
            "resident SCF potential energy params",
            &potential_energy_params,
        );
        let control_params_buffer =
            context.create_uniform("resident SCF control params", &control_params);
        let external_status =
            context.create_mutable_readback_storage("resident SCF external status", &[0_u32; 4])?;
        let potential_energy = context
            .create_mutable_readback_storage("resident SCF potential energy", &[[0.0_f32; 2]])?;
        let total_energy = context
            .create_mutable_readback_storage("resident SCF total energy", &[[0.0_f32; 2]])?;
        let control =
            context.create_mutable_readback_storage("resident SCF control", &[initial_control])?;
        let potential_pipeline =
            context.pipeline(find_kernel("gxtb_resident_potential_energy_reduce_main")?);
        let potential_layout = potential_pipeline.get_bind_group_layout(0);
        let potential_bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resident SCF potential energy reduction"),
                layout: &potential_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: potential_energy_params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: control.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: shell_state.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: atom_state.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: potential.shell_to_atom.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: potential.fused_shell_static.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: potential_energy.as_entire_binding(),
                    },
                ],
            });

        let total_pipeline =
            context.pipeline(find_kernel("gxtb_resident_total_energy_reduce_main")?);
        let total_layout = total_pipeline.get_bind_group_layout(0);
        let total_bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resident SCF total energy reduction"),
                layout: &total_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: energy_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: control.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: density.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: fock._h0_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: potential_energy.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: exchange_energy.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: extra_energy.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: total_energy.as_entire_binding(),
                    },
                ],
            });

        let control_pipeline = context.pipeline(find_kernel("gxtb_resident_scf_control_main")?);
        let control_layout = control_pipeline.get_bind_group_layout(0);
        let control_bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resident SCF convergence control"),
                layout: &control_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: control_params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: control.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: total_energy.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: diis_state.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: external_status.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: indirect_dispatches.as_entire_binding(),
                    },
                ],
            });

        Ok(Self {
            _energy_params: energy_params,
            _potential_energy_params: potential_energy_params_buffer,
            _control_params: control_params_buffer,
            extra_energy: extra_energy.clone(),
            external_status,
            potential_energy,
            total_energy,
            control,
            potential_pipeline,
            potential_bind_group,
            total_pipeline,
            total_bind_group,
            control_pipeline,
            control_bind_group,
        })
    }

    fn append_reduction_dispatches(target: &mut Vec<ResidentDispatchIndirectArgs>) {
        target.push([1, 1, 1].into());
        target.push([1, 1, 1].into());
    }

    fn encode_dispatch_with_cursor(
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        label: &'static str,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        workgroups: [u32; 3],
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        cursor.dispatch(&mut pass, workgroups);
        context.telemetry.record_dispatch();
    }

    fn encode_dispatch(
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        label: &'static str,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        workgroups: [u32; 3],
    ) {
        let mut cursor = ResidentDispatchCursor::direct();
        Self::encode_dispatch_with_cursor(
            context,
            encoder,
            label,
            pipeline,
            bind_group,
            workgroups,
            &mut cursor,
        );
    }

    fn encode_reductions_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        Self::encode_dispatch_with_cursor(
            context,
            encoder,
            "resident SCF potential energy reduction",
            &self.potential_pipeline,
            &self.potential_bind_group,
            [1, 1, 1],
            cursor,
        );
        Self::encode_dispatch_with_cursor(
            context,
            encoder,
            "resident SCF total energy reduction",
            &self.total_pipeline,
            &self.total_bind_group,
            [1, 1, 1],
            cursor,
        );
    }

    fn encode_reductions(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_reductions_with_cursor(context, encoder, &mut cursor);
    }

    fn encode_convergence(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        Self::encode_dispatch(
            context,
            encoder,
            "resident SCF convergence control",
            &self.control_pipeline,
            &self.control_bind_group,
            [1, 1, 1],
        );
    }

    fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.encode_reductions(context, encoder);
        self.encode_convergence(context, encoder);
    }

    fn extra_energy(&self) -> &wgpu::Buffer {
        &self.extra_energy
    }

    fn external_status(&self) -> &wgpu::Buffer {
        &self.external_status
    }

    fn total_energy(&self) -> &wgpu::Buffer {
        &self.total_energy
    }

    fn control(&self) -> &wgpu::Buffer {
        &self.control
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct GxtbResidentFinalState {
    density: wgpu::Buffer,
    weighted_density: wgpu::Buffer,
    coefficients: wgpu::Buffer,
    orbital_energies: wgpu::Buffer,
    alpha_occupations: wgpu::Buffer,
    beta_occupations: wgpu::Buffer,
    mixed_fock: wgpu::Buffer,
    next_raw_fock: wgpu::Buffer,
    shell_state: wgpu::Buffer,
    atom_state: wgpu::Buffer,
    exchange_scalar_response: wgpu::Buffer,
    total_energy: wgpu::Buffer,
    control: wgpu::Buffer,
}

#[cfg(not(target_arch = "wasm32"))]
impl GxtbResidentFinalState {
    fn new(
        context: &WebGpuContext,
        n: usize,
        shell_count: usize,
        atom_count: usize,
    ) -> Result<Self> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("resident final-state AO-square overflows usize".to_string())
        })?;
        Ok(Self {
            density: context.create_output::<f32>("resident final density", square)?,
            weighted_density: context
                .create_output::<f32>("resident final weighted density", square)?,
            coefficients: context.create_output::<f32>("resident final coefficients", square)?,
            orbital_energies: context.create_output::<f32>("resident final orbital energies", n)?,
            alpha_occupations: context
                .create_output::<f32>("resident final alpha occupations", n)?,
            beta_occupations: context.create_output::<f32>("resident final beta occupations", n)?,
            mixed_fock: context.create_output::<f32>("resident final mixed Fock", square)?,
            next_raw_fock: context.create_output::<f32>("resident final next raw Fock", square)?,
            shell_state: context
                .create_output::<[f32; 4]>("resident final shell state", shell_count)?,
            atom_state: context
                .create_output::<AtomMullikenStateGpu>("resident final atom state", atom_count)?,
            exchange_scalar_response: context
                .create_output::<f32>("resident final exchange scalar response", shell_count)?,
            total_energy: context.create_output::<[f32; 2]>("resident final total energy", 1)?,
            control: context
                .create_output::<GxtbResidentScfControlGpu>("resident final control", 1)?,
        })
    }

    fn capture(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &GxtbResidentCanonicalMacrocycle,
    ) {
        let matrix_bytes = (source.square * size_of::<f32>()) as u64;
        let vector_bytes = (source.n * size_of::<f32>()) as u64;
        let shell_bytes =
            (source.density_fock.mulliken().shell_count * size_of::<[f32; 4]>()) as u64;
        let atom_bytes =
            (source.density_fock.mulliken().atom_count * size_of::<AtomMullikenStateGpu>()) as u64;
        encoder.copy_buffer_to_buffer(source.density(), 0, &self.density, 0, matrix_bytes);
        encoder.copy_buffer_to_buffer(
            source.weighted_density(),
            0,
            &self.weighted_density,
            0,
            matrix_bytes,
        );
        encoder.copy_buffer_to_buffer(
            source.coefficients(),
            0,
            &self.coefficients,
            0,
            matrix_bytes,
        );
        encoder.copy_buffer_to_buffer(
            source.orbital_energies(),
            0,
            &self.orbital_energies,
            0,
            vector_bytes,
        );
        encoder.copy_buffer_to_buffer(
            source.alpha_occupations(),
            0,
            &self.alpha_occupations,
            0,
            vector_bytes,
        );
        encoder.copy_buffer_to_buffer(
            source.beta_occupations(),
            0,
            &self.beta_occupations,
            0,
            vector_bytes,
        );
        encoder.copy_buffer_to_buffer(
            source.diis.previous_mixed_fock(),
            0,
            &self.mixed_fock,
            0,
            matrix_bytes,
        );
        encoder.copy_buffer_to_buffer(
            source.next_raw_fock(),
            0,
            &self.next_raw_fock,
            0,
            matrix_bytes,
        );
        encoder.copy_buffer_to_buffer(source.shell_state(), 0, &self.shell_state, 0, shell_bytes);
        encoder.copy_buffer_to_buffer(source.atom_state(), 0, &self.atom_state, 0, atom_bytes);
        encoder.copy_buffer_to_buffer(
            source.exchange_scalar_response(),
            0,
            &self.exchange_scalar_response,
            0,
            shell_bytes / size_of::<[f32; 4]>() as u64 * size_of::<f32>() as u64,
        );
        encoder.copy_buffer_to_buffer(
            source.control.total_energy(),
            0,
            &self.total_energy,
            0,
            size_of::<[f32; 2]>() as u64,
        );
        encoder.copy_buffer_to_buffer(
            source.control.control(),
            0,
            &self.control,
            0,
            size_of::<GxtbResidentScfControlGpu>() as u64,
        );
    }
}

/// Geometry-static inputs required to compose one canonical restricted g-xTB
/// macrocycle entirely from resident WebGPU buffers.
#[derive(Debug, Clone, Copy)]
pub(super) struct GxtbResidentCanonicalMacrocycleInput<'a> {
    pub(super) initial_raw_fock: &'a [f32],
    pub(super) orthogonalizer: &'a [f32],
    pub(super) electron_counts: [f32; 2],
    pub(super) max_jacobi_sweeps: usize,
    pub(super) jacobi_tolerance: f32,
    pub(super) mulliken: GxtbMullikenInputF32<'a>,
    pub(super) shell_meta: &'a [GxtbKfockShellMetaF32],
    pub(super) atom_count: usize,
    pub(super) max_local_shells: usize,
    pub(super) kfock_coefficients: GxtbKfockResidentCoefficientInputF32<'a>,
    pub(super) convergence: GxtbResidentConvergenceSettings,
}

/// One canonical restricted closed-shell g-xTB SCF state transition.
///
/// The graph owns all intermediate buffers. `encode_cycle` performs the full
/// transition
///
/// ```text
/// raw Fock -> DIIS -> canonical eigensolve -> density/Mulliken
///          -> potential/base Fock -> KFOCK -> next raw Fock
/// ```
///
/// without submitting work or mapping a buffer. The final device copy makes
/// the complete generated Fock the input of the following encoded cycle.
#[cfg(not(target_arch = "wasm32"))]
pub(super) struct GxtbResidentCanonicalMacrocycle {
    n: usize,
    square: usize,
    potential_signature: u64,
    fock_signature: u64,
    diis: ResidentFockDiisGraph,
    spectral: ScfSpectralResident,
    density_fock: GxtbResidentDensityFockGraph,
    kfock_coefficients: GxtbKfockCoefficientResident,
    kfock: GxtbKfockResident,
    control: GxtbResidentScfControl,
    indirect_dispatches: wgpu::Buffer,
    dispatches_per_cycle: usize,
    max_cycles: usize,
    final_state: GxtbResidentFinalState,
}

#[cfg(not(target_arch = "wasm32"))]
impl GxtbResidentCanonicalMacrocycle {
    pub(super) fn new(
        context: &WebGpuContext,
        input: GxtbResidentCanonicalMacrocycleInput<'_>,
    ) -> Result<Self> {
        Self::new_with_physics(context, input, None, None)
    }

    pub(super) fn new_with_repulsion(
        context: &WebGpuContext,
        input: GxtbResidentCanonicalMacrocycleInput<'_>,
        repulsion: Option<GxtbResidentRepulsionInputF32<'_>>,
    ) -> Result<Self> {
        Self::new_with_physics(context, input, repulsion, None)
    }

    pub(super) fn new_with_physics(
        context: &WebGpuContext,
        input: GxtbResidentCanonicalMacrocycleInput<'_>,
        repulsion: Option<GxtbResidentRepulsionInputF32<'_>>,
        d4: Option<GxtbResidentD4InputF32<'_>>,
    ) -> Result<Self> {
        let n = input.mulliken.ao_to_shell.len();
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput(
                "resident canonical macrocycle AO-square overflows usize".to_string(),
            )
        })?;
        if n == 0
            || n > 256
            || input.initial_raw_fock.len() != square
            || input.orthogonalizer.len() != square
            || input.mulliken.ao_to_atom.len() != n
            || input.mulliken.overlap.len() != square
            || input.shell_meta.len() != input.mulliken.reference_shell.len()
            || input.atom_count != input.mulliken.reference_atom.len()
            || input.max_local_shells == 0
            || input.convergence.max_cycles == 0
            || !input.convergence.energy_threshold.is_finite()
            || input.convergence.energy_threshold <= 0.0
            || !input.convergence.density_threshold.is_finite()
            || input.convergence.density_threshold <= 0.0
            || !input
                .initial_raw_fock
                .iter()
                .chain(input.orthogonalizer)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "resident canonical macrocycle received inconsistent restricted inputs".to_string(),
            ));
        }

        let potential_guard = context
            .gxtb_potential
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let potential = potential_guard.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "resident canonical macrocycle requires prepared potential resources".to_string(),
            )
        })?;
        let fock_guard = context
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fock = fock_guard.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "resident canonical macrocycle requires prepared Fock resources".to_string(),
            )
        })?;
        if fock.n != n
            || fock.nspin != 1
            || fock.shell_count != input.shell_meta.len()
            || fock.atom_count != input.atom_count
            || potential.shell_count != fock.shell_count
            || potential.atom_count != fock.atom_count
            || potential.has_spin
        {
            return Err(Error::InvalidInput(
                "resident canonical macrocycle requires matching restricted closed-shell potential and Fock resources"
                    .to_string(),
            ));
        }

        let raw_fock = context.create_mutable_readback_storage(
            "resident canonical raw Fock",
            input.initial_raw_fock,
        )?;
        let diis = ResidentFockDiisGraph::new_with_current(
            context,
            &raw_fock,
            square,
            FockDiisSettings::from_policy(&GxtbScfPolicy::recovered_default()),
        )?;
        let spectral = ScfSpectralResident::new_with_fock_buffers(
            context,
            &[diis.current_fock()],
            input.orthogonalizer,
            input.electron_counts,
            1,
            n,
            input.max_jacobi_sweeps,
            input.jacobi_tolerance,
        )?;
        let density = spectral.density(0).ok_or_else(|| {
            Error::InvalidInput(
                "resident canonical macrocycle spectral density is absent".to_string(),
            )
        })?;
        let extra_energy = context.create_mutable_readback_storage(
            "resident SCF extra energy",
            &[[0.0_f32; 2]; RESIDENT_EXTRA_ENERGY_SLOTS],
        )?;
        let density_fock = GxtbResidentDensityFockGraph::new_with_density_and_physics(
            context,
            potential,
            fock,
            density,
            input.mulliken,
            repulsion,
            d4,
            &extra_energy,
            RESIDENT_REPULSION_ENERGY_SLOT,
            RESIDENT_D4_ENERGY_SLOT,
        )?;
        let kfock = GxtbKfockResident::new_with_density(
            context,
            fock.alpha_fock(),
            density,
            input.mulliken.overlap,
            input.shell_meta,
            input.mulliken.ao_to_shell,
            input.atom_count,
            input.max_local_shells,
            n,
        )?;
        let kfock_coefficients = kfock.prepare_resident_coefficients(
            context,
            density_fock.mulliken().shell_state(),
            input.kfock_coefficients,
        )?;

        let mut cycle_dispatches = Vec::with_capacity(30);
        diis.append_dispatches(&mut cycle_dispatches);
        spectral.append_dispatches(&mut cycle_dispatches)?;
        density_fock.append_dispatches(fock, &mut cycle_dispatches)?;
        kfock_coefficients.append_dispatches(&mut cycle_dispatches);
        kfock.append_dispatches(&mut cycle_dispatches);
        GxtbResidentScfControl::append_reduction_dispatches(&mut cycle_dispatches);
        let dispatches_per_cycle = cycle_dispatches.len();
        let max_cycles = input.convergence.max_cycles;
        let total_dispatches = dispatches_per_cycle
            .checked_mul(max_cycles)
            .ok_or_else(|| {
                Error::InvalidInput(
                    "resident SCF indirect dispatch budget overflows usize".to_string(),
                )
            })?;
        let mut dispatch_budget = Vec::with_capacity(total_dispatches);
        for _ in 0..max_cycles {
            dispatch_budget.extend_from_slice(&cycle_dispatches);
        }
        let indirect_dispatches =
            context
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("resident SCF indirect dispatch budget"),
                    contents: bytemuck::cast_slice(&dispatch_budget),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                });
        let control = GxtbResidentScfControl::new(
            context,
            potential,
            fock,
            density,
            density_fock.mulliken().shell_state(),
            density_fock.mulliken().atom_state(),
            kfock.energy(),
            &extra_energy,
            diis.state(),
            &indirect_dispatches,
            dispatches_per_cycle,
            input.convergence,
        )?;
        let final_state =
            GxtbResidentFinalState::new(context, n, potential.shell_count, potential.atom_count)?;

        Ok(Self {
            n,
            square,
            potential_signature: potential.signature,
            fock_signature: fock.signature,
            diis,
            spectral,
            density_fock,
            kfock_coefficients,
            kfock,
            control,
            indirect_dispatches,
            dispatches_per_cycle,
            max_cycles,
            final_state,
        })
    }

    fn encode_cycle_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
        stage_timestamps: Option<&GpuStageTimestampQueries>,
    ) -> Result<()> {
        {
            let potential_guard = context
                .gxtb_potential
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let potential = potential_guard.as_ref().ok_or_else(|| {
                Error::InvalidInput(
                    "resident canonical macrocycle potential state was cleared".to_string(),
                )
            })?;
            if potential.signature != self.potential_signature {
                return Err(Error::InvalidInput(
                    "resident canonical macrocycle potential state changed after composition"
                        .to_string(),
                ));
            }
        }

        if let Some(timestamps) = stage_timestamps {
            timestamps.write_start(encoder, 0)?;
        }
        self.diis.encode_with_cursor(context, encoder, cursor);
        if let Some(timestamps) = stage_timestamps {
            timestamps.write_end(encoder, 0)?;
            timestamps.write_start(encoder, 1)?;
        }
        self.spectral.encode_with_cursor(context, encoder, cursor)?;
        if let Some(timestamps) = stage_timestamps {
            timestamps.write_end(encoder, 1)?;
        }
        {
            let fock_guard = context
                .gxtb_scf_fock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let fock = fock_guard.as_ref().ok_or_else(|| {
                Error::InvalidInput(
                    "resident canonical macrocycle Fock state was cleared".to_string(),
                )
            })?;
            if fock.signature != self.fock_signature || fock.n != self.n || fock.nspin != 1 {
                return Err(Error::InvalidInput(
                    "resident canonical macrocycle Fock state changed after composition"
                        .to_string(),
                ));
            }
            if let Some(timestamps) = stage_timestamps {
                timestamps.write_start(encoder, 2)?;
            }
            self.density_fock
                .encode_with_cursor(context, fock, encoder, cursor)?;
            if let Some(timestamps) = stage_timestamps {
                timestamps.write_end(encoder, 2)?;
            }
        }
        if let Some(timestamps) = stage_timestamps {
            timestamps.write_start(encoder, 3)?;
        }
        self.kfock_coefficients
            .encode_with_cursor(context, encoder, cursor);
        if let Some(timestamps) = stage_timestamps {
            timestamps.write_end(encoder, 3)?;
            timestamps.write_start(encoder, 4)?;
        }
        self.kfock.encode_with_cursor(context, encoder, cursor);
        encoder.copy_buffer_to_buffer(
            self.kfock.complete_fock(),
            0,
            self.diis.current_fock(),
            0,
            (self.square * size_of::<f32>()) as u64,
        );
        if let Some(timestamps) = stage_timestamps {
            timestamps.write_end(encoder, 4)?;
        }
        Ok(())
    }

    pub(super) fn encode_cycle(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_cycle_with_cursor(context, encoder, &mut cursor, None)
    }

    pub(super) fn encode_controlled_cycle(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        self.encode_cycle(context, encoder)?;
        self.control.encode(context, encoder);
        self.final_state.capture(encoder, self);
        Ok(())
    }

    /// Encode the complete SCF iteration budget into one command buffer. All
    /// physics and energy reductions consume packed indirect workgroup records.
    /// The convergence controller clears every later record after convergence,
    /// max-cycle termination, or a propagated device error. One final capture
    /// remains after the budget, so production needs one submission and one
    /// terminal readback only.
    pub(super) fn encode_iteration_budget(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        stage_timestamps: Option<&GpuStageTimestampQueries>,
    ) -> Result<()> {
        let mut cursor = ResidentDispatchCursor::indirect(&self.indirect_dispatches);
        for cycle in 0..self.max_cycles {
            let cycle_timestamps = if cycle == 0 { stage_timestamps } else { None };
            self.encode_cycle_with_cursor(context, encoder, &mut cursor, cycle_timestamps)?;
            if let Some(timestamps) = cycle_timestamps {
                timestamps.write_start(encoder, 5)?;
            }
            self.control
                .encode_reductions_with_cursor(context, encoder, &mut cursor);
            self.control.encode_convergence(context, encoder);
            if let Some(timestamps) = cycle_timestamps {
                timestamps.write_end(encoder, 5)?;
            }
        }
        let expected = self
            .dispatches_per_cycle
            .checked_mul(self.max_cycles)
            .ok_or_else(|| {
                Error::InvalidInput(
                    "resident SCF encoded dispatch count overflows usize".to_string(),
                )
            })?;
        if cursor.count() != expected {
            return Err(Error::InvalidInput(format!(
                "resident SCF encoded {} indirect dispatches, expected {expected}",
                cursor.count()
            )));
        }
        self.final_state.capture(encoder, self);
        Ok(())
    }

    pub(super) fn next_raw_fock(&self) -> &wgpu::Buffer {
        self.diis.current_fock()
    }

    pub(super) fn density(&self) -> &wgpu::Buffer {
        self.spectral
            .density(0)
            .expect("restricted canonical macrocycle always has one density")
    }

    pub(super) fn weighted_density(&self) -> &wgpu::Buffer {
        self.spectral
            .weighted_density(0)
            .expect("restricted canonical macrocycle always has one weighted density")
    }

    pub(super) fn coefficients(&self) -> &wgpu::Buffer {
        self.spectral
            .coefficients(0)
            .expect("restricted canonical macrocycle always has one coefficient matrix")
    }

    pub(super) fn orbital_energies(&self) -> &wgpu::Buffer {
        self.spectral
            .eigenvalues(0)
            .expect("restricted canonical macrocycle always has one eigenvalue vector")
    }

    pub(super) fn alpha_occupations(&self) -> &wgpu::Buffer {
        self.spectral.alpha_occupation()
    }

    pub(super) fn beta_occupations(&self) -> &wgpu::Buffer {
        self.spectral.beta_occupation()
    }

    pub(super) fn shell_state(&self) -> &wgpu::Buffer {
        self.density_fock.mulliken().shell_state()
    }

    pub(super) fn atom_state(&self) -> &wgpu::Buffer {
        self.density_fock.mulliken().atom_state()
    }

    pub(super) fn exchange_scalar_response(&self) -> &wgpu::Buffer {
        self.kfock.scalar_response()
    }

    pub(super) fn exchange_energy(&self) -> &wgpu::Buffer {
        self.kfock.energy()
    }

    pub(super) fn fock_error(&self) -> &wgpu::Buffer {
        self.diis.latest_error()
    }

    pub(super) fn diis_state(&self) -> &wgpu::Buffer {
        self.diis.state()
    }

    pub(super) fn extra_energy(&self) -> &wgpu::Buffer {
        self.control.extra_energy()
    }

    pub(super) fn repulsion_atom(&self) -> &wgpu::Buffer {
        self.density_fock.repulsion_atom()
    }

    pub(super) fn external_status(&self) -> &wgpu::Buffer {
        self.control.external_status()
    }

    pub(super) fn final_density(&self) -> &wgpu::Buffer {
        &self.final_state.density
    }

    pub(super) fn final_weighted_density(&self) -> &wgpu::Buffer {
        &self.final_state.weighted_density
    }

    pub(super) fn final_coefficients(&self) -> &wgpu::Buffer {
        &self.final_state.coefficients
    }

    pub(super) fn final_orbital_energies(&self) -> &wgpu::Buffer {
        &self.final_state.orbital_energies
    }

    pub(super) fn final_alpha_occupations(&self) -> &wgpu::Buffer {
        &self.final_state.alpha_occupations
    }

    pub(super) fn final_beta_occupations(&self) -> &wgpu::Buffer {
        &self.final_state.beta_occupations
    }

    pub(super) fn final_mixed_fock(&self) -> &wgpu::Buffer {
        &self.final_state.mixed_fock
    }

    pub(super) fn final_next_raw_fock(&self) -> &wgpu::Buffer {
        &self.final_state.next_raw_fock
    }

    pub(super) fn final_shell_state(&self) -> &wgpu::Buffer {
        &self.final_state.shell_state
    }

    pub(super) fn final_atom_state(&self) -> &wgpu::Buffer {
        &self.final_state.atom_state
    }

    pub(super) fn final_exchange_scalar_response(&self) -> &wgpu::Buffer {
        &self.final_state.exchange_scalar_response
    }

    pub(super) fn final_total_energy(&self) -> &wgpu::Buffer {
        &self.final_state.total_energy
    }

    pub(super) fn final_control(&self) -> &wgpu::Buffer {
        &self.final_state.control
    }
}

/// Complete borrowed input for one production resident restricted g-xTB SCF run.
///
/// Geometry-static potential and AO-Fock resources must already be prepared in
/// the [`WebGpuContext`]. This boundary owns graph composition, the complete
/// indirect macrocycle budget, one submission, and one terminal readback.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GxtbResidentScfExecutionInputF32<'a> {
    pub(crate) initial_raw_fock: &'a [f32],
    pub(crate) orthogonalizer: &'a [f32],
    pub(crate) electron_counts: [f32; 2],
    pub(crate) max_jacobi_sweeps: usize,
    pub(crate) jacobi_tolerance: f32,
    pub(crate) mulliken: GxtbMullikenInputF32<'a>,
    pub(crate) shell_meta: &'a [GxtbKfockShellMetaF32],
    pub(crate) atom_count: usize,
    pub(crate) max_local_shells: usize,
    pub(crate) kfock_pair_static: &'a [[f32; 4]],
    pub(crate) kfock_ao_shell: &'a [u32],
    pub(crate) kfock_ao_coefficients: &'a [[f32; 2]],
    pub(crate) kfock_charge_derivative: &'a [f32],
    pub(crate) kfock_rotational_derivative: &'a [f32],
    pub(crate) max_cycles: usize,
    pub(crate) energy_threshold: f32,
    pub(crate) density_threshold: f32,
    pub(crate) repulsion_kernel_matrix: &'a [f32],
    pub(crate) repulsion_charge_parameters: &'a [[f32; 4]],
    pub(crate) d4_kernel_matrix: Option<&'a [f32]>,
    pub(crate) d4_charge_parameters: Option<&'a [[f32; 4]]>,
}

/// Terminal state decoded from one resident g-xTB SCF submission.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbResidentScfExecutionOutputF32 {
    pub(crate) density: Vec<f32>,
    pub(crate) weighted_density: Vec<f32>,
    pub(crate) coefficients: Vec<f32>,
    pub(crate) orbital_energies: Vec<f32>,
    pub(crate) alpha_occupations: Vec<f32>,
    pub(crate) beta_occupations: Vec<f32>,
    pub(crate) mixed_fock: Vec<f32>,
    pub(crate) next_raw_fock: Vec<f32>,
    pub(crate) mulliken: crate::scf::f32_native::GxtbMullikenStateF32,
    pub(crate) exchange_scalar_response: Vec<f32>,
    pub(crate) device_energy: f64,
    pub(crate) previous_device_energy: f64,
    pub(crate) delta_energy: f32,
    pub(crate) density_rmsd: f32,
    pub(crate) cycles: usize,
    pub(crate) converged: bool,
    pub(crate) error_code: u32,
}

#[cfg(not(target_arch = "wasm32"))]
impl WebGpuContext {
    /// Execute the complete canonical restricted g-xTB SCF recurrence in one
    /// command buffer and decode the final accepted state exactly once.
    pub(crate) fn run_gxtb_resident_scf_f32(
        &self,
        input: GxtbResidentScfExecutionInputF32<'_>,
    ) -> Result<GxtbResidentScfExecutionOutputF32> {
        let d4 = match (input.d4_kernel_matrix, input.d4_charge_parameters) {
            (Some(kernel_matrix), Some(charge_parameters)) => Some(GxtbResidentD4InputF32 {
                kernel_matrix,
                charge_parameters,
                atom_count: input.atom_count,
            }),
            (None, None) => None,
            _ => {
                return Err(Error::InvalidInput(
                    "resident g-xTB D4 requires both the atom-pair matrix and charge parameters"
                        .to_string(),
                ));
            }
        };
        let graph = GxtbResidentCanonicalMacrocycle::new_with_physics(
            self,
            GxtbResidentCanonicalMacrocycleInput {
                initial_raw_fock: input.initial_raw_fock,
                orthogonalizer: input.orthogonalizer,
                electron_counts: input.electron_counts,
                max_jacobi_sweeps: input.max_jacobi_sweeps,
                jacobi_tolerance: input.jacobi_tolerance,
                mulliken: input.mulliken,
                shell_meta: input.shell_meta,
                atom_count: input.atom_count,
                max_local_shells: input.max_local_shells,
                kfock_coefficients: GxtbKfockResidentCoefficientInputF32 {
                    pair_static: input.kfock_pair_static,
                    ao_shell: input.kfock_ao_shell,
                    ao_coefficients: input.kfock_ao_coefficients,
                    charge_derivative: input.kfock_charge_derivative,
                    rotational_derivative: input.kfock_rotational_derivative,
                },
                convergence: GxtbResidentConvergenceSettings {
                    max_cycles: input.max_cycles,
                    energy_threshold: input.energy_threshold,
                    density_threshold: input.density_threshold,
                },
            },
            Some(GxtbResidentRepulsionInputF32 {
                kernel_matrix: input.repulsion_kernel_matrix,
                charge_parameters: input.repulsion_charge_parameters,
                atom_count: input.atom_count,
            }),
            d4,
        )?;

        let n = input.mulliken.ao_to_shell.len();
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("resident SCF terminal AO-square overflows usize".to_string())
        })?;
        let shell_count = input.mulliken.reference_shell.len();
        let atom_count = input.mulliken.reference_atom.len();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("production resident g-xTB SCF iteration budget"),
            });
        let stage_timestamps = GpuStageTimestampQueries::new(
            self,
            "resident_complete_macrocycle_cycle_1",
            RESIDENT_SCF_TIMESTAMP_STAGES,
        )?;
        graph.encode_iteration_budget(self, &mut encoder, stage_timestamps.as_ref())?;
        if let Some(timestamps) = stage_timestamps.as_ref() {
            timestamps.resolve(&mut encoder);
        }
        let mut sources = vec![
            (graph.final_density(), square * size_of::<f32>()),
            (graph.final_weighted_density(), square * size_of::<f32>()),
            (graph.final_coefficients(), square * size_of::<f32>()),
            (graph.final_orbital_energies(), n * size_of::<f32>()),
            (graph.final_alpha_occupations(), n * size_of::<f32>()),
            (graph.final_beta_occupations(), n * size_of::<f32>()),
            (graph.final_mixed_fock(), square * size_of::<f32>()),
            (graph.final_next_raw_fock(), square * size_of::<f32>()),
            (
                graph.final_shell_state(),
                shell_count * size_of::<[f32; 4]>(),
            ),
            (
                graph.final_atom_state(),
                atom_count * size_of::<AtomMullikenStateGpu>(),
            ),
            (
                graph.final_exchange_scalar_response(),
                shell_count * size_of::<f32>(),
            ),
            (graph.final_total_energy(), size_of::<[f32; 2]>()),
            (
                graph.final_control(),
                size_of::<GxtbResidentScfControlGpu>(),
            ),
        ];
        if let Some(timestamps) = stage_timestamps.as_ref() {
            sources.push((timestamps.resolve_buffer(), timestamps.result_bytes()));
        }
        let output = self
            .begin_readback_many(
                encoder,
                &sources,
                "production resident g-xTB SCF terminal state",
            )?
            .wait_decode(|slices| {
                let total_energy =
                    pod_vec_from_bytes::<[f32; 2]>(slices[11], 1, "resident final total energy")?
                        [0];
                let control = pod_vec_from_bytes::<GxtbResidentScfControlGpu>(
                    slices[12],
                    1,
                    "resident final convergence control",
                )?[0];
                let mulliken = super::gxtb_mulliken::decode_mulliken_state(
                    slices[8],
                    slices[9],
                    shell_count,
                    atom_count,
                )?;
                if let Some(timestamps) = stage_timestamps.as_ref() {
                    timestamps.emit_bytes(slices[13])?;
                }
                Ok(GxtbResidentScfExecutionOutputF32 {
                    density: pod_vec_from_bytes::<f32>(
                        slices[0],
                        square,
                        "resident final density",
                    )?,
                    weighted_density: pod_vec_from_bytes::<f32>(
                        slices[1],
                        square,
                        "resident final weighted density",
                    )?,
                    coefficients: pod_vec_from_bytes::<f32>(
                        slices[2],
                        square,
                        "resident final coefficients",
                    )?,
                    orbital_energies: pod_vec_from_bytes::<f32>(
                        slices[3],
                        n,
                        "resident final orbital energies",
                    )?,
                    alpha_occupations: pod_vec_from_bytes::<f32>(
                        slices[4],
                        n,
                        "resident final alpha occupations",
                    )?,
                    beta_occupations: pod_vec_from_bytes::<f32>(
                        slices[5],
                        n,
                        "resident final beta occupations",
                    )?,
                    mixed_fock: pod_vec_from_bytes::<f32>(
                        slices[6],
                        square,
                        "resident final mixed Fock",
                    )?,
                    next_raw_fock: pod_vec_from_bytes::<f32>(
                        slices[7],
                        square,
                        "resident final next raw Fock",
                    )?,
                    mulliken,
                    exchange_scalar_response: pod_vec_from_bytes::<f32>(
                        slices[10],
                        shell_count,
                        "resident final exchange scalar response",
                    )?,
                    device_energy: f64::from(total_energy[0]) + f64::from(total_energy[1]),
                    previous_device_energy: f64::from(control.energy[2])
                        + f64::from(control.energy[3]),
                    delta_energy: control.diagnostics[0],
                    density_rmsd: control.diagnostics[1],
                    cycles: control.flags[1] as usize,
                    converged: control.flags[2] != 0,
                    error_code: control.flags[3],
                })
            })?;

        if output.error_code != 0 {
            return Err(Error::Numerical(format!(
                "resident g-xTB SCF device control reported error code {} after {} cycles",
                output.error_code, output.cycles
            )));
        }
        if output.cycles == 0
            || !output.device_energy.is_finite()
            || !output.previous_device_energy.is_finite()
            || !output.delta_energy.is_finite()
            || !output.density_rmsd.is_finite()
        {
            return Err(Error::Numerical(
                "resident g-xTB SCF returned an invalid terminal control state".to_string(),
            ));
        }
        Ok(output)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::scf::f32_native::{
        gxtb_first_order_energy_potential_f32, gxtb_fourth_order_shell_energy_potential_f32,
        gxtb_second_order_energy_potential_f32, gxtb_third_order_energy_potential_f32,
        GxtbAesDampingF32, GxtbAesWeightsF32, GxtbFirstOrderSwitchF32,
    };

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    struct TestDiisStateGpu {
        cycle: u32,
        history_len: u32,
        head: u32,
        flags: u32,
        error_rmsd: f32,
        reserved0: f32,
        reserved1: f32,
        reserved2: f32,
    }

    const TINY_SHELL_TO_ATOM: [u32; 1] = [0];
    const TINY_AO_TO_SHELL: [u32; 1] = [0];
    const TINY_AO_TO_ATOM: [u32; 1] = [0];
    const TINY_ONSITE: [f32; 1] = [0.3];
    const TINY_OFFSITE: [f32; 1] = [0.04];
    const TINY_SECOND: [f32; 1] = [1.2];
    const TINY_GAMMA: [f32; 1] = [0.8];
    const TINY_TAU: [f32; 1] = [1.0];
    const TINY_FOURTH: [f32; 1] = [0.07];
    const TINY_POSITIONS: [[f32; 3]; 1] = [[0.0, 0.0, 0.0]];
    const TINY_DIPOLE_RESPONSE: [f32; 1] = [0.8];
    const TINY_REFERENCE_DISTANCE: [f32; 1] = [0.0];
    const TINY_H0: [f32; 1] = [-0.2];
    const TINY_OVERLAP: [f32; 1] = [1.0];
    const TINY_ORTHOGONALIZER: [f32; 1] = [1.0];
    const TINY_DIPOLE: [f32; 3] = [0.0; 3];
    const TINY_QUADRUPOLE: [f32; 6] = [0.0; 6];
    const TINY_INITIAL_FOCK: [f32; 1] = [-0.25];
    const TINY_REFERENCE_SHELL: [f32; 1] = [1.0];
    const TINY_REFERENCE_ATOM: [f32; 1] = [1.0];

    fn build_tiny_macrocycle(
        context: &WebGpuContext,
        convergence: GxtbResidentConvergenceSettings,
    ) -> GxtbResidentCanonicalMacrocycle {
        prepare_static_graphs(
            context,
            &TINY_SHELL_TO_ATOM,
            &TINY_ONSITE,
            &TINY_OFFSITE,
            &TINY_SECOND,
            &TINY_GAMMA,
            &TINY_TAU,
            &TINY_FOURTH,
            &TINY_POSITIONS,
            &TINY_DIPOLE_RESPONSE,
            &TINY_REFERENCE_DISTANCE,
            &TINY_H0,
            &TINY_OVERLAP,
            &TINY_DIPOLE,
            &TINY_QUADRUPOLE,
            &TINY_AO_TO_ATOM,
            &TINY_AO_TO_SHELL,
            1,
        );
        let shell_meta = [GxtbKfockShellMetaF32 {
            owner_local: [0, 0],
            ao_range: [0, 1],
            angular_pad: [0; 2],
            reserved: [0; 2],
        }];
        let pair_static = [[0.2_f32, 0.07, 0.16, 0.0]];
        let ao_coefficients = [[0.12_f32, 0.03]];
        let charge_derivative = [0.015_f32];
        let rotational_derivative = [0.004_f32];
        let repulsion_kernel = [0.0_f32];
        let repulsion_charge_parameters = [[1.0_f32, 0.0, 0.0, 0.0]];
        GxtbResidentCanonicalMacrocycle::new_with_repulsion(
            context,
            GxtbResidentCanonicalMacrocycleInput {
                initial_raw_fock: &TINY_INITIAL_FOCK,
                orthogonalizer: &TINY_ORTHOGONALIZER,
                electron_counts: [1.0, 1.0],
                max_jacobi_sweeps: 32,
                jacobi_tolerance: 1.0e-6,
                mulliken: GxtbMullikenInputF32 {
                    overlap: &TINY_OVERLAP,
                    dipole_integrals: &TINY_DIPOLE,
                    quadrupole_integrals: &TINY_QUADRUPOLE,
                    ao_to_shell: &TINY_AO_TO_SHELL,
                    ao_to_atom: &TINY_AO_TO_ATOM,
                    reference_shell: &TINY_REFERENCE_SHELL,
                    reference_atom: &TINY_REFERENCE_ATOM,
                },
                shell_meta: &shell_meta,
                atom_count: 1,
                max_local_shells: 1,
                kfock_coefficients: GxtbKfockResidentCoefficientInputF32 {
                    pair_static: &pair_static,
                    ao_shell: &TINY_AO_TO_SHELL,
                    ao_coefficients: &ao_coefficients,
                    charge_derivative: &charge_derivative,
                    rotational_derivative: &rotational_derivative,
                },
                convergence,
            },
            Some(GxtbResidentRepulsionInputF32 {
                kernel_matrix: &repulsion_kernel,
                charge_parameters: &repulsion_charge_parameters,
                atom_count: 1,
            }),
        )
        .expect("compose tiny canonical resident macrocycle")
    }

    fn assert_close(label: &str, actual: f32, expected: f32, tolerance: f32) {
        let error = (actual - expected).abs();
        assert!(
            error <= tolerance,
            "{label}: actual={actual:.8e}, expected={expected:.8e}, error={error:.3e}"
        );
    }

    fn assert_slice_close(label: &str, actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len(), "{label} length mismatch");
        for (index, (&value, &reference)) in actual.iter().zip(expected).enumerate() {
            assert_close(&format!("{label}[{index}]"), value, reference, tolerance);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_static_graphs(
        context: &WebGpuContext,
        shell_to_atom: &[u32],
        onsite: &[f32],
        offsite: &[f32],
        second: &[f32],
        gamma: &[f32],
        tau: &[f32],
        fourth: &[f32],
        positions: &[[f32; 3]],
        dipole_response: &[f32],
        reference_distance: &[f32],
        h0: &[f32],
        overlap: &[f32],
        dipole: &[f32],
        quadrupole: &[f32],
        ao_to_atom: &[u32],
        ao_to_shell: &[u32],
        n: usize,
    ) {
        context.reset_gxtb_scf_resident();
        context.ensure_gxtb_geometry_signature(0xC4A0_0001);
        context
            .prepare_gxtb_potential_resident_f32(
                0,
                shell_to_atom,
                onsite,
                offsite,
                GxtbFirstOrderSwitchF32::default(),
                second,
                Some(gamma),
                Some(tau),
                fourth,
                None,
                positions,
                dipole_response,
                reference_distance,
                GxtbAesDampingF32 {
                    amplitudes: [0.4, 0.3, 0.2, 0.1],
                    slopes: [1.0, 1.1, 1.2, 1.3],
                },
                GxtbAesWeightsF32 {
                    charge_dipole: 1.0,
                    dipole_dipole: 0.8,
                    charge_quadrupole: 0.7,
                    dipole_quadrupole: 0.6,
                    quadrupole_quadrupole: 0.5,
                },
            )
            .expect("prepare canonical-cycle potential resources");
        context
            .prepare_gxtb_scf_fock_resident_f32(
                h0,
                overlap,
                dipole,
                quadrupole,
                ao_to_atom,
                ao_to_shell,
                0,
                1,
                n,
                shell_to_atom.len(),
                positions.len(),
            )
            .expect("prepare canonical-cycle Fock resources");
    }

    #[test]
    fn canonical_resident_macrocycle_matches_sequential_gpu_stages_in_one_submission() {
        let context = match WebGpuContext::request_blocking() {
            Ok(context) => context,
            Err(error) => {
                eprintln!("skipping canonical resident macrocycle test: {error}");
                return;
            }
        };
        let baseline = context.fork_session();
        let n = 2usize;
        let square = n * n;
        let shell_to_atom = [0_u32, 1_u32];
        let ao_to_shell = [0_u32, 1_u32];
        let ao_to_atom = [0_u32, 1_u32];
        let onsite = [0.3_f32, -0.2];
        let offsite = [0.04_f32, -0.03];
        let second = [1.2_f32, 0.25, 0.25, 0.9];
        let gamma = [0.8_f32, 1.1];
        let tau = [1.0_f32, 0.2, 0.2, 1.0];
        let fourth = [0.07_f32, -0.03];
        let positions = [[0.0_f32, 0.0, 0.0], [2.2, 0.3, -0.1]];
        let dipole_response = [0.8_f32, 1.1];
        let reference_distance = [0.0_f32, 2.0, 2.0, 0.0];
        let h0 = [0.2_f32, 0.03, 0.03, -0.1];
        let overlap = [1.0_f32, 0.15, 0.15, 1.0];
        let orthogonalizer = [1.0_f32, 0.0, 0.0, 1.0];
        let dipole = [
            0.1_f32, 0.02, -0.01, 0.2, 0.0, 0.03, 0.04, -0.1, -0.02, 0.01, 0.03, 0.05,
        ];
        let quadrupole = (0..24)
            .map(|index| 0.005 * (index as f32 - 7.0))
            .collect::<Vec<_>>();
        let initial_raw_fock = [0.24_f32, 0.035, 0.035, -0.08];
        let reference_shell = [1.0_f32, 1.0];
        let reference_atom = [1.0_f32, 1.0];
        let shell_meta = [
            GxtbKfockShellMetaF32 {
                owner_local: [0, 0],
                ao_range: [0, 1],
                angular_pad: [0; 2],
                reserved: [0; 2],
            },
            GxtbKfockShellMetaF32 {
                owner_local: [1, 0],
                ao_range: [1, 1],
                angular_pad: [0; 2],
                reserved: [0; 2],
            },
        ];
        let pair_static = [
            [0.20_f32, 0.07, 0.16, 0.0],
            [0.18, 0.05, 0.14, 0.0],
            [0.18, 0.05, 0.14, 0.0],
            [0.22, 0.08, 0.17, 0.0],
        ];
        let ao_coefficients = [[0.12_f32, 0.03], [0.09, 0.04]];
        let charge_derivative = [0.015_f32, -0.012];
        let rotational_derivative = [0.004_f32, -0.003];
        let repulsion_kernel = [0.0_f32, 0.7, 0.7, 0.0];
        let repulsion_charge_parameters = [[1.5_f32, 0.2, 0.0, 0.0], [8.0_f32, -0.1, 0.03, 0.0]];
        let mulliken = GxtbMullikenInputF32 {
            overlap: &overlap,
            dipole_integrals: &dipole,
            quadrupole_integrals: &quadrupole,
            ao_to_shell: &ao_to_shell,
            ao_to_atom: &ao_to_atom,
            reference_shell: &reference_shell,
            reference_atom: &reference_atom,
        };
        let coefficient_input = GxtbKfockResidentCoefficientInputF32 {
            pair_static: &pair_static,
            ao_shell: &ao_to_shell,
            ao_coefficients: &ao_coefficients,
            charge_derivative: &charge_derivative,
            rotational_derivative: &rotational_derivative,
        };

        for target in [&context, &baseline] {
            prepare_static_graphs(
                target,
                &shell_to_atom,
                &onsite,
                &offsite,
                &second,
                &gamma,
                &tau,
                &fourth,
                &positions,
                &dipole_response,
                &reference_distance,
                &h0,
                &overlap,
                &dipole,
                &quadrupole,
                &ao_to_atom,
                &ao_to_shell,
                n,
            );
        }

        let expected_spectral = baseline
            .generalized_scf_spectral_step_f32(
                &[initial_raw_fock.as_slice()],
                &orthogonalizer,
                [1.0, 1.0],
                1,
                n,
                32,
                1.0e-6,
                None,
            )
            .expect("sequential canonical spectral stage");
        let zero_shell = [[0.0_f32; 2]; 2];
        let zero_dipole = [[[0.0_f32; 3]; 2]; 2];
        let zero_quadrupole = [[[0.0_f32; 6]; 2]; 2];
        let expected_base = baseline
            .gxtb_resident_density_fock_f32(
                &expected_spectral.densities[0],
                mulliken,
                &zero_shell,
                &zero_dipole,
                &zero_quadrupole,
            )
            .expect("sequential density-to-Fock stage");
        let baseline_fock_shell = {
            let guard = baseline
                .gxtb_scf_fock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .as_ref()
                .expect("baseline Fock graph remains prepared")
                .shell_buffer
                .clone()
        };
        let baseline_packed_shell = {
            let encoder = baseline
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("baseline packed shell diagnostic"),
                });
            baseline
                .begin_readback_many(
                    encoder,
                    &[(
                        &baseline_fock_shell,
                        shell_meta.len() * size_of::<[f32; 4]>(),
                    )],
                    "baseline packed shell diagnostic",
                )
                .expect("begin baseline packed shell diagnostic")
                .wait_decode(|slices| {
                    pod_vec_from_bytes::<[f32; 4]>(
                        slices[0],
                        shell_meta.len(),
                        "baseline packed shell",
                    )
                })
                .expect("finish baseline packed shell diagnostic")
        };
        let shell_state = expected_base
            .mulliken
            .shell
            .iter()
            .map(|state| [state[0], state[1], 0.0, 0.0])
            .collect::<Vec<_>>();
        let expected_coefficients = baseline
            .gxtb_kfock_resident_coefficients_f32(&shell_state, coefficient_input, n)
            .expect("sequential KFOCK coefficient stage");
        let expected_exchange = baseline
            .gxtb_kfock_direct_f32(super::GxtbKfockDirectInputF32 {
                density: &expected_spectral.densities[0],
                overlap: &overlap,
                invariant_scale: &expected_coefficients.invariant_scale,
                cluster1_scales: &expected_coefficients.cluster1_scales,
                onsite_lambda: &expected_coefficients.onsite_lambda,
                shell_meta: &shell_meta,
                charge_derivative: &charge_derivative,
                rotational_derivative: &rotational_derivative,
                atom_count: positions.len(),
                max_local_shells: 1,
                nspin: 1,
                n,
            })
            .expect("sequential direct KFOCK stage");
        let atom_charges = expected_base
            .mulliken
            .atom
            .iter()
            .map(|state| state[0])
            .collect::<Vec<_>>();
        let scaled_zeff = atom_charges
            .iter()
            .zip(repulsion_charge_parameters)
            .map(|(&charge, parameters)| {
                parameters[0] * (1.0 - parameters[1] * charge + parameters[2] * charge * charge)
            })
            .collect::<Vec<_>>();
        let repulsion_derivative = atom_charges
            .iter()
            .zip(repulsion_charge_parameters)
            .map(|(&charge, parameters)| {
                parameters[0] * (-parameters[1] + 2.0 * parameters[2] * charge)
            })
            .collect::<Vec<_>>();
        let repulsion_matvec = (0..positions.len())
            .map(|atom| {
                (0..positions.len())
                    .map(|source| {
                        repulsion_kernel[atom * positions.len() + source] * scaled_zeff[source]
                    })
                    .sum::<f32>()
            })
            .collect::<Vec<_>>();
        let expected_repulsion_potential = repulsion_derivative
            .iter()
            .zip(&repulsion_matvec)
            .map(|(&derivative, &matvec)| derivative * matvec)
            .collect::<Vec<_>>();
        let expected_repulsion_energy = scaled_zeff
            .iter()
            .zip(&repulsion_matvec)
            .map(|(&zeff, &matvec)| 0.5 * zeff * matvec)
            .sum::<f32>();
        let expected_next_fock = (0..square)
            .map(|index| {
                let row = index / n;
                let col = index % n;
                let row_shell = ao_to_shell[row] as usize;
                let col_shell = ao_to_shell[col] as usize;
                let lowering = 0.5
                    * overlap[index]
                    * (expected_exchange.scalar_response[row_shell]
                        + expected_exchange.scalar_response[col_shell]);
                let row_atom = ao_to_atom[row] as usize;
                let col_atom = ao_to_atom[col] as usize;
                // q_A = Z_A - (P S)_A, hence dE/dq contributes with a
                // negative density-matrix derivative to the AO Fock.
                let repulsion_fock_lowering = 0.5
                    * overlap[index]
                    * (expected_repulsion_potential[row_atom]
                        + expected_repulsion_potential[col_atom]);
                expected_base.fock.alpha[index] - repulsion_fock_lowering
                    + expected_exchange.fock[index]
                    - lowering
            })
            .collect::<Vec<_>>();

        let graph = GxtbResidentCanonicalMacrocycle::new_with_repulsion(
            &context,
            GxtbResidentCanonicalMacrocycleInput {
                initial_raw_fock: &initial_raw_fock,
                orthogonalizer: &orthogonalizer,
                electron_counts: [1.0, 1.0],
                max_jacobi_sweeps: 32,
                jacobi_tolerance: 1.0e-6,
                mulliken,
                shell_meta: &shell_meta,
                atom_count: positions.len(),
                max_local_shells: 1,
                kfock_coefficients: coefficient_input,
                convergence: GxtbResidentConvergenceSettings::default(),
            },
            Some(GxtbResidentRepulsionInputF32 {
                kernel_matrix: &repulsion_kernel,
                charge_parameters: &repulsion_charge_parameters,
                atom_count: positions.len(),
            }),
        )
        .expect("compose canonical resident macrocycle");

        let actual_fock_shell = {
            let guard = context
                .gxtb_scf_fock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .as_ref()
                .expect("canonical Fock graph remains prepared")
                .shell_buffer
                .clone()
        };

        context.reset_telemetry();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("canonical resident macrocycle parity"),
            });
        graph
            .encode_cycle(&context, &mut encoder)
            .expect("encode canonical resident macrocycle");
        let (
            actual_next_fock,
            actual_density,
            actual_coefficients,
            actual_shell,
            actual_response,
            actual_energy,
            actual_repulsion_energy,
            actual_repulsion_atom,
            actual_packed_shell,
        ) = context
            .begin_readback_many(
                encoder,
                &[
                    (graph.next_raw_fock(), square * size_of::<f32>()),
                    (graph.density(), square * size_of::<f32>()),
                    (graph.coefficients(), square * size_of::<f32>()),
                    (
                        graph.shell_state(),
                        shell_meta.len() * size_of::<[f32; 4]>(),
                    ),
                    (
                        graph.exchange_scalar_response(),
                        shell_meta.len() * size_of::<f32>(),
                    ),
                    (graph.exchange_energy(), size_of::<f32>()),
                    (
                        graph.extra_energy(),
                        RESIDENT_EXTRA_ENERGY_SLOTS * size_of::<[f32; 2]>(),
                    ),
                    (
                        graph.repulsion_atom(),
                        positions.len() * size_of::<[f32; 2]>(),
                    ),
                    (&actual_fock_shell, shell_meta.len() * size_of::<[f32; 4]>()),
                ],
                "canonical resident macrocycle parity outputs",
            )
            .expect("begin canonical macrocycle readback")
            .wait_decode(|slices| {
                Ok((
                    pod_vec_from_bytes::<f32>(slices[0], square, "canonical next Fock")?,
                    pod_vec_from_bytes::<f32>(slices[1], square, "canonical density")?,
                    pod_vec_from_bytes::<f32>(slices[2], square, "canonical coefficients")?,
                    pod_vec_from_bytes::<[f32; 4]>(
                        slices[3],
                        shell_meta.len(),
                        "canonical shell state",
                    )?,
                    pod_vec_from_bytes::<f32>(
                        slices[4],
                        shell_meta.len(),
                        "canonical exchange response",
                    )?,
                    pod_vec_from_bytes::<f32>(slices[5], 1, "canonical exchange energy")?[0],
                    pod_vec_from_bytes::<[f32; 2]>(
                        slices[6],
                        RESIDENT_EXTRA_ENERGY_SLOTS,
                        "canonical extra energy",
                    )?[RESIDENT_REPULSION_ENERGY_SLOT],
                    pod_vec_from_bytes::<[f32; 2]>(
                        slices[7],
                        positions.len(),
                        "canonical repulsion atom output",
                    )?,
                    pod_vec_from_bytes::<[f32; 4]>(
                        slices[8],
                        shell_meta.len(),
                        "canonical packed shell potential",
                    )?,
                ))
            })
            .expect("finish canonical macrocycle readback");

        for (atom, actual) in actual_repulsion_atom.iter().enumerate() {
            assert_close(
                &format!("canonical repulsion atom energy {atom}"),
                actual[0],
                0.5 * scaled_zeff[atom] * repulsion_matvec[atom],
                4.0e-5,
            );
            assert_close(
                &format!("canonical repulsion atom potential {atom}"),
                actual[1],
                expected_repulsion_potential[atom],
                4.0e-5,
            );
        }
        assert_close(
            "canonical repulsion energy",
            actual_repulsion_energy[0] + actual_repulsion_energy[1],
            expected_repulsion_energy,
            4.0e-5,
        );

        for shell in 0..shell_meta.len() {
            assert_close(
                &format!("canonical repulsion packed shell scalar {shell}"),
                actual_packed_shell[shell][0],
                baseline_packed_shell[shell][0]
                    + expected_repulsion_potential[shell_to_atom[shell] as usize],
                4.0e-5,
            );
        }

        assert_slice_close(
            "canonical next Fock",
            &actual_next_fock,
            &expected_next_fock,
            4.0e-5,
        );
        assert_slice_close(
            "canonical density",
            &actual_density,
            &expected_spectral.densities[0],
            3.0e-6,
        );
        assert_slice_close(
            "canonical coefficients",
            &actual_coefficients,
            &expected_spectral.coefficients[0],
            3.0e-6,
        );
        for (index, actual) in actual_shell.iter().enumerate() {
            assert_slice_close(
                &format!("canonical shell {index}"),
                &actual[..2],
                &expected_base.mulliken.shell[index],
                3.0e-6,
            );
        }
        assert_slice_close(
            "canonical exchange response",
            &actual_response,
            &expected_exchange.scalar_response,
            4.0e-5,
        );
        assert_close(
            "canonical exchange energy",
            actual_energy,
            expected_exchange.energy,
            4.0e-5,
        );
        let telemetry = context.telemetry_snapshot();
        assert_eq!(telemetry.submissions, 1);
        assert_eq!(telemetry.dispatches, 26);
        assert_eq!(telemetry.hard_waits, 1);
        assert_eq!(telemetry.readback_calls, 1);
        assert_eq!(telemetry.upload_calls, 0);
    }

    #[test]
    fn controlled_cycle_reduces_compensated_energy_and_captures_final_state() {
        let context = match WebGpuContext::request_blocking() {
            Ok(context) => context,
            Err(error) => {
                eprintln!("skipping resident controlled-cycle test: {error}");
                return;
            }
        };
        let graph = build_tiny_macrocycle(&context, GxtbResidentConvergenceSettings::default());

        context.reset_telemetry();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident controlled cycle and final snapshot"),
            });
        graph
            .encode_controlled_cycle(&context, &mut encoder)
            .expect("encode controlled resident macrocycle");
        let (
            total_energy,
            control,
            final_density,
            live_density,
            final_shell,
            exchange_energy,
            final_next_fock,
            live_next_fock,
            final_response,
            live_response,
        ) = context
            .begin_readback_many(
                encoder,
                &[
                    (graph.final_total_energy(), size_of::<[f32; 2]>()),
                    (
                        graph.final_control(),
                        size_of::<GxtbResidentScfControlGpu>(),
                    ),
                    (graph.final_density(), size_of::<f32>()),
                    (graph.density(), size_of::<f32>()),
                    (graph.final_shell_state(), size_of::<[f32; 4]>()),
                    (graph.exchange_energy(), size_of::<f32>()),
                    (graph.final_next_raw_fock(), size_of::<f32>()),
                    (graph.next_raw_fock(), size_of::<f32>()),
                    (graph.final_exchange_scalar_response(), size_of::<f32>()),
                    (graph.exchange_scalar_response(), size_of::<f32>()),
                ],
                "resident controlled-cycle outputs",
            )
            .expect("begin controlled-cycle readback")
            .wait_decode(|slices| {
                Ok((
                    pod_vec_from_bytes::<[f32; 2]>(slices[0], 1, "controlled total energy")?[0],
                    pod_vec_from_bytes::<GxtbResidentScfControlGpu>(
                        slices[1],
                        1,
                        "controlled SCF state",
                    )?[0],
                    pod_vec_from_bytes::<f32>(slices[2], 1, "controlled final density")?[0],
                    pod_vec_from_bytes::<f32>(slices[3], 1, "controlled live density")?[0],
                    pod_vec_from_bytes::<[f32; 4]>(slices[4], 1, "controlled shell state")?[0],
                    pod_vec_from_bytes::<f32>(slices[5], 1, "controlled exchange energy")?[0],
                    pod_vec_from_bytes::<f32>(slices[6], 1, "controlled final next Fock")?[0],
                    pod_vec_from_bytes::<f32>(slices[7], 1, "controlled live next Fock")?[0],
                    pod_vec_from_bytes::<f32>(slices[8], 1, "controlled final response")?[0],
                    pod_vec_from_bytes::<f32>(slices[9], 1, "controlled live response")?[0],
                ))
            })
            .expect("finish controlled-cycle readback");

        let shell_charge = [final_shell[0]];
        let atomic_charge = [final_shell[0]];
        let tb1 = gxtb_first_order_energy_potential_f32(
            &shell_charge,
            &atomic_charge,
            &TINY_SHELL_TO_ATOM,
            &TINY_ONSITE,
            &TINY_OFFSITE,
            GxtbFirstOrderSwitchF32::default(),
        )
        .expect("CPU first-order energy reference");
        let tb2 = gxtb_second_order_energy_potential_f32(&shell_charge, &TINY_SECOND)
            .expect("CPU second-order energy reference");
        let tb3 = gxtb_third_order_energy_potential_f32(&shell_charge, &TINY_GAMMA, &TINY_TAU)
            .expect("CPU third-order energy reference");
        let tb4 = gxtb_fourth_order_shell_energy_potential_f32(&shell_charge, &TINY_FOURTH)
            .expect("CPU fourth-order energy reference");
        let expected_energy = f64::from(final_density) * f64::from(TINY_H0[0])
            + f64::from(tb1.energy)
            + f64::from(tb2.energy)
            + f64::from(tb3.energy)
            + f64::from(tb4.energy)
            + f64::from(exchange_energy);
        let actual_energy = f64::from(total_energy[0]) + f64::from(total_energy[1]);
        assert!(
            (actual_energy - expected_energy).abs() <= 2.0e-6,
            "controlled energy {actual_energy:.12e} versus CPU component sum {expected_energy:.12e}"
        );
        assert_close("captured density", final_density, live_density, 0.0);
        assert_close(
            "captured next raw Fock",
            final_next_fock,
            live_next_fock,
            0.0,
        );
        assert_close(
            "captured exchange response",
            final_response,
            live_response,
            0.0,
        );
        assert_eq!(control.flags[0], 1, "cycle one remains active");
        assert_eq!(control.flags[1], 1);
        assert_eq!(control.flags[2], 0);
        assert_eq!(control.flags[3], 0);
        assert_eq!(
            control.latch[1], 0,
            "density convergence starts after cycle one"
        );
        assert_close(
            "controlled full-Fock RMSD",
            control.diagnostics[1],
            0.0,
            0.0,
        );

        let telemetry = context.telemetry_snapshot();
        assert_eq!(telemetry.submissions, 1);
        assert_eq!(telemetry.dispatches, 29);
        assert_eq!(telemetry.hard_waits, 1);
        assert_eq!(telemetry.readback_calls, 1);
        assert_eq!(telemetry.upload_calls, 0);
    }

    #[test]
    fn iteration_budget_zeros_future_indirect_cycles_and_uses_one_host_join() {
        let context = match WebGpuContext::request_blocking() {
            Ok(context) => context,
            Err(error) => {
                eprintln!("skipping resident iteration-budget test: {error}");
                return;
            }
        };
        let graph = build_tiny_macrocycle(
            &context,
            GxtbResidentConvergenceSettings {
                max_cycles: 4,
                energy_threshold: 1.0e6,
                density_threshold: 1.0e6,
            },
        );
        let dispatch_count = graph.dispatches_per_cycle * graph.max_cycles;

        context.reset_telemetry();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident single-submission iteration budget"),
            });
        graph
            .encode_iteration_budget(&context, &mut encoder, None)
            .expect("encode resident iteration budget");
        let (control, diis_state, indirect) = context
            .begin_readback_many(
                encoder,
                &[
                    (
                        graph.final_control(),
                        size_of::<GxtbResidentScfControlGpu>(),
                    ),
                    (graph.diis.state(), size_of::<TestDiisStateGpu>()),
                    (
                        &graph.indirect_dispatches,
                        dispatch_count * size_of::<ResidentDispatchIndirectArgs>(),
                    ),
                ],
                "resident iteration-budget outputs",
            )
            .expect("begin resident iteration-budget readback")
            .wait_decode(|slices| {
                Ok((
                    pod_vec_from_bytes::<GxtbResidentScfControlGpu>(
                        slices[0],
                        1,
                        "resident iteration-budget control",
                    )?[0],
                    pod_vec_from_bytes::<TestDiisStateGpu>(
                        slices[1],
                        1,
                        "resident iteration-budget DIIS state",
                    )?[0],
                    pod_vec_from_bytes::<ResidentDispatchIndirectArgs>(
                        slices[2],
                        dispatch_count,
                        "resident iteration-budget indirect arguments",
                    )?,
                ))
            })
            .expect("finish resident iteration-budget readback");

        assert_eq!(control.flags, [0, 2, 1, 0]);
        assert_eq!(control.latch, [1, 1, 2, 0]);
        assert_eq!(
            diis_state.cycle, 2,
            "future DIIS dispatches must be suppressed"
        );
        for (cycle, records) in indirect
            .chunks_exact(graph.dispatches_per_cycle)
            .enumerate()
        {
            if cycle < 2 {
                assert!(
                    records
                        .iter()
                        .all(|record| record.x != 0 && record.y != 0 && record.z != 0),
                    "executed cycle {cycle} lost an indirect workgroup record"
                );
            } else {
                assert!(
                    records
                        .iter()
                        .all(|record| *record == ResidentDispatchIndirectArgs::zeroed()),
                    "future cycle {cycle} retained executable indirect work"
                );
            }
        }

        let telemetry = context.telemetry_snapshot();
        assert_eq!(telemetry.submissions, 1);
        assert_eq!(telemetry.hard_waits, 1);
        assert_eq!(telemetry.readback_calls, 1);
        assert_eq!(telemetry.upload_calls, 0);
        assert_eq!(
            telemetry.dispatches as usize,
            graph.max_cycles * (graph.dispatches_per_cycle + 1),
        );
    }

    #[test]
    fn device_control_latches_energy_and_density_on_distinct_cycles() {
        let context = match WebGpuContext::request_blocking() {
            Ok(context) => context,
            Err(error) => {
                eprintln!("skipping resident latch test: {error}");
                return;
            }
        };
        let graph = build_tiny_macrocycle(
            &context,
            GxtbResidentConvergenceSettings {
                max_cycles: 10,
                energy_threshold: 1.0e-4,
                density_threshold: 2.0e-5,
            },
        );
        let energies = context
            .create_mutable_readback_storage(
                "resident latch energy sequence",
                &[[1.0_f32, 0.0], [1.00005, 0.0], [2.0, 0.0]],
            )
            .expect("create latch energy sequence");
        let states = context
            .create_mutable_readback_storage(
                "resident latch DIIS sequence",
                &[
                    TestDiisStateGpu {
                        cycle: 1,
                        history_len: 0,
                        head: 0,
                        flags: 0,
                        error_rmsd: 1.0,
                        reserved0: 0.0,
                        reserved1: 0.0,
                        reserved2: 0.0,
                    },
                    TestDiisStateGpu {
                        cycle: 2,
                        history_len: 0,
                        head: 0,
                        flags: 0,
                        error_rmsd: 1.0,
                        reserved0: 0.0,
                        reserved1: 0.0,
                        reserved2: 0.0,
                    },
                    TestDiisStateGpu {
                        cycle: 3,
                        history_len: 0,
                        head: 0,
                        flags: 0,
                        error_rmsd: 1.0e-6,
                        reserved0: 0.0,
                        reserved1: 0.0,
                        reserved2: 0.0,
                    },
                ],
            )
            .expect("create latch DIIS sequence");

        context.reset_telemetry();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident released convergence latch sequence"),
            });
        for cycle in 0..3u64 {
            encoder.copy_buffer_to_buffer(
                &energies,
                cycle * size_of::<[f32; 2]>() as u64,
                graph.control.total_energy(),
                0,
                size_of::<[f32; 2]>() as u64,
            );
            encoder.copy_buffer_to_buffer(
                &states,
                cycle * size_of::<TestDiisStateGpu>() as u64,
                graph.diis.state(),
                0,
                size_of::<TestDiisStateGpu>() as u64,
            );
            graph.control.encode_convergence(&context, &mut encoder);
        }
        let control = context
            .begin_readback_many(
                encoder,
                &[(
                    graph.control.control(),
                    size_of::<GxtbResidentScfControlGpu>(),
                )],
                "resident released convergence latch output",
            )
            .expect("begin latch readback")
            .wait_decode(|slices| {
                Ok(pod_vec_from_bytes::<GxtbResidentScfControlGpu>(
                    slices[0],
                    1,
                    "released convergence latch",
                )?[0])
            })
            .expect("finish latch readback");

        assert_eq!(control.flags, [0, 3, 1, 0]);
        assert_eq!(control.latch, [1, 1, 3, 0]);
        assert_close("latched current energy", control.energy[0], 2.0, 0.0);
        assert_close("latched previous energy", control.energy[2], 1.00005, 0.0);
        assert_close(
            "latched density residual",
            control.diagnostics[1],
            1.0e-6,
            0.0,
        );
        let telemetry = context.telemetry_snapshot();
        assert_eq!(telemetry.submissions, 1);
        assert_eq!(telemetry.dispatches, 3);
        assert_eq!(telemetry.hard_waits, 1);
        assert_eq!(telemetry.readback_calls, 1);
        assert_eq!(telemetry.upload_calls, 0);
    }

    #[test]
    fn device_control_propagates_external_error_and_stops() {
        let context = match WebGpuContext::request_blocking() {
            Ok(context) => context,
            Err(error) => {
                eprintln!("skipping resident error propagation test: {error}");
                return;
            }
        };
        let graph = build_tiny_macrocycle(&context, GxtbResidentConvergenceSettings::default());
        let energy = context
            .create_mutable_readback_storage("resident error energy", &[[1.0_f32, 0.0]])
            .expect("create error energy");
        let state = context
            .create_mutable_readback_storage(
                "resident error DIIS state",
                &[TestDiisStateGpu {
                    cycle: 1,
                    history_len: 0,
                    head: 0,
                    flags: 0,
                    error_rmsd: 0.0,
                    reserved0: 0.0,
                    reserved1: 0.0,
                    reserved2: 0.0,
                }],
            )
            .expect("create error DIIS state");
        let status = context
            .create_mutable_readback_storage("resident propagated error code", &[17_u32, 0, 0, 0])
            .expect("create propagated error code");

        context.reset_telemetry();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident propagated error control"),
            });
        encoder.copy_buffer_to_buffer(
            &energy,
            0,
            graph.control.total_energy(),
            0,
            size_of::<[f32; 2]>() as u64,
        );
        encoder.copy_buffer_to_buffer(
            &state,
            0,
            graph.diis.state(),
            0,
            size_of::<TestDiisStateGpu>() as u64,
        );
        encoder.copy_buffer_to_buffer(
            &status,
            0,
            graph.control.external_status(),
            0,
            4 * size_of::<u32>() as u64,
        );
        graph.control.encode_convergence(&context, &mut encoder);
        let control = context
            .begin_readback_many(
                encoder,
                &[(
                    graph.control.control(),
                    size_of::<GxtbResidentScfControlGpu>(),
                )],
                "resident propagated error output",
            )
            .expect("begin propagated-error readback")
            .wait_decode(|slices| {
                Ok(pod_vec_from_bytes::<GxtbResidentScfControlGpu>(
                    slices[0],
                    1,
                    "propagated error control",
                )?[0])
            })
            .expect("finish propagated-error readback");

        assert_eq!(control.flags, [0, 1, 0, 17]);
        assert_eq!(control.latch[2], 0);
        let telemetry = context.telemetry_snapshot();
        assert_eq!(telemetry.submissions, 1);
        assert_eq!(telemetry.dispatches, 1);
        assert_eq!(telemetry.hard_waits, 1);
        assert_eq!(telemetry.readback_calls, 1);
        assert_eq!(telemetry.upload_calls, 0);
    }
}
