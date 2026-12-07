use super::diis::ResidentFockDiisGraph;
use super::eigensolver::ScfSpectralResident;
use super::gxtb_kfock::{
    GxtbKfockCoefficientResident, GxtbKfockResident, GxtbKfockResidentCoefficientInputF32,
    GxtbKfockShellMetaF32,
};
use super::gxtb_mulliken::AtomMullikenStateGpu;
use super::gxtb_potential::GxtbPotentialResident;
use super::gxtb_resident_d4::GxtbResidentClassicalGraph;
use super::gxtb_resident_d4::GxtbResidentD4InputF32;
use super::gxtb_resident_fock::GxtbResidentDensityFockGraph;
use super::gxtb_resident_repulsion::GxtbResidentRepulsionInputF32;
use super::gxtb_scf::GxtbScfFockResident;
use super::stage_timing::GpuStageTimestampQueries;
use super::*;
use crate::error::{Error, Result};
#[cfg(test)]
use crate::scf::f32_native::GxtbMullikenInputF32;
use crate::scf::fock_diis::{
    FockDiisSettings, GxtbScfPolicy, GXTB_DEFAULT_DENSITY_CONVERGENCE,
    GXTB_DEFAULT_ENERGY_CONVERGENCE,
};
use bytemuck::{Pod, Zeroable};

// A scheduling hint controls only checkpoint spacing. A missed prediction
// continues through the complete unchanged SCF iteration budget.
fn resident_command_batch_cycles(trace: bool, restart: bool, previous: usize, n: usize) -> usize {
    if trace {
        1
    } else if restart && previous <= 2 {
        2
    } else if restart {
        3
    } else if n > 528 && (7..=12).contains(&previous) {
        previous.div_ceil(2)
    } else {
        4
    }
}

/// Zero-based SCF cycle covered by diagnostic stage timestamps.
fn resident_timed_cycle() -> usize {
    std::env::var("TB_DEBUG_WEBGPU_STAGE_TIMESTAMPS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .map_or(0, |cycle| cycle.saturating_sub(1))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn resident_command_batch_hint_preserves_full_budget() {
    for n in [34, 528, 529, 612, 1088] {
        for previous in [0, 1, 2, 7, 8, 9, 10, 11, 12, 13, 250, usize::MAX] {
            for restart in [false, true] {
                let batch = resident_command_batch_cycles(false, restart, previous, n);
                assert!((1..=6).contains(&batch));
                assert_eq!(resident_command_batch_cycles(true, restart, previous, n), 1);
                for budget in [1, 2, 7, 8, 9, 10, 11, 12, 13, 249, 250] {
                    let covered: Vec<_> = (0..budget)
                        .step_by(batch)
                        .flat_map(|first| first..(first + batch).min(budget))
                        .collect();
                    assert_eq!(covered, (0..budget).collect::<Vec<_>>());
                }
            }
        }
    }
    assert_eq!(resident_command_batch_cycles(false, false, 9, 1088), 5);
    assert_eq!(resident_command_batch_cycles(false, false, 9, 528), 4);
    assert_eq!(resident_command_batch_cycles(false, true, 2, 1088), 2);
}

#[derive(Clone, Copy)]
struct ResidentEnergyCheckpointLayout {
    n: usize,
    shell_count: usize,
    atom_count: usize,
}

/// A submitted scheduling checkpoint that the host has not joined yet.
enum ResidentCheckpointTicket {
    Control(ReadbackTicket),
    Fused(ReadbackTicket, ResidentEnergyCheckpointLayout),
}

const RESIDENT_EXTRA_ENERGY_SLOTS: usize = 4;
const RESIDENT_REPULSION_ENERGY_SLOT: usize = 0;
const RESIDENT_D4_ENERGY_SLOT: usize = 1;
const RESIDENT_FIELD_ENERGY_SLOT: usize = 2;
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

fn emit_resident_progress(callback: Option<&crate::scf::ScfProgressCallback>, control: GxtbResidentScfControlGpu, max_iterations: usize) {
    if let Some(callback) = callback {
        // These scalars already belong to the scheduling readback. Matrix
        // materialization and the terminal orbital certificate remain separate.
        callback.emit(crate::scf::ScfProgress {
            iteration: control.flags[1] as usize, max_iterations,
            electronic_temperature: 0.0,
            energy: f64::from(control.diagnostics[2]) + f64::from(control.diagnostics[3]),
            delta_e: f64::from(control.diagnostics[0]), density_rmsd: f64::from(control.diagnostics[1]),
            orbital_gradient: 0.0, status: crate::scf::ConvergenceStatus::NotConverged,
        });
    }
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

fn decode_resident_scf_diagnostics(
    control: GxtbResidentScfControlGpu,
    certificate: Option<TerminalCertificateGpu>,
    canonical_valid: bool,
    convergence: GxtbResidentConvergenceSettings,
    solve_generation: u64,
) -> crate::xtb::gxtb::GxtbResidentScfDiagnostics {
    use crate::xtb::gxtb::{GxtbResidentScfDiagnostics, GxtbTerminalScfDiagnostics, ScfMetricCheck};
    let check = |value: f32, limit: f32, unit, norm| ScfMetricCheck {
        value: f64::from(value), limit: f64::from(limit),
        passed: value.is_finite() && value >= 0.0 && value <= limit, unit, norm,
    };
    let terminal = certificate.filter(|c| c.flags[0] != 0).map(|c| {
        GxtbTerminalScfDiagnostics {
            corrections: c.flags[1] as usize,
            passed: c.flags[3] == 0 && c.residuals[1].is_finite() && c.residuals[1] >= 0.0
                && c.residuals[1] <= TerminalRefinementGraph::RESIDUAL_LIMIT
                && (c.flags[1] == 0 || (c.quality[0].is_finite()
                    && c.quality[0] >= 0.0 && c.quality[0] <= 1e-6
                    && c.quality[3].is_finite() && c.quality[3] >= 0.0 && c.quality[3] <= 5e-5)),
            stationarity: check(c.residuals[1], TerminalRefinementGraph::RESIDUAL_LIMIT,
                "hartree", "maximum AO-row occupation-block 2-norm of S C H_off"),
            metric: (c.flags[1] > 0).then(|| check(c.quality[0], 1e-6,
                "dimensionless", "maximum absolute entry of C^T S C - I")),
            electron_count: (c.flags[1] > 0).then(|| check(c.quality[3], 5e-5,
                "electrons", "absolute electron-count error")),
            canonical_residual: canonical_valid.then(|| check(c.residuals[2], 2e-5,
                "hartree", "maximum absolute entry of F C - S C epsilon")),
        }
    });
    GxtbResidentScfDiagnostics {
        solve_generation, macrocycle: control.flags[1] as usize,
        converged: control.flags[2] != 0 && control.flags[3] == 0,
        input_fock_rms: f64::from(control.diagnostics[1]),
        input_fock_rms_limit: f64::from(convergence.density_threshold),
        input_fock_rms_below_limit: control.diagnostics[1].is_finite()
            && control.diagnostics[1] < convergence.density_threshold,
        historical_fock_passed: control.latch[1] != 0,
        historical_energy_passed: control.latch[0] != 0,
        energy_limit_hartree: f64::from(convergence.energy_threshold),
        terminal,
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn resident_diagnostics_distinguish_latched_and_unevaluated_checks() {
    let mut control = GxtbResidentScfControlGpu::zeroed();
    control.flags = [0, 4, 1, 0];
    control.latch = [1, 1, 4, 0];
    control.diagnostics[1] = 3e-5;
    let settings = GxtbResidentConvergenceSettings::default();
    let mut certificate = TerminalCertificateGpu::zeroed();
    let decode = |c, canonical| decode_resident_scf_diagnostics(
        control, c, canonical, settings, 7);
    let absent = decode(None, false);
    assert_eq!(absent.solve_generation, 7);
    assert!(absent.historical_fock_passed);
    assert!(!absent.input_fock_rms_below_limit);
    assert!(absent.terminal.is_none());
    assert!(decode(Some(certificate), false).terminal.is_none());
    certificate.flags[0] = 1;
    certificate.residuals[1] = 1e-6;
    let initial = decode(Some(certificate), false).terminal.unwrap();
    assert!(initial.passed);
    assert!(initial.metric.is_none() && initial.electron_count.is_none());
    assert!(initial.canonical_residual.is_none());
    certificate.flags[1] = 1;
    certificate.flags[3] = 2;
    certificate.quality[0] = 2e-6;
    let corrected = decode(Some(certificate), false).terminal.unwrap();
    assert!(!corrected.passed && !corrected.metric.unwrap().passed);
    assert!(corrected.electron_count.is_some());
    assert!(decode(Some(certificate), true).terminal.unwrap().canonical_residual.is_some());
    certificate.flags[3] = 0;
    certificate.quality[0] = 0.0;
    for residual in [-1.0, f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
        certificate.residuals[1] = residual;
        let invalid = decode(Some(certificate), false).terminal.unwrap();
        assert!(!invalid.passed && !invalid.stationarity.passed);
    }
}

struct GxtbResidentScfControl {
    _energy_params: wgpu::Buffer,
    _potential_energy_params: wgpu::Buffer,
    _control_params: wgpu::Buffer,
    control_params: GxtbResidentControlParamsGpu,
    extra_energy: wgpu::Buffer,
    external_status: wgpu::Buffer,
    potential_energy: wgpu::Buffer,
    total_energy: wgpu::Buffer,
    control: wgpu::Buffer,
    initial_control: wgpu::Buffer,
    potential_pipeline: wgpu::ComputePipeline,
    potential_bind_group: wgpu::BindGroup,
    /// Shell block pairs of the potential-energy reduction.
    potential_groups: [u32; 3],
    _energy_partials: wgpu::Buffer,
    /// Tr(P H0) partials over AO-square element groups, then the single-group
    /// total-energy fold.
    energy_stages: [super::resident_dispatch::ResidentDispatch; 2],
    control_pipeline: wgpu::ComputePipeline,
    control_bind_group: wgpu::BindGroup,
}

impl GxtbResidentScfControl {
    #[allow(clippy::too_many_arguments)]
    fn new(
        context: &WebGpuContext,
        potential: &GxtbPotentialResident,
        fock: &GxtbScfFockResident,
        density: &wgpu::Buffer,
        density_beta: Option<&wgpu::Buffer>,
        shell_state: &wgpu::Buffer,
        atom_state: &wgpu::Buffer,
        exchange_energy: &wgpu::Buffer,
        extra_energy: &wgpu::Buffer,
        diis_state: &wgpu::Buffer,
        indirect_dispatches: &wgpu::Buffer,
        dispatches_per_cycle: usize,
        settings: GxtbResidentConvergenceSettings,
        eigensolve_states: [&wgpu::Buffer; 2],
        occupied_force: bool,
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
            )? | (u32::from(fock.nspin > 1) << 8),
            reserved0: 0,
        };
        let mut offsets1 = potential.fused_shell_offsets1;
        offsets1[3] = u32::from(potential.has_spin);
        let potential_energy_params = GxtbResidentPotentialEnergyParamsGpu {
            counts: [
                to_u32(potential.shell_count, "resident energy shell count")?,
                to_u32(potential.atom_count, "resident energy atom count")?,
                u32::from(potential.has_third),
                0, // Opaque zero mask preserves compensated-sum rounding.
            ],
            offsets0: potential.fused_shell_offsets0,
            offsets1,
            switch_values: potential.first_order_switch,
        };
        let control_params = GxtbResidentControlParamsGpu {
            limits: [
                to_u32(settings.max_cycles, "resident SCF maximum cycle count")?,
                to_u32(
                    fock.nspin * fock.n * fock.n,
                    "resident Fock vector length",
                )?,
                to_u32(
                    dispatches_per_cycle,
                    "resident SCF indirect dispatches per cycle",
                )?,
                0,
            ],
            thresholds: [
                settings.energy_threshold,
                settings.density_threshold,
                Self::occupied_force_threshold(occupied_force),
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
        let potential_groups = Self::potential_energy_groups(potential.shell_count)?;
        let potential_energy = context.create_mutable_readback_storage(
            "resident SCF potential energy partials",
            &vec![[0.0_f32; 2]; Self::potential_energy_partial_count(potential.shell_count)],
        )?;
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
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: potential.aes_scalar_output.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: fock.atom_buffer.as_entire_binding(),
                    },
                ],
            });

        let energy_partials = context.create_output::<[f32; 2]>(
            "resident SCF Tr(P H0) partials",
            Self::energy_partial_count(fock.n)?,
        )?;
        let density_beta = density_beta.unwrap_or(density);
        let energy_stages = [
            super::resident_dispatch::resident_dispatch(
                context,
                "resident SCF Tr(P H0) partials",
                "gxtb_resident_total_energy_partial_main",
                &[(0, &energy_params), (1, &control), (2, density), (3, &fock._h0_buffer),
                  (8, density_beta), (9, &energy_partials)],
                Self::energy_partial_groups(fock.n)?,
            )?,
            super::resident_dispatch::resident_dispatch(
                context,
                "resident SCF total energy reduction",
                "gxtb_resident_total_energy_reduce_main",
                &[(0, &energy_params), (1, &control), (4, &potential_energy),
                  (5, exchange_energy), (6, extra_energy), (7, &total_energy),
                  (9, &energy_partials)],
                [1, 1, 1],
            )?,
        ];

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
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: eigensolve_states[0].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: eigensolve_states[1].as_entire_binding(),
                    },
                ],
            });

        Ok(Self {
            _energy_params: energy_params,
            _potential_energy_params: potential_energy_params_buffer,
            _control_params: control_params_buffer,
            control_params,
            extra_energy: extra_energy.clone(),
            external_status,
            potential_energy,
            total_energy,
            control,
            initial_control: context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("resident initial SCF control"),
                contents: bytemuck::bytes_of(&initial_control),
                usage: wgpu::BufferUsages::COPY_SRC,
            }),
            potential_pipeline,
            potential_bind_group,
            potential_groups,
            _energy_partials: energy_partials,
            energy_stages,
            control_pipeline,
            control_bind_group,
        })
    }

    /// AO-square elements per Tr(P H0) group (`ELEMENTS_PER_GROUP` in WGSL).
    const ENERGY_ELEMENTS_PER_GROUP: usize = 4096;

    fn energy_partial_count(n: usize) -> Result<usize> {
        n.checked_mul(n)
            .map(|square| square.div_ceil(Self::ENERGY_ELEMENTS_PER_GROUP).max(1))
            .ok_or_else(|| Error::InvalidInput("resident energy AO square overflows".into()))
    }

    fn energy_partial_groups(n: usize) -> Result<[u32; 3]> {
        Ok(linear_workgroups_2d(to_u32(
            Self::energy_partial_count(n)?,
            "resident energy partial groups",
        )?))
    }

    /// Shells per potential-energy block (target and source); matches the
    /// workgroup size of gxtb_resident_potential_energy_reduce_main.
    const POTENTIAL_SHELLS_PER_GROUP: usize = 256;

    fn potential_energy_partial_count(shell_count: usize) -> usize {
        shell_count.div_ceil(Self::POTENTIAL_SHELLS_PER_GROUP).pow(2).max(1)
    }

    fn potential_energy_groups(shell_count: usize) -> Result<[u32; 3]> {
        let blocks = to_u32(
            shell_count.div_ceil(Self::POTENTIAL_SHELLS_PER_GROUP).max(1),
            "resident potential-energy shell blocks",
        )?;
        Ok([blocks, blocks, 1])
    }

    /// Force runs accept a cycle only once the device occupied stationarity
    /// residual is at most this bound (the CPU molecular force gate).
    fn occupied_force_threshold(occupied_force: bool) -> f32 {
        if occupied_force { 1e-6 } else { 0.0 }
    }

    fn set_occupied_force(&mut self, context: &WebGpuContext, occupied_force: bool) {
        let target = Self::occupied_force_threshold(occupied_force);
        if self.control_params.thresholds[2] != target {
            self.control_params.thresholds[2] = target;
            context.write_buffer(&self._control_params, 0, bytemuck::bytes_of(&self.control_params));
        }
    }

    fn append_reduction_dispatches(
        n: usize,
        shell_count: usize,
        target: &mut Vec<ResidentDispatchIndirectArgs>,
    ) -> Result<()> {
        target.push(Self::potential_energy_groups(shell_count)?.into());
        target.push(Self::energy_partial_groups(n)?.into());
        target.push([1, 1, 1].into());
        Ok(())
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
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident SCF energy reductions"),
            ..Default::default()
        });
        self.encode_reductions_in_pass(context, &mut pass, cursor);
    }

    fn encode_reductions_in_pass(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        pass.set_pipeline(&self.potential_pipeline);
        pass.set_bind_group(0, &self.potential_bind_group, &[]);
        cursor.dispatch(pass, self.potential_groups);
        context.telemetry.record_dispatch();
        for stage in &self.energy_stages {
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &stage.bind_group, &[]);
            cursor.dispatch(pass, stage.workgroups);
            context.telemetry.record_dispatch();
        }
    }

    #[cfg(test)]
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

    #[cfg(test)]
    fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.encode_reductions(context, encoder);
        self.encode_convergence(context, encoder);
    }

    fn extra_energy(&self) -> &wgpu::Buffer {
        &self.extra_energy
    }

    #[cfg(test)]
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TerminalParamsGpu {
    counts: [u32; 4],
    thresholds: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
struct TerminalCertificateGpu {
    flags: [u32; 4],
    residuals: [f32; 4],
    quality: [f32; 4],
}

pub(super) struct TerminalRefinementGraph {
    params: [wgpu::Buffer; 2],
    state: wgpu::Buffer,
    secant: wgpu::Buffer,
    orbital_frame: Option<wgpu::Buffer>,
    partials: wgpu::Buffer,
    template: wgpu::Buffer,
    work: wgpu::Buffer,
    dispatches: usize,
    eigenvalues: wgpu::Buffer,
    shape: [usize; 2],
    max_steps: usize,
    multisecant: bool,
    schedule: Vec<ResidentDispatchIndirectArgs>,
}

impl TerminalRefinementGraph {
    const MAX_STEPS: usize = 4;
    // Four history slots learn multiple response modes. Actual corrections
    // stop on device as soon as the unchanged physical gate passes.
    const MAX_PERIODIC_STEPS: usize = 16;
    // Each occupation-block AO-row 2-norm of S C H_off is invariant under
    // within-block rotations and bounds every corresponding output component.
    // Reserve rounding margin below the independent full AO residual gate.
    const RESIDUAL_LIMIT: f32 = 1.8e-5;
    fn new(
        context: &WebGpuContext,
        n: usize,
        occupied: usize,
        eigenvalues: &wgpu::Buffer,
        schedule: &[ResidentDispatchIndirectArgs],
        max_steps: usize,
        multisecant: bool,
    ) -> Result<Self> {
        let matrix_tiles = n.div_ceil(16);
        let full_tiles = matrix_tiles.pow(2);
        let params = [
            context.create_uniform(
                "terminal compact stationarity params",
                &TerminalParamsGpu {
                    counts: [
                        full_tiles as u32,
                        schedule.len() as u32,
                        max_steps as u32,
                        0,
                    ],
                    thresholds: [Self::RESIDUAL_LIMIT, 2e-5, occupied as f32, 0.0],
                },
            ),
            context.create_uniform(
                "terminal corrected-state params",
                &TerminalParamsGpu {
                    counts: [
                        full_tiles as u32,
                        schedule.len() as u32,
                        max_steps as u32,
                        0,
                    ],
                    thresholds: [Self::RESIDUAL_LIMIT, 2e-5, occupied as f32, 1.0],
                },
            ),
        ];
        Ok(Self {
            params,
            state: context.create_mutable_readback_storage(
                "terminal certificate",
                &[TerminalCertificateGpu::zeroed()],
            )?,
            secant: if multisecant {
                context.create_output::<f32>("terminal multisecant history",
                    ScfSpectralResident::multisecant_state_len(n)?)?
            } else {
                context.create_mutable_readback_storage("terminal scalar secant state",
                    &[[1.0_f32, 0.0, 0.0, 0.0]])?
            },
            orbital_frame: if multisecant {
                Some(context.create_output::<f32>("terminal orthonormal Q", n * n)?)
            } else { None },
            partials: context
                .create_output::<f32>("terminal residual and invariant tiles", 4 * full_tiles)?,
            template: context.create_storage("terminal immutable dispatch template", schedule)?,
            work: context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("terminal guarded dispatches"),
                contents: bytemuck::cast_slice(schedule),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_SRC,
            }),
            dispatches: schedule.len(),
            eigenvalues: eigenvalues.clone(),
            shape: [n, occupied],
            max_steps,
            multisecant,
            schedule: schedule.to_vec(),
        })
    }
    fn rebind(
        &mut self,
        n: usize,
        occupied: usize,
        eigenvalues: &wgpu::Buffer,
        schedule: &[ResidentDispatchIndirectArgs],
        max_steps: usize,
        multisecant: bool,
    ) -> bool {
        if self.multisecant != multisecant || self.max_steps != max_steps
            || self.shape != [n, occupied]
            || bytemuck::cast_slice::<_, u8>(&self.schedule)
                != bytemuck::cast_slice::<_, u8>(schedule)
        {
            return false;
        }
        self.eigenvalues = eigenvalues.clone();
        true
    }
    fn dispatch(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        control: &GxtbResidentScfControl,
        entry: &str,
        phase: usize,
    ) -> Result<()> {
        let mut entries = vec![
            (0, &self.params[phase]),
            (1, control.control()),
            (2, &self.state),
        ];
        if entry == "spectral_terminal_accept_main" {
            entries.extend([(6, control.total_energy()), (7, &self.eigenvalues)]);
        } else {
            if entry == "spectral_terminal_check_main" {
                entries.push((3, &self.partials));
            }
            entries.extend([(4, &self.template), (5, &self.work)]);
        }
        if entry != "spectral_terminal_check_main" {
            entries.push((8, &self.secant));
        }
        context.encode_dispatch(encoder, find_kernel(entry)?, &entries, [1, 1, 1]);
        Ok(())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn terminal_certificate_obeys_failure_exhaustion_and_generation_reset() {
    let context = WebGpuContext::request_blocking().expect("native GPU required");
    let schedule = [[2, 3, 1].into(), [4, 5, 1].into()];
    let levels = context
        .create_mutable_storage(
            "certificate levels test",
            &(0..17).map(|i| i as f32).collect::<Vec<_>>(),
        )
        .unwrap();
    let terminal = TerminalRefinementGraph::new(
        &context,
        17,
        6,
        &levels,
        &schedule,
        TerminalRefinementGraph::MAX_STEPS,
        false,
    )
    .unwrap();
    let control = context
        .create_mutable_readback_storage(
            "certificate control test",
            &[GxtbResidentScfControlGpu::zeroed()],
        )
        .unwrap();
    let energy = context
        .create_storage("certificate energy test", &[[1.0_f32, 0.0]])
        .unwrap();
    for case in 0..8 {
        let mut eigenvalues: Vec<f32> = (0..17).map(|i| i as f32).collect();
        if case == 7 {
            eigenvalues[0] = 99.0;
        }
        context.write_buffer(&levels, 0, bytemuck::cast_slice(&eigenvalues));
        let enabled = case != 0;
        let initial = GxtbResidentScfControlGpu {
            flags: [0, 7, u32::from(enabled), if enabled { 0 } else { 4 }],
            energy: [1.0, 0.0, 1.0, 0.0],
            ..GxtbResidentScfControlGpu::zeroed()
        };
        context.write_buffer(&control, 0, bytemuck::bytes_of(&initial));
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        context.encode_dispatch(
            &mut encoder,
            find_kernel("spectral_terminal_start_main").unwrap(),
            &[
                (0, &terminal.params[0]),
                (1, &control),
                (2, &terminal.state),
                (4, &terminal.template),
                (5, &terminal.work),
                (8, &terminal.secant),
            ],
            [1, 1, 1],
        );
        context.queue.submit([encoder.finish()]);
        let check = |phase: usize, value: f32, metric: f32, population: f32| {
            context.write_buffer(
                &terminal.partials,
                0,
                bytemuck::cast_slice(&[[value * value, metric, population, 0.0]; 4]),
            );
            let mut encoder = context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            context.encode_dispatch(
                &mut encoder,
                find_kernel("spectral_terminal_check_main").unwrap(),
                &[
                    (0, &terminal.params[phase]),
                    (1, &control),
                    (2, &terminal.state),
                    (3, &terminal.partials),
                    (4, &terminal.template),
                    (5, &terminal.work),
                ],
                [1, 1, 1],
            );
            context.queue.submit([encoder.finish()]);
        };
        match case {
            0 => {}
            1 => check(0, 1e-7, 0.0, 0.0),
            2 => {
                check(0, 1e-3, 0.0, 0.0);
                check(1, 1e-7, 1e-8, 3.0);
            }
            3 => {
                check(0, 1e-3, 0.0, 0.0);
                for _ in 0..4 {
                    check(1, 1e-3, 1e-8, 3.0);
                }
            }
            4 => check(0, f32::NAN, 0.0, 0.0),
            5 => {
                check(0, 1e-3, 0.0, 0.0);
                check(1, 1e-7, 0.1, 3.0);
            }
            6 => {
                check(0, 1e-3, 0.0, 0.0);
                check(1, 1e-7, 1e-8, 0.0);
            }
            7 => check(0, 1e-7, 0.0, 0.0),
            _ => unreachable!(),
        }
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        context.encode_dispatch(
            &mut encoder,
            find_kernel("spectral_terminal_accept_main").unwrap(),
            &[
                (0, &terminal.params[1]),
                (1, &control),
                (2, &terminal.state),
                (6, &energy),
                (7, &levels),
                (8, &terminal.secant),
            ],
            [1, 1, 1],
        );
        let (state, result, work) = context
            .begin_readback_many(
                encoder,
                &[
                    (&terminal.state, size_of::<TerminalCertificateGpu>()),
                    (&control, 64),
                    (&terminal.work, 24),
                ],
                "certificate state test",
            )
            .unwrap()
            .wait_decode(|b| {
                Ok((
                    pod_slice_from_bytes::<TerminalCertificateGpu>(b[0], 1, "certificate")?[0],
                    pod_slice_from_bytes::<GxtbResidentScfControlGpu>(b[1], 1, "control")?[0],
                    pod_vec_from_bytes::<u32>(b[2], 6, "work")?,
                ))
            })
            .unwrap();
        assert!(work.iter().all(|&v| v == 0), "case={case}");
        assert_eq!(result.flags[0], 0);
        assert_eq!(
            result.flags[1], 7,
            "refinement must not forge macrocycle counts"
        );
        if case == 0 {
            assert_eq!(result.flags, initial.flags);
        } else if matches!(case, 3..=7) {
            assert_eq!(result.flags[2], 0);
            assert_eq!(result.flags[3], 5);
        } else {
            assert_eq!(result.flags[2], 1);
            assert_eq!(result.flags[3], 0);
        }
        assert_eq!(
            state.flags[1],
            match case {
                2 | 5 | 6 => 1,
                3 => 4,
                _ => 0,
            }
        );
    }
}

/// Geometry-static inputs required to compose one canonical restricted g-xTB
/// macrocycle entirely from resident WebGPU buffers.
#[derive(Debug, Clone, Copy)]
pub(super) struct GxtbResidentCanonicalMacrocycleInput<'a> {
    pub(super) orthogonalizer: &'a wgpu::Buffer,
    pub(super) orthogonalizer_status: &'a wgpu::Buffer,
    pub(super) electron_counts: [f32; 2],
    pub(super) max_jacobi_sweeps: usize,
    pub(super) jacobi_tolerance: f32,
    pub(super) mulliken: super::super::GxtbMullikenReferenceF32<'a>,
    pub(super) shell_meta: &'a [GxtbKfockShellMetaF32],
    pub(super) atom_count: usize,
    pub(super) max_local_shells: usize,
    pub(super) kfock_coefficients: GxtbKfockResidentCoefficientInputF32<'a>,
    pub(super) convergence: GxtbResidentConvergenceSettings,
    pub(super) force_stationarity: bool,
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
pub(super) struct GxtbResidentCanonicalMacrocycle {
    force_stationarity: bool,
    occupied: Option<super::occupied::OccupiedGraph>,
    n: usize,
    nspin: usize,
    square: usize,
    potential_signature: u64,
    fock_signature: u64,
    diis: ResidentFockDiisGraph,
    spectral: ScfSpectralResident,
    density_fock: GxtbResidentDensityFockGraph,
    kfock_coefficients: GxtbKfockCoefficientResident,
    kfock: GxtbKfockResident,
    handoff_pipeline: wgpu::ComputePipeline,
    beta_unpack_bind_group: Option<wgpu::BindGroup>,
    handoff_bind_group: wgpu::BindGroup,
    control: GxtbResidentScfControl,
    indirect_dispatches: wgpu::Buffer,
    cycle_dispatch_template: wgpu::Buffer,
    dispatches_per_cycle: usize,
    max_cycles: usize,
    convergence: GxtbResidentConvergenceSettings,
    electron_counts: [f32; 2],
    max_jacobi_sweeps: usize,
    jacobi_tolerance: f32,
    has_d4: bool,
    classical: Option<GxtbResidentClassicalGraph>,
    terminal: Option<TerminalRefinementGraph>,
    canonical_orbitals_valid: bool,
    warm_basis_valid: bool,
    nuclear_response: Option<super::gxtb_resident_response::ResidentNuclearResponse>,
}

impl GxtbResidentCanonicalMacrocycle {
    #[cfg(test)]
    pub(super) fn new_with_repulsion(
        context: &WebGpuContext,
        input: GxtbResidentCanonicalMacrocycleInput<'_>,
        repulsion: Option<GxtbResidentRepulsionInputF32<'_>>,
    ) -> Result<Self> {
        Self::new_with_physics(context, input, repulsion, None, None)
    }

    pub(super) fn new_with_physics(
        context: &WebGpuContext,
        input: GxtbResidentCanonicalMacrocycleInput<'_>,
        repulsion: Option<GxtbResidentRepulsionInputF32<'_>>,
        d4: Option<GxtbResidentD4InputF32<'_>>,
        external_field: Option<[f32; 3]>,
    ) -> Result<Self> {
        let n = input.mulliken.ao_to_shell.len();
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput(
                "resident canonical macrocycle AO-square overflows usize".to_string(),
            )
        })?;
        if n == 0
            || n > super::block_jacobi::MAX_BLOCK_JACOBI_N
            || input.orthogonalizer.size() != (square * size_of::<f32>()) as u64
            || input.orthogonalizer_status.size() != (2 * size_of::<u32>()) as u64
            || input.mulliken.ao_to_atom.len() != n
            || input.shell_meta.len() != input.mulliken.reference_shell.len()
            || input.atom_count != input.mulliken.reference_atom.len()
            || input.max_local_shells == 0
            || input.convergence.max_cycles == 0
            || !input.convergence.energy_threshold.is_finite()
            || input.convergence.energy_threshold <= 0.0
            || !input.convergence.density_threshold.is_finite()
            || input.convergence.density_threshold <= 0.0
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
        let nspin = fock.nspin;
        if fock.n != n
            || !matches!(nspin, 1 | 2)
            || fock.shell_count != input.shell_meta.len()
            || fock.atom_count != input.atom_count
            || potential.shell_count != fock.shell_count
            || potential.atom_count != fock.atom_count
            || potential.has_spin != (nspin == 2)
        {
            return Err(Error::InvalidInput(
                "resident canonical macrocycle requires matching potential and Fock resources"
                    .to_string(),
            ));
        }
        let orbital_state_bytes = square
            .checked_mul(2 * nspin * size_of::<f32>())
            .ok_or_else(|| {
                Error::InvalidInput("resident orbital staging extent overflows usize".into())
            })?;
        context.ensure_readback_staging_capacity(
            orbital_state_bytes,
            "resident orbital state staging",
        );

        let settings = FockDiisSettings::from_policy(&GxtbScfPolicy::production_defaults());
        let cached_diis = context
            .resident_fock_diis
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        let diis = if nspin == 1 {
            match cached_diis.filter(|graph| graph.matches_symmetric(n, &settings)) {
                Some(graph) => graph,
                None => {
                    let raw_fock =
                        context.create_output::<f32>("resident canonical raw Fock", square)?;
                    ResidentFockDiisGraph::new_symmetric_with_current(
                        context, &raw_fock, n, settings,
                    )?
                }
            }
        } else {
            let vector_len = square.checked_mul(2).ok_or_else(|| {
                Error::InvalidInput("resident unrestricted DIIS vector overflows usize".into())
            })?;
            match cached_diis.filter(|graph| graph.matches(vector_len, &settings)) {
                Some(graph) => graph,
                None => {
                    let raw_fock = context
                        .create_output::<f32>("resident canonical unrestricted raw Fock", vector_len)?;
                    ResidentFockDiisGraph::new_with_current(
                        context,
                        &raw_fock,
                        vector_len,
                        settings,
                    )?
                }
            }
        };
        let beta_fock_input = (nspin == 2)
            .then(|| context.create_output::<f32>("resident canonical beta Fock input", square))
            .transpose()?;
        let spectral_fock_buffers = if let Some(beta_fock) = beta_fock_input.as_ref() {
            vec![diis.current_fock(), beta_fock]
        } else {
            vec![diis.current_fock()]
        };
        // Molecular forces and production resident SCF runs require the
        // same physical metric repair as periodic and large-system execution.
        let metric_repair_required = input.force_stationarity
            || n > 32
            || ScfSpectralResident::precision_aware_dimension(n)
            || potential.periodic_aes.is_some();
        let mut cached_spectral = context
            .spectral_resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        let mut spectral = if cached_spectral.as_mut().is_some_and(|graph| {
            graph.precision_reconditioned() == metric_repair_required
                && graph.rebind_device_buffers(
                    &spectral_fock_buffers,
                    input.orthogonalizer,
                    input.electron_counts,
                    nspin,
                    n,
                    input.max_jacobi_sweeps,
                    input.jacobi_tolerance,
                )
        }) {
            cached_spectral.expect("validated spectral workspace")
        } else {
            ScfSpectralResident::new_with_device_buffers(
                context,
                &spectral_fock_buffers,
                input.orthogonalizer,
                input.electron_counts,
                nspin,
                n,
                input.max_jacobi_sweeps,
                input.jacobi_tolerance,
            )?
        };
        if metric_repair_required {
            spectral.enable_metric_repair(context, &fock.overlap_buffer)?;
        }
        // Warm SCF eigensolves stop at a fraction of the current DIIS residual.
        // Periodic AES states end in a terminal certificate that needs tight
        // eigensolves, so they keep the fixed tolerance.
        if potential.periodic_aes.is_none() {
            spectral.bind_adaptive_residual(context, diis.state())?;
        }
        // Late closed-shell cycles rotate the occupied subspace with GEMMs.
        spectral.prepare_occupied_update(context)?;
        let density = spectral.density(0).ok_or_else(|| {
            Error::InvalidInput(
                "resident canonical macrocycle spectral density is absent".to_string(),
            )
        })?;
        let density_beta = spectral.density(1);
        let extra_energy = context.create_mutable_readback_storage(
            "resident SCF extra energy",
            &[[0.0_f32; 2]; RESIDENT_EXTRA_ENERGY_SLOTS],
        )?;
        let density_fock = GxtbResidentDensityFockGraph::new_with_density_and_physics(
            context,
            potential,
            fock,
            density,
            density_beta,
            input.mulliken,
            repulsion,
            d4,
            &extra_energy,
            RESIDENT_REPULSION_ENERGY_SLOT,
            RESIDENT_D4_ENERGY_SLOT,
            external_field.map(|field| (field, RESIDENT_FIELD_ENERGY_SLOT)),
        )?;
        let kfock = GxtbKfockResident::new_with_spin_buffers(
            context,
            fock.alpha_fock(),
            (nspin == 2).then(|| fock.beta_fock()),
            density,
            density_beta,
            &fock.overlap_buffer,
            input.shell_meta,
            input.mulliken.ao_to_shell,
            input.atom_count,
            input.max_local_shells,
            n,
            Some(input.kfock_coefficients.pair_prefactor),
            fock.kfock_overlap_tiles.clone(),
        )?;
        let kfock_coefficients = kfock.prepare_resident_coefficients(
            context,
            density_fock.mulliken().shell_state(),
            input.kfock_coefficients,
        )?;

        let occupied = if nspin == 1 && input.force_stationarity && potential.periodic_aes.is_none() {
            Some(super::occupied::OccupiedGraph::new(
                context,
                n,
                input.electron_counts[0] as usize,
                spectral.coefficients(0).unwrap(),
                diis.current_fock(),
                &fock.overlap_buffer,
                diis.state(),
                input.convergence.density_threshold,
            )?)
        } else {
            None
        };

        let fock_groups = linear_workgroups_2d(div_ceil(to_u32(square, "SCF Fock extent")?, 64));
        let mut cycle_dispatches = Vec::with_capacity(if nspin == 2 { 48 } else { 30 });
        diis.append_dispatches(&mut cycle_dispatches);
        if nspin == 2 {
            cycle_dispatches.push(fock_groups.into());
        }
        spectral.append_dispatches(&mut cycle_dispatches)?;
        density_fock.append_dispatches(fock, &mut cycle_dispatches)?;
        kfock_coefficients.append_dispatches(&mut cycle_dispatches);
        kfock.append_dispatches(&mut cycle_dispatches);
        cycle_dispatches.push(fock_groups.into());
        GxtbResidentScfControl::append_reduction_dispatches(
            n,
            potential.shell_count,
            &mut cycle_dispatches,
        )?;
        // Force runs measure occupied stationarity every cycle; the control
        // accepts a cycle only once it meets the force bound.
        if let Some(graph) = &occupied {
            graph.append_dispatches(&mut cycle_dispatches);
        }
        let cycle_dispatch_template =
            context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("resident SCF immutable dispatch template"),
                contents: bytemuck::cast_slice(&cycle_dispatches),
                usage: wgpu::BufferUsages::COPY_SRC,
            });
        let dispatches_per_cycle = cycle_dispatches.len();
        let max_cycles = input.convergence.max_cycles;
        let indirect_dispatches = context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("resident SCF reusable indirect dispatches"),
            contents: bytemuck::cast_slice(&cycle_dispatches),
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
            density_beta,
            density_fock.mulliken().shell_state(),
            density_fock.mulliken().atom_state(),
            kfock.energy(),
            &extra_energy,
            diis.state(),
            &indirect_dispatches,
            dispatches_per_cycle,
            input.convergence,
            [
                spectral.decomposition_state(0).expect("primary spectral channel"),
                spectral
                    .decomposition_state(1)
                    .or_else(|| spectral.decomposition_state(0))
                    .expect("primary spectral channel"),
            ],
            occupied.is_some(),
        )?;
        spectral.bind_occupied_update(
            context,
            diis.state(),
            control.control(),
            [input.convergence.energy_threshold, input.convergence.density_threshold],
        )?;
        let handoff_pipeline = context.pipeline(find_kernel("gxtb_resident_scf_handoff_main")?);
        let spectral_state_0 = spectral
            .decomposition_state(0)
            .expect("primary spectral channel");
        let spectral_state_1 = spectral.decomposition_state(1).unwrap_or(spectral_state_0);
        let complete_fock_beta = kfock
            .complete_fock_beta()
            .unwrap_or_else(|| kfock.complete_fock());
        let beta_unpack_bind_group = beta_fock_input.as_ref().map(|beta_fock| {
            context
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("resident SCF post-DIIS beta Fock unpack"),
                    layout: &handoff_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: diis.current_fock().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: beta_fock.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: spectral_state_0.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: control.external_status.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: input.orthogonalizer_status.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: kfock.complete_fock().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: spectral_state_1.as_entire_binding(),
                        },
                    ],
                })
        });
        let handoff_bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resident SCF next-cycle handoff"),
                layout: &handoff_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: kfock.complete_fock().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: diis.current_fock().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: spectral_state_0.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: control.external_status.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: input.orthogonalizer_status.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: complete_fock_beta.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: spectral_state_1.as_entire_binding(),
                    },
                ],
            });

        // Molecular SCF accepts on the CPU rule alone; only periodic AES
        // states retain the certified multisecant terminal refinement.
        let terminal = if nspin == 1 && potential.periodic_aes.is_some() && occupied.is_none() {
            let matrix = [div_ceil(n as u32, 16), div_ceil(n as u32, 16), 1];
            let occupied = input.electron_counts[0].ceil() as u32;
            let compact_dispatches = ScfSpectralResident::terminal_ov_dispatches(n as u32, occupied);
            let square_groups = linear_workgroups_2d(div_ceil(square as u32, 64));
            let multisecant = potential.periodic_aes.is_some();
            // The initial certificate always uses the same four stages.
            // The remaining slots are enabled only if device stationarity fails.
            let mut stages = compact_dispatches
                .map(ResidentDispatchIndirectArgs::from).to_vec();
            stages.extend(
                [
                    matrix,
                    matrix,
                    [div_ceil(square as u32, 256), 1, 1],
                    [1, 1, 1],
                    square_groups,
                    matrix,
                    matrix,
                    matrix,
                    matrix,
                ]
                .map(ResidentDispatchIndirectArgs::from),
            );
            if multisecant {
                stages.extend(
                    [
                        matrix,
                        matrix,
                        matrix,
                        matrix,
                        square_groups,
                        matrix,
                        matrix,
                        matrix,
                        square_groups,
                        matrix,
                        square_groups,
                    ]
                    .map(ResidentDispatchIndirectArgs::from),
                );
            }
            stages.push(matrix.into()); // density from the final physical C
            density_fock.append_dispatches(fock, &mut stages)?;
            kfock_coefficients.append_dispatches(&mut stages);
            kfock.append_dispatches(&mut stages);
            stages.push(square_groups.into()); // guarded Fock handoff
            GxtbResidentScfControl::append_reduction_dispatches(
                n,
                potential.shell_count,
                &mut stages,
            )?;
            stages.extend(
                [
                    matrix,
                    matrix,
                    matrix,
                    matrix,
                    [1, 1, 1],
                    [div_ceil(n as u32, 64), 1, 1],
                    matrix,
                    matrix,
                ]
                .map(ResidentDispatchIndirectArgs::from),
            );
            // Collective periodic response can contain several stiff modes.
            // Device residual checks stop early; the physical limits and the
            // SCF macrocycle budget stay unchanged.
            let max_steps = if multisecant {
                TerminalRefinementGraph::MAX_PERIODIC_STEPS
            } else {
                TerminalRefinementGraph::MAX_STEPS
            };
            let mut cached = spectral.terminal_scratch.take();
            if cached.as_mut().is_some_and(|t| {
                t.rebind(
                    n,
                    input.electron_counts[0] as usize,
                    spectral.eigenvalues(0).unwrap(),
                    &stages,
                    max_steps,
                    multisecant,
                )
            }) {
                cached
            } else {
                Some(TerminalRefinementGraph::new(
                    context,
                    n,
                    input.electron_counts[0] as usize,
                    spectral.eigenvalues(0).unwrap(),
                    &stages,
                    max_steps,
                    multisecant,
                )?)
            }
        } else {
            None
        };

        Ok(Self {
            force_stationarity: input.force_stationarity,
            occupied,
            n,
            nspin,
            square,
            potential_signature: potential.signature,
            fock_signature: fock.signature,
            diis,
            spectral,
            density_fock,
            kfock_coefficients,
            kfock,
            handoff_pipeline,
            beta_unpack_bind_group,
            handoff_bind_group,
            control,
            indirect_dispatches,
            cycle_dispatch_template,
            dispatches_per_cycle,
            max_cycles,
            convergence: input.convergence,
            electron_counts: input.electron_counts,
            max_jacobi_sweeps: input.max_jacobi_sweeps,
            jacobi_tolerance: input.jacobi_tolerance,
            has_d4: d4.is_some(),
            classical: None,
            terminal,
            canonical_orbitals_valid: false,
            warm_basis_valid: true,
            nuclear_response: None,
        })
    }

    pub(super) fn retain_algebra(mut self, context: &WebGpuContext) {
        // Dimensions/settings are checked again before reuse. Clear the history
        // length so no old geometry can enter a subsequent standalone DIIS call.
        self.diis.clear_history(context);
        *context
            .resident_fock_diis
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(self.diis);
        self.spectral.terminal_scratch = self.terminal.take();
        *context
            .spectral_resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(self.spectral);
    }

    fn matches_request(&self, input: &GxtbResidentScfExecutionInputF32<'_>) -> bool {
        self.n == input.mulliken.ao_to_shell.len()
            && self.nspin == input.nspin
            && (self.nspin > 1
                || !input.force_stationarity
                || self.occupied.is_some()
                || self.force_stationarity)
            && self.convergence.max_cycles == input.max_cycles
            && self.convergence.energy_threshold == input.energy_threshold
            && self.convergence.density_threshold == input.density_threshold
            && self.electron_counts == input.electron_counts
            && self.max_jacobi_sweeps == input.max_jacobi_sweeps
            && self.jacobi_tolerance == input.jacobi_tolerance
            && self.density_fock.has_external_field() == input.external_field.is_some()
            && self.has_d4
            && self.classical.is_some()
    }

    fn reset(&self, encoder: &mut wgpu::CommandEncoder) -> Result<()> {
        encoder.copy_buffer_to_buffer(&self.control.initial_control, 0, &self.control.control, 0, self.control.initial_control.size());
        encoder.clear_buffer(self.diis.state(), 0, None);
        encoder.clear_buffer(&self.control.external_status, 0, None);
        // A zero history length makes stale history unreachable until overwritten.
        let bytes = self.cycle_dispatch_template.size();
        encoder.copy_buffer_to_buffer(
            &self.cycle_dispatch_template,
            0,
            &self.indirect_dispatches,
            0,
            bytes,
        );
        Ok(())
    }

    fn encode_initial_fock(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        density: Option<&[f32]>,
        density_beta: Option<&[f32]>,
        populations: Option<&super::super::GxtbMullikenStateF32>,
    ) -> Result<()> {
        if let Some(density) = density {
            if density.len() != self.square || !density.iter().all(|x| x.is_finite()) {
                return Err(Error::InvalidInput(
                    "resident initial density has invalid extent or values".into(),
                ));
            }
            context.write_buffer(
                self.density_fock.density(),
                0,
                bytemuck::cast_slice(density),
            );
        }
        if let Some(density_beta) = density_beta {
            if density_beta.len() != self.square || !density_beta.iter().all(|x| x.is_finite()) {
                return Err(Error::InvalidInput(
                    "resident initial beta density has invalid extent or values".into(),
                ));
            }
            let target = self.spectral.density(1).ok_or_else(|| {
                Error::InvalidInput("resident unrestricted beta density buffer missing".into())
            })?;
            context.write_buffer(target, 0, bytemuck::cast_slice(density_beta));
        }
        if let Some(seed) = populations {
            self.density_fock.mulliken().write_state(context, seed)?;
        }
        let guard = context
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fock = guard.as_ref().ok_or_else(|| {
            Error::InvalidInput("resident initial Fock buffers were cleared".into())
        })?;
        let mut cursor = ResidentDispatchCursor::direct();
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resident initial population-to-Fock"),
                ..Default::default()
            });
            if populations.is_some() {
                self.density_fock.encode_potential_in_pass_with_cursor(context, fock, &mut pass, &mut cursor)?;
            } else {
                self.density_fock.encode_in_pass_with_cursor(context, fock, &mut pass, &mut cursor)?;
            }
            self.kfock_coefficients
                .encode_in_pass_with_cursor(context, &mut pass, &mut cursor);
            self.kfock.encode_bootstrap_fock_passes(context, &mut pass);
        }
        let fock_bytes = (self.square * size_of::<f32>()) as u64;
        encoder.copy_buffer_to_buffer(
            self.kfock.complete_fock(),
            0,
            self.diis.current_fock(),
            0,
            fock_bytes,
        );
        if let Some(beta_fock) = self.kfock.complete_fock_beta() {
            encoder.copy_buffer_to_buffer(
                beta_fock,
                0,
                self.diis.current_fock(),
                fock_bytes,
                fock_bytes,
            );
        }
        Ok(())
    }

    fn encode_cycle_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
        stage_timestamps: Option<&GpuStageTimestampQueries>,
        warm_basis: bool,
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

        let fenced = crate::diagnostics::flag("TB_DEBUG_WEBGPU_STAGE_FENCES");
        if fenced {
            Self::diagnostic_stage_fence(context, encoder, "initialization")?;
        }
        if let Some(timestamps) = stage_timestamps {
            timestamps.write_start(encoder, 0)?;
        }
        self.diis.encode_with_cursor(context, encoder, cursor);
        if let Some(beta_unpack) = self.beta_unpack_bind_group.as_ref() {
            GxtbResidentScfControl::encode_dispatch_with_cursor(
                context,
                encoder,
                "resident SCF post-DIIS beta Fock unpack",
                &self.handoff_pipeline,
                beta_unpack,
                linear_workgroups_2d(div_ceil(to_u32(self.square, "SCF Fock extent")?, 64)),
                cursor,
            );
        }
        if fenced {
            Self::diagnostic_stage_fence(context, encoder, "diis")?;
        }
        if let Some(timestamps) = stage_timestamps {
            timestamps.write_end(encoder, 0)?;
            timestamps.write_start(encoder, 1)?;
        }
        if warm_basis {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            self.spectral
                .encode_warm_in_pass_with_cursor(context, &mut pass, cursor)?;
        } else {
            self.spectral.encode_with_cursor(context, encoder, cursor)?;
        }
        let spectral_state = self
            .spectral
            .decomposition_state(0)
            .expect("resident graph owns at least one spectral channel");
        // Jacobi flags are [error, active, sweeps, converged]. Preserve the
        // first two independently of finite density and energy values.
        encoder.copy_buffer_to_buffer(spectral_state, 0, &self.control.external_status, 8, 8);
        if fenced {
            Self::diagnostic_stage_fence(context, encoder, "spectral_and_density")?;
        }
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
            if fock.signature != self.fock_signature
                || fock.n != self.n
                || fock.nspin != self.nspin
            {
                return Err(Error::InvalidInput(
                    "resident canonical macrocycle Fock state changed after composition"
                        .to_string(),
                ));
            }
            if fenced {
                self.density_fock
                    .encode_with_cursor(context, fock, encoder, cursor)?;
                Self::diagnostic_stage_fence(context, encoder, "mulliken_potential_base_fock")?;
                self.kfock_coefficients
                    .encode_with_cursor(context, encoder, cursor);
                Self::diagnostic_stage_fence(context, encoder, "kfock_coefficients")?;
                self.kfock.encode_with_cursor(context, encoder, cursor);
            } else if let Some(timestamps) = stage_timestamps {
                timestamps.write_start(encoder, 2)?;
                self.density_fock
                    .encode_with_cursor(context, fock, encoder, cursor)?;
                timestamps.write_end(encoder, 2)?;
                timestamps.write_start(encoder, 3)?;
                self.kfock_coefficients
                    .encode_with_cursor(context, encoder, cursor);
                timestamps.write_end(encoder, 3)?;
                timestamps.write_start(encoder, 4)?;
                self.kfock.encode_with_cursor(context, encoder, cursor);
            } else {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("resident density-to-complete-Fock"),
                    ..Default::default()
                });
                self.density_fock
                    .encode_in_pass_with_cursor(context, fock, &mut pass, cursor)?;
                self.kfock_coefficients
                    .encode_in_pass_with_cursor(context, &mut pass, cursor);
                self.kfock
                    .encode_passes_with_cursor(context, &mut pass, cursor);
            }
        }
        let fock_bytes = (self.square * size_of::<f32>()) as u64;
        encoder.copy_buffer_to_buffer(
            self.kfock.complete_fock(),
            0,
            self.diis.current_fock(),
            0,
            fock_bytes,
        );
        if let Some(beta_fock) = self.kfock.complete_fock_beta() {
            encoder.copy_buffer_to_buffer(
                beta_fock,
                0,
                self.diis.current_fock(),
                fock_bytes,
                fock_bytes,
            );
        }
        GxtbResidentScfControl::encode_dispatch_with_cursor(
            context,
            encoder,
            "resident SCF next-cycle handoff",
            &self.handoff_pipeline,
            &self.handoff_bind_group,
            linear_workgroups_2d(div_ceil(to_u32(self.square, "SCF Fock extent")?, 64)),
            cursor,
        );
        if fenced {
            Self::diagnostic_stage_fence(context, encoder, "kfock_and_handoff")?;
        }
        if let Some(timestamps) = stage_timestamps {
            timestamps.write_end(encoder, 4)?;
        }
        Ok(())
    }

    fn diagnostic_stage_fence(
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        label: &str,
    ) -> Result<()> {
        let replacement = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let commands = std::mem::replace(encoder, replacement).finish();
        let started = crate::time::Instant::now();
        let submission = context.queue.submit([commands]);
        context.wait_submission(submission)
            .map_err(|error| Error::External(format!("diagnostic GPU stage fence: {error}")))?;
        eprintln!(
            "DBG_WEBGPU_STAGE_FENCE stage={label} wall_ms={:.6}",
            started.elapsed().as_secs_f64() * 1e3
        );
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn encode_cycle(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_cycle_with_cursor(context, encoder, &mut cursor, None, false)
    }

    #[cfg(test)]
    pub(super) fn encode_controlled_cycle(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        self.encode_cycle(context, encoder)?;
        self.control.encode(context, encoder);
        Ok(())
    }

    /// Standalone full-budget encoding retained for direct graph tests.
    #[cfg(test)]
    pub(super) fn encode_iteration_budget(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        stage_timestamps: Option<&GpuStageTimestampQueries>,
    ) -> Result<()> {
        self.encode_iteration_range(
            context,
            encoder,
            0..self.max_cycles,
            stage_timestamps,
            false,
            false,
        )?;
        Ok(())
    }

    /// Bound native command-buffer resources without bringing electronic state
    /// back to the host between macrocycles.
    fn encode_iteration_range(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cycles: std::ops::Range<usize>,
        stage_timestamps: Option<&GpuStageTimestampQueries>,
        warm_start_spectral: bool,
        reuse_initial_basis: bool,
    ) -> Result<()> {
        if cycles.start >= cycles.end || cycles.end > self.max_cycles {
            return Err(Error::InvalidInput(
                "invalid resident SCF command batch range".into(),
            ));
        }
        let multi_block_reconditioned = self.n > 32 && self.spectral.precision_reconditioned();
        let reuse_initial_basis = reuse_initial_basis && multi_block_reconditioned;
        let warm_start_spectral = (warm_start_spectral
            && (!self.spectral.precision_reconditioned() || self.n > 32))
            || multi_block_reconditioned;
        let cycle_count = cycles.len();
        let mut encoded_dispatches = 0;
        let mut cycles = cycles;
        // Diagnostic stage timestamps cover one cycle (1-based value of
        // TB_DEBUG_WEBGPU_STAGE_TIMESTAMPS, default the cold first cycle).
        let separate = if stage_timestamps.is_some() {
            Some(resident_timed_cycle())
        } else if crate::diagnostics::flag("TB_DEBUG_WEBGPU_STAGE_FENCES") {
            Some(0)
        } else {
            None
        };
        if let Some(timed) = separate.filter(|cycle| cycles.contains(cycle)) {
            if cycles.start < timed {
                encoded_dispatches += self.encode_cycles_in_pass(
                    context,
                    encoder,
                    cycles.start..timed,
                    warm_start_spectral,
                    reuse_initial_basis,
                )?;
            }
            let mut cursor = ResidentDispatchCursor::indirect(&self.indirect_dispatches);
            self.encode_cycle_with_cursor(
                context,
                encoder,
                &mut cursor,
                stage_timestamps,
                if timed == 0 { reuse_initial_basis && warm_start_spectral } else { warm_start_spectral },
            )?;
            if let Some(timestamps) = stage_timestamps {
                timestamps.write_start(encoder, 5)?;
            }
            self.control
                .encode_reductions_with_cursor(context, encoder, &mut cursor);
            if let Some(graph) = &self.occupied {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                graph.encode_cycle(context, &mut pass, &mut cursor);
            }
            self.control.encode_convergence(context, encoder);
            if let Some(timestamps) = stage_timestamps {
                timestamps.write_end(encoder, 5)?;
            }
            encoded_dispatches += cursor.count();
            cycles.start = timed + 1;
        }
        if !cycles.is_empty() {
            encoded_dispatches += self.encode_cycles_in_pass(
                context,
                encoder,
                cycles,
                warm_start_spectral,
                reuse_initial_basis,
            )?;
        }
        let expected = self
            .dispatches_per_cycle
            .checked_mul(cycle_count)
            .ok_or_else(|| {
                Error::InvalidInput(
                    "resident SCF encoded dispatch count overflows usize".to_string(),
                )
            })?;
        if encoded_dispatches != expected {
            return Err(Error::InvalidInput(format!(
                "resident SCF encoded {encoded_dispatches} indirect dispatches, expected {expected}",
            )));
        }
        Ok(())
    }

    /// Encode consecutive macrocycles into one compute pass; returns the
    /// number of indirect parent dispatches.
    fn encode_cycles_in_pass(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cycles: std::ops::Range<usize>,
        warm_start_spectral: bool,
        reuse_initial_basis: bool,
    ) -> Result<usize> {
        let mut encoded_dispatches = 0;
        {
            let potential_guard = context
                .gxtb_potential
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if potential_guard
                .as_ref()
                .map(|potential| potential.signature)
                != Some(self.potential_signature)
            {
                return Err(Error::InvalidInput(
                    "resident SCF potential changed after composition".into(),
                ));
            }
            let fock_guard = context
                .gxtb_scf_fock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let fock = fock_guard
                .as_ref()
                .ok_or_else(|| Error::InvalidInput("resident SCF Fock state was cleared".into()))?;
            if fock.signature != self.fock_signature
                || fock.n != self.n
                || fock.nspin != self.nspin
            {
                return Err(Error::InvalidInput(
                    "resident SCF Fock changed after composition".into(),
                ));
            }
            let groups = linear_workgroups_2d(div_ceil(to_u32(self.square, "SCF Fock extent")?, 64));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resident canonical SCF recurrence"),
                ..Default::default()
            });
            for cycle in cycles {
                let mut cursor = ResidentDispatchCursor::indirect(&self.indirect_dispatches);
                self.diis
                    .encode_in_pass_with_cursor(context, &mut pass, &mut cursor);
                if let Some(beta_unpack) = self.beta_unpack_bind_group.as_ref() {
                    pass.set_pipeline(&self.handoff_pipeline);
                    pass.set_bind_group(0, beta_unpack, &[]);
                    cursor.dispatch(&mut pass, groups);
                    context.telemetry.record_dispatch();
                }
                if (cycle == 0 && !reuse_initial_basis) || !warm_start_spectral {
                    self.spectral
                        .encode_in_pass_with_cursor(context, &mut pass, &mut cursor)?;
                } else {
                    self.spectral.encode_warm_in_pass_with_cursor(
                        context,
                        &mut pass,
                        &mut cursor,
                    )?;
                }
                self.density_fock.encode_in_pass_with_cursor(
                    context,
                    fock,
                    &mut pass,
                    &mut cursor,
                )?;
                self.kfock_coefficients
                    .encode_in_pass_with_cursor(context, &mut pass, &mut cursor);
                self.kfock
                    .encode_passes_with_cursor(context, &mut pass, &mut cursor);
                pass.set_pipeline(&self.handoff_pipeline);
                pass.set_bind_group(0, &self.handoff_bind_group, &[]);
                cursor.dispatch(&mut pass, groups);
                context.telemetry.record_dispatch();
                self.control
                    .encode_reductions_in_pass(context, &mut pass, &mut cursor);
                if let Some(graph) = &self.occupied {
                    graph.encode_cycle(context, &mut pass, &mut cursor);
                }
                pass.set_pipeline(&self.control.control_pipeline);
                pass.set_bind_group(0, &self.control.control_bind_group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                context.telemetry.record_dispatch();
                encoded_dispatches += cursor.count();
            }
        }
        Ok(encoded_dispatches)
    }

    fn encode_canonical_orbitals(
        &mut self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let Some(terminal) = self.terminal.as_ref() else {
            return Ok(());
        };
        self.spectral.prepare_canonicalization(context)?;
        self.spectral.encode_canonicalization(
            context,
            encoder,
            self.diis.current_fock(),
            self.control.control(),
        )?;
        self.spectral.encode_terminal_residual(
            context,
            encoder,
            self.diis.current_fock(),
            &terminal.partials,
            &mut ResidentDispatchCursor::direct(),
        )?;
        context.encode_dispatch(
            encoder,
            find_kernel("spectral_canonical_check_main")?,
            &[
                (0, &terminal.params[1]),
                (1, self.control.control()),
                (2, &terminal.partials),
                (3, self.final_orbital_energies()),
                (4, &terminal.state),
            ],
            [1, 1, 1],
        );
        Ok(())
    }

    fn encode_certified_terminal(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let Some(terminal) = &self.terminal else {
            return Ok(());
        };
        // Reconstruct Q from the current generation on every solve, including
        // continuation, restart and cached geometry. No previous Q is reused.
        if let Some(frame) = &terminal.orbital_frame {
            self.spectral.encode_terminal_frame_start(context, encoder, frame)?;
        }
        terminal.dispatch(
            context,
            encoder,
            &self.control,
            "spectral_terminal_start_main",
            0,
        )?;
        self.spectral.encode_terminal_ov_stationarity(
            context,
            encoder,
            self.diis.current_fock(),
            &terminal.partials,
            &mut ResidentDispatchCursor::indirect(&terminal.work),
        )?;
        terminal.dispatch(
            context,
            encoder,
            &self.control,
            "spectral_terminal_check_main",
            0,
        )?;
        for step in 0..terminal.max_steps {
            // The first compact certificate contains only H_ov. Later checks
            // leave the full projected Fock live through quality validation,
            // so skip its two unchanged GEMMs and their indirect command slots.
            let skipped = if step == 0 { 4 } else { 6 };
            let mut cursor = ResidentDispatchCursor::indirect_at(
                &terminal.work,
                skipped as u64 * DISPATCH_INDIRECT_ARGUMENT_BYTES,
            );
            if terminal.multisecant {
                self.spectral.encode_terminal_multisecant_with_cursor(
                    context,
                    encoder,
                    (step == 0).then_some(self.diis.current_fock()),
                    &terminal.secant,
                    &terminal.partials,
                    &mut cursor,
                    terminal.orbital_frame.as_ref().expect("periodic orbital frame"),
                )?;
            } else {
                self.spectral.encode_terminal_secant_with_cursor(
                    context,
                    encoder,
                    (step == 0).then_some(self.diis.current_fock()),
                    &terminal.secant,
                    &terminal.partials,
                    &mut cursor,
                )?;
            }
            {
                let guard = context
                    .gxtb_scf_fock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let fock = guard
                    .as_ref()
                    .ok_or_else(|| Error::InvalidInput("terminal Fock resources missing".into()))?;
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                self.density_fock.encode_in_pass_with_cursor(
                    context,
                    fock,
                    &mut pass,
                    &mut cursor,
                )?;
                self.kfock_coefficients
                    .encode_in_pass_with_cursor(context, &mut pass, &mut cursor);
                self.kfock
                    .encode_passes_with_cursor(context, &mut pass, &mut cursor);
                pass.set_pipeline(&self.handoff_pipeline);
                pass.set_bind_group(0, &self.handoff_bind_group, &[]);
                cursor.dispatch(&mut pass, linear_workgroups_2d(div_ceil(self.square as u32, 64)));
                context.telemetry.record_dispatch();
            }
            self.control
                .encode_reductions_with_cursor(context, encoder, &mut cursor);
            self.spectral.encode_terminal_stationarity(
                context,
                encoder,
                self.diis.current_fock(),
                &terminal.partials,
                &mut cursor,
            )?;
            self.spectral
                .encode_terminal_projected_diagonal(context, encoder, &mut cursor)?;
            self.spectral.encode_terminal_quality_from_stationarity(
                context,
                encoder,
                &terminal.partials,
                &mut cursor,
            )?;
            debug_assert_eq!(cursor.count() + skipped, terminal.dispatches);
            terminal.dispatch(
                context,
                encoder,
                &self.control,
                "spectral_terminal_check_main",
                1,
            )?;
            #[cfg(test)]
            if std::env::var_os("CTB_TEST_TERMINAL_STEPS").is_some() {
                let replacement = context.device.create_command_encoder(&Default::default());
                let pending = std::mem::replace(encoder, replacement);
                let (certificate, secant) = context.begin_readback_many(pending, &[
                    (&terminal.state, size_of::<TerminalCertificateGpu>()),
                    (&terminal.secant, size_of::<[f32; 4]>()),
                ], "explicit terminal correction diagnostic")?.wait_decode(|s| {
                    Ok((pod_slice_from_bytes::<TerminalCertificateGpu>(s[0],1,"certificate")?[0],
                        pod_slice_from_bytes::<[f32;4]>(s[1],1,"secant")?[0]))
                })?;
                eprintln!("TERMINAL_STEP n={} step={step} flags={:?} residual={:?} secant={secant:?}",
                    self.n, certificate.flags, certificate.residuals);
                if std::env::var_os("CTB_TEST_TERMINAL_MATRICES").is_some() && self.n <= 16 {
                    let [overlap, projected, direction, orthogonalizer] = self.spectral.terminal_diagnostic_buffers();
                    let square_bytes = self.n * self.n * size_of::<f32>();
                    let matrices = context.readback_many(&[
                        (self.diis.current_fock(), square_bytes),
                        (self.spectral.coefficients(0).unwrap(), square_bytes),
                        (overlap, square_bytes), (projected, square_bytes),
                        (direction, square_bytes),
                        (self.spectral.alpha_occupation(), self.n * size_of::<f32>()),
                        (orthogonalizer, square_bytes),
                    ], "test terminal matrices", |s| {
                        (0..7).map(|i| pod_vec_from_bytes::<f32>(
                            s[i], if i == 5 { self.n } else { self.n * self.n }, "terminal matrix"
                        )).collect::<Result<Vec<_>>>()
                    })?;
                    eprintln!("TERMINAL_MATRICES step={step} n={} occupied={} f={:?} c={:?} s={:?} h={:?} direction={:?} occupation={:?} x={:?}",
                        self.n, terminal.shape[1], matrices[0], matrices[1],
                        matrices[2], matrices[3], matrices[4], matrices[5], matrices[6]);
                }
            }
        }
        terminal.dispatch(
            context,
            encoder,
            &self.control,
            "spectral_terminal_accept_main",
            1,
        )?;
        // Density rollover already copied the corrected coefficient frame into
        // the warm basis. Equal-occupation ordering is gauge only; explicit
        // state materialization performs its own block Rayleigh-Ritz ordering.
        Ok(())
    }

    pub(super) fn next_raw_fock(&self) -> &wgpu::Buffer {
        self.diis.current_fock()
    }

    pub(super) fn density(&self) -> &wgpu::Buffer {
        self.spectral
            .density(0)
            .expect("canonical macrocycle always has primary density")
    }

    fn encode_force_weighted_density(&mut self, ctx: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) -> Result<()> {
        if let Some(occupied) = &self.occupied {
            // The occupied projection is evaluated once, for the final state.
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                occupied.encode_cycle(ctx, &mut pass, &mut ResidentDispatchCursor::direct());
            }
            occupied.encode_weighted(ctx, encoder);
        } else {
            self.spectral.prepare_weighted_density(ctx)?;
            self.spectral.encode_weighted_density(ctx, encoder)?;
        }
        Ok(())
    }

    pub(super) fn weighted_density(&self) -> &wgpu::Buffer {
        if let Some(graph) = &self.occupied {
            return &graph.density;
        }
        self.spectral
            .weighted_density(0)
            .expect("canonical macrocycle always has primary weighted density")
    }

    pub(super) fn coefficients(&self) -> &wgpu::Buffer {
        self.spectral
            .coefficients(0)
            .expect("canonical macrocycle always has primary coefficient matrix")
    }

    pub(super) fn orbital_energies(&self) -> &wgpu::Buffer {
        self.spectral
            .eigenvalues(0)
            .expect("canonical macrocycle always has primary eigenvalue vector")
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

    pub(super) fn extra_energy(&self) -> &wgpu::Buffer {
        self.control.extra_energy()
    }

    #[cfg(test)]
    pub(super) fn repulsion_atom(&self) -> &wgpu::Buffer {
        self.density_fock.repulsion_atom()
    }

    // The controller zeros future dispatches at acceptance. These owners remain
    // unchanged until reset, so terminal consumers need no duplicate snapshots.
    pub(super) fn final_density(&self) -> &wgpu::Buffer {
        self.density()
    }

    pub(super) fn final_density_beta(&self) -> Option<&wgpu::Buffer> {
        self.spectral.density(1)
    }

    pub(super) fn final_weighted_density(&self) -> &wgpu::Buffer {
        self.weighted_density()
    }

    pub(super) fn final_weighted_density_beta(&self) -> Option<&wgpu::Buffer> {
        self.spectral.weighted_density(1)
    }

    pub(super) fn final_coefficients(&self) -> &wgpu::Buffer {
        self.coefficients()
    }

    pub(super) fn final_coefficients_beta(&self) -> Option<&wgpu::Buffer> {
        self.spectral.coefficients(1)
    }

    pub(super) fn final_orbital_energies(&self) -> &wgpu::Buffer {
        self.orbital_energies()
    }

    pub(super) fn final_orbital_energies_beta(&self) -> Option<&wgpu::Buffer> {
        self.spectral.eigenvalues(1)
    }

    pub(super) fn final_alpha_occupations(&self) -> &wgpu::Buffer {
        self.alpha_occupations()
    }

    pub(super) fn final_beta_occupations(&self) -> &wgpu::Buffer {
        self.beta_occupations()
    }

    pub(super) fn final_mixed_fock(&self) -> &wgpu::Buffer {
        self.diis.previous_mixed_fock()
    }

    pub(super) fn final_next_raw_fock(&self) -> &wgpu::Buffer {
        self.next_raw_fock()
    }

    pub(super) fn final_shell_state(&self) -> &wgpu::Buffer {
        self.shell_state()
    }

    pub(super) fn final_atom_state(&self) -> &wgpu::Buffer {
        self.atom_state()
    }

    pub(super) fn final_exchange_scalar_response(&self) -> &wgpu::Buffer {
        self.exchange_scalar_response()
    }

    pub(super) fn final_total_energy(&self) -> &wgpu::Buffer {
        self.control.total_energy()
    }

    pub(super) fn final_control(&self) -> &wgpu::Buffer {
        self.control.control()
    }
}

/// Complete borrowed input for one production resident g-xTB SCF run.
///
/// Geometry-static potential and AO-Fock resources must already be prepared in
/// the [`WebGpuContext`]. This boundary owns graph composition, the complete
/// indirect macrocycle budget, one submission, and one terminal readback.
#[derive(Clone, Copy)]
pub(crate) struct GxtbResidentScfExecutionInputF32<'a> {
    pub(crate) progress_callback: Option<&'a crate::scf::ScfProgressCallback>,
    pub(crate) external_field: Option<[f32; 3]>,
    pub(crate) nspin: usize,
    pub(crate) initial_density: &'a [f32],
    pub(crate) initial_density_beta: &'a [f32],
    pub(crate) materialize_host_state: bool,
    pub(crate) restart_device_state: bool,
    /// Explicit restart request; usable only while the geometry-owned graph survives.
    pub(crate) restart_spectral_basis: bool,
    pub(crate) initial_populations: Option<&'a super::super::GxtbMullikenStateF32>,
    pub(crate) build_xmat: bool,
    /// Apply the force convergence criterion even when the caller defers derivatives.
    pub(crate) force_stationarity: bool,
    pub(crate) electron_counts: [f32; 2],
    pub(crate) max_jacobi_sweeps: usize,
    pub(crate) jacobi_tolerance: f32,
    pub(crate) mulliken: super::super::GxtbMullikenReferenceF32<'a>,
    pub(crate) shell_meta: &'a [GxtbKfockShellMetaF32],
    pub(crate) atom_count: usize,
    pub(crate) max_local_shells: usize,
    pub(crate) kfock_pair_base_sp: &'a [[f32; 2]],
    pub(crate) kfock_pair_prefactor: &'a [f32],
    pub(crate) kfock_ao_shell: &'a [u32],
    pub(crate) kfock_ao_coefficients: &'a [[f32; 2]],
    pub(crate) kfock_charge_derivative: &'a [f32],
    pub(crate) kfock_rotational_derivative: &'a [f32],
    pub(crate) max_cycles: usize,
    pub(crate) energy_threshold: f32,
    pub(crate) density_threshold: f32,
    pub(crate) repulsion_model: &'a crate::xtb::gxtb::Model,
    pub(crate) pre_scf: &'a crate::xtb::gxtb::PreparedSystem,
    pub(crate) repulsion_charge_parameters: &'a [[f32; 4]],
    pub(crate) d4: &'a ScfDispersion,
}

/// Terminal state decoded from one resident g-xTB SCF submission.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbResidentScfExecutionOutputF32 {
    pub(crate) density: Vec<f32>,
    pub(crate) density_beta: Vec<f32>,
    pub(crate) weighted_density: Vec<f32>,
    pub(crate) weighted_density_beta: Vec<f32>,
    /// Final device exchange source required by the H0/q-vSZP derivative writers.
    pub(crate) derivative_exchange_handoff: Vec<f32>,
    pub(crate) coefficients: Vec<f32>,
    pub(crate) coefficients_beta: Vec<f32>,
    pub(crate) orbital_energies: Vec<f32>,
    pub(crate) orbital_energies_beta: Vec<f32>,
    pub(crate) alpha_occupations: Vec<f32>,
    pub(crate) beta_occupations: Vec<f32>,
    #[cfg(feature = "runtime-diagnostics")]
    pub(crate) mixed_fock: Vec<f32>,
    #[cfg(feature = "runtime-diagnostics")]
    pub(crate) next_raw_fock: Vec<f32>,
    pub(crate) mulliken: crate::scf::f32_native::GxtbMullikenStateF32,
    #[cfg(feature = "runtime-diagnostics")]
    pub(crate) exchange_scalar_response: Vec<f32>,
    #[cfg(feature = "runtime-diagnostics")]
    pub(crate) diagnostic_base_fock: Vec<f32>,
    pub(crate) shell_potential: Vec<[f32; 4]>,
    #[cfg(feature = "runtime-diagnostics")]
    pub(crate) diagnostic_energy_terms: Vec<[f32; 2]>,
    pub(crate) atom_potential: Vec<[f32; 4]>,
    pub(crate) atom_scalar_potential: Vec<f32>,
    pub(crate) device_energy: f64,
    pub(crate) classical_energy: f64,
    pub(crate) total_energy: f64,
    pub(crate) previous_device_energy: f64,
    pub(crate) delta_energy: f32,
    pub(crate) density_rmsd: f32,
    pub(crate) cycles: usize,
    pub(crate) converged: bool,
    pub(crate) error_code: u32,
}

impl WebGpuContext {
    pub(crate) fn gxtb_resident_response_storage_bytes(&self) -> Option<u64> {
        let retained = self.gxtb_resident_scf.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let graph = retained.as_ref()?;
        let response = graph.nuclear_response.as_ref()?;
        Some(response.storage_bytes + graph.final_weighted_density().size())
    }

    /// Evaluate the complete periodic response without mapping electronic matrices.
    /// The cached graph dies with its SCF owner, including geometry replacement.
    pub(crate) fn gxtb_resident_nuclear_response(
        &self,
        model: &crate::xtb::gxtb::Model,
        prepared: &crate::xtb::gxtb::PreparedSystem,
        structure: &mctc::io::Structure,
        cutoff: f64,
        d4: &PeriodicD4,
    ) -> Result<(ndarray::Array2<f64>, ndarray::Array2<f64>)> {
        let count = 1 + 3 * structure.natoms + 9;
        self.finish_nuclear_response(model, prepared, structure, cutoff, d4, true, |encoder, buffers| {
            self.begin_readback_many(encoder, buffers, "periodic gradient and sigma observables")?.wait_decode(|slices| {
                let control = pod_slice_from_bytes::<GxtbResidentScfControlGpu>(slices[3], 1, "response SCF control")?[0];
                let exchange_status = pod_slice_from_bytes::<u32>(slices[1], 1, "response exchange status")?[0];
                let source_status = pod_slice_from_bytes::<u32>(slices[2], 1, "response source status")?[0];
                let physical_status = pod_slice_from_bytes::<u32>(slices[4], 1, "direct response status")?[0];
                if control.flags[2] == 0 || control.flags[3] != 0 || exchange_status | source_status | physical_status != 0 {
                    return Err(Error::Numerical(format!(
                        "resident response rejected SCF/status: converged={} scf={} exchange={} sources={} physical={}",
                        control.flags[2], control.flags[3], exchange_status, source_status, physical_status)));
                }
                let values = pod_slice_from_bytes::<[f32; 2]>(slices[0], count, "response observables")?;
                if values[0] != [1.0, 0.0] || values.iter().flatten().any(|v| !v.is_finite()) {
                    return Err(Error::Numerical("resident response is nonfinite or lost its source sentinel".into()));
                }
                let value = |i: usize| f64::from(values[i][0]) + f64::from(values[i][1]);
                let gradient = ndarray::Array2::from_shape_fn((structure.natoms, 3), |(a,c)| value(1+3*a+c));
                let sigma = ndarray::Array2::from_shape_fn((3,3), |(r,c)| value(1+3*structure.natoms+3*r+c));
                Ok((gradient, sigma))
            })
        })
    }

    pub(crate) fn gxtb_device_nuclear_gradient(
        &self,
        model: &crate::xtb::gxtb::Model,
        prepared: &crate::xtb::gxtb::PreparedSystem,
        structure: &mctc::io::Structure,
        cutoff: f64,
        d4: &PeriodicD4,
    ) -> Result<crate::xtb::gxtb::ResidentNuclearGradient> {
        self.finish_nuclear_response(model, prepared, structure, cutoff, d4, false, |mut encoder, buffers| {
            let rows = self.create_output::<[f32; 2]>("nuclear gradient snapshot", 1 + 3 * structure.natoms + 9)?;
            let status = self.create_output::<u32>("nuclear gradient snapshot status", 5)?;
            let generation = self.create_output::<u32>("gradient generation", 1)?;
            encoder.copy_buffer_to_buffer(buffers[0].0, 0, &rows, 0, buffers[0].1 as u64);
            encoder.copy_buffer_to_buffer(buffers[3].0, 8, &status, 0, 8);
            for (index, source) in [buffers[1].0, buffers[2].0, buffers[4].0].into_iter().enumerate() {
                encoder.copy_buffer_to_buffer(source, 0, &status, (index as u64 + 2) * 4, 4);
            }
            self.queue.submit([encoder.finish()]);
            Ok(crate::xtb::gxtb::ResidentNuclearGradient {
                device: self.device.clone(), queue: self.queue.clone(), rows, status, generation, natoms: structure.natoms,
            })
        })
    }

    pub(crate) fn check_trajectory_device(&self) -> Result<()> { self.shared.check_health() }

    pub(crate) fn capture_force_reference(&self) -> Result<wgpu::Buffer> {
        let retained = self.gxtb_resident_scf.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let graph = retained.as_ref().ok_or_else(|| Error::InvalidInput("missing reference SCF".into()))?;
        let reference = self.create_output::<f32>("independent force reference density", graph.square)?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(graph.final_density(), 0, &reference, 0, reference.size());
        self.submit(encoder.finish());
        Ok(reference)
    }

    pub(crate) fn submit_trial_force(&self,trial:&PeriodicTrialIntegrals,d4:&PeriodicD4,
        packet:&crate::xtb::gxtb::ResidentNuclearGradient, reference:Option<&wgpu::Buffer>)->Result<()> {
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = self.queue_trial_force(trial, d4, packet, reference);
        for scope in [validation, internal, memory] {
            if let Some(error) = block_on(scope.pop()) {
                return Err(Error::External(format!("resident trajectory submission: {error}")));
            }
        }
        result
    }

    fn queue_trial_force(&self,trial:&PeriodicTrialIntegrals,d4:&PeriodicD4,
        packet:&crate::xtb::gxtb::ResidentNuclearGradient, reference:Option<&wgpu::Buffer>)->Result<()> {
        let mut retained=self.gxtb_resident_scf.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let graph=retained.as_mut().ok_or_else(||Error::InvalidInput("missing resident trajectory SCF".into()))?;
        if graph.nspin!=1 || graph.terminal.is_none() || graph.nuclear_response.is_none() {
            return Err(Error::InvalidInput("device trajectory requires a restricted, certified bulk force graph".into()));
        }
        let mut encoder=self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&packet.status, 0, None);
        trial.encode(self,&mut encoder);
        graph.canonical_orbitals_valid=false;
        graph.reset(&mut encoder)?;
        d4.encode(self,&mut encoder);
        {
            let guard=self.gxtb_potential.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.as_ref().and_then(|p|p.periodic_plan.as_ref()).ok_or_else(||Error::InvalidInput("missing periodic trajectory potential".into()))?.encode(self,&mut encoder);
        }
        encoder.copy_buffer_to_buffer(trial.status(),0,&graph.control.external_status,4,4);
        if let Some(reference) = reference {
            encoder.copy_buffer_to_buffer(reference,0,graph.density_fock.density(),0,reference.size());
        }
        graph.encode_initial_fock(self,&mut encoder,None,None,None)?;
        for first in (0..graph.max_cycles).step_by(4) {
            let end=(first+4).min(graph.max_cycles);
            graph.encode_iteration_range(self,&mut encoder,first..end,None,true,false)?;
            self.submit(encoder.finish());
            encoder=self.device.create_command_encoder(&Default::default());
        }
        graph.encode_certified_terminal(self,&mut encoder)?;
        graph.density_fock.encode_final_atom_scalar(self,&mut encoder);
        let classical=graph.classical.as_ref().ok_or_else(||Error::InvalidInput("missing classical energy graph".into()))?;
        classical.encode_static(self,&mut encoder);
        classical.encode_total(self,&mut encoder);
        graph.encode_canonical_orbitals(self,&mut encoder)?;
        graph.spectral.encode_weighted_density(self,&mut encoder)?;
        let response=graph.nuclear_response.as_ref().unwrap();
        let mut encoder=response.encode(self,encoder);
        encoder.copy_buffer_to_buffer(&response.output,0,&packet.rows,0,packet.rows.size());
        encoder.copy_buffer_to_buffer(&trial.generation,0,&packet.generation,0,4);
        encoder.copy_buffer_to_buffer(graph.final_control(),8,&packet.status,0,8);
        for (slot,status) in [&response.exchange.status,&response.sources.status,&response.status].into_iter().enumerate() {
            encoder.copy_buffer_to_buffer(status,0,&packet.status,8+4*slot as u64,4);
        }
        trial.certificate.as_ref().ok_or_else(||Error::InvalidInput("force session lacks a packet certificate".into()))?.encode(self,&mut encoder);
        self.submit(encoder.finish());
        self.check_trajectory_device()
    }

    fn finish_nuclear_response<T>(
        &self,
        model: &crate::xtb::gxtb::Model,
        prepared: &crate::xtb::gxtb::PreparedSystem,
        structure: &mctc::io::Structure,
        cutoff: f64,
        d4: &PeriodicD4,
        validates_output: bool,
        finish: impl FnOnce(wgpu::CommandEncoder, &[(&wgpu::Buffer, usize)]) -> Result<T>,
    ) -> Result<T> {
        use super::gxtb_resident_response::{
            ResidentExchangeResponse, ResidentNuclearResponse, ResidentSourceInputs, ResidentSources,
        };
        if structure.periodic != mctc::io::PeriodicBoundary::Bulk {
            return Err(Error::InvalidInput("resident nuclear response requires bulk Gamma-point geometry".into()));
        }
        let mut retained = self.gxtb_resident_scf.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let graph = retained.as_mut().ok_or_else(|| Error::InvalidInput(
            "resident nuclear response has no accepted SCF graph".into()))?;
        if graph.nspin != 1 || structure.num_unpaired != 0 {
            return Err(Error::InvalidInput("resident nuclear response requires a restricted state".into()));
        }
        graph.spectral.prepare_weighted_density(self)?;
        if graph.nuclear_response.as_ref().is_none_or(|r| r.cutoff != cutoff) {
            let geometry = crate::xtb::gxtb::response::geometry::GeometryResponse::prepare(
                model, prepared, structure, cutoff,
            )?;
            if geometry.sources.nao != graph.n {
                return Err(Error::InvalidInput("resident response and accepted AO layouts differ".into()));
            }
            let fock_guard = self.gxtb_scf_fock.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let fock = fock_guard.as_ref().ok_or_else(|| Error::InvalidInput(
                "resident response lost its geometry Fock buffers".into()))?;
            let switch = self.gxtb_potential.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref().ok_or_else(|| Error::InvalidInput(
                    "resident response lost its potential parameters".into()))?.first_order_switch;
            let repulsion = &model.repulsion().element;
            let charge_laws = model.atomic_numbers().iter().map(|&z| {
                let i = z - 1;
                [repulsion.rep_zeff[i] as f32, repulsion.rep_q[i] as f32, 0.0, 0.0]
            }).collect::<Vec<_>>();
            let owners = prepared.acp_basis.sh2at.iter().map(|&a| to_u32(a, "response shell owner"))
                .collect::<Result<Vec<_>>>()?;
            let exchange = ResidentExchangeResponse::new(self, graph.n, graph.final_density(),
                &fock.overlap_buffer, &graph.kfock.shell_scales,
                graph.kfock.shell_count, &graph.kfock.ao_to_shell, 1.0)?;
            let sources = ResidentSources::new(self, geometry.sources, &owners, &charge_laws,
                &d4.charge_parameters, switch, ResidentSourceInputs {
                    density: graph.final_density(), weighted_density: graph.final_weighted_density(),
                    overlap_adjoint: &exchange.adjoint,
                    shell_state: graph.final_shell_state(), atom_state: graph.final_atom_state(),
                    shell_potential: &fock.shell_buffer, atom_potential: &fock.atom_buffer,
                    exchange_scalar: graph.final_exchange_scalar_response(),
                })?;
            graph.nuclear_response = Some(ResidentNuclearResponse::new(self, &geometry, cutoff, exchange, sources,
                model, prepared, structure, d4)?);
        }
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("periodic resident nuclear response"),
        });
        if !graph.canonical_orbitals_valid { graph.encode_canonical_orbitals(self, &mut encoder)?; }
        graph.spectral.encode_weighted_density(self, &mut encoder)?;
        let response = graph.nuclear_response.as_ref().expect("prepared response graph");
        let encoder = response.encode(self, encoder);
        let count = 1 + 3 * structure.natoms + 9;
        let result = finish(encoder, &[
            (&response.output, count * size_of::<[f32; 2]>()),
            (&response.exchange.status, size_of::<u32>()),
            (&response.sources.status, size_of::<u32>()),
            (graph.final_control(), size_of::<GxtbResidentScfControlGpu>()),
            (&response.status, size_of::<u32>()),
        ]);
        if validates_output && result.is_ok() {
            graph.canonical_orbitals_valid = true;
        }
        result
    }

    pub(crate) fn read_gxtb_resident_scf_diagnostics(
        &self,
        solve_generation: u64,
    ) -> Result<Option<crate::xtb::gxtb::GxtbResidentScfDiagnostics>> {
        let retained = self.gxtb_resident_scf.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(graph) = retained.as_ref() else { return Ok(None); };
        let mut sources = vec![(graph.final_control(), size_of::<GxtbResidentScfControlGpu>())];
        if let Some(terminal) = &graph.terminal {
            sources.push((&terminal.state, size_of::<TerminalCertificateGpu>()));
        }
        self.readback_many(&sources, "explicit resident scalar diagnostics", |s| {
            let control = pod_slice_from_bytes::<GxtbResidentScfControlGpu>(
                s[0], 1, "resident diagnostics control")?[0];
            let certificate = if s.len() > 1 {
                Some(pod_slice_from_bytes::<TerminalCertificateGpu>(
                    s[1], 1, "resident diagnostics certificate")?[0])
            } else { None };
            Ok(Some(decode_resident_scf_diagnostics(
                control, certificate, graph.canonical_orbitals_valid,
                graph.convergence, solve_generation,
            )))
        })
    }

    /// Compute $\operatorname{Tr}(P^\alpha S P^\beta S)$ on the resident GPU state and read back
    /// only the 8-byte compensated scalar pair without materializing AO matrices on the host.
    pub(crate) fn read_gxtb_resident_spin_overlap_trace(&self) -> Result<f64> {
        self.check_health()?;
        let retained = self
            .gxtb_resident_scf
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let graph = retained.as_ref().ok_or_else(|| {
            Error::InvalidInput("resident spin overlap trace has no accepted SCF graph".into())
        })?;
        if graph.nspin != 2 {
            return Err(Error::InvalidInput(
                "resident spin overlap trace requires an unrestricted (nspin == 2) SCF graph"
                    .into(),
            ));
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident g-xTB spin overlap trace"),
            });
        let energy_buf = graph.kfock.encode_spin_overlap_trace(self, &mut encoder)?;
        let pair = self
            .begin_readback_many(
                encoder,
                &[(energy_buf, size_of::<[f32; 2]>())],
                "resident spin overlap trace scalar",
            )?
            .wait_decode(|slices| {
                Ok(pod_slice_from_bytes::<[f32; 2]>(
                    slices[0],
                    1,
                    "resident spin overlap trace",
                )?[0])
            })?;
        let tr = 2.0 * (f64::from(pair[0]) + f64::from(pair[1]));
        if !tr.is_finite() {
            return Err(Error::Numerical(
                "resident spin overlap trace produced a non-finite scalar".into(),
            ));
        }
        Ok(tr)
    }

    /// Swap the AO density blocks belonging to flipped atoms (`flip_mask[ao_to_atom[mu]] && flip_mask[ao_to_atom[nu]]`)
    /// between the resident GPU $\alpha$ and $\beta$ density buffers in-place on-device without host readback.
    pub(crate) fn flip_gxtb_resident_atom_spins(
        &self,
        ao_to_atom: &[usize],
        flip_mask: &[bool],
    ) -> Result<()> {
        self.check_health()?;
        let mut retained = self
            .gxtb_resident_scf
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let graph = retained.as_mut().ok_or_else(|| {
            Error::InvalidInput("resident spin flip has no accepted SCF graph".into())
        })?;
        if graph.nspin != 2 {
            return Err(Error::InvalidInput(
                "resident broken-symmetry spin flip requires an unrestricted (nspin == 2) SCF graph"
                    .into(),
            ));
        }
        if ao_to_atom.len() != graph.n {
            return Err(Error::InvalidInput(format!(
                "resident spin flip AO map length {} does not match graph AO dimension {}",
                ao_to_atom.len(),
                graph.n
            )));
        }
        let p_alpha = graph.final_density();
        let p_beta = graph.final_density_beta().ok_or_else(|| {
            Error::InvalidInput("resident unrestricted SCF graph is missing beta density".into())
        })?;
        let scratch = graph.kfock.complete_fock();
        let n = graph.n;
        let mut flipped_ao_spans: Vec<(usize, usize)> = Vec::new();
        let mut idx = 0;
        while idx < n {
            let is_flipped = ao_to_atom[idx] < flip_mask.len() && flip_mask[ao_to_atom[idx]];
            if is_flipped {
                let start = idx;
                idx += 1;
                while idx < n && ao_to_atom[idx] < flip_mask.len() && flip_mask[ao_to_atom[idx]] {
                    idx += 1;
                }
                flipped_ao_spans.push((start, idx));
            } else {
                idx += 1;
            }
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident g-xTB broken-symmetry spin flip"),
            });
        for &(row_start, row_end) in &flipped_ao_spans {
            for mu in row_start..row_end {
                for &(col_start, col_end) in &flipped_ao_spans {
                    let offset = ((mu * n + col_start) * size_of::<f32>()) as u64;
                    let bytes = ((col_end - col_start) * size_of::<f32>()) as u64;
                    encoder.copy_buffer_to_buffer(p_alpha, offset, scratch, offset, bytes);
                    encoder.copy_buffer_to_buffer(p_beta, offset, p_alpha, offset, bytes);
                    encoder.copy_buffer_to_buffer(scratch, offset, p_beta, offset, bytes);
                }
            }
        }
        self.queue.submit(Some(encoder.finish()));
        graph.warm_basis_valid = false;
        graph.canonical_orbitals_valid = false;
        *self
            .gxtb_last_resident_cycles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        Ok(())
    }

    pub(crate) fn density_snapshot(&self) -> Result<Option<crate::fields::ResidentDensity>> {
        self.check_health()?;
        let retained = self.gxtb_resident_scf.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(graph) = retained.as_ref() else { return Ok(None); };
        let bytes = (graph.square * size_of::<f32>()) as u64;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut matrices = Vec::with_capacity(graph.nspin);
        for source in [Some(graph.final_density()), graph.final_density_beta()].into_iter().flatten() {
            let matrix = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("accepted density analysis snapshot"), size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(source, 0, &matrix, 0, bytes);
            matrices.push(matrix);
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(Some(crate::fields::ResidentDensity { device: self.device.clone(), queue: self.queue.clone(),
            adapter: self.adapter_info.clone(), device_local_bytes: self.device_local_bytes(), matrices, nao: graph.n, interleaved: false }))
    }

    pub(crate) fn install_independent_density(&self, density: &crate::fields::ResidentDensity) -> Result<()> {
        self.check_health()?;
        let bytes = density.nao.checked_mul(density.nao)
            .and_then(|n| n.checked_mul(size_of::<f32>()));
        if density.device != self.device || density.interleaved || density.nao == 0
            || !matches!(density.matrices.len(), 1 | 2)
            || bytes.is_none()
            || density.matrices.iter().any(|b| b.size() != bytes.unwrap() as u64)
        {
            return Err(Error::InvalidInput("independent density differs from its owning device or AO layout".into()));
        }
        *self.gxtb_independent_density.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(density.clone());
        Ok(())
    }

    pub(crate) fn clear_independent_density(&self) {
        *self.gxtb_independent_density.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    pub(crate) fn density_from_host(&self, channels: &[ndarray::Array2<f64>]) -> Result<crate::fields::ResidentDensity> {
        self.check_health()?;
        let nao = channels.first().map_or(0, |d| d.nrows());
        if nao == 0 || !matches!(channels.len(), 1 | 2) || channels.iter().any(|d| d.dim() != (nao, nao)) {
            return Err(Error::InvalidInput("host density dimensions differ".into()));
        }
        let matrices = channels.iter().map(|matrix| {
            let words = matrix.iter().map(|&v| {
                if !v.is_finite() || !(v as f32).is_finite() { return Err(Error::Numerical("nonfinite host density".into())); }
                Ok([v as f32, (v - f64::from(v as f32)) as f32])
            }).collect::<Result<Vec<_>>>()?;
            self.create_storage("host-produced density analysis", &words)
        }).collect::<Result<Vec<_>>>()?;
        Ok(crate::fields::ResidentDensity { device: self.device.clone(), queue: self.queue.clone(),
            adapter: self.adapter_info.clone(), device_local_bytes: self.device_local_bytes(), matrices, nao, interleaved: true })
    }

    pub(crate) fn read_force_sources(
        &self, xmat: &mut [ndarray::Array2<f64>], shells: usize,
    ) -> Result<ndarray::Array1<f64>> {
        let mut retained = self.gxtb_resident_scf.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let graph = retained.as_mut().ok_or_else(|| Error::InvalidInput("missing resident SCF state".into()))?;
        if graph.nspin != xmat.len() || !graph.force_stationarity {
            return Err(Error::InvalidInput("resident force state does not match the requested spin channels".into()));
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        graph.encode_force_weighted_density(self, &mut encoder)?;
        let bytes = graph.square * size_of::<f32>();
        let mut sources = vec![(graph.final_weighted_density(), bytes)];
        if let Some(beta) = graph.final_weighted_density_beta() {
            sources.push((beta, bytes));
        }
        sources.push((graph.final_exchange_scalar_response(), shells * size_of::<f32>()));
        self.begin_readback_many(encoder, &sources, "accepted force sources")?.wait_decode(|slices| {
            let handoff = pod_slice_from_bytes::<f32>(slices[xmat.len()], shells, "exchange shell potential")?;
            if handoff.iter().any(|v| !v.is_finite()) {
                return Err(Error::Numerical("nonfinite resident exchange shell potential".into()));
            }
            for (channel, slice) in xmat.iter_mut().zip(slices) {
                let values = pod_slice_from_bytes::<f32>(slice, graph.square, "weighted density")?;
                if values.iter().any(|v| !v.is_finite()) {
                    return Err(Error::Numerical("nonfinite resident weighted density".into()));
                }
                *channel = ndarray::Array2::from_shape_fn((graph.n, graph.n), |(i, j)| f64::from(values[i * graph.n + j]));
                crate::scf::f32_native::symmetrize_device_matrix(channel);
            }
            Ok(ndarray::Array1::from_iter(handoff.iter().copied().map(f64::from)))
        })
    }

    pub(crate) fn read_gxtb_resident_orbitals<R>(
        &self,
        decode: impl FnOnce(&[&[u8]], &[&[u8]], Option<&[&[u8]]>) -> Result<R>,
    ) -> Result<R> {
        let mut retained = self
            .gxtb_resident_scf
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let graph = retained.as_mut().ok_or_else(|| {
            Error::InvalidInput("resident orbital state was invalidated before readback".into())
        })?;
        let bytes = graph.square * size_of::<f32>();
        if graph.terminal.is_none() {
            let mut sources = vec![
                (graph.final_density(), bytes),
                (graph.final_coefficients(), bytes),
            ];
            if let (Some(density_beta), Some(coeff_beta)) = (
                graph.final_density_beta(),
                graph.final_coefficients_beta(),
            ) {
                sources.push((density_beta, bytes));
                sources.push((coeff_beta, bytes));
            }
            return self.readback_many(
                &sources,
                "resident orbital state materialization",
                |s| {
                    if s.len() == 4 {
                        decode(&[s[0], s[2]], &[s[1], s[3]], None)
                    } else {
                        decode(&[s[0]], &[s[1]], None)
                    }
                },
            );
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        if !graph.canonical_orbitals_valid {
            graph.encode_canonical_orbitals(self, &mut encoder)?;
        }
        let result = self
            .begin_readback_many(
                encoder,
                &[
                    (graph.final_density(), bytes),
                    (graph.final_coefficients(), bytes),
                    (graph.final_orbital_energies(), graph.n * size_of::<f32>()),
                    (
                        graph.final_control(),
                        size_of::<GxtbResidentScfControlGpu>(),
                    ),
                ],
                "certified canonical orbital materialization",
            )?
            .wait_decode(|s| {
                let control = pod_slice_from_bytes::<GxtbResidentScfControlGpu>(
                    s[3],
                    1,
                    "canonical control",
                )?[0];
                if control.flags[2] == 0 || control.flags[3] != 0 {
                    return Err(Error::Numerical(format!(
                        "canonical orbital certificate failed with code {}",
                        control.flags[3]
                    )));
                }
                decode(&[s[0]], &[s[1]], Some(&[s[2]]))
            });
        if result.is_ok() {
            graph.canonical_orbitals_valid = true;
        }
        result
    }

    /// Submit queued SCF batches with a terminal-energy checkpoint. The
    /// returned ticket is decoded by [`Self::decode_gxtb_resident_energy_checkpoint`].
    fn begin_gxtb_resident_energy_checkpoint(
        &self,
        graph: &GxtbResidentCanonicalMacrocycle,
        classical: &GxtbResidentClassicalGraph,
        mut encoder: wgpu::CommandEncoder,
        commands: Vec<wgpu::CommandBuffer>,
        encode_static: bool,
        layout: ResidentEnergyCheckpointLayout,
    ) -> Result<ReadbackTicket> {
        if graph.terminal.is_some() {
            graph.encode_certified_terminal(self, &mut encoder)?;
        }
        graph
            .density_fock
            .encode_final_atom_scalar(self, &mut encoder);
        if encode_static {
            classical.encode_static(self, &mut encoder);
        }
        classical.encode_total(self, &mut encoder);
        let ResidentEnergyCheckpointLayout { n, shell_count, atom_count } = layout;
        let mut sources = vec![
            (graph.final_orbital_energies(), n * size_of::<f32>()),
            (graph.final_alpha_occupations(), n * size_of::<f32>()),
            (graph.final_beta_occupations(), n * size_of::<f32>()),
            (
                graph.final_shell_state(),
                shell_count * size_of::<[f32; 4]>(),
            ),
            (
                graph.final_atom_state(),
                atom_count * size_of::<AtomMullikenStateGpu>(),
            ),
            (graph.final_total_energy(), size_of::<[f32; 2]>()),
            (
                graph.final_control(),
                size_of::<GxtbResidentScfControlGpu>(),
            ),
            (&classical.energy, size_of::<[f32; 4]>()),
        ];
        let fock_guard = self
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fock = fock_guard.as_ref().expect("resident Fock lifetime");
        sources.push((&fock.shell_buffer, shell_count * size_of::<[f32; 4]>()));
        sources.push((&fock.atom_buffer, atom_count * 6 * size_of::<[f32; 4]>()));
        sources.push((
            graph.density_fock.final_atom_scalar(),
            atom_count * size_of::<f32>(),
        ));
        if let Some(buffer) = graph.final_orbital_energies_beta() {
            sources.push((buffer, n * size_of::<f32>()));
        }
        self.begin_readback_many_impl(
            encoder,
            &sources,
            commands,
            Cow::Borrowed("resident g-xTB fused terminal checkpoint"),
        )
    }

    fn decode_gxtb_resident_energy_checkpoint(
        ticket: ReadbackTicket,
        layout: ResidentEnergyCheckpointLayout,
    ) -> Result<GxtbResidentScfExecutionOutputF32> {
        let ResidentEnergyCheckpointLayout { n, shell_count, atom_count } = layout;
        ticket.wait_decode(|slices| {
            let classical_total = pod_slice_from_bytes::<[f32; 4]>(
                slices[7],
                1,
                "resident checkpoint classical and total energy",
            )?[0];
            if !classical_total.iter().all(|value| value.is_finite()) {
                return Err(Error::Numerical(
                    "resident final energy is non-finite".into(),
                ));
            }
            let total_energy =
                pod_slice_from_bytes::<[f32; 2]>(slices[5], 1, "resident checkpoint total energy")?
                    [0];
            let control = pod_slice_from_bytes::<GxtbResidentScfControlGpu>(
                slices[6],
                1,
                "resident checkpoint convergence control",
            )?[0];
            Ok(GxtbResidentScfExecutionOutputF32 {
                density: Vec::new(),
                density_beta: Vec::new(),
                weighted_density: Vec::new(),
                weighted_density_beta: Vec::new(),
                derivative_exchange_handoff: Vec::new(),
                coefficients: Vec::new(),
                coefficients_beta: Vec::new(),
                orbital_energies: pod_vec_from_bytes::<f32>(
                    slices[0],
                    n,
                    "resident checkpoint orbital energies",
                )?,
                orbital_energies_beta: match slices.get(11) {
                    Some(beta) => pod_vec_from_bytes::<f32>(
                        beta,
                        n,
                        "resident checkpoint beta orbital energies",
                    )?,
                    None => Vec::new(),
                },
                alpha_occupations: pod_vec_from_bytes::<f32>(
                    slices[1],
                    n,
                    "resident checkpoint alpha occupations",
                )?,
                beta_occupations: pod_vec_from_bytes::<f32>(
                    slices[2],
                    n,
                    "resident checkpoint beta occupations",
                )?,
                #[cfg(feature = "runtime-diagnostics")]
                mixed_fock: Vec::new(),
                #[cfg(feature = "runtime-diagnostics")]
                next_raw_fock: Vec::new(),
                mulliken: super::gxtb_mulliken::decode_mulliken_state(
                    slices[3],
                    slices[4],
                    shell_count,
                    atom_count,
                )?,
                #[cfg(feature = "runtime-diagnostics")]
                exchange_scalar_response: Vec::new(),
                #[cfg(feature = "runtime-diagnostics")]
                diagnostic_base_fock: Vec::new(),
                shell_potential: pod_vec_from_bytes::<[f32; 4]>(
                    slices[8],
                    shell_count,
                    "resident checkpoint shell potential",
                )?,
                #[cfg(feature = "runtime-diagnostics")]
                diagnostic_energy_terms: Vec::new(),
                atom_potential: pod_vec_from_bytes::<[f32; 4]>(
                    slices[9],
                    atom_count * 6,
                    "resident checkpoint atom potential",
                )?,
                atom_scalar_potential: pod_vec_from_bytes::<f32>(
                    slices[10],
                    atom_count,
                    "resident checkpoint atom scalar potential",
                )?,
                device_energy: f64::from(total_energy[0]) + f64::from(total_energy[1]),
                classical_energy: f64::from(classical_total[0]) + f64::from(classical_total[1]),
                total_energy: f64::from(classical_total[2]) + f64::from(classical_total[3]),
                previous_device_energy: f64::from(control.energy[2]) + f64::from(control.energy[3]),
                delta_energy: control.diagnostics[0],
                density_rmsd: control.diagnostics[1],
                cycles: control.flags[1] as usize,
                converged: control.flags[2] != 0,
                error_code: control.flags[3],
            })
        })
    }

    /// Join one scheduling checkpoint. Returns whether the SCF controller has
    /// stopped; a stopping fused checkpoint is retained as the final output.
    fn finish_gxtb_resident_checkpoint(
        ticket: ResidentCheckpointTicket,
        progress_callback: Option<&crate::scf::ScfProgressCallback>,
        max_cycles: usize,
        checkpoint_output: &mut Option<GxtbResidentScfExecutionOutputF32>,
    ) -> Result<bool> {
        match ticket {
            ResidentCheckpointTicket::Control(ticket) => {
                let control = ticket.wait_decode(|slices| {
                    Ok(pod_slice_from_bytes::<GxtbResidentScfControlGpu>(
                        slices[0],
                        1,
                        "resident scheduling control",
                    )?[0])
                })?;
                emit_resident_progress(progress_callback, control, max_cycles);
                Ok(control.flags[0] == 0)
            }
            ResidentCheckpointTicket::Fused(ticket, layout) => {
                let output = Self::decode_gxtb_resident_energy_checkpoint(ticket, layout)?;
                if let Some(callback) = progress_callback {
                    callback.emit(crate::scf::ScfProgress {
                        iteration: output.cycles, max_iterations: max_cycles,
                        electronic_temperature: 0.0, energy: output.device_energy,
                        delta_e: f64::from(output.delta_energy), density_rmsd: f64::from(output.density_rmsd),
                        orbital_gradient: 0.0, status: crate::scf::ConvergenceStatus::NotConverged,
                    });
                }
                // A failing checkpoint already produced its terminal certificate.
                // Starting it again would erase that evidence.
                let stopped = output.error_code != 0 || output.converged;
                if stopped {
                    *checkpoint_output = Some(output);
                }
                Ok(stopped)
            }
        }
    }

    /// Potential replacement changes storage buffers captured by the SCF graph.
    /// Preserve the accepted device density, then rebuild its bind groups on the
    /// next run. Algebra storage can be reused without retaining stale operators.
    pub(super) fn invalidate_gxtb_resident_potential_graph(&self) {
        let previous = self.gxtb_resident_scf.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner).take();
        if let Some(previous) = previous {
            *self.gxtb_restart_density.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((
                    previous.density().clone(), previous.final_density_beta().cloned(),
                ));
            previous.retain_algebra(self);
        }
    }

    /// Submit the full device-controlled budget and terminal state together.
    /// Warm eigensolves that exhaust their sweep budget are refined by the
    /// next cycle; the device controller never accepts such a cycle.
    pub(crate) fn run_gxtb_resident_scf_f32(
        &self,
        input: GxtbResidentScfExecutionInputF32<'_>,
    ) -> Result<GxtbResidentScfExecutionOutputF32> {
        let result = self.run_gxtb_resident_scf_once_f32(input);
        if let Ok(output) = result.as_ref() {
            if let Some(callback) = input.progress_callback {
                callback.emit(crate::scf::ScfProgress {
                    iteration: output.cycles, max_iterations: input.max_cycles,
                    electronic_temperature: 0.0, energy: output.device_energy,
                    delta_e: f64::from(output.delta_energy), density_rmsd: f64::from(output.density_rmsd),
                    orbital_gradient: 0.0,
                    status: if output.converged { crate::scf::ConvergenceStatus::FullyConverged }
                        else { crate::scf::ConvergenceStatus::MaxIterationsReached },
                });
            }
            *self
                .gxtb_last_resident_cycles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(output.cycles);
        }
        result
    }

    fn run_gxtb_resident_scf_once_f32(
        &self,
        input: GxtbResidentScfExecutionInputF32<'_>,
    ) -> Result<GxtbResidentScfExecutionOutputF32> {
        let internal_scope = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let memory_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let d4 = Some(input.d4.input());
        let mut retained = self
            .gxtb_resident_scf
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let reuse = retained
            .as_ref()
            .is_some_and(|graph| graph.matches_request(&input));
        let independent_density = self.gxtb_independent_density.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner).take();
        let independent_restart = independent_density.is_some();
        let restart_density = if let Some(reference) = independent_density {
            if !input.restart_device_state || reference.nao != input.mulliken.ao_to_shell.len()
                || reference.matrices.len() != input.nspin
            {
                return Err(Error::InvalidInput("independent restart changed the AO or spin dimension".into()));
            }
            Some((reference.matrices[0].clone(), reference.matrices.get(1).cloned()))
        } else if input.restart_device_state {
            if let Some(previous) = retained.as_ref() {
                if previous.n != input.mulliken.ao_to_shell.len() || previous.nspin != input.nspin {
                    return Err(Error::InvalidInput(
                        "resident restart changed the AO or spin dimension".into(),
                    ));
                }
                Some((
                    previous.density().clone(),
                    previous.final_density_beta().cloned(),
                ))
            } else {
                let (density, density_beta) = self
                    .gxtb_restart_density
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone()
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "resident restart has no retained device density".into(),
                        )
                    })?;
                if (input.nspin > 1) != density_beta.is_some() {
                    return Err(Error::InvalidInput(
                        "resident restart changed the spin dimension".into(),
                    ));
                }
                Some((density, density_beta))
            }
        } else {
            None
        };
        let n = input.mulliken.ao_to_shell.len();
        if !reuse {
            if let Some(previous) = retained.take() {
                previous.retain_algebra(self);
            }
            let (cached_orthogonalizer, overlap_buffer) = {
                let guard = self
                    .gxtb_scf_fock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let fock = guard.as_ref().ok_or_else(|| {
                    Error::InvalidInput("resident SCF requires device one-electron buffers".into())
                })?;
                (fock.orthogonalizer.clone(), fock.overlap_buffer.clone())
            };
            let (orthogonalizer, orthogonalizer_status) = match cached_orthogonalizer {
                Some(pair) => pair,
                None => {
                    let pair = if let Some(geometry)=input.pre_scf.device_one_electron.as_ref().and_then(|one|one.periodic_geometry.as_ref()) {
                        let metric=geometry.metric(self,&overlap_buffer,n)?;
                        (metric.result.clone(),metric.status.clone())
                    } else {self.lowdin_from_overlap_f32(&overlap_buffer,n)?};
                    if let Some(fock) = self
                        .gxtb_scf_fock
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .as_mut()
                    {
                        fock.orthogonalizer = Some(pair.clone());
                    }
                    pair
                }
            };
            let occupied_count = input.electron_counts[0] as usize;
            // The occupied factor supplies the gauge-invariant force source only.
            let attach_occupied =
                input.force_stationarity && occupied_count > 0 && occupied_count < n;
            let repulsion_kernel =
                self.gxtb_prepared_repulsion_kernel_f32(input.repulsion_model, input.pre_scf)?;
            *retained = Some(GxtbResidentCanonicalMacrocycle::new_with_physics(
                self,
                GxtbResidentCanonicalMacrocycleInput {
                    force_stationarity: attach_occupied,
                    orthogonalizer: &orthogonalizer,
                    orthogonalizer_status: &orthogonalizer_status,
                    electron_counts: input.electron_counts,
                    max_jacobi_sweeps: input.max_jacobi_sweeps,
                    jacobi_tolerance: input.jacobi_tolerance,
                    mulliken: input.mulliken,
                    shell_meta: input.shell_meta,
                    atom_count: input.atom_count,
                    max_local_shells: input.max_local_shells,
                    kfock_coefficients: GxtbKfockResidentCoefficientInputF32 {
                        pair_base_sp: match input.pre_scf.device_one_electron.as_ref().and_then(|one|one.periodic_geometry.as_ref()).and_then(|geometry|geometry.gamma.as_ref()) {
                            Some(gamma)=>KfockPairBase::Device(&gamma.matrix),
                            None=>KfockPairBase::Host(input.kfock_pair_base_sp),
                        },
                        pair_prefactor: input.kfock_pair_prefactor,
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
                    kernel_matrix: &repulsion_kernel,
                    charge_parameters: input.repulsion_charge_parameters,
                    atom_count: input.atom_count,
                }),
                d4,
                input.external_field,
            )?);
        }
        let graph = retained
            .as_mut()
            .expect("resident SCF graph prepared above");
        graph.force_stationarity = input.force_stationarity;
        graph
            .control
            .set_occupied_force(self, input.force_stationarity && graph.occupied.is_some());
        graph.density_fock.update_external_field(self, input.external_field);
        graph.canonical_orbitals_valid = false;
        if !reuse {
            graph.classical = Some(input.d4.classical(
                self,
                graph.final_total_energy(),
                input
                    .pre_scf
                    .atomic_increment_energies
                    .as_slice()
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "resident atomic increments require contiguous storage".into(),
                        )
                    })?,
            )?);
        }

        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("resident SCF terminal AO-square overflows usize".to_string())
        })?;
        let shell_count = input.mulliken.reference_shell.len();
        let atom_count = input.mulliken.reference_atom.len();
        let stage_timestamps = GpuStageTimestampQueries::new(
            self,
            "resident_complete_macrocycle_cycle_1",
            RESIDENT_SCF_TIMESTAMP_STAGES,
        )?;
        #[cfg(feature = "runtime-diagnostics")]
        let trace_cycles = std::env::var_os("TB_DEBUG_RESIDENT_CYCLE_TRACE").is_some();
        #[cfg(not(feature = "runtime-diagnostics"))]
        let trace_cycles = false;
        #[cfg(feature = "runtime-diagnostics")]
        let parity_diagnostic = std::env::var_os("TB_DEBUG_RESIDENT_PARITY").is_some();
        #[cfg(not(feature = "runtime-diagnostics"))]
        let parity_diagnostic = false;
        let certified_terminal = graph.terminal.is_some();
        let fused_terminal_checkpoint = input.restart_device_state
            && !trace_cycles
            && !input.build_xmat
            && !input.materialize_host_state
            && !parity_diagnostic
            && stage_timestamps.is_none();
        let classical = graph
            .classical
            .as_ref()
            .expect("resident classical graph prepared above");
        let mut classical_static_pending = !reuse || matches!(input.d4, ScfDispersion::Bulk(_));
        let mut checkpoint_output = None;
        // Bound native command residency as well as individual command buffers.
        // Scalar checkpoints avoid encoding the unused remainder of the SCF budget;
        // all density, Fock, eigensystem and convergence decisions stay on device.
        let previous_cycles = self
            .gxtb_last_resident_cycles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .unwrap_or(usize::MAX);
        let batch_cycles = resident_command_batch_cycles(
            trace_cycles,
            input.restart_device_state,
            previous_cycles,
            n,
        );
        const COMMAND_BATCHES_PER_SUBMISSION: usize = 2;
        let mut trace_clock = std::time::Instant::now();
        let mut commands = Vec::with_capacity(COMMAND_BATCHES_PER_SUBMISSION);
        // Without a terminal refinement nothing can reactivate the device
        // controller, so cycles after convergence are gated no-op dispatches.
        // Each batch is then submitted with its scalar checkpoint as soon as it
        // is encoded, and the host joins the previous checkpoint only after the
        // next batch is queued: the device never waits for host encoding.
        let pipelined = !trace_cycles && graph.terminal.is_none();
        let checkpoint_layout = ResidentEnergyCheckpointLayout { n, shell_count, atom_count };
        let mut pending: Option<ResidentCheckpointTicket> = None;
        for first in (0..graph.max_cycles).step_by(batch_cycles) {
            let end = (first + batch_cycles).min(graph.max_cycles);
            let mut batch = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("resident g-xTB SCF command batch"),
                });
            if first == 0 {
                graph.reset(&mut batch)?;
                if let ScfDispersion::Bulk(plan) = input.d4 {
                    plan.encode(self, &mut batch);
                    let guard=self.gxtb_potential.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard.as_ref().and_then(|p|p.periodic_plan.as_ref()).ok_or_else(||Error::InvalidInput("bulk SCF requires resident electrostatics".into()))?.encode(self,&mut batch);
                }
                if let Some(geometry) = input.pre_scf.device_one_electron.as_ref()
                    .and_then(|owner| owner.periodic_geometry.as_ref()) {
                    batch.copy_buffer_to_buffer(&geometry.descriptors.status, 0, &graph.control.external_status, 4, 4);
                }
                if let Some((density, density_beta)) = restart_density.as_ref() {
                    if (independent_restart || !reuse) && density != graph.density_fock.density() {
                        batch.copy_buffer_to_buffer(
                            density,
                            0,
                            graph.density_fock.density(),
                            0,
                            (square * size_of::<f32>()) as u64,
                        );
                    }
                    if let (false, Some(source_beta), Some(target_beta)) =
                        (reuse && !independent_restart, density_beta.as_ref(), graph.final_density_beta())
                    {
                        if source_beta != target_beta {
                            batch.copy_buffer_to_buffer(
                                source_beta,
                                0,
                                target_beta,
                                0,
                                (square * size_of::<f32>()) as u64,
                            );
                        }
                    }
                }
                graph.encode_initial_fock(
                    self,
                    &mut batch,
                    (!input.restart_device_state).then_some(input.initial_density),
                    (!input.restart_device_state && input.nspin > 1)
                        .then_some(input.initial_density_beta),
                    input.initial_populations,
                )?;
            }
            graph.encode_iteration_range(
                self,
                &mut batch,
                first..end,
                stage_timestamps.as_ref(),
                input.restart_device_state,
                // Geometry invalidation takes the complete graph out of this
                // cache. Compatible buffer sizes alone never authorize reuse.
                input.restart_spectral_basis && !independent_restart && reuse && graph.warm_basis_valid,
            )?;
            graph.warm_basis_valid = true;
            if !trace_cycles {
                // The final group shares its submission with terminal materialization.
                let joined = if end == graph.max_cycles
                    || (!pipelined && commands.len() + 1 < COMMAND_BATCHES_PER_SUBMISSION)
                {
                    commands.push(batch.finish());
                    if !pipelined {
                        continue;
                    }
                    pending.take()
                } else {
                    let ticket = if fused_terminal_checkpoint {
                        let ticket = self.begin_gxtb_resident_energy_checkpoint(
                            graph,
                            classical,
                            batch,
                            std::mem::take(&mut commands),
                            classical_static_pending,
                            checkpoint_layout,
                        )?;
                        classical_static_pending = false;
                        ResidentCheckpointTicket::Fused(ticket, checkpoint_layout)
                    } else {
                        ResidentCheckpointTicket::Control(self.begin_readback_many_impl(
                            batch,
                            &[(
                                graph.final_control(),
                                size_of::<GxtbResidentScfControlGpu>(),
                            )],
                            std::mem::take(&mut commands),
                            Cow::Borrowed("resident SCF scheduling checkpoint"),
                        )?)
                    };
                    if pipelined {
                        pending.replace(ticket)
                    } else {
                        Some(ticket)
                    }
                };
                if let Some(ticket) = joined {
                    if Self::finish_gxtb_resident_checkpoint(
                        ticket,
                        input.progress_callback,
                        input.max_cycles,
                        &mut checkpoint_output,
                    )? {
                        // Queued batches past convergence are device-gated no-ops.
                        commands.clear();
                        break;
                    }
                }
                continue;
            }
            let coefficient_bytes = graph.diis.coefficients().size() as usize;
            let jacobi_bytes = size_of::<super::block_jacobi::BlockJacobiState>();
            let sources = if trace_cycles {
                vec![
                    (
                        graph.final_control(),
                        size_of::<GxtbResidentScfControlGpu>(),
                    ),
                    (graph.diis.coefficients(), coefficient_bytes),
                    (
                        graph.spectral.decomposition_state(0).expect("primary spectral state"),
                        jacobi_bytes,
                    ),
                ]
            } else {
                vec![(
                    graph.final_control(),
                    size_of::<GxtbResidentScfControlGpu>(),
                )]
            };
            let (control, coefficients, jacobi) = self
                .begin_readback_many(batch, &sources, "resident g-xTB SCF batch control")?
                .wait_decode(|slices| {
                    let control = pod_slice_from_bytes::<GxtbResidentScfControlGpu>(
                        slices[0],
                        1,
                        "resident batch control",
                    )?[0];
                    let (coefficients, jacobi) = if trace_cycles {
                        (
                            pod_vec_from_bytes::<f32>(
                                slices[1],
                                coefficient_bytes / size_of::<f32>(),
                                "resident DIIS coefficients",
                            )?,
                            Some(pod_slice_from_bytes::<super::block_jacobi::BlockJacobiState>(
                                slices[2],
                                1,
                                "resident Jacobi state",
                            )?[0]),
                        )
                    } else {
                        (Vec::new(), None)
                    };
                    Ok((control, coefficients, jacobi))
                })?;
            emit_resident_progress(input.progress_callback, control, input.max_cycles);
            if let Some(jacobi) = jacobi {
                eprintln!(
                    "DBG_RESIDENT_JACOBI iter={} wall_ms={:.3} sweeps={} converged={} error={} off={:.3e} diagonal={:.3e} tolerance={:.3e}",
                    control.flags[1],
                    trace_clock.elapsed().as_secs_f64() * 1e3,
                    jacobi.flags[2], jacobi.flags[3], jacobi.flags[0],
                    jacobi.norms[0], jacobi.norms[1], jacobi.norms[3],
                );
                trace_clock = std::time::Instant::now();
            }
            if trace_cycles {
                eprintln!(
                    "DBG_RESIDENT_SCF_CONV iter={} energy={:.16e} delta_e={:.16e} delta_p={:.16e} energy_latch={} density_latch={} active={} error={} coefficients={:?}",
                    control.flags[1],
                    f64::from(control.diagnostics[2]) + f64::from(control.diagnostics[3]),
                    control.diagnostics[0],
                    control.diagnostics[1],
                    control.latch[0],
                    control.latch[1],
                    control.flags[0],
                    control.flags[3],
                    coefficients,
                );
            }
            if control.flags[0] == 0 {
                break;
            }
        }
        if let Some(output) = checkpoint_output {
            let validation = super::block_on(validation_scope.pop());
            let memory = super::block_on(memory_scope.pop());
            let internal = super::block_on(internal_scope.pop());
            if let Some(error) = validation.or(memory).or(internal) {
                return Err(Error::External(format!(
                    "resident g-xTB SCF command submission failed: {error}"
                )));
            }
            if output.error_code != 0 {
                let certificate = if let Some(terminal) = graph.terminal.as_ref() {
                    Some(self.readback_many(
                        &[(&terminal.state, size_of::<TerminalCertificateGpu>())],
                        "failed fused resident terminal certificate",
                        |s| Ok(pod_slice_from_bytes::<TerminalCertificateGpu>(s[0],1,"certificate")?[0]),
                    )?)
                } else { None };
                return Err(Error::Numerical(format!(
                    "resident g-xTB fused checkpoint failed: code={} cycles={} delta_energy={:e} fock_rms={:e} certificate={certificate:?}",
                    output.error_code, output.cycles, output.delta_energy, output.density_rmsd,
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
            return Ok(output);
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident g-xTB terminal materialization"),
            });
        if certified_terminal {
            graph.encode_certified_terminal(self, &mut encoder)?;
        }
        if certified_terminal && input.materialize_host_state {
            graph.encode_canonical_orbitals(self, &mut encoder)?;
        }
        graph
            .density_fock
            .encode_final_atom_scalar(self, &mut encoder);
        if input.build_xmat {
            graph.encode_force_weighted_density(self, &mut encoder)?;
        }
        let classical = graph
            .classical
            .as_ref()
            .expect("resident classical graph prepared above");
        if classical_static_pending {
            classical.encode_static(self, &mut encoder);
        }
        classical.encode_total(self, &mut encoder);
        if let Some(timestamps) = stage_timestamps.as_ref() {
            timestamps.resolve(&mut encoder);
        }
        let mut sources = vec![
            (graph.final_orbital_energies(), n * size_of::<f32>()),
            (graph.final_alpha_occupations(), n * size_of::<f32>()),
            (graph.final_beta_occupations(), n * size_of::<f32>()),
            (
                graph.final_shell_state(),
                shell_count * size_of::<[f32; 4]>(),
            ),
            (
                graph.final_atom_state(),
                atom_count * size_of::<AtomMullikenStateGpu>(),
            ),
            (graph.final_total_energy(), size_of::<[f32; 2]>()),
            (
                graph.final_control(),
                size_of::<GxtbResidentScfControlGpu>(),
            ),
        ];
        let classical_index = sources.len();
        sources.push((&classical.energy, size_of::<[f32; 4]>()));
        let fock_guard = self
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fock = fock_guard.as_ref().expect("resident Fock lifetime");
        let potential_start = sources.len();
        sources.push((&fock.shell_buffer, shell_count * size_of::<[f32; 4]>()));
        sources.push((&fock.atom_buffer, atom_count * 6 * size_of::<[f32; 4]>()));
        sources.push((
            graph.density_fock.final_atom_scalar(),
            atom_count * size_of::<f32>(),
        ));
        let beta_orbital_energies_index = graph.final_orbital_energies_beta().map(|buffer| {
            let index = sources.len();
            sources.push((buffer, n * size_of::<f32>()));
            index
        });
        let timestamp_index = stage_timestamps.as_ref().map(|timestamps| {
            let index = sources.len();
            sources.push((timestamps.resolve_buffer(), timestamps.result_bytes()));
            index
        });
        let weighted_index = if input.build_xmat {
            let index = sources.len();
            sources.push((graph.final_weighted_density(), square * size_of::<f32>()));
            if let Some(beta) = graph.final_weighted_density_beta() {
                sources.push((beta, square * size_of::<f32>()));
            }
            Some(index)
        } else {
            None
        };
        // Join the O(nshell) derivative source to the existing terminal readback.
        // Scalar energy requests keep their original transfer contract.
        let derivative_handoff_index = if input.build_xmat {
            let index = sources.len();
            sources.push((graph.final_exchange_scalar_response(), shell_count * size_of::<f32>()));
            Some(index)
        } else {
            None
        };
        #[cfg(feature = "runtime-diagnostics")]
        let diagnostic_start = sources.len();
        #[cfg(feature = "runtime-diagnostics")]
        let diagnostic = std::env::var_os("TB_DEBUG_RESIDENT_PARITY").is_some();
        #[cfg(feature = "runtime-diagnostics")]
        if diagnostic {
            sources.push((fock.alpha_fock(), square * size_of::<f32>()));
            sources.push((graph.final_mixed_fock(), square * size_of::<f32>()));
            sources.push((graph.final_next_raw_fock(), square * size_of::<f32>()));
            sources.push((
                graph.final_exchange_scalar_response(),
                shell_count * size_of::<f32>(),
            ));
            sources.push((
                &graph.control.potential_energy,
                GxtbResidentScfControl::potential_energy_partial_count(shell_count)
                    * size_of::<[f32; 2]>(),
            ));
            sources.push((graph.exchange_energy(), size_of::<[f32; 2]>()));
            sources.push((
                graph.extra_energy(),
                RESIDENT_EXTRA_ENERGY_SLOTS * size_of::<[f32; 2]>(),
            ));
        }
        let orbital_state_index = if input.materialize_host_state {
            let index = sources.len();
            sources.push((graph.final_density(), square * size_of::<f32>()));
            sources.push((graph.final_coefficients(), square * size_of::<f32>()));
            if let (Some(density_beta), Some(coeff_beta)) = (
                graph.final_density_beta(),
                graph.final_coefficients_beta(),
            ) {
                sources.push((density_beta, square * size_of::<f32>()));
                sources.push((coeff_beta, square * size_of::<f32>()));
            }
            Some(index)
        } else {
            None
        };
        let certificate_index =
            if certified_terminal && crate::diagnostics::flag("TB_DEBUG_RESIDENT_PARITY") {
                graph.terminal.as_ref().map(|terminal| {
                    let index = sources.len();
                    sources.push((&terminal.state, size_of::<TerminalCertificateGpu>()));
                    index
                })
            } else {
                None
            };
        let ticket = self.begin_readback_many_impl(
            encoder,
            &sources,
            commands,
            Cow::Borrowed("production resident g-xTB SCF terminal state"),
        )?;
        let validation = super::block_on(validation_scope.pop());
        let memory = super::block_on(memory_scope.pop());
        let internal = super::block_on(internal_scope.pop());
        if let Some(error) = validation.or(memory).or(internal) {
            return Err(Error::External(format!(
                "resident g-xTB SCF command submission failed: {error}"
            )));
        }
        let has_beta = graph.nspin > 1;
        let output = ticket.wait_decode(|slices| {
                if let Some(index) = certificate_index {
                    let cert = pod_slice_from_bytes::<TerminalCertificateGpu>(slices[index],1,"terminal certificate")?[0];
                    eprintln!("RESIDENT_TERMINAL n={n} corrections={} enabled={} failed={} initial_stationarity={:e} final_stationarity={:e} metric={:e} electron_error={:e} secant_alpha={:e} canonical_residual={:e}",
                        cert.flags[1],cert.flags[0],cert.flags[3],cert.residuals[0],cert.residuals[1],cert.quality[0],cert.quality[3],cert.residuals[3],cert.residuals[2]);
                }
                let classical_total = pod_vec_from_bytes::<[f32; 4]>(
                    slices[classical_index], 1, "resident classical and total energy",
                )?[0];
                if !classical_total.iter().all(|value| value.is_finite()) {
                    return Err(Error::Numerical("resident final energy is non-finite".into()));
                }
                let total_energy =
                    pod_vec_from_bytes::<[f32; 2]>(slices[5], 1, "resident final total energy")?
                        [0];
                let control = pod_vec_from_bytes::<GxtbResidentScfControlGpu>(
                    slices[6],
                    1,
                    "resident final convergence control",
                )?[0];
                let mulliken = super::gxtb_mulliken::decode_mulliken_state(
                    slices[3],
                    slices[4],
                    shell_count,
                    atom_count,
                )?;
                if let (Some(timestamps), Some(index)) = (stage_timestamps.as_ref(), timestamp_index) {
                    timestamps.emit_bytes(slices[index])?;
                }
                Ok(GxtbResidentScfExecutionOutputF32 {
                    density: match orbital_state_index {
                        Some(index) => pod_vec_from_bytes::<f32>(slices[index], square, "resident final density")?,
                        None => Vec::new(),
                    },
                    density_beta: match (orbital_state_index, has_beta) {
                        (Some(index), true) => pod_vec_from_bytes::<f32>(slices[index + 2], square, "resident final beta density")?,
                        _ => Vec::new(),
                    },
                    weighted_density: match weighted_index {
                        Some(index) => pod_vec_from_bytes::<f32>(slices[index], square, "resident final weighted density")?,
                        None => Vec::new(),
                    },
                    weighted_density_beta: match (weighted_index, has_beta) {
                        (Some(index), true) => pod_vec_from_bytes::<f32>(slices[index + 1], square, "resident final beta weighted density")?,
                        _ => Vec::new(),
                    },
                    derivative_exchange_handoff: match derivative_handoff_index {
                        Some(index) => pod_vec_from_bytes::<f32>(slices[index], shell_count, "resident derivative exchange handoff")?,
                        None => Vec::new(),
                    },
                    coefficients: match orbital_state_index {
                        Some(index) => pod_vec_from_bytes::<f32>(slices[index + 1], square, "resident final coefficients")?,
                        None => Vec::new(),
                    },
                    coefficients_beta: match (orbital_state_index, has_beta) {
                        (Some(index), true) => pod_vec_from_bytes::<f32>(slices[index + 3], square, "resident final beta coefficients")?,
                        _ => Vec::new(),
                    },
                    orbital_energies: pod_vec_from_bytes::<f32>(
                        slices[0],
                        n,
                        "resident final orbital energies",
                    )?,
                    orbital_energies_beta: match beta_orbital_energies_index {
                        Some(index) => pod_vec_from_bytes::<f32>(
                            slices[index],
                            n,
                            "resident final beta orbital energies",
                        )?,
                        None => Vec::new(),
                    },
                    alpha_occupations: pod_vec_from_bytes::<f32>(
                        slices[1],
                        n,
                        "resident final alpha occupations",
                    )?,
                    beta_occupations: pod_vec_from_bytes::<f32>(
                        slices[2],
                        n,
                        "resident final beta occupations",
                    )?,
                    #[cfg(feature = "runtime-diagnostics")]
                    mixed_fock: if diagnostic {
                        pod_vec_from_bytes::<f32>(slices[diagnostic_start + 1], square, "resident final mixed Fock")?
                    } else { Vec::new() },
                    #[cfg(feature = "runtime-diagnostics")]
                    next_raw_fock: if diagnostic {
                        pod_vec_from_bytes::<f32>(slices[diagnostic_start + 2], square, "resident final next raw Fock")?
                    } else { Vec::new() },
                    mulliken,
                    #[cfg(feature = "runtime-diagnostics")]
                    exchange_scalar_response: if diagnostic {
                        pod_vec_from_bytes::<f32>(slices[diagnostic_start + 3], shell_count, "resident final exchange scalar response")?
                    } else { Vec::new() },
                    #[cfg(feature = "runtime-diagnostics")]
                    diagnostic_base_fock: if diagnostic { pod_vec_from_bytes::<f32>(slices[diagnostic_start], square, "base Fock diagnostic")? } else { Vec::new() },
                    shell_potential: pod_vec_from_bytes::<[f32; 4]>(
                        slices[potential_start], shell_count, "resident final shell potential",
                    )?,
                    #[cfg(feature = "runtime-diagnostics")]
                    diagnostic_energy_terms: if diagnostic {
                        let mut terms = vec![
                            {
                                let partials = pod_vec_from_bytes::<[f32; 2]>(
                                    slices[diagnostic_start + 4],
                                    GxtbResidentScfControl::potential_energy_partial_count(shell_count),
                                    "resident potential energy",
                                )?;
                                let sum = partials.iter().map(|p| f64::from(p[0]) + f64::from(p[1])).sum::<f64>();
                                [sum as f32, (sum - f64::from(sum as f32)) as f32]
                            },
                            pod_slice_from_bytes::<[f32; 2]>(slices[diagnostic_start + 5], 1, "resident exchange energy")?[0],
                        ];
                        terms.extend_from_slice(pod_slice_from_bytes::<[f32; 2]>(
                            slices[diagnostic_start + 6], RESIDENT_EXTRA_ENERGY_SLOTS, "resident extra energy",
                        )?);
                        terms
                    } else { Vec::new() },
                    atom_potential: pod_vec_from_bytes::<[f32; 4]>(
                        slices[potential_start + 1], atom_count * 6, "resident final atom potential",
                    )?,
                    atom_scalar_potential: pod_vec_from_bytes::<f32>(
                        slices[potential_start + 2], atom_count, "resident final atom scalar potential",
                    )?,
                    device_energy: f64::from(total_energy[0]) + f64::from(total_energy[1]),
                    classical_energy: f64::from(classical_total[0]) + f64::from(classical_total[1]),
                    total_energy: f64::from(classical_total[2]) + f64::from(classical_total[3]),
                    previous_device_energy: f64::from(control.energy[2])
                        + f64::from(control.energy[3]),
                    delta_energy: control.diagnostics[0],
                    density_rmsd: control.diagnostics[1],
                    cycles: control.flags[1] as usize,
                    converged: control.flags[2] != 0,
                    error_code: control.flags[3],
                })
            })?;

        if output.error_code == 4 {
            let mut jacobi_sources = vec![(
                graph
                    .spectral
                    .decomposition_state(0)
                    .expect("primary spectral state"),
                size_of::<super::block_jacobi::BlockJacobiState>(),
            )];
            if let Some(state_beta) = graph.spectral.decomposition_state(1) {
                jacobi_sources.push((
                    state_beta,
                    size_of::<super::block_jacobi::BlockJacobiState>(),
                ));
            }
            let states = self.readback_many(
                &jacobi_sources,
                "failed resident eigensolver state",
                |slices| {
                    slices
                        .iter()
                        .map(|slice| {
                            Ok(
                                pod_slice_from_bytes::<super::block_jacobi::BlockJacobiState>(
                                    slice,
                                    1,
                                    "failed Jacobi state",
                                )?[0],
                            )
                        })
                        .collect::<Result<Vec<_>>>()
                },
            )?;
            let state = states
                .iter()
                .find(|s| s.flags[0] != 0)
                .copied()
                .unwrap_or(states[0]);
            return Err(Error::Numerical(format!(
                "resident g-xTB SCF eigensolver failed after {} cycles: Jacobi flags={:?} norms={:?}",
                output.cycles, state.flags, state.norms,
            )));
        }
        if output.error_code == 5 {
            if let Some(terminal) = graph.terminal.as_ref() {
                let certificate = self.readback_many(
                    &[(&terminal.state, size_of::<TerminalCertificateGpu>())],
                    "failed resident terminal certificate",
                    |s| Ok(pod_slice_from_bytes::<TerminalCertificateGpu>(s[0],1,"certificate")?[0]),
                )?;
                return Err(Error::Numerical(format!(
                    "resident g-xTB SCF terminal certificate failed after {} cycles: flags={:?} residuals={:?} quality={:?}",
                    output.cycles, certificate.flags, certificate.residuals, certificate.quality,
                )));
            }
        }
        if output.error_code != 0 {
            return Err(Error::Numerical(format!(
                "resident g-xTB SCF device control reported error code {} after {} cycles",
                output.error_code, output.cycles
            )));
        }
        graph.canonical_orbitals_valid =
            certified_terminal && input.materialize_host_state && output.converged;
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

    #[test]
    fn potential_energy_preserves_cancellation_low_part() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        let params = context.create_uniform(
            "potential cancellation params",
            &GxtbResidentPotentialEnergyParamsGpu {
                counts: [3, 1, 0, 0],
                offsets0: [0, 3, 6, 15],
                offsets1: [18, 27, 0, 0],
                switch_values: [0.0; 4],
            },
        );
        let control = context
            .create_storage(
                "potential cancellation control",
                &[GxtbResidentScfControlGpu {
                    flags: [1, 0, 0, 0],
                    ..GxtbResidentScfControlGpu::zeroed()
                }],
            )
            .unwrap();
        let shell = context
            .create_storage(
                "potential cancellation charges",
                &[[1.0_f32, 0.0, 0.0, 0.0]; 3],
            )
            .unwrap();
        let atom = context
            .create_storage(
                "potential cancellation atom",
                &[AtomMullikenStateGpu::zeroed()],
            )
            .unwrap();
        let owners = context
            .create_storage("potential cancellation owners", &[0_u32; 3])
            .unwrap();
        let scalar = context
            .create_storage("potential cancellation scalar", &[0.0_f32])
            .unwrap();
        let aes = context
            .create_storage("potential cancellation AES", &[[0.0_f32; 4]; 6])
            .unwrap();
        let output = context
            .create_output::<[f32; 2]>("potential cancellation energy", 1)
            .unwrap();
        // The reduction tree first combines lanes 0 and 2. Losing that low part
        // incorrectly returns zero when lane 1 subsequently cancels the large term.
        let mut values = [0.0_f32; 30];
        values[..3].copy_from_slice(&[1.0e8, -1.0e8, 1.0]);
        let data = context
            .create_storage("potential cancellation tables", &values)
            .unwrap();
        let expected: f64 = values[..3].iter().map(|&value| f64::from(value)).sum();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        context.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_resident_potential_energy_reduce_main").unwrap(),
            &[
                (0, &params),
                (1, &control),
                (2, &shell),
                (3, &atom),
                (4, &owners),
                (5, &data),
                (6, &output),
                (7, &scalar),
                (8, &aes),
            ],
            [1, 1, 1],
        );
        let result = context
            .begin_readback_many(
                encoder,
                &[(&output, size_of::<[f32; 2]>())],
                "potential cancellation result",
            )
            .unwrap()
            .wait_decode(|slices| {
                Ok(pod_slice_from_bytes::<[f32; 2]>(slices[0], 1, "potential cancellation")?[0])
            })
            .unwrap();
        assert_eq!(f64::from(result[0]) + f64::from(result[1]), expected);
    }

    #[test]
    fn total_energy_preserves_product_and_component_low_parts() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        for n in [1, 16, 66, 264] {
            let params = context.create_uniform(
                "total energy test parameters",
                &GxtbResidentEnergyParamsGpu {
                    n: n as u32,
                    shell_count: 1,
                    extra_count: 2,
                    reserved0: 0,
                },
            );
            let control = context
                .create_storage(
                    "total energy test control",
                    &[GxtbResidentScfControlGpu {
                        flags: [1, 0, 0, 0],
                        ..GxtbResidentScfControlGpu::zeroed()
                    }],
                )
                .unwrap();
            let p: Vec<f32> = (0..n * n)
                .map(|i| ((i * 19 + 3) % 97) as f32 / 127.3 - 0.3)
                .collect();
            let h: Vec<f32> = (0..n * n)
                .map(|i| ((i * 23 + 7) % 103) as f32 / 37.7 - 1.3)
                .collect();
            let potential = [3.25_f32, 7.0e-8];
            let exchange = [-1.75_f32, -3.0e-8];
            let extra = [[0.125_f32, 1.0e-9], [-0.75_f32, 9.0e-9]];
            let mut expected = 0.0_f64;
            let mut magnitude = 0.0_f64;
            for (&p, &h) in p.iter().zip(&h) {
                expected += f64::from(p) * f64::from(h);
                magnitude += (f64::from(p) * f64::from(h)).abs();
            }
            for &value in potential
                .iter()
                .chain(&exchange)
                .chain(extra.iter().flatten())
            {
                expected += f64::from(value);
                magnitude += f64::from(value).abs();
            }
            let density = context
                .create_storage("total energy test density", &p)
                .unwrap();
            let h0 = context.create_storage("total energy test H0", &h).unwrap();
            let potential = context
                .create_storage("total energy test potential", &[potential])
                .unwrap();
            let exchange = context
                .create_storage("total energy test exchange", &exchange)
                .unwrap();
            let extra = context
                .create_storage("total energy test extras", &extra)
                .unwrap();
            let output = context
                .create_output::<[f32; 2]>("total energy test result", 1)
                .unwrap();
            let partials = context
                .create_output::<[f32; 2]>(
                    "total energy test partials",
                    GxtbResidentScfControl::energy_partial_count(n).unwrap(),
                )
                .unwrap();
            let mut encoder = context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            context.encode_dispatch(
                &mut encoder,
                find_kernel("gxtb_resident_total_energy_partial_main").unwrap(),
                &[(0, &params), (1, &control), (2, &density), (3, &h0), (8, &density),
                  (9, &partials)],
                GxtbResidentScfControl::energy_partial_groups(n).unwrap(),
            );
            context.encode_dispatch(
                &mut encoder,
                find_kernel("gxtb_resident_total_energy_reduce_main").unwrap(),
                &[(0, &params), (1, &control), (4, &potential), (5, &exchange),
                  (6, &extra), (7, &output), (9, &partials)],
                [1, 1, 1],
            );
            let value = context
                .begin_readback_many(
                    encoder,
                    &[(&output, size_of::<[f32; 2]>())],
                    "total energy compensated regression",
                )
                .unwrap()
                .wait_decode(|slices| {
                    Ok(pod_vec_from_bytes::<[f32; 2]>(slices[0], 1, "total energy pair")?[0])
                })
                .unwrap();
            let error = (f64::from(value[0]) + f64::from(value[1]) - expected).abs();
            eprintln!("TOTAL_ENERGY_PAIR n={n} error={error:e} low={:e}", value[1]);
            assert!(
                error <= 2.0e-12 * magnitude.max(1.0),
                "n={n}, error={error:e}"
            );
            assert_ne!(value[1], 0.0, "n={n}: low component discarded");
        }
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
        build_tiny_macrocycle_with_sweep_budget(context, convergence, 32)
    }

    fn build_tiny_macrocycle_with_sweep_budget(
        context: &WebGpuContext,
        convergence: GxtbResidentConvergenceSettings,
        max_jacobi_sweeps: usize,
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
        let pair_base_sp = [[0.2_f32, 0.07]];
        let pair_prefactor = [0.16_f32];
        let ao_coefficients = [[0.12_f32, 0.03]];
        let charge_derivative = [0.015_f32];
        let rotational_derivative = [0.004_f32];
        let repulsion_kernel = context
            .create_storage("tiny repulsion kernel", &[0.0_f32])
            .unwrap();
        let repulsion_charge_parameters = [[1.0_f32, 0.0, 0.0, 0.0]];
        let orthogonalizer = context
            .create_storage("tiny orthogonalizer", &TINY_ORTHOGONALIZER)
            .unwrap();
        let orthogonalizer_status = context
            .create_storage("tiny orthogonalizer status", &[0_u32, 1])
            .unwrap();
        let graph = GxtbResidentCanonicalMacrocycle::new_with_repulsion(
            context,
            GxtbResidentCanonicalMacrocycleInput {
                force_stationarity: false,
                orthogonalizer: &orthogonalizer,
                orthogonalizer_status: &orthogonalizer_status,
                electron_counts: [1.0, 1.0],
                max_jacobi_sweeps,
                jacobi_tolerance: 1.0e-6,
                mulliken: GxtbMullikenInputF32 {
                    overlap: &TINY_OVERLAP,
                    dipole_integrals: &TINY_DIPOLE,
                    quadrupole_integrals: &TINY_QUADRUPOLE,
                    ao_to_shell: &TINY_AO_TO_SHELL,
                    ao_to_atom: &TINY_AO_TO_ATOM,
                    reference_shell: &TINY_REFERENCE_SHELL,
                    reference_atom: &TINY_REFERENCE_ATOM,
                }
                .reference(),
                shell_meta: &shell_meta,
                atom_count: 1,
                max_local_shells: 1,
                kfock_coefficients: GxtbKfockResidentCoefficientInputF32 {
                    pair_base_sp: crate::scf::f32_native::KfockPairBase::Host(&pair_base_sp),
                    pair_prefactor: &pair_prefactor,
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
        .expect("compose tiny canonical resident macrocycle");
        context.write_buffer(
            graph.diis.current_fock(),
            0,
            bytemuck::cast_slice(&TINY_INITIAL_FOCK),
        );
        graph
    }

    #[test]
    #[ignore = "release acceptance: all 6N caffeine vibration force evaluations"]
    fn resident_caffeine_vibrational_displacements_complete() {
        use crate::{ElectronicTemperature, Gxtb, ScfOptions, StateReuse};
        use mctc::io::{read_structure, CoordinateUnit};

        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench_data/caffeine.xyz");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let mut calculation = Gxtb::default()
            .with_execution(crate::xtb::gxtb::scf::ExecutionPolicy::resident_webgpu_required())
            .prepare(structure.clone())
            .unwrap();
        let nao = calculation.basis().nao();
        assert!((33..=96).contains(&nao), "regression must exercise the six-sweep tier");
        let options = ScfOptions {
            electronic_temperature: ElectronicTemperature::Explicit(0.0),
            ..ScfOptions::default()
        };
        let displacement = 0.005 / 0.529177210903;
        let mut evaluations = 0;
        for atom in 0..structure.positions.len() {
            for axis in 0..3 {
                for sign in [-1.0, 1.0] {
                    let mut displaced = structure.clone();
                    displaced.positions[atom][axis] += sign * displacement;
                    calculation.replace_structure(displaced, StateReuse::Preserve).unwrap();
                    let result = calculation.gradient(&options).unwrap_or_else(|error| {
                        panic!("atom {atom}, axis {axis}, sign {sign}: {error}");
                    });
                    assert!(result.energy.convergence.converged);
                    assert!(result.energy.total.is_finite());
                    assert!(result.gradient.iter().all(|value| value.is_finite()));
                    evaluations += 1;
                }
            }
        }
        assert_eq!(evaluations, 6 * structure.positions.len());
        eprintln!("CAFFEINE_VIBRATION nao={nao} force_evaluations={evaluations} displacement_angstrom=0.005");
    }

    #[test]
    fn geometry_invalidation_retains_algebra_and_resets_history() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        let mut reference = None;
        let mut buffers = None;
        for _ in 0..3 {
            let graph = build_tiny_macrocycle(
                &context,
                GxtbResidentConvergenceSettings {
                    max_cycles: 6,
                    energy_threshold: 100.0,
                    density_threshold: 100.0,
                },
            );
            let current = (
                graph.diis.current_fock().clone(),
                graph.diis.previous_mixed_fock().clone(),
                graph.spectral.density(0).unwrap().clone(),
                graph.spectral.coefficients(0).unwrap().clone(),
            );
            if let Some(expected) = buffers.as_ref() {
                assert_eq!(&current, expected);
            }
            buffers = Some(current);
            let mut encoder = context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            graph.reset(&mut encoder).unwrap();
            graph
                .encode_iteration_budget(&context, &mut encoder, None)
                .unwrap();
            let result = context
                .begin_readback_many(
                    encoder,
                    &[
                        (
                            graph.final_control(),
                            size_of::<GxtbResidentScfControlGpu>(),
                        ),
                        (graph.final_density(), size_of::<f32>()),
                    ],
                    "geometry algebra reuse",
                )
                .unwrap()
                .wait_decode(|slices| {
                    Ok((
                        pod_slice_from_bytes::<GxtbResidentScfControlGpu>(
                            slices[0],
                            1,
                            "reused control",
                        )?[0],
                        pod_slice_from_bytes::<f32>(slices[1], 1, "reused density")?[0],
                    ))
                })
                .unwrap();
            assert_eq!(result.0.flags[2..], [1, 0]);
            if let Some(expected) = reference {
                assert_eq!(result, expected);
            }
            reference = Some(result);
            *context.gxtb_resident_scf.lock().unwrap() = Some(graph);
            context.ensure_gxtb_geometry_signature(0xC4A0_0001);
            assert!(
                context.gxtb_resident_scf.lock().unwrap().is_some(),
                "same-generation graph must retain the accepted restart basis"
            );
            context.ensure_gxtb_geometry_signature(0xC4A0_0002);
            assert!(context.gxtb_resident_scf.lock().unwrap().is_none());
            assert!(context.gxtb_scf_fock.lock().unwrap().is_none());
        }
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
                None,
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
        let pair_base_sp = [[0.20_f32, 0.07], [0.18, 0.05], [0.18, 0.05], [0.22, 0.08]];
        let pair_prefactor = [0.16_f32, 0.14, 0.14, 0.17];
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
            pair_base_sp: crate::scf::f32_native::KfockPairBase::Host(&pair_base_sp),
            pair_prefactor: &pair_prefactor,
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
                local_correction_scale_fields: &expected_coefficients.local_correction_scale_fields,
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

        let repulsion_kernel_buffer = context
            .create_storage("canonical repulsion kernel", &repulsion_kernel)
            .unwrap();
        let orthogonalizer_buffer = context
            .create_storage("canonical test orthogonalizer", &orthogonalizer)
            .unwrap();
        let orthogonalizer_status = context
            .create_storage("canonical test orthogonalizer status", &[0_u32, n as u32])
            .unwrap();
        let graph = GxtbResidentCanonicalMacrocycle::new_with_repulsion(
            &context,
            GxtbResidentCanonicalMacrocycleInput {
                force_stationarity: false,
                orthogonalizer: &orthogonalizer_buffer,
                orthogonalizer_status: &orthogonalizer_status,
                electron_counts: [1.0, 1.0],
                max_jacobi_sweeps: 32,
                jacobi_tolerance: 1.0e-6,
                mulliken: mulliken.reference(),
                shell_meta: &shell_meta,
                atom_count: positions.len(),
                max_local_shells: 1,
                kfock_coefficients: coefficient_input,
                convergence: GxtbResidentConvergenceSettings::default(),
            },
            Some(GxtbResidentRepulsionInputF32 {
                kernel_matrix: &repulsion_kernel_buffer,
                charge_parameters: &repulsion_charge_parameters,
                atom_count: positions.len(),
            }),
        )
        .expect("compose canonical resident macrocycle");
        context.write_buffer(
            graph.diis.current_fock(),
            0,
            bytemuck::cast_slice(&initial_raw_fock),
        );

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
        assert_eq!(telemetry.hard_waits, 1);
        assert_eq!(telemetry.readback_calls, 1);
        assert_eq!(telemetry.upload_calls, 0);

        let mut bootstrap = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        graph.reset(&mut bootstrap).unwrap();
        graph
            .encode_initial_fock(
                &context,
                &mut bootstrap,
                Some(&expected_spectral.densities[0]),
                None,
                Some(&expected_base.mulliken),
            )
            .unwrap();
        let initial_fock = context
            .begin_readback_many(
                bootstrap,
                &[(graph.diis.current_fock(), square * size_of::<f32>())],
                "initial GPU Fock parity",
            )
            .unwrap()
            .wait_decode(|slices| pod_vec_from_bytes::<f32>(slices[0], square, "initial GPU Fock"))
            .unwrap();
        assert_slice_close(
            "initial population-to-Fock",
            &initial_fock,
            &expected_next_fock,
            4.0e-5,
        );
    }

    #[test]
    fn controlled_cycle_reduces_compensated_energy_and_retains_terminal_owners() {
        let context = match WebGpuContext::request_blocking() {
            Ok(context) => context,
            Err(error) => {
                eprintln!("skipping resident controlled-cycle test: {error}");
                return;
            }
        };
        let graph = build_tiny_macrocycle(&context, GxtbResidentConvergenceSettings::default());
        assert!(std::ptr::eq(graph.final_density(), graph.density()));
        assert!(std::ptr::eq(
            graph.final_coefficients(),
            graph.coefficients()
        ));
        assert!(std::ptr::eq(
            graph.final_mixed_fock(),
            graph.diis.previous_mixed_fock()
        ));
        assert!(std::ptr::eq(
            graph.final_next_raw_fock(),
            graph.next_raw_fock()
        ));

        context.reset_telemetry();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident controlled cycle and terminal owners"),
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
        let dispatch_count = graph.dispatches_per_cycle;
        assert_eq!(
            graph.indirect_dispatches.size(),
            (dispatch_count * size_of::<ResidentDispatchIndirectArgs>()) as u64,
        );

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
        assert!(
            indirect
                .iter()
                .all(|record| *record == ResidentDispatchIndirectArgs::zeroed()),
            "the reusable schedule must suppress every subsequent cycle",
        );

        let telemetry = context.telemetry_snapshot();
        assert_eq!(telemetry.submissions, 1);
        assert_eq!(telemetry.hard_waits, 1);
        assert_eq!(telemetry.readback_calls, 1);
        assert_eq!(telemetry.upload_calls, 0);
    }

    /// The convergence control accepts a cycle only after both eigensolves
    /// report convergence (Block-Jacobi state word 3).
    fn mark_eigensolves_converged(context: &WebGpuContext, graph: &GxtbResidentCanonicalMacrocycle) {
        for spin in 0..2 {
            if let Some(state) = graph.spectral.decomposition_state(spin) {
                context.write_buffer(state, 0, bytemuck::cast_slice(&[0_u32, 0, 0, 1]));
            }
        }
    }

    #[test]
    fn convergence_control_uses_compensated_energy_low_part() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        let graph = build_tiny_macrocycle(
            &context,
            GxtbResidentConvergenceSettings {
                max_cycles: 20,
                energy_threshold: 1.0e-6,
                density_threshold: 2.0e-5,
            },
        );
        let previous = GxtbResidentScfControlGpu {
            flags: [1, 13, 0, 0],
            latch: [0, 1, 0, 0],
            energy: [-59.0, 0.0, 0.0, 0.0],
            diagnostics: [0.0; 4],
        };
        let diis = TestDiisStateGpu {
            cycle: 14,
            history_len: 7,
            head: 0,
            flags: 0,
            error_rmsd: 5.0e-6,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        mark_eigensolves_converged(&context, &graph);
        context.write_buffer(&graph.control.control, 0, bytemuck::bytes_of(&previous));
        context.write_buffer(
            &graph.control.total_energy,
            0,
            bytemuck::cast_slice(&[[-59.0_f32, 4.0e-7]]),
        );
        context.write_buffer(graph.diis.state(), 0, bytemuck::bytes_of(&diis));
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        graph.control.encode_convergence(&context, &mut encoder);
        let control = context
            .begin_readback_many(
                encoder,
                &[(
                    &graph.control.control,
                    size_of::<GxtbResidentScfControlGpu>(),
                )],
                "compensated convergence control",
            )
            .unwrap()
            .wait_decode(|slices| {
                Ok(pod_vec_from_bytes::<GxtbResidentScfControlGpu>(
                    slices[0],
                    1,
                    "compensated control",
                )?[0])
            })
            .unwrap();
        assert_eq!(control.flags, [0, 14, 1, 0]);
        assert_eq!(control.latch[..3], [1, 1, 14]);
        assert!((control.diagnostics[0] - 4.0e-7).abs() <= 2.0e-13);
    }

    #[test]
    fn spectral_failure_stops_scf_with_finite_energy() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        for spectral_flags in [[2_u32, 0, 8, 0], [0_u32, 1, 0, 0]] {
            let graph = build_tiny_macrocycle(
                &context,
                GxtbResidentConvergenceSettings {
                    max_cycles: 6,
                    energy_threshold: 100.0,
                    density_threshold: 100.0,
                },
            );
            let state = graph.spectral.decomposition_state(0).unwrap();
            context.write_buffer(state, 0, bytemuck::cast_slice(&spectral_flags));
            context.write_buffer(
                &graph.control.total_energy,
                0,
                bytemuck::cast_slice(&[1.25_f32, 0.0]),
            );
            let mut encoder = context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            encoder.copy_buffer_to_buffer(state, 0, &graph.control.external_status, 8, 8);
            graph.control.encode_convergence(&context, &mut encoder);
            let control = context
                .begin_readback_many(
                    encoder,
                    &[(
                        &graph.control.control,
                        size_of::<GxtbResidentScfControlGpu>(),
                    )],
                    "spectral failure propagation",
                )
                .unwrap()
                .wait_decode(|slices| {
                    Ok(pod_vec_from_bytes::<GxtbResidentScfControlGpu>(
                        slices[0],
                        1,
                        "failed SCF control",
                    )?[0])
                })
                .unwrap();
            assert_eq!(control.flags, [0, 1, 0, 4]);
            assert_eq!(control.latch[2], 0);
        }
    }

    #[test]
    fn weighted_density_is_terminal_and_reuses_capacity() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        let mut graph = build_tiny_macrocycle(
            &context,
            GxtbResidentConvergenceSettings {
                max_cycles: 6,
                energy_threshold: 100.0,
                density_threshold: 100.0,
            },
        );
        assert!(graph.spectral.weighted_density(0).is_none());
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        graph
            .encode_iteration_budget(&context, &mut encoder, None)
            .unwrap();
        let (coeff, eigenvalues, alpha, beta) = context
            .begin_readback_many(
                encoder,
                &[
                    (graph.final_coefficients(), graph.square * size_of::<f32>()),
                    (graph.final_orbital_energies(), graph.n * size_of::<f32>()),
                    (graph.final_alpha_occupations(), graph.n * size_of::<f32>()),
                    (graph.final_beta_occupations(), graph.n * size_of::<f32>()),
                ],
                "lazy weighted density reference",
            )
            .unwrap()
            .wait_decode(|slices| {
                Ok((
                    pod_vec_from_bytes::<f32>(slices[0], graph.square, "coefficients")?,
                    pod_vec_from_bytes::<f32>(slices[1], graph.n, "energies")?,
                    pod_vec_from_bytes::<f32>(slices[2], graph.n, "alpha occupation")?,
                    pod_vec_from_bytes::<f32>(slices[3], graph.n, "beta occupation")?,
                ))
            })
            .unwrap();
        assert!(graph.spectral.weighted_density(0).is_none());
        for repetition in 0..2 {
            let before = context.telemetry_snapshot();
            graph.spectral.prepare_weighted_density(&context).unwrap();
            let prepared = context.telemetry_snapshot().delta_since(before);
            assert_eq!(
                prepared.buffer_allocations,
                if repetition == 0 { 1 } else { 0 }
            );
            let mut encoder = context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            graph
                .spectral
                .encode_weighted_density(&context, &mut encoder)
                .unwrap();
            let actual = context
                .begin_readback_many(
                    encoder,
                    &[(
                        graph.final_weighted_density(),
                        graph.square * size_of::<f32>(),
                    )],
                    "lazy weighted density result",
                )
                .unwrap()
                .wait_decode(|slices| {
                    pod_vec_from_bytes::<f32>(slices[0], graph.square, "weighted density")
                })
                .unwrap();
            assert!(actual.iter().any(|value| value.abs() > 1.0e-4));
            for row in 0..graph.n {
                for col in 0..graph.n {
                    let expected = (0..graph.n)
                        .map(|orbital| {
                            f64::from(coeff[row * graph.n + orbital])
                                * f64::from(coeff[col * graph.n + orbital])
                                * f64::from(eigenvalues[orbital])
                                * f64::from(alpha[orbital] + beta[orbital])
                        })
                        .sum::<f64>();
                    assert!((f64::from(actual[row * graph.n + col]) - expected).abs() < 2.0e-6);
                }
            }
            let delta = context.telemetry_snapshot().delta_since(before);
            assert_eq!(delta.dispatches, 1);
            assert_eq!(
                delta.readback_bytes,
                (graph.square * size_of::<f32>()) as u64
            );
        }
    }

    #[test]
    fn retained_recurrence_reset_restores_indirect_work_without_allocating() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        let graph = build_tiny_macrocycle(
            &context,
            GxtbResidentConvergenceSettings {
                max_cycles: 64,
                energy_threshold: 100.0,
                density_threshold: 100.0,
            },
        );
        let mut reference = None;
        for repetition in 0..2 {
            let before = context.telemetry_snapshot();
            let mut encoder = context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            if repetition > 0 {
                context.write_buffer(
                    graph.diis.current_fock(),
                    0,
                    bytemuck::cast_slice(&TINY_INITIAL_FOCK),
                );
                graph.reset(&mut encoder).unwrap();
            }
            let mut commands = Vec::with_capacity(graph.max_cycles.div_ceil(4));
            for first in (0..graph.max_cycles).step_by(4) {
                graph
                    .encode_iteration_range(
                        &context,
                        &mut encoder,
                        first..(first + 4).min(graph.max_cycles),
                        None,
                        false,
                        false,
                    )
                    .unwrap();
                commands.push(encoder.finish());
                encoder = context
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            }
            let result = context
                .begin_readback_many_impl(
                    encoder,
                    &[
                        (
                            graph.final_control(),
                            size_of::<GxtbResidentScfControlGpu>(),
                        ),
                        (graph.diis.state(), size_of::<TestDiisStateGpu>()),
                        (graph.final_density(), graph.square * size_of::<f32>()),
                        (graph.final_total_energy(), size_of::<[f32; 2]>()),
                    ],
                    commands,
                    Cow::Borrowed("retained recurrence reset"),
                )
                .unwrap()
                .wait_decode(|slices| {
                    Ok((
                        pod_vec_from_bytes::<GxtbResidentScfControlGpu>(
                            slices[0],
                            1,
                            "reset control",
                        )?[0],
                        pod_vec_from_bytes::<TestDiisStateGpu>(slices[1], 1, "reset DIIS")?[0]
                            .cycle,
                        pod_vec_from_bytes::<f32>(slices[2], graph.square, "reset density")?,
                        pod_vec_from_bytes::<[f32; 2]>(slices[3], 1, "reset energy")?[0],
                    ))
                })
                .unwrap();
            assert_eq!(result.0.flags, [0, 2, 1, 0]);
            assert_eq!(result.1, 2);
            if let Some(expected) = &reference {
                assert_eq!(&result, expected, "repetition={repetition}");
                let delta = context.telemetry_snapshot().delta_since(before);
                assert_eq!(delta.buffer_allocations, 0);
                assert_eq!(delta.pipeline_compilations, 0);
                assert_eq!(delta.submissions, 1);
                assert_eq!(delta.hard_waits, 1);
                assert_eq!(delta.upload_calls, 1);
            } else {
                reference = Some(result);
            }
        }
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

        mark_eigensolves_converged(&context, &graph);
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
