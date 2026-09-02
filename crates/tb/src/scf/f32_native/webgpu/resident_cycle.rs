use super::super::{BlockRangeF32, GxtbMullikenInputF32, GxtbMullikenStateF32};
use super::diis::{ResidentFockDiisGraph, ResidentFockDiisStateGpu};
use super::gxtb_kfock::{
    GxtbKfockCoefficientResident, GxtbKfockResident, GxtbKfockResidentCoefficientInputF32,
    GxtbKfockShellMetaF32,
};
use super::gxtb_mulliken::{decode_mulliken_state, AtomMullikenStateGpu};
use super::gxtb_potential::GxtbPotentialResident;
use super::gxtb_resident_fock::GxtbResidentDensityFockGraph;
use super::gxtb_scf::GxtbScfFockResident;
use super::resident_subspace::{resident_dispatch, OccupiedSubspaceResident, ResidentDispatch};
use super::stage_timing::GpuStageTimestampQueries;
use super::*;
use crate::scf::fock_diis::{FockDiisSettings, GxtbScfPolicy};
use bytemuck::{Pod, Zeroable};
use std::mem::size_of;
use wgpu::util::DeviceExt;

pub(crate) const RESIDENT_CYCLES_PER_CHUNK: usize = 4;

const RESIDENT_MACROCYCLE_TIMESTAMP_STAGES: &[&str] = &[
    "initial_mulliken",
    "potential_and_base_fock",
    "kfock_coefficients",
    "kfock",
    "diis",
    "occupied_subspace",
    "post_mulliken",
];
pub(crate) const RESIDENT_DIIS_CAPACITY: usize = 7;
pub(crate) const RESIDENT_SMALL_MAX_NAO: usize = 96;
pub(crate) const RESIDENT_MAX_STAGES: usize = 32;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq)]
pub(crate) struct ResidentScfStatusGpu {
    /// active, converged, fallback, accepted iteration
    pub flags: [u32; 4],
    /// energy, delta energy, Fock residual, gap estimate
    pub scalars: [f32; 4],
}

impl ResidentScfStatusGpu {
    pub(crate) const fn active() -> Self {
        Self {
            flags: [1, 0, 0, 0],
            scalars: [0.0; 4],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResidentExecutionRoute {
    PersistentSmall,
    ChunkedGraph,
    BatchedGraph,
}

#[inline]
pub(crate) const fn resident_execution_route(
    nao: usize,
    batch_size: usize,
) -> ResidentExecutionRoute {
    if batch_size > 1 {
        ResidentExecutionRoute::BatchedGraph
    } else if nao > 0 && nao <= RESIDENT_SMALL_MAX_NAO {
        ResidentExecutionRoute::PersistentSmall
    } else {
        ResidentExecutionRoute::ChunkedGraph
    }
}

/// Geometry-static and initial electronic state used to prepare one restricted
/// device-resident g-xTB macrocycle graph.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResidentMacrocyclePrepareInputF32<'a> {
    pub(crate) initial_density: &'a [f32],
    pub(crate) initial_subspace: &'a [f32],
    pub(crate) occupations: &'a [f32],
    pub(crate) metric: &'a [f32],
    pub(crate) blocks: &'a [BlockRangeF32],
    pub(crate) mulliken: GxtbMullikenInputF32<'a>,
    pub(crate) shell_meta: &'a [GxtbKfockShellMetaF32],
    pub(crate) atom_count: usize,
    pub(crate) max_local_shells: usize,
    pub(crate) n: usize,
    pub(crate) subspace_cols: usize,
    pub(crate) kfock_coefficients: GxtbKfockResidentCoefficientInputF32<'a>,
    pub(crate) level_shift: f32,
    pub(crate) pivot_floor: f32,
    pub(crate) applied_step: f32,
    pub(crate) diagonal_floor: f32,
}

/// Host-owned potential terms that are still evaluated outside the resident
/// graph. They are compact shell/atom vectors and never include an AO matrix.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResidentMacrocycleCpuResidualF32<'a> {
    pub(crate) shell_potential: &'a [[f32; 2]],
    pub(crate) atom_dipole_potential: &'a [[[f32; 3]; 2]],
    pub(crate) atom_quadrupole_potential: &'a [[[f32; 6]; 2]],
}

/// Host observation after one resident macrocycle. The same graph can also be
/// encoded without this observation when four-cycle chunks are used.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResidentMacrocycleStepF32 {
    pub(crate) density: Vec<f32>,
    pub(crate) mixed_fock: Vec<f32>,
    pub(crate) subspace: Vec<f32>,
    pub(crate) residual: Vec<f32>,
    pub(crate) projected_fock: Vec<f32>,
    pub(crate) projected_eigenvalues: Vec<f32>,
    pub(crate) mulliken: GxtbMullikenStateF32,
    pub(crate) kfock_energy: f32,
    pub(crate) kfock_scalar_response: Vec<f32>,
    pub(crate) diis_cycle: usize,
    pub(crate) diis_history_len: usize,
    pub(crate) diis_error_rmsd: f32,
    pub(crate) diis_coefficients: Vec<f32>,
    pub(crate) diis_solve_succeeded: bool,
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct ResidentMacrocycleGraph {
    n: usize,
    subspace_cols: usize,
    block_count: usize,
    mulliken_current: bool,
    density_fock: GxtbResidentDensityFockGraph,
    kfock: GxtbKfockResident,
    kfock_coefficients: GxtbKfockCoefficientResident,
    diis: ResidentFockDiisGraph,
    subspace: OccupiedSubspaceResident,
    post_mulliken: ResidentDispatch,
}

#[cfg(not(target_arch = "wasm32"))]
fn pack_resident_blocks(blocks: &[BlockRangeF32], n: usize) -> Result<Vec<[u32; 2]>> {
    if blocks.is_empty() {
        return Err(Error::InvalidInput(
            "resident macrocycle requires at least one subspace block".to_string(),
        ));
    }
    let mut expected = 0usize;
    let mut packed = Vec::with_capacity(blocks.len());
    for (index, block) in blocks.iter().copied().enumerate() {
        let end = block.start.checked_add(block.len).ok_or_else(|| {
            Error::InvalidInput(format!(
                "resident macrocycle block {index} range overflows usize"
            ))
        })?;
        if block.start != expected || block.len == 0 || block.len > 16 || end > n {
            return Err(Error::InvalidInput(format!(
                "resident macrocycle block {index} range {}..{end} does not partition 0..{n}",
                block.start
            )));
        }
        packed.push([
            to_u32(block.start, "resident macrocycle block start")?,
            to_u32(block.len, "resident macrocycle block length")?,
        ]);
        expected = end;
    }
    if expected != n {
        return Err(Error::InvalidInput(format!(
            "resident macrocycle blocks cover 0..{expected}, expected 0..{n}"
        )));
    }
    Ok(packed)
}

#[cfg(not(target_arch = "wasm32"))]
impl ResidentMacrocycleGraph {
    fn new(
        context: &WebGpuContext,
        potential: &GxtbPotentialResident,
        fock: &GxtbScfFockResident,
        input: ResidentMacrocyclePrepareInputF32<'_>,
    ) -> Result<Self> {
        let square = input.n.checked_mul(input.n).ok_or_else(|| {
            Error::InvalidInput("resident macrocycle AO-square overflows usize".to_string())
        })?;
        let thin = input.n.checked_mul(input.subspace_cols).ok_or_else(|| {
            Error::InvalidInput("resident macrocycle subspace extent overflows usize".to_string())
        })?;
        if input.n == 0
            || input.subspace_cols == 0
            || input.subspace_cols > input.n
            || input.initial_density.len() != square
            || input.initial_subspace.len() != thin
            || input.occupations.len() != input.subspace_cols
            || input.metric.len() != square
            || input.shell_meta.len() != input.mulliken.reference_shell.len()
            || input.atom_count != input.mulliken.reference_atom.len()
            || input.mulliken.ao_to_shell.len() != input.n
            || input.mulliken.ao_to_atom.len() != input.n
            || !input
                .initial_density
                .iter()
                .chain(input.initial_subspace)
                .chain(input.occupations)
                .chain(input.metric)
                .all(|value| value.is_finite())
            || input.occupations.iter().any(|value| *value < 0.0)
            || !input.level_shift.is_finite()
            || input.level_shift < 0.0
            || !input.pivot_floor.is_finite()
            || input.pivot_floor <= 0.0
            || !input.applied_step.is_finite()
            || input.applied_step < 0.0
            || !input.diagonal_floor.is_finite()
            || input.diagonal_floor <= 0.0
        {
            return Err(Error::InvalidInput(
                "resident macrocycle preparation inputs are inconsistent or non-finite".to_string(),
            ));
        }
        if fock.n != input.n
            || fock.nspin != 1
            || potential.shell_count != input.shell_meta.len()
            || potential.atom_count != input.atom_count
        {
            return Err(Error::InvalidInput(
                "resident macrocycle requires matching restricted potential, Fock, and model extents"
                    .to_string(),
            ));
        }
        let packed_blocks = pack_resident_blocks(input.blocks, input.n)?;
        let density = context.create_mutable_readback_storage(
            "resident macrocycle authoritative density",
            input.initial_density,
        )?;
        let density_fock = GxtbResidentDensityFockGraph::new_with_density(
            context,
            potential,
            fock,
            &density,
            input.mulliken,
        )?;
        let kfock = GxtbKfockResident::new_with_density(
            context,
            &fock.alpha_output,
            &density,
            input.mulliken.overlap,
            input.shell_meta,
            input.mulliken.ao_to_shell,
            input.atom_count,
            input.max_local_shells,
            input.n,
        )?;
        let kfock_coefficients = kfock.prepare_resident_coefficients(
            context,
            &density_fock.mulliken().shell_output,
            input.kfock_coefficients,
        )?;
        let diis = ResidentFockDiisGraph::new_with_current(
            context,
            kfock.complete_fock(),
            square,
            FockDiisSettings::from_policy(&GxtbScfPolicy::recovered_default()),
        )?;
        let subspace = OccupiedSubspaceResident::new_with_buffers(
            context,
            kfock.complete_fock(),
            &density,
            input.metric,
            input.initial_subspace,
            input.occupations,
            &packed_blocks,
            input.n,
            input.subspace_cols,
            input.level_shift,
            input.pivot_floor,
            input.applied_step,
            input.diagonal_floor,
            None,
        )?;
        let mulliken = density_fock.mulliken();
        let post_mulliken = resident_dispatch(
            context,
            "resident macrocycle post-density Mulliken",
            "gxtb_resident_mulliken_main",
            &[
                (0, &mulliken.params),
                (1, &density),
                (2, &density),
                (3, &mulliken.integrals),
                (4, &mulliken.owners),
                (5, &mulliken.reference_shell),
                (6, &mulliken.reference_atom),
                (7, &mulliken.shell_output),
                (8, &mulliken.atom_output),
            ],
            mulliken.dispatch,
        )?;
        Ok(Self {
            n: input.n,
            subspace_cols: input.subspace_cols,
            block_count: packed_blocks.len(),
            mulliken_current: false,
            density_fock,
            kfock,
            kfock_coefficients,
            diis,
            subspace,
            post_mulliken,
        })
    }

    fn encode_cycle(
        &mut self,
        context: &WebGpuContext,
        fock: &GxtbScfFockResident,
        encoder: &mut wgpu::CommandEncoder,
        stage_timestamps: Option<&GpuStageTimestampQueries>,
    ) -> Result<()> {
        if let Some(timestamps) = stage_timestamps {
            {
                let descriptor = timestamps.pass_descriptor(0);
                let mut pass = encoder.begin_compute_pass(&descriptor);
                if !self.mulliken_current {
                    self.density_fock
                        .encode_mulliken_in_pass(context, &mut pass);
                }
            }
            {
                let descriptor = timestamps.pass_descriptor(1);
                let mut pass = encoder.begin_compute_pass(&descriptor);
                self.density_fock
                    .encode_potential_fock_in_pass(context, fock, &mut pass)?;
            }
            {
                let descriptor = timestamps.pass_descriptor(2);
                let mut pass = encoder.begin_compute_pass(&descriptor);
                self.kfock_coefficients.encode_in_pass(context, &mut pass);
            }
            {
                let descriptor = timestamps.pass_descriptor(3);
                let mut pass = encoder.begin_compute_pass(&descriptor);
                self.kfock.encode_passes(context, &mut pass);
            }
            {
                let descriptor = timestamps.pass_descriptor(4);
                let mut pass = encoder.begin_compute_pass(&descriptor);
                self.diis.encode_in_pass(context, &mut pass);
            }
            {
                let descriptor = timestamps.pass_descriptor(5);
                let mut pass = encoder.begin_compute_pass(&descriptor);
                self.subspace.encode_in_pass(context, &mut pass);
            }
            {
                let descriptor = timestamps.pass_descriptor(6);
                let mut pass = encoder.begin_compute_pass(&descriptor);
                pass.set_pipeline(&self.post_mulliken.pipeline);
                pass.set_bind_group(0, &self.post_mulliken.bind_group, &[]);
                pass.dispatch_workgroups(
                    self.post_mulliken.workgroups[0],
                    self.post_mulliken.workgroups[1],
                    self.post_mulliken.workgroups[2],
                );
                context.telemetry.record_dispatch();
            }
        } else {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resident complete g-xTB macrocycle"),
                ..Default::default()
            });
            if !self.mulliken_current {
                self.density_fock
                    .encode_mulliken_in_pass(context, &mut pass);
            }
            self.density_fock
                .encode_potential_fock_in_pass(context, fock, &mut pass)?;
            self.kfock_coefficients.encode_in_pass(context, &mut pass);
            self.kfock.encode_passes(context, &mut pass);
            self.diis.encode_in_pass(context, &mut pass);
            self.subspace.encode_in_pass(context, &mut pass);
            pass.set_pipeline(&self.post_mulliken.pipeline);
            pass.set_bind_group(0, &self.post_mulliken.bind_group, &[]);
            pass.dispatch_workgroups(
                self.post_mulliken.workgroups[0],
                self.post_mulliken.workgroups[1],
                self.post_mulliken.workgroups[2],
            );
            context.telemetry.record_dispatch();
        }
        self.subspace.encode_rollover(encoder);
        self.mulliken_current = true;
        Ok(())
    }

    fn step(
        &mut self,
        context: &WebGpuContext,
        fock: &GxtbScfFockResident,
        residual: ResidentMacrocycleCpuResidualF32<'_>,
    ) -> Result<ResidentMacrocycleStepF32> {
        self.density_fock.pack_cpu_residual(
            residual.shell_potential,
            residual.atom_dipole_potential,
            residual.atom_quadrupole_potential,
        )?;
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident complete g-xTB macrocycle"),
            });
        {
            let mut belt = context
                .upload_belt
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.density_fock
                .encode_cpu_residual_uploads(context, &mut belt, &mut encoder)?;
            belt.finish_and_recall_on_submit(&encoder);
        }
        let stage_timestamps = GpuStageTimestampQueries::new(
            context,
            "resident_complete_macrocycle",
            RESIDENT_MACROCYCLE_TIMESTAMP_STAGES,
        )?;
        self.encode_cycle(context, fock, &mut encoder, stage_timestamps.as_ref())?;
        if let Some(timestamps) = stage_timestamps.as_ref() {
            timestamps.resolve(&mut encoder);
        }

        let square = self.n * self.n;
        let thin = self.n * self.subspace_cols;
        let small = self.subspace_cols * self.subspace_cols;
        let block_status_len = self.block_count * self.subspace_cols;
        let mulliken = self.density_fock.mulliken();
        let mut sources = vec![
            (self.subspace.density(), square * size_of::<f32>()),
            (self.diis.current_fock(), square * size_of::<f32>()),
            (self.subspace.q_final(), thin * size_of::<f32>()),
            (self.subspace.residual(), thin * size_of::<f32>()),
            (self.subspace.projected(), small * size_of::<f32>()),
            (
                self.subspace.projected_eigenvalues(),
                self.subspace_cols * size_of::<f32>(),
            ),
            (
                self.subspace.block_status(),
                block_status_len * size_of::<u32>(),
            ),
            (self.subspace.cholesky_status_first(), size_of::<u32>()),
            (self.subspace.cholesky_status_second(), size_of::<u32>()),
            (
                &mulliken.shell_output,
                mulliken.shell_count * size_of::<[f32; 4]>(),
            ),
            (
                &mulliken.atom_output,
                mulliken.atom_count * size_of::<AtomMullikenStateGpu>(),
            ),
            (
                &self.kfock.scalar_response,
                self.kfock.shell_count * size_of::<f32>(),
            ),
            (&self.kfock.energy, size_of::<f32>()),
            (self.diis.state(), size_of::<ResidentFockDiisStateGpu>()),
            (
                self.diis.coefficients(),
                self.diis.max_vectors * size_of::<f32>(),
            ),
        ];
        if let Some(timestamps) = stage_timestamps.as_ref() {
            sources.push((timestamps.resolve_buffer(), timestamps.result_bytes()));
        }
        context
            .begin_readback_many_static(
                encoder,
                &sources,
                "resident complete g-xTB macrocycle outputs",
            )?
            .wait_decode(|slices| {
                let block_status = pod_slice_from_bytes::<u32>(
                    slices[6],
                    block_status_len,
                    "resident macrocycle block status",
                )?;
                if let Some((task, code)) = block_status
                    .iter()
                    .copied()
                    .enumerate()
                    .find(|(_, code)| *code != 0)
                {
                    return Err(Error::Numerical(format!(
                        "resident macrocycle block task {task} returned status {code}"
                    )));
                }
                let first_cholesky = pod_slice_from_bytes::<u32>(
                    slices[7],
                    1,
                    "resident macrocycle first Cholesky status",
                )?[0];
                let second_cholesky = pod_slice_from_bytes::<u32>(
                    slices[8],
                    1,
                    "resident macrocycle second Cholesky status",
                )?[0];
                if first_cholesky != 0 || second_cholesky != 0 {
                    return Err(Error::Numerical(format!(
                        "resident macrocycle Cholesky statuses are first={first_cholesky}, second={second_cholesky}"
                    )));
                }
                let mut projected_fock = pod_vec_from_bytes::<f32>(
                    slices[4],
                    small,
                    "resident macrocycle projected Fock",
                )?;
                for row in 0..self.subspace_cols {
                    for col in (row + 1)..self.subspace_cols {
                        let value = 0.5
                            * (projected_fock[row * self.subspace_cols + col]
                                + projected_fock[col * self.subspace_cols + row]);
                        projected_fock[row * self.subspace_cols + col] = value;
                        projected_fock[col * self.subspace_cols + row] = value;
                    }
                }
                let diis_state = pod_slice_from_bytes::<ResidentFockDiisStateGpu>(
                    slices[13],
                    1,
                    "resident macrocycle DIIS state",
                )?[0];
                if let Some(timestamps) = stage_timestamps.as_ref() {
                    timestamps.emit_bytes(slices[15])?;
                }
                Ok(ResidentMacrocycleStepF32 {
                    density: pod_vec_from_bytes::<f32>(
                        slices[0],
                        square,
                        "resident macrocycle density",
                    )?,
                    mixed_fock: pod_vec_from_bytes::<f32>(
                        slices[1],
                        square,
                        "resident macrocycle mixed Fock",
                    )?,
                    subspace: pod_vec_from_bytes::<f32>(
                        slices[2],
                        thin,
                        "resident macrocycle subspace",
                    )?,
                    residual: pod_vec_from_bytes::<f32>(
                        slices[3],
                        thin,
                        "resident macrocycle subspace residual",
                    )?,
                    projected_fock,
                    projected_eigenvalues: pod_vec_from_bytes::<f32>(
                        slices[5],
                        self.subspace_cols,
                        "resident macrocycle projected eigenvalues",
                    )?,
                    mulliken: decode_mulliken_state(
                        slices[9],
                        slices[10],
                        mulliken.shell_count,
                        mulliken.atom_count,
                    )?,
                    kfock_energy: pod_slice_from_bytes::<f32>(
                        slices[12],
                        1,
                        "resident macrocycle KFOCK energy",
                    )?[0],
                    kfock_scalar_response: pod_vec_from_bytes::<f32>(
                        slices[11],
                        self.kfock.shell_count,
                        "resident macrocycle KFOCK scalar response",
                    )?,
                    diis_cycle: diis_state.cycle as usize,
                    diis_history_len: diis_state.history_len as usize,
                    diis_error_rmsd: diis_state.error_rmsd,
                    diis_coefficients: pod_vec_from_bytes::<f32>(
                        slices[14],
                        self.diis.max_vectors,
                        "resident macrocycle DIIS coefficients",
                    )?,
                    diis_solve_succeeded: diis_state.flags == 0,
                })
            })
    }
}

impl WebGpuContext {
    /// Prepare one calculation-local restricted resident macrocycle. Geometry-
    /// static potential/Fock state must already be installed in this session.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn prepare_gxtb_resident_macrocycle_f32(
        &self,
        input: ResidentMacrocyclePrepareInputF32<'_>,
    ) -> Result<()> {
        let potential_guard = self
            .gxtb_potential
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let potential = potential_guard.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "resident macrocycle potential state is absent; prepare g-xTB potential first"
                    .to_string(),
            )
        })?;
        let fock_guard = self
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fock = fock_guard.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "resident macrocycle Fock state is absent; prepare g-xTB Fock first".to_string(),
            )
        })?;
        let graph = ResidentMacrocycleGraph::new(self, potential, fock, input)?;
        *self
            .gxtb_resident_macrocycle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(graph);
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_resident_macrocycle_is_prepared(&self) -> bool {
        self.gxtb_resident_macrocycle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }

    /// Execute one complete restricted macrocycle in one queue submission and
    /// return a host observation for the existing convergence/energy owner.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_resident_macrocycle_step_f32(
        &self,
        residual: ResidentMacrocycleCpuResidualF32<'_>,
    ) -> Result<ResidentMacrocycleStepF32> {
        let fock_guard = self
            .gxtb_scf_fock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fock = fock_guard.as_ref().ok_or_else(|| {
            Error::InvalidInput("resident macrocycle Fock state is absent".to_string())
        })?;
        let mut graph_guard = self
            .gxtb_resident_macrocycle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let graph = graph_guard.as_mut().ok_or_else(|| {
            Error::InvalidInput(
                "resident macrocycle is absent; prepare it before execution".to_string(),
            )
        })?;
        graph.step(self, fock, residual)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn clear_gxtb_resident_macrocycle(&self) {
        *self
            .gxtb_resident_macrocycle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}

/// Buffers shared by all stages of one restricted resident SCF calculation.
///
/// Component graphs bind these buffers directly. No component is allowed to own
/// a private density, Fock, occupied-subspace, DIIS-history, or convergence
/// buffer. This makes a complete macrocycle encodable without host copies.
#[cfg(not(target_arch = "wasm32"))]
pub(super) struct ResidentScfBuffers {
    pub(super) n: usize,
    pub(super) subspace_cols: usize,
    pub(super) shell_count: usize,
    pub(super) atom_count: usize,
    pub(super) density: [wgpu::Buffer; 2],
    pub(super) fock_raw: wgpu::Buffer,
    pub(super) fock_mixed: wgpu::Buffer,
    pub(super) fock_error: wgpu::Buffer,
    pub(super) subspace: [wgpu::Buffer; 2],
    pub(super) occupations: wgpu::Buffer,
    pub(super) shell_state: wgpu::Buffer,
    pub(super) atom_state: wgpu::Buffer,
    pub(super) ao_square_scratch: Vec<wgpu::Buffer>,
    pub(super) thin_scratch: Vec<wgpu::Buffer>,
    pub(super) status: wgpu::Buffer,
}

#[cfg(not(target_arch = "wasm32"))]
impl ResidentScfBuffers {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        context: &WebGpuContext,
        n: usize,
        subspace_cols: usize,
        shell_count: usize,
        atom_count: usize,
        ao_square_scratch_count: usize,
        thin_scratch_count: usize,
    ) -> Result<Self> {
        if n == 0
            || subspace_cols == 0
            || subspace_cols > n
            || shell_count == 0
            || atom_count == 0
            || ao_square_scratch_count == 0
            || thin_scratch_count == 0
        {
            return Err(Error::InvalidInput(
                "resident SCF buffer dimensions must be nonzero and subspace_cols <= n".to_string(),
            ));
        }
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("resident SCF AO-square extent overflows usize".to_string())
        })?;
        let thin = n.checked_mul(subspace_cols).ok_or_else(|| {
            Error::InvalidInput("resident SCF thin-subspace extent overflows usize".to_string())
        })?;
        let zero_square = vec![0.0_f32; square];
        let zero_thin = vec![0.0_f32; thin];
        let density = [
            context.create_mutable_storage("resident SCF density 0", &zero_square)?,
            context.create_mutable_storage("resident SCF density 1", &zero_square)?,
        ];
        let subspace = [
            context.create_mutable_storage("resident SCF subspace 0", &zero_thin)?,
            context.create_mutable_storage("resident SCF subspace 1", &zero_thin)?,
        ];
        let mut ao_square_scratch = Vec::with_capacity(ao_square_scratch_count);
        for index in 0..ao_square_scratch_count {
            ao_square_scratch.push(context.create_output::<f32>(
                &format!("resident SCF AO-square scratch {index}"),
                square,
            )?);
        }
        let mut thin_scratch = Vec::with_capacity(thin_scratch_count);
        for index in 0..thin_scratch_count {
            thin_scratch.push(
                context
                    .create_output::<f32>(&format!("resident SCF thin scratch {index}"), thin)?,
            );
        }
        Ok(Self {
            n,
            subspace_cols,
            shell_count,
            atom_count,
            density,
            fock_raw: context.create_output::<f32>("resident SCF raw Fock", square)?,
            fock_mixed: context.create_output::<f32>("resident SCF mixed Fock", square)?,
            fock_error: context.create_output::<f32>("resident SCF Fock error", square)?,
            subspace,
            occupations: context.create_mutable_storage(
                "resident SCF occupations",
                &vec![0.0_f32; subspace_cols],
            )?,
            shell_state: context
                .create_output::<[f32; 4]>("resident SCF shell state", shell_count)?,
            atom_state: context.create_output::<[f32; 4]>("resident SCF atom state", atom_count)?,
            ao_square_scratch,
            thin_scratch,
            status: context
                .create_mutable_storage("resident SCF status", &[ResidentScfStatusGpu::active()])?,
        })
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ResidentDispatchArgsGpu {
    xyz: [u32; 3],
    pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ResidentGateParamsGpu {
    stage_count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
}

const RESIDENT_CYCLE_GATE_WGSL: &str = r#"
struct Params { stage_count: u32, reserved0: u32, reserved1: u32, reserved2: u32 };
struct Status { flags: vec4<u32>, scalars: vec4<f32> };
struct Args { xyz: vec3<u32>, pad: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> status: Status;
@group(0) @binding(2) var<storage, read> templates: array<Args>;
@group(0) @binding(3) var<storage, read_write> indirect: array<Args>;
@compute @workgroup_size(64)
fn resident_cycle_gate_main(@builtin(global_invocation_id) global: vec3<u32>) {
    let index = global.x;
    if (index >= params.stage_count) { return; }
    var value = templates[index];
    if (status.flags.x == 0u) { value.xyz = vec3<u32>(0u); }
    indirect[index] = value;
}
"#;

const RESIDENT_CYCLE_GATE_KERNEL: WgslKernelSource = WgslKernelSource {
    source_name: "resident_cycle_gate_main.wgsl",
    canonical_source_name: "resident_cycle_gate_main.wgsl",
    entry_point: "resident_cycle_gate_main",
    source: RESIDENT_CYCLE_GATE_WGSL,
    workgroup_size: [64, 1, 1],
};

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct ResidentIndirectStage {
    pub(super) pipeline: wgpu::ComputePipeline,
    pub(super) bind_group: wgpu::BindGroup,
    pub(super) workgroups: [u32; 3],
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct ResidentCycleChunk {
    _params: wgpu::Buffer,
    _templates: wgpu::Buffer,
    indirect: wgpu::Buffer,
    gate_pipeline: wgpu::ComputePipeline,
    gate_bind_group: wgpu::BindGroup,
    stages: Vec<ResidentIndirectStage>,
}

#[cfg(not(target_arch = "wasm32"))]
impl ResidentCycleChunk {
    pub(super) fn new(
        context: &WebGpuContext,
        status: &wgpu::Buffer,
        stages: Vec<ResidentIndirectStage>,
    ) -> Result<Self> {
        if stages.is_empty() || stages.len() > RESIDENT_MAX_STAGES {
            return Err(Error::InvalidInput(format!(
                "resident cycle chunk requires 1..={RESIDENT_MAX_STAGES} stages"
            )));
        }
        let templates = stages
            .iter()
            .map(|stage| ResidentDispatchArgsGpu {
                xyz: stage.workgroups,
                pad: 0,
            })
            .collect::<Vec<_>>();
        let params = ResidentGateParamsGpu {
            stage_count: to_u32(stages.len(), "resident cycle stage count")?,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
        };
        let params_buffer = context.create_uniform("resident cycle gate params", &params);
        let templates_buffer = context.create_storage("resident cycle templates", &templates)?;
        let indirect = context
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("resident cycle indirect dispatches"),
                contents: bytemuck::cast_slice(&templates),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
            });
        let gate_pipeline = context.pipeline(RESIDENT_CYCLE_GATE_KERNEL);
        let layout = gate_pipeline.get_bind_group_layout(0);
        let gate_bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resident cycle gate"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: status.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: templates_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: indirect.as_entire_binding(),
                    },
                ],
            });
        Ok(Self {
            _params: params_buffer,
            _templates: templates_buffer,
            indirect,
            gate_pipeline,
            gate_bind_group,
            stages,
        })
    }

    /// Encode four logical SCF cycles in one command buffer. A cycle-ending
    /// convergence stage clears `status.flags.x`; later cycles are then emitted
    /// as zero-workgroup indirect dispatches without a host decision.
    pub(super) fn encode_four_cycles(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        for cycle in 0..RESIDENT_CYCLES_PER_CHUNK {
            {
                let mut gate = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("resident SCF cycle gate"),
                    ..Default::default()
                });
                gate.set_pipeline(&self.gate_pipeline);
                gate.set_bind_group(0, &self.gate_bind_group, &[]);
                gate.dispatch_workgroups(div_ceil(self.stages.len() as u32, 64), 1, 1);
                context.telemetry.record_dispatch();
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("resident SCF four-cycle chunk"),
                    ..Default::default()
                });
                for (index, stage) in self.stages.iter().enumerate() {
                    pass.set_pipeline(&stage.pipeline);
                    pass.set_bind_group(0, &stage.bind_group, &[]);
                    pass.dispatch_workgroups_indirect(
                        &self.indirect,
                        (index * size_of::<ResidentDispatchArgsGpu>()) as u64,
                    );
                    context.telemetry.record_dispatch();
                }
            }
            let _ = cycle;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ResidentBatchKey {
    pub padded_nao: usize,
    pub padded_subspace: usize,
    pub nspin: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResidentBatchMember {
    pub original_index: usize,
    pub nao: usize,
    pub subspace_cols: usize,
    pub matrix_offset: usize,
    pub subspace_offset: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResidentBatch {
    pub key: ResidentBatchKey,
    pub members: Vec<ResidentBatchMember>,
    pub matrix_stride: usize,
    pub subspace_stride: usize,
}

fn next_bucket(value: usize) -> Option<usize> {
    [32usize, 48, 64, 80, 96, 128, 160, 192, 256]
        .into_iter()
        .find(|&bucket| value <= bucket)
}

pub(crate) fn build_resident_batches(
    systems: &[(usize, usize, usize)],
) -> Result<Vec<ResidentBatch>> {
    use std::collections::BTreeMap;
    let mut buckets: BTreeMap<ResidentBatchKey, Vec<(usize, usize, usize)>> = BTreeMap::new();
    for (index, &(nao, subspace_cols, nspin)) in systems.iter().enumerate() {
        if nao == 0 || subspace_cols == 0 || subspace_cols > nao || !(1..=2).contains(&nspin) {
            return Err(Error::InvalidInput(format!(
                "resident batch member {index} has invalid dimensions"
            )));
        }
        let padded_nao = next_bucket(nao).ok_or_else(|| {
            Error::InvalidInput(format!("resident batch member {index} exceeds 256 AOs"))
        })?;
        let padded_subspace = next_bucket(subspace_cols).ok_or_else(|| {
            Error::InvalidInput(format!(
                "resident batch member {index} subspace exceeds 256"
            ))
        })?;
        buckets
            .entry(ResidentBatchKey {
                padded_nao,
                padded_subspace,
                nspin,
            })
            .or_default()
            .push((index, nao, subspace_cols));
    }
    let mut output = Vec::with_capacity(buckets.len());
    for (key, members) in buckets {
        let matrix_stride = key.padded_nao.checked_mul(key.padded_nao).ok_or_else(|| {
            Error::InvalidInput("resident batch matrix stride overflows usize".to_string())
        })?;
        let subspace_stride = key
            .padded_nao
            .checked_mul(key.padded_subspace)
            .ok_or_else(|| {
                Error::InvalidInput("resident batch subspace stride overflows usize".to_string())
            })?;
        let members = members
            .into_iter()
            .enumerate()
            .map(
                |(slot, (original_index, nao, subspace_cols))| ResidentBatchMember {
                    original_index,
                    nao,
                    subspace_cols,
                    matrix_offset: slot * matrix_stride,
                    subspace_offset: slot * subspace_stride,
                },
            )
            .collect();
        output.push(ResidentBatch {
            key,
            members,
            matrix_stride,
            subspace_stride,
        });
    }
    Ok(output)
}

#[inline]
pub(crate) fn frontier_subspace_cols(
    nao: usize,
    occupied: usize,
    requested_low_virtuals: usize,
) -> Result<usize> {
    if nao == 0 || occupied == 0 || occupied > nao {
        return Err(Error::InvalidInput(
            "resident frontier subspace requires 0 < occupied <= nao".to_string(),
        ));
    }
    Ok(occupied.saturating_add(requested_low_virtuals).min(nao))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_selects_small_chunked_and_batched_modes() {
        assert_eq!(
            resident_execution_route(66, 1),
            ResidentExecutionRoute::PersistentSmall
        );
        assert_eq!(
            resident_execution_route(97, 1),
            ResidentExecutionRoute::ChunkedGraph
        );
        assert_eq!(
            resident_execution_route(66, 2),
            ResidentExecutionRoute::BatchedGraph
        );
    }

    #[test]
    fn frontier_subspace_keeps_requested_low_virtuals() {
        assert_eq!(frontier_subspace_cols(66, 36, 6).unwrap(), 42);
        assert_eq!(frontier_subspace_cols(40, 38, 6).unwrap(), 40);
        assert!(frontier_subspace_cols(0, 0, 6).is_err());
    }

    #[test]
    fn batching_is_stable_and_uses_nonoverlapping_strides() {
        let batches = build_resident_batches(&[(66, 42, 1), (79, 47, 2), (65, 40, 1)]).unwrap();
        assert_eq!(batches.len(), 2);
        let restricted = batches.iter().find(|batch| batch.key.nspin == 1).unwrap();
        assert_eq!(restricted.key.padded_nao, 80);
        assert_eq!(restricted.key.padded_subspace, 48);
        assert_eq!(restricted.members.len(), 2);
        assert_eq!(restricted.members[0].matrix_offset, 0);
        assert_eq!(
            restricted.members[1].matrix_offset,
            restricted.matrix_stride
        );
        assert_eq!(
            restricted.members[1].subspace_offset,
            restricted.subspace_stride
        );
    }
}
