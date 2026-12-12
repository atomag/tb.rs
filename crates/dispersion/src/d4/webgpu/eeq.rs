//! Device-resident automatic-charge D4 with projected EEQ refinement.
//! Only explicit terminal readback waits for GPU completion.
use super::{
    eeq_bulk::{self, GpuEeqBulk},
    error, pass, GpuD4, GpuD4Context, GpuD4Result, GpuEeq2019, GpuResult, Options,
};
use crate::d4::{charges::Eeq2019State, D4Model, D4QMod, Model, PeriodicBoundary, Structure};
use std::{sync::Arc, time::Instant};

/// Per-evaluation wall times, including GPU synchronization and readback.
#[derive(Clone, Copy, Debug, Default)]
pub struct EeqEvaluationTiming {
    /// CPU EEQ: D4 GPU evaluation/readback; GPU EEQ: the complete fused
    /// D4+EEQ GPU chain and terminal readback (no intermediate host sync).
    pub gpu_and_readback_seconds: f64,
    /// CPU EEQ: separate f64 adjoint/Cartesian strain contraction.
    /// GPU EEQ: zero because its adjoint is included in the GPU chain above.
    pub charge_response_seconds: f64,
}
enum ChargeState {
    Cpu(Eeq2019State),
    Gpu(GpuEeq2019),
    Refined(GpuEeqBulk),
}
#[derive(Clone, Copy)]
enum C6Policy {
    Auto,
    Dense,
    Compact,
}
/// Automatic EEQ2019 charge model for independent D4 dispersion.
///
/// The default GPU path builds the EEQ matrix on-device. Bulk cells use
/// reciprocal structure factors. Chains and slabs use the mixed Ewald
/// kernel. Both charge and adjoint solves use float-float residuals.
/// The returned energy is only the dispersion correction; gradients and strain
/// include the full \(dq/dR\) and \(dq/d\epsilon\) chain. revD4 combined with
/// EEQ is a deliberate alternative to native g-xTB electronic charges.
pub struct EeqGpuD4 {
    pass: GpuD4,
    state: ChargeState,
    charge_preparation_seconds: f64,
    timing: EeqEvaluationTiming,
    c6_policy: C6Policy,
    energy_pending: bool,
}
fn device_model(structure: &Structure) -> Model {
    D4Model::with_scaling_f32(
        structure,
        D4QMod::Eeq,
        D4Model::GA_DEFAULT,
        D4Model::GC_DEFAULT,
        D4Model::WF_DEFAULT,
    )
    .into()
}

impl EeqGpuD4 {
    /// Standard D4 + automatically computed EEQ charges.
    ///
    /// ```no_run
    /// use dftd4::{Element,Point3,Structure};
    /// use dftd4::webgpu::{EeqGpuD4,GpuD4Context,Options};
    /// # async fn example() -> Result<(),Box<dyn std::error::Error>> {
    /// let mut molecule=Structure::new(
    ///     vec![Element::Oxygen,Element::Hydrogen,Element::Hydrogen],
    ///     vec![Point3::origin(),Point3::new(1.43,0.0,1.11),Point3::new(-1.43,0.0,1.11)]
    /// )?;
    /// molecule.total_charge=0.0;
    /// let context=GpuD4Context::request().await?;
    /// let mut pass=EeqGpuD4::d4(context,&molecule,Options::gfn2())?;
    /// let result=pass.evaluate()?;
    /// assert!(result.energy.is_finite());
    /// # Ok(()) }
    /// ```
    pub fn d4(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        options: Options,
    ) -> GpuResult<Self> {
        Self::new(context, structure, &device_model(structure), options)
    }
    /// Create a GPU charge and adjoint plan. Evaluation solves both systems.
    pub fn new(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
    ) -> GpuResult<Self> {
        validate_device_budget(&context, structure, &options)?;
        let start = Instant::now();
        let mut gpu = GpuEeqBulk::new(context.clone(), structure)?;
        let charge_preparation_seconds = start.elapsed().as_secs_f64();
        let pass = GpuD4::from_eeq_device_inputs(
            context,
            structure,
            model,
            options,
            gpu.position_buffer(),
            gpu.charge_buffer(),
            false,
            pass::Terminal::Refined,
        )?;
        gpu.link_d4_result(pass.result_buffer(), pass.status_buffer())?;
        Ok(Self {
            pass,
            state: ChargeState::Refined(gpu),
            energy_pending: false,
            charge_preparation_seconds,
            timing: Default::default(),
            c6_policy: C6Policy::Dense,
        })
    }
    /// Explicit GPU-f32 EEQ and D4, including a GPU adjoint charge response.
    /// This lower-precision charge mode has a separate numerical contract.
    pub fn d4_gpu(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        options: Options,
    ) -> GpuResult<Self> {
        Self::new_gpu(context, structure, &device_model(structure), options)
    }
    /// Explicit GPU solver. Periodic cells use the refined Ewald operator.
    pub fn new_gpu(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
    ) -> GpuResult<Self> {
        Self::new_gpu_policy(context, structure, model, options, C6Policy::Auto)
    }

    /// Select the low-memory molecular D4 mode: O(N*M) per-atom reference
    /// features are retained in place of N² C6 coefficient planes. On GPU this
    /// trades additional pair-local arithmetic for less resident memory.
    pub fn new_gpu_low_memory(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
    ) -> GpuResult<Self> {
        Self::new_gpu_policy(context, structure, model, options, C6Policy::Compact)
    }

    /// Keep the dense coefficient plane on the GPU, useful as a precision and
    /// speed reference for large molecular EEQ/D4 work.
    pub fn new_gpu_dense(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
    ) -> GpuResult<Self> {
        Self::new_gpu_policy(context, structure, model, options, C6Policy::Dense)
    }

    fn new_gpu_policy(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
        c6_policy: C6Policy,
    ) -> GpuResult<Self> {
        if structure.periodic != PeriodicBoundary::None {
            if matches!(c6_policy, C6Policy::Compact) {
                return Err(error("compact C6 is a molecular mode"));
            }
            return Self::new(context, structure, model, options);
        }
        if matches!(c6_policy, C6Policy::Compact)
            && (!matches!(model, Model::D4(_)) || structure.natoms < 256)
        {
            return Err(error(
                "low-memory C6 feature mode requires standard D4 with at least 256 atoms",
            ));
        }
        validate_device_budget(&context, structure, &options)?;
        let start = Instant::now();
        let mut gpu = GpuEeq2019::new_for_d4(context.clone(), structure)?;
        let charge_preparation_seconds = start.elapsed().as_secs_f64();
        let pass = GpuD4::from_eeq_device_inputs(
            context,
            structure,
            model,
            options,
            gpu.position_buffer(),
            gpu.charge_buffer(),
            matches!(c6_policy, C6Policy::Compact)
                || (matches!(c6_policy, C6Policy::Auto) && structure.natoms >= 2048),
            pass::Terminal::Molecular,
        )?;
        gpu.link_d4_result(pass.result_buffer())?;
        Ok(Self {
            pass,
            state: ChargeState::Gpu(gpu),
            energy_pending: false,
            charge_preparation_seconds,
            timing: Default::default(),
            c6_policy,
        })
    }
    /// Host f64 EEQ LU with GPU dispersion for molecules and partial cells.
    pub fn new_cpu(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
    ) -> GpuResult<Self> {
        validate_device_budget(&context, structure, &options)?;
        let start = Instant::now();
        let state = prepare_charges(structure)?;
        let charge_preparation_seconds = start.elapsed().as_secs_f64();
        let pass = GpuD4::new(context, structure, model, options, state.charges())?;
        Ok(Self {
            pass,
            state: ChargeState::Cpu(state),
            energy_pending: false,
            charge_preparation_seconds,
            timing: Default::default(),
            c6_policy: C6Policy::Dense,
        })
    }
    /// Record the refined EEQ-D4 evaluation. Check status before using its records.
    pub fn encode(&mut self, encoder: &mut wgpu::CommandEncoder, stress: bool) -> GpuResult<()> {
        let ChargeState::Refined(gpu) = &self.state else {
            return Err(error("resident encoding requires the refined EEQ plan"));
        };
        self.energy_pending = false;
        gpu.encode_charges(encoder);
        self.pass
            .encode_stages(encoder, stress, pass::Stages::BeforeAdjoint);
        gpu.encode_adjoint(encoder, stress)?;
        self.pass.encode_reduction(encoder);
        Ok(())
    }

    /// Import N vec4<f32> positions in bohr from a COPY_SRC buffer.
    /// The cell, species and total charge stay fixed. No host upload or wait.
    pub fn encode_from_positions(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        positions: &wgpu::Buffer,
        stress: bool,
    ) -> GpuResult<()> {
        let ChargeState::Refined(gpu) = &mut self.state else {
            return Err(error("device positions require the refined EEQ plan"));
        };
        gpu.encode_positions(encoder, positions)?;
        self.encode(encoder, stress)
    }

    /// Complete D4 energy, gradient and strain records after resident encoding.
    pub fn result_buffer(&self) -> &wgpu::Buffer {
        self.pass.result_buffer()
    }

    /// Read the u32 at byte zero before consuming the full result buffer.
    /// Zero certifies the complete response. Energy-only leaves 0x40 here.
    pub fn status_buffer(&self) -> &wgpu::Buffer {
        self.pass.status_buffer()
    }

    /// Download the last submitted resident evaluation and its charge certificate.
    pub fn readback(&mut self) -> GpuResult<GpuD4Result> {
        if self.energy_pending {
            return Err(error("energy-only evaluation has no charge response"));
        }
        let encoder = self
            .pass
            .context()
            .device()
            .create_command_encoder(&Default::default());
        self.submit_readback(encoder, false)
    }

    fn submit_readback(
        &mut self,
        mut encoder: wgpu::CommandEncoder,
        totals_only: bool,
    ) -> GpuResult<GpuD4Result> {
        let ChargeState::Refined(gpu) = &mut self.state else {
            return Err(error("resident readback requires the refined EEQ plan"));
        };
        let (staging, offset) = self.pass.staging(totals_only);
        gpu.encode_terminal(&mut encoder, staging, offset);
        let n = if totals_only { 0 } else { self.pass.natoms() };
        self.pass.finish(encoder, totals_only, |values, tail| {
            let result = pass::decode(values, n)?;
            gpu.decode_terminal(tail)?;
            Ok(result)
        })
    }

    /// Return total, two-body and ATM energy in Hartree. Omit the adjoint
    /// and atom readback. Keep direct potentials for a force request.
    /// Only a full evaluation refreshes the public result buffer.
    pub fn evaluate_energy(&mut self) -> GpuResult<[f64; 3]> {
        let ChargeState::Refined(gpu) = &self.state else {
            return Err(error(
                "energy-only evaluation requires the refined EEQ plan",
            ));
        };
        let start = Instant::now();
        self.energy_pending = false;
        let mut encoder = self
            .pass
            .context()
            .device()
            .create_command_encoder(&Default::default());
        gpu.encode_charges(&mut encoder);
        self.pass
            .encode_stages(&mut encoder, false, pass::Stages::Energy);
        let result = self.submit_readback(encoder, true)?;
        self.energy_pending = true;
        self.timing = EeqEvaluationTiming {
            gpu_and_readback_seconds: start.elapsed().as_secs_f64(),
            charge_response_seconds: 0.,
        };
        Ok([
            result.energy,
            result.two_body_energy,
            result.three_body_energy,
        ])
    }

    /// Evaluate complete dispersion energy, gradient and strain including EEQ response.
    pub fn evaluate(&mut self) -> GpuResult<GpuD4Result> {
        self.evaluate_with_options(true)
    }

    /// Evaluate dispersion energy and gradient. Optionally include the strain response.
    pub fn evaluate_with_options(&mut self, need_stress: bool) -> GpuResult<GpuD4Result> {
        if let ChargeState::Refined(gpu) = &self.state {
            let start = Instant::now();
            let mut encoder = self
                .pass
                .context()
                .device()
                .create_command_encoder(&Default::default());
            if self.energy_pending {
                self.energy_pending = false;
                self.pass
                    .encode_stages(&mut encoder, need_stress, pass::Stages::AfterEnergy);
                gpu.encode_adjoint(&mut encoder, need_stress)?;
                self.pass.encode_reduction(&mut encoder);
            } else {
                self.encode(&mut encoder, need_stress)?;
            }
            let result = self.submit_readback(encoder, false)?;
            self.timing = EeqEvaluationTiming {
                gpu_and_readback_seconds: start.elapsed().as_secs_f64(),
                charge_response_seconds: 0.,
            };
            return Ok(result);
        }
        let start = Instant::now();
        match &mut self.state {
            ChargeState::Gpu(gpu) => {
                let mut encoder = self
                    .pass
                    .context()
                    .device()
                    .create_command_encoder(&Default::default());
                let (staging, offset) = self.pass.staging(false);
                gpu.encode_d4_charges(&mut encoder, staging, offset);
                self.pass.encode_internal(&mut encoder, need_stress);
                gpu.encode_d4_adjoint(&mut encoder)?;
                gpu.encode_response_into(&mut encoder, staging, offset)?;
                let n = self.pass.natoms();
                let result = self.pass.finish(encoder, false, |values, tail| {
                    let mut result = pass::decode(values, n)?;
                    gpu.decode_combined_response(tail, &mut result, need_stress)?;
                    Ok(result)
                })?;
                self.timing = EeqEvaluationTiming {
                    gpu_and_readback_seconds: start.elapsed().as_secs_f64(),
                    charge_response_seconds: 0.,
                };
                Ok(result)
            }
            ChargeState::Cpu(state) => {
                let mut result = self.pass.evaluate_with_sigma(need_stress)?;
                let gpu_and_readback_seconds = start.elapsed().as_secs_f64();
                let start = Instant::now();
                let (gradient, virial) = state
                    .contract_response_with_options(&result.charge_potential, need_stress)
                    .ok_or_else(|| error("CPU EEQ2019 adjoint response failed"))?;
                for (g, chain) in result.gradient.iter_mut().zip(gradient.iter()) {
                    for a in 0..3 {
                        g[a] += chain[a];
                    }
                }
                if need_stress {
                    for a in 0..3 {
                        for b in 0..3 {
                            result.sigma[a][b] += virial[(a, b)];
                        }
                    }
                }
                if result
                    .gradient
                    .iter()
                    .flatten()
                    .chain(result.sigma.iter().flatten())
                    .any(|v| !v.is_finite())
                {
                    return Err(error("nonfinite total D4 EEQ response"));
                }
                self.timing = EeqEvaluationTiming {
                    gpu_and_readback_seconds,
                    charge_response_seconds: start.elapsed().as_secs_f64(),
                };
                Ok(result)
            }
            ChargeState::Refined(_) => unreachable!(),
        }
    }
    /// Update atom positions or total charge without reallocating GPU buffers.
    /// Bulk cells keep the previous charges and adjoint resident as the next
    /// initial guess. Invalid CPU inputs leave state untouched.
    pub fn update_geometry(&mut self, structure: &Structure) -> GpuResult<()> {
        let start = Instant::now();
        match &mut self.state {
            ChargeState::Cpu(_) => {
                let state = prepare_charges(structure)?;
                self.pass.update_inputs(structure, state.charges())?;
                self.state = ChargeState::Cpu(state);
            }
            ChargeState::Refined(gpu) => gpu.update_geometry(structure)?,
            ChargeState::Gpu(gpu) => gpu.update_geometry(structure)?,
        }
        self.energy_pending = false;
        if matches!(self.state, ChargeState::Refined(_)) {
            self.pass.context().queue().write_buffer(
                self.pass.status_buffer(),
                0,
                bytemuck::bytes_of(&1_u32),
            );
        }
        self.charge_preparation_seconds = start.elapsed().as_secs_f64();
        self.timing = Default::default();
        Ok(())
    }
    /// A position or charge update may reuse this plan when the cell and species match.
    pub fn matches_topology(&self, structure: &Structure) -> bool {
        self.pass.matches_topology(structure)
    }

    /// Transactional cell and topology replacement. Pipelines stay shared.
    pub fn replace_geometry(
        &mut self,
        structure: &Structure,
        model: &Model,
        options: Options,
    ) -> GpuResult<()> {
        let replacement = if matches!(&self.state, ChargeState::Cpu(_)) {
            Self::new_cpu(self.pass.context().clone(), structure, model, options)?
        } else if matches!(&self.state, ChargeState::Gpu(_)) {
            Self::new_gpu_policy(
                self.pass.context().clone(),
                structure,
                model,
                options,
                self.c6_policy,
            )?
        } else {
            Self::new(self.pass.context().clone(), structure, model, options)?
        };
        *self = replacement;
        Ok(())
    }
    /// Terminal charges in electron units. The refined path fills this slice
    /// on evaluation and clears it when geometry changes.
    pub fn charges(&self) -> &[f64] {
        match &self.state {
            ChargeState::Cpu(state) => state.charges(),
            ChargeState::Gpu(state) => state.charges(),
            ChargeState::Refined(state) => state.charges(),
        }
    }
    /// Retained GPU buffers for dispersion AND charge computation.
    pub fn allocated_bytes(&self) -> u64 {
        self.pass.allocated_bytes()
            + match &self.state {
                ChargeState::Cpu(_) => 0,
                ChargeState::Gpu(gpu) => gpu.allocated_bytes(),
                ChargeState::Refined(gpu) => gpu.allocated_bytes(),
            }
    }
    /// Logical retained CPU dense LU bytes, excluding vectors and other metadata.
    pub fn charge_factor_bytes(&self) -> u64 {
        match &self.state {
            ChargeState::Cpu(state) => state.factor_storage_bytes(),
            ChargeState::Gpu(_) | ChargeState::Refined(_) => 0,
        }
    }
    /// Most recent charge preparation or geometry update wall time.
    pub fn charge_preparation_seconds(&self) -> f64 {
        self.charge_preparation_seconds
    }
    /// Most recent full evaluation stage timings.
    pub fn timing(&self) -> EeqEvaluationTiming {
        self.timing
    }
    /// Largest atom count this device admits for `options`, from its queried
    /// storage-binding limit and the 32-bit pair index.
    pub fn admitted_atoms(context: &GpuD4Context, options: &Options) -> GpuResult<usize> {
        Ok(pass::admitted_atoms(&context.device().limits(), pass::c6_planes(options)?) as usize)
    }
    /// Modeled retained device bytes for `structure` before allocation:
    /// the dispersion pass and the refined EEQ operator.
    pub fn resident_bytes(structure: &Structure, options: &Options) -> GpuResult<u64> {
        let dispersion = pass::resident_bytes(structure, options)?;
        Ok(dispersion + eeq_bulk::resident_bytes(structure)?)
    }
    /// Explicit lattice image count (zero for finite molecules).
    pub fn image_count(&self) -> usize {
        self.pass.image_count()
    }
    /// Shared device and cached pipelines.
    pub fn context(&self) -> &Arc<GpuD4Context> {
        self.pass.context()
    }
    /// True when both EEQ charge and adjoint responses run on the GPU.
    pub fn gpu_charge_solver(&self) -> bool {
        matches!(self.state, ChargeState::Gpu(_) | ChargeState::Refined(_))
    }
    /// Periodic EEQ work of the last evaluation: reciprocal vectors K, then
    /// CG iterations of the charge and of the adjoint solve. `None` for molecules.
    pub fn periodic_charge_work(&self) -> Option<(usize, [u32; 2])> {
        match &self.state {
            ChargeState::Refined(gpu) if self.pass.image_count() != 0 => {
                Some((gpu.reciprocal_count(), gpu.iterations()))
            }
            _ => None,
        }
    }
}
/// Reject, before the EEQ solve, a structure whose C6 planes the device cannot bind.
fn validate_device_budget(
    ctx: &GpuD4Context,
    structure: &Structure,
    options: &Options,
) -> GpuResult<()> {
    let admitted = EeqGpuD4::admitted_atoms(ctx, options)?;
    if structure.natoms > admitted {
        return Err(error(format!(
            "{} atoms exceed the {admitted} atoms this device admits: the dense C6 planes \
             must fit one storage binding of {} bytes and 32-bit pair indices",
            structure.natoms,
            pass::binding_limit(&ctx.device().limits()),
        )));
    }
    Ok(())
}
fn prepare_charges(s: &Structure) -> GpuResult<Eeq2019State> {
    match s.periodic {
        PeriodicBoundary::None | PeriodicBoundary::Chain | PeriodicBoundary::Slab => {
            Eeq2019State::new(s, s.total_charge)
                .ok_or_else(|| error("EEQ2019 matrix, solve or total-charge constraint failed"))
        }
        PeriodicBoundary::Bulk => Err(error(
            "bulk EEQ2019 charges are solved on the device; construct with EeqGpuD4::new",
        )),
    }
}
