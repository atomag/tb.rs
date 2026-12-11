//! Standalone automatic-charge D4 with molecular and bulk charge policies.
//! Bulk cells solve the Ewald EEQ charges and their adjoint on the device.
//! The molecular CPU-f64 path separates charge, dispersion, and adjoint stages.
//! The explicitly requested molecular GPU-f32 path chains D4 and the EEQ adjoint
//! in one device submission and reads only terminal results.
use super::{
    eeq_bulk::{self, GpuEeqBulk},
    error, pass, GpuD4, GpuD4Context, GpuD4Result, GpuEeq2019, GpuResult, Options,
};
use crate::d4::{charges::Eeq2019State, Model, PeriodicBoundary, Structure};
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
    Bulk(GpuEeqBulk),
}
#[derive(Clone, Copy)]
enum C6Policy {
    Auto,
    Dense,
    Compact,
}
/// Automatic EEQ2019 charge model for independent D4 dispersion.
///
/// Molecules default to CPU-f64 EEQ and charge response for existing accuracy gates.
/// `new_gpu` and `d4_gpu` run the molecular EEQ matrix, projected Krylov
/// charge solution and adjoint response on GPU in f32 with a convergence gate.
/// 3D periodic cells run the split-Ewald charge solve and its adjoint on the
/// device with float-float iterative refinement. There is no
/// substitution of 3D Ewald for unsupported chain/slab electrostatics.
///
/// The returned energy is only the dispersion correction; gradients and strain
/// include the full \(dq/dR\) and \(dq/d\epsilon\) chain. revD4 combined with
/// EEQ is a deliberate alternative to native g-xTB electronic charges.
pub struct EeqGpuD4 {
    pass: GpuD4,
    state: ChargeState,
    charge_preparation_seconds: f64,
    timing: EeqEvaluationTiming,
    c6_policy: C6Policy,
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
        let model = crate::d4::D4Model::new(structure, crate::d4::D4QMod::Eeq).into();
        Self::new(context, structure, &model, options)
    }
    /// Default charge policy: device-resident split-Ewald EEQ for bulk cells,
    /// f64 EEQ2019 charge solve and response for molecules.
    pub fn new(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
    ) -> GpuResult<Self> {
        if structure.periodic == PeriodicBoundary::Bulk {
            Self::new_bulk(context, structure, model, options)
        } else {
            Self::new_cpu(context, structure, model, options)
        }
    }

    fn new_bulk(
        context: Arc<GpuD4Context>,
        structure: &Structure,
        model: &Model,
        options: Options,
    ) -> GpuResult<Self> {
        validate_device_budget(&context, structure, &options)?;
        let start = Instant::now();
        let mut gpu = GpuEeqBulk::new(context.clone(), structure)?;
        gpu.solve_charges()?;
        let charge_preparation_seconds = start.elapsed().as_secs_f64();
        let canonical = structure.central_cell_canonicalized().map_err(error)?;
        let pass = GpuD4::from_eeq_device_inputs(
            context,
            &canonical,
            model,
            options,
            gpu.position_buffer(),
            gpu.charge_buffer(),
            false,
        )?;
        gpu.link_d4_result(pass.result_buffer())?;
        Ok(Self {
            pass,
            state: ChargeState::Bulk(gpu),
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
        let model = crate::d4::D4Model::new(structure, crate::d4::D4QMod::Eeq).into();
        Self::new_gpu(context, structure, &model, options)
    }
    /// Explicit GPU charge solver for a finite molecule; no CPU charge solve.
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
        gpu.solve_charges()?;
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
        )?;
        gpu.link_d4_result(pass.result_buffer())?;
        Ok(Self {
            pass,
            state: ChargeState::Gpu(gpu),
            charge_preparation_seconds,
            timing: Default::default(),
            c6_policy,
        })
    }
    /// Explicit reference CPU-f64 EEQ LU with GPU dispersion for a molecule.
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
            charge_preparation_seconds,
            timing: Default::default(),
            c6_policy: C6Policy::Dense,
        })
    }
    /// Evaluate complete dispersion energy, gradient and strain including EEQ response.
    pub fn evaluate(&mut self) -> GpuResult<GpuD4Result> {
        self.evaluate_with_options(true)
    }
    /// Evaluate dispersion energy and gradient including EEQ response, optionally
    /// skipping GPU sigma and CPU EEQ virial accumulation when `need_stress` is false.
    pub fn evaluate_with_options(&mut self, need_stress: bool) -> GpuResult<GpuD4Result> {
        let (mut result, gradient, virial, gpu_and_readback_seconds, charge_response_seconds) =
            match &mut self.state {
                ChargeState::Cpu(state) => {
                    let start = Instant::now();
                    let result = self.pass.evaluate_with_sigma(need_stress)?;
                    let gpu_time = start.elapsed().as_secs_f64();
                    let start = Instant::now();
                    let (resp_grad, resp_virial) = state
                        .contract_response_with_options(&result.charge_potential, need_stress)
                        .ok_or_else(|| error("CPU EEQ2019 adjoint response failed"))?;
                    let gradient = resp_grad
                        .iter()
                        .map(|g| [g.x, g.y, g.z])
                        .collect::<Vec<_>>();
                    let virial = if need_stress {
                        std::array::from_fn(|a| std::array::from_fn(|b| resp_virial[(a, b)]))
                    } else {
                        [[0.0; 3]; 3]
                    };
                    (
                        result,
                        gradient,
                        virial,
                        gpu_time,
                        start.elapsed().as_secs_f64(),
                    )
                }
                ChargeState::Gpu(gpu) => {
                    // D4 terminal dE/dq remains on-device and is imported directly
                    // into the GPU adjoint. The host observes terminal outputs.
                    let start = Instant::now();
                    let context = self.pass.context();
                    let mut encoder = context.device().create_command_encoder(&Default::default());
                    self.pass.encode(&mut encoder);
                    gpu.encode_d4_adjoint(&mut encoder)?;
                    let (staging, offset) = self.pass.eeq_staging()?;
                    gpu.encode_response_into(&mut encoder, staging, offset)?;
                    self.pass.encode_readback(&mut encoder);
                    let submission = context.queue().submit([encoder.finish()]);
                    let (result, payload) = self.pass.readback_combined_submitted(submission)?;
                    let (gradient, virial) = gpu.decode_combined_response(&payload)?;
                    (result, gradient, virial, start.elapsed().as_secs_f64(), 0.0)
                }
                ChargeState::Bulk(gpu) => {
                    // One submission: dispersion, dE/dq import, adjoint solve and
                    // response. A further submission follows only when the ATM
                    // rows grew or the adjoint needs more sweeps.
                    let start = Instant::now();
                    let context = self.pass.context().clone();
                    let mut opening = true;
                    let (result, gradient, virial) = loop {
                        let mut encoder =
                            context.device().create_command_encoder(&Default::default());
                        if opening {
                            self.pass.encode_internal(&mut encoder, need_stress);
                        }
                        gpu.encode_adjoint(&mut encoder, need_stress, opening)?;
                        let (staging, offset) = self.pass.eeq_staging()?;
                        gpu.encode_response_into(&mut encoder, staging, offset)?;
                        self.pass.encode_readback(&mut encoder);
                        let submission = context.queue().submit([encoder.finish()]);
                        let Some((result, payload)) =
                            self.pass.readback_combined_or_grow(submission)?
                        else {
                            opening = true;
                            continue;
                        };
                        match gpu.decode_response(&payload)? {
                            Some((gradient, virial)) => break (result, gradient, virial),
                            None => opening = false,
                        }
                    };
                    (result, gradient, virial, start.elapsed().as_secs_f64(), 0.0)
                }
            };
        for (g, chain) in result.gradient.iter_mut().zip(gradient) {
            for a in 0..3 {
                g[a] += chain[a];
            }
        }
        if need_stress {
            for a in 0..3 {
                for b in 0..3 {
                    result.sigma[a][b] += virial[a][b];
                }
            }
        } else {
            result.sigma = [[0.0; 3]; 3];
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
            charge_response_seconds,
        };
        Ok(result)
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
            ChargeState::Bulk(gpu) => {
                gpu.update_geometry(structure)?;
                gpu.solve_charges()?;
            }
            ChargeState::Gpu(gpu) => {
                gpu.update_geometry(structure)?;
                gpu.solve_charges()?;
            }
        }
        self.charge_preparation_seconds = start.elapsed().as_secs_f64();
        self.timing = Default::default();
        Ok(())
    }
    /// Transactional cell/topology replacement; pipelines stay shared.
    pub fn replace_geometry(
        &mut self,
        structure: &Structure,
        model: &Model,
        options: Options,
    ) -> GpuResult<()> {
        let replacement = if matches!(&self.state, ChargeState::Gpu(_)) {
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
    /// Last successfully computed atomic charges, electron units.
    pub fn charges(&self) -> &[f64] {
        match &self.state {
            ChargeState::Cpu(state) => state.charges(),
            ChargeState::Gpu(state) => state.charges(),
            ChargeState::Bulk(state) => state.charges(),
        }
    }
    /// Retained GPU buffers for dispersion AND charge computation.
    pub fn allocated_bytes(&self) -> u64 {
        self.pass.allocated_bytes()
            + match &self.state {
                ChargeState::Cpu(_) => 0,
                ChargeState::Gpu(gpu) => gpu.allocated_bytes(),
                ChargeState::Bulk(gpu) => gpu.allocated_bytes(),
            }
    }
    /// Logical retained CPU dense LU bytes, excluding vectors and other metadata.
    pub fn charge_factor_bytes(&self) -> u64 {
        match &self.state {
            ChargeState::Cpu(state) => state.factor_storage_bytes(),
            ChargeState::Gpu(_) | ChargeState::Bulk(_) => 0,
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
    /// the dispersion pass plus, for a bulk cell, the periodic EEQ pass.
    pub fn resident_bytes(structure: &Structure, options: &Options) -> GpuResult<u64> {
        let periodic = structure.periodic != PeriodicBoundary::None;
        let volume = structure
            .lattice
            .as_ref()
            .filter(|_| periodic)
            .map(|lattice| lattice.vectors.determinant().abs());
        let charges = if structure.periodic == PeriodicBoundary::Bulk {
            eeq_bulk::resident_bytes(structure)?
        } else {
            0
        };
        Ok(pass::resident_bytes(structure.natoms, options, volume)? + charges)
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
        matches!(self.state, ChargeState::Gpu(_) | ChargeState::Bulk(_))
    }
    /// Periodic EEQ work of the last evaluation: reciprocal vectors K, then
    /// CG iterations of the charge and of the adjoint solve. `None` for molecules.
    pub fn periodic_charge_work(&self) -> Option<(usize, [u32; 2])> {
        match &self.state {
            ChargeState::Bulk(gpu) => Some((gpu.reciprocal_count(), gpu.iterations())),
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
        PeriodicBoundary::None => Eeq2019State::new(s, s.total_charge)
            .ok_or_else(|| error("EEQ2019 matrix, solve or total-charge constraint failed")),
        PeriodicBoundary::Bulk => Err(error(
            "bulk EEQ2019 charges are solved on the device; construct with EeqGpuD4::new",
        )),
        PeriodicBoundary::Chain | PeriodicBoundary::Slab => Err(error(
            "EEQ2019 periodic automatic charges require 3D Ewald; chain/slab require explicit charges",
        )),
    }
}
