use super::*;
use bytemuck::{Pod, Zeroable};

/// Dimension bound from u32 element indexing and one-dimensional sort groups.
pub(super) const MAX_BLOCK_JACOBI_N: usize = 16384;

/// Cold-start decomposition budget; the device residual test determines the
/// actual count. Warm SCF solves use at most [`WARM_SWEEPS`] per cycle: an
/// unconverged adaptive solve is refined by the next cycle's warm basis.
pub(crate) const fn resident_block_jacobi_sweep_budget(n: usize) -> usize {
    match n {
        0..=32 => 2,
        33..=96 => 6,
        97..=528 => 16,
        _ => 12,
    }
}

const WARM_SWEEPS: usize = 4;

/// Warm budget after an unconverged solve, for dimensions where the first
/// cycles leave the warm basis too far from the eigenbasis for `WARM_SWEEPS`.
/// Smaller systems pay for the encoded sweeps without gaining iterations.
const EXTENDED_WARM_SWEEPS: usize = 24;
const EXTENDED_WARM_MIN_N: usize = 2048;

fn extended_warm_sweeps(n: usize) -> usize {
    if n >= EXTENDED_WARM_MIN_N { EXTENDED_WARM_SWEEPS } else { 0 }
}

/// Adaptive SCF solves stop at `ADAPTIVE_SCALE` times the DIIS Fock RMS
/// residual (relative to 1+max|diag|), never looser than `ADAPTIVE_CAP`.
pub(super) const ADAPTIVE_SCALE: f32 = 0.1;
pub(super) const ADAPTIVE_CAP: f32 = 1.0e-3;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BlockJacobiParams {
    n: u32,
    blocks: u32,
    pairs: u32,
    round: u32,
    tolerance: f32,
    local_sweeps: u32,
    max_sweeps: u32,
    /// Warm-solve budget granted after an unconverged solve (0: none).
    extended_sweeps: u32,
    adaptive_scale: f32,
    adaptive_cap: f32,
    reserved1: u32,
    reserved2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct BlockJacobiState {
    /// `[error, active, sweeps, converged]`.
    pub(super) flags: [u32; 4],
    /// `[off-diagonal, diagonal, nonfinite, effective tolerance]`.
    pub(super) norms: [f32; 4],
    /// `[sweep budget, adaptive, 0, 0]`.
    pub(super) limits: [u32; 4],
}

/// Full-matrix element passes use 128-lane groups, folded into two dimensions.
fn element_groups(n: usize) -> [u32; 3] {
    linear_workgroups_2d(div_ceil((n * n) as u32, 128))
}

#[derive(Debug)]
struct JacobiPass {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    groups: [u32; 3],
}

impl JacobiPass {
    fn new(
        context: &WebGpuContext,
        entry: &str,
        bindings: &[(u32, &wgpu::Buffer)],
        groups: [u32; 3],
    ) -> Result<Self> {
        let kernel = find_kernel(entry)?;
        let pipeline = context.pipeline(kernel);
        let entries = bindings
            .iter()
            .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(kernel.entry_point),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
        Ok(Self {
            pipeline,
            bind_group,
            groups,
        })
    }

    fn encode(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        cursor.dispatch(pass, self.groups);
        context.telemetry.record_dispatch();
    }
}

/// Two-sided block Jacobi: U^T A U and V U, with disjoint 32-column pivots.
/// The cyclic scalar rotation is the one used by jacobi_eigensolve_main.wgsl;
/// dispatch boundaries provide ordering between full-matrix transformations.
/// Only init and sort occupy parent dispatch slots. Sweeps run from the
/// solver's own indirect records, which init arms and control clears, so a
/// cold solve may encode more sweeps than a warm one.
#[derive(Debug)]
pub(super) struct BlockJacobiGraph {
    /// Cold and warm initializations; they differ only in the sweep budget.
    initial: [JacobiPass; 2],
    rounds: Vec<[JacobiPass; 2]>,
    reduction: [JacobiPass; 2],
    finish: JacobiPass,
    pub(super) state: wgpu::Buffer,
    work: wgpu::Buffer,
    params: BlockJacobiParams,
    matrix: wgpu::Buffer,
    vectors: wgpu::Buffer,
    max_sweeps: [usize; 2],
}

impl BlockJacobiGraph {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        context: &WebGpuContext,
        matrix: &wgpu::Buffer,
        vectors: &wgpu::Buffer,
        sorted_vectors: &wgpu::Buffer,
        eigenvalues: &wgpu::Buffer,
        n: usize,
        max_sweeps: usize,
        tolerance: f32,
    ) -> Result<Self> {
        if n == 0
            || n > MAX_BLOCK_JACOBI_N
            || max_sweeps == 0
            || !tolerance.is_finite()
            || tolerance <= 0.0
        {
            return Err(Error::InvalidInput(
                "invalid block-Jacobi size, sweep budget or tolerance".into(),
            ));
        }
        let square_bytes = (n * n * size_of::<f32>()) as u64;
        if [matrix, vectors, sorted_vectors]
            .iter()
            .any(|b| b.size() < square_bytes)
            || eigenvalues.size() < (n * size_of::<f32>()) as u64
        {
            return Err(Error::InvalidInput(
                "block-Jacobi device buffer extent mismatch".into(),
            ));
        }
        let blocks = n.div_ceil(16);
        let participants = blocks.max(2).next_multiple_of(2);
        let pairs_per_round = participants / 2;
        let mut ring: Vec<u32> = (0..participants as u32).collect();
        let mut pairs = Vec::with_capacity((participants - 1) * pairs_per_round);
        for _ in 0..participants - 1 {
            for i in 0..pairs_per_round {
                pairs.push([ring[i], ring[participants - 1 - i]]);
            }
            ring[1..].rotate_right(1);
        }
        let pairs = context.create_storage("block-Jacobi pivot schedule", &pairs)?;
        // Append one device activity flag per pivot; zero denotes exact identity.
        let rotations =
            context.create_output::<f32>("block-Jacobi local rotations", pairs_per_round * 1025)?;
        let state = context.create_output::<BlockJacobiState>("block-Jacobi status", 1)?;
        let partials = context
            .create_output::<[f32; 4]>("block-Jacobi norm partials", (n * n).div_ceil(128))?;
        let params = BlockJacobiParams {
            n: n as u32,
            blocks: blocks as u32,
            pairs: pairs_per_round as u32,
            round: 0,
            tolerance,
            // Inexact local solves avoid oversolving every block pair; the full
            // matrix residual still controls acceptance of each global sweep.
            local_sweeps: if n <= 32 {
                8
            } else if n <= 96 {
                2
            } else {
                1
            },
            max_sweeps: to_u32(max_sweeps, "block-Jacobi sweep budget")?,
            extended_sweeps: 0,
            adaptive_scale: 0.0,
            adaptive_cap: 0.0,
            reserved1: 0,
            reserved2: 0,
        };
        let work = context.create_buffer(&wgpu::BufferDescriptor {
            label: Some("block-Jacobi device work arguments"),
            size: 36,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let base = context.create_uniform("block-Jacobi parameters", &params);
        let fixed = context.create_storage("block-Jacobi fixed residual", &[0_u32; 8])?;
        let initial = Self::initial_passes(context, params, matrix, vectors, &state, &work, &fixed, max_sweeps)?;
        let mut rounds = Vec::with_capacity(participants - 1);
        for round in 0..participants - 1 {
            let params = context.create_uniform(
                "block-Jacobi immutable round",
                &BlockJacobiParams {
                    round: round as u32,
                    ..params
                },
            );
            rounds.push([
                JacobiPass::new(
                    context,
                    "block_jacobi_rotation_main",
                    &[
                        (0, &params),
                        (1, matrix),
                        (2, &pairs),
                        (3, &rotations),
                        (4, &state),
                    ],
                    [pairs_per_round as u32, 1, 1],
                )?,
                JacobiPass::new(
                    context,
                    "block_jacobi_right_main",
                    &[
                        (0, &params),
                        (1, matrix),
                        (2, vectors),
                        (3, &pairs),
                        (4, &rotations),
                        (5, &state),
                    ],
                    [pairs_per_round as u32, pairs_per_round as u32, 1],
                )?,
            ]);
        }
        let reduction = [
            JacobiPass::new(
                context,
                "block_jacobi_norm_main",
                &[(0, &base), (1, matrix), (2, &partials), (3, &state)],
                element_groups(n),
            )?,
            JacobiPass::new(
                context,
                "block_jacobi_control_main",
                &[(0, &base), (1, &partials), (2, &state), (3, &work)],
                [1, 1, 1],
            )?,
        ];
        let finish = JacobiPass::new(
            context,
            "block_jacobi_sort_main",
            &[
                (0, &base),
                (1, matrix),
                (2, vectors),
                (3, sorted_vectors),
                (4, eigenvalues),
                (5, &state),
            ],
            [n as u32, 1, 1],
        )?;
        Ok(Self {
            initial,
            rounds,
            reduction,
            finish,
            state,
            work,
            params,
            matrix: matrix.clone(),
            vectors: vectors.clone(),
            max_sweeps: [
                max_sweeps,
                extended_warm_sweeps(n).max(max_sweeps.min(WARM_SWEEPS)),
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn initial_passes(
        context: &WebGpuContext,
        params: BlockJacobiParams,
        matrix: &wgpu::Buffer,
        vectors: &wgpu::Buffer,
        state: &wgpu::Buffer,
        work: &wgpu::Buffer,
        residual: &wgpu::Buffer,
        max_sweeps: usize,
    ) -> Result<[JacobiPass; 2]> {
        let mut passes = Vec::with_capacity(2);
        let extended = extended_warm_sweeps(params.n as usize);
        for (warm, budget) in [max_sweeps, max_sweeps.min(WARM_SWEEPS)].into_iter().enumerate() {
            let uniform = context.create_uniform(
                "block-Jacobi initialization",
                &BlockJacobiParams {
                    max_sweeps: to_u32(budget, "block-Jacobi sweep budget")?,
                    extended_sweeps: if warm == 1 { to_u32(extended, "extended warm sweeps")? } else { 0 },
                    ..params
                },
            );
            passes.push(JacobiPass::new(
                context,
                "block_jacobi_init_main",
                &[
                    (0, &uniform),
                    (1, matrix),
                    (2, vectors),
                    (3, state),
                    (4, work),
                    (5, residual),
                ],
                element_groups(params.n as usize),
            )?);
        }
        let warm = passes.pop().expect("warm initialization");
        let cold = passes.pop().expect("cold initialization");
        Ok([cold, warm])
    }

    /// Stop SCF solves at a fraction of the current DIIS residual. `residual`
    /// is the resident DIIS state; exhausted adaptive budgets are not errors.
    pub(super) fn bind_adaptive_residual(
        &mut self,
        context: &WebGpuContext,
        residual: &wgpu::Buffer,
    ) -> Result<()> {
        self.params.adaptive_scale = ADAPTIVE_SCALE;
        self.params.adaptive_cap = ADAPTIVE_CAP;
        self.initial = Self::initial_passes(
            context,
            self.params,
            &self.matrix,
            &self.vectors,
            &self.state,
            &self.work,
            residual,
            self.max_sweeps[0],
        )?;
        Ok(())
    }

    pub(super) fn append_dispatches(&self, target: &mut Vec<ResidentDispatchIndirectArgs>) {
        target.push(self.initial[0].groups.into());
        target.push(self.finish.groups.into());
    }

    pub(super) fn encode_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("block-Jacobi symmetric eigensolve"),
            ..Default::default()
        });
        self.encode_in_pass_with_cursor(context, &mut pass, cursor);
    }

    /// Cold solve with the full sweep budget.
    pub(super) fn encode_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        self.encode_solve_in_pass(context, pass, cursor, false);
    }

    /// `warm` solves start from a converged basis and use the short budget.
    pub(super) fn encode_solve_in_pass(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
        warm: bool,
    ) {
        self.initial[usize::from(warm)].encode(context, pass, cursor);
        self.encode_sweeps(context, pass, warm);
        self.finish.encode(context, pass, cursor);
    }

    /// Initialization and sort dispatch groups, for externally gated solves.
    pub(super) fn gated_groups(&self) -> [[u32; 3]; 2] {
        [self.initial[0].groups, self.finish.groups]
    }

    /// Solve whose initialization and sort run from `gate` records that a
    /// parent decision kernel arms; disarmed records skip the whole solve.
    pub(super) fn encode_gated_solve_in_pass(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        warm: bool,
        gate: &wgpu::Buffer,
        [init, sort]: [u64; 2],
    ) {
        let initial = &self.initial[usize::from(warm)];
        pass.set_pipeline(&initial.pipeline);
        pass.set_bind_group(0, &initial.bind_group, &[]);
        pass.dispatch_workgroups_indirect(gate, init);
        context.telemetry.record_dispatch();
        self.encode_sweeps(context, pass, warm);
        pass.set_pipeline(&self.finish.pipeline);
        pass.set_bind_group(0, &self.finish.bind_group, &[]);
        pass.dispatch_workgroups_indirect(gate, sort);
        context.telemetry.record_dispatch();
    }

    fn encode_sweeps(&self, context: &WebGpuContext, pass: &mut wgpu::ComputePass<'_>, warm: bool) {
        for _ in 0..self.max_sweeps[usize::from(warm)] {
            for round in &self.rounds {
                for (index, stage) in round.iter().enumerate() {
                    pass.set_pipeline(&stage.pipeline);
                    pass.set_bind_group(0, &stage.bind_group, &[]);
                    pass.dispatch_workgroups_indirect(
                        &self.work,
                        index as u64 * DISPATCH_INDIRECT_ARGUMENT_BYTES,
                    );
                    context.telemetry.record_dispatch();
                }
            }
            let stage = &self.reduction[0];
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &stage.bind_group, &[]);
            pass.dispatch_workgroups_indirect(&self.work, 2 * DISPATCH_INDIRECT_ARGUMENT_BYTES);
            context.telemetry.record_dispatch();
            // Control returns immediately once the solve is inactive.
            let stage = &self.reduction[1];
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &stage.bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            context.telemetry.record_dispatch();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::ArrayView2;

    #[test]
    fn block_jacobi_preserves_spectrum_residual_and_orthogonality() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        // 792-AO residual/metric coverage belongs to release acceptance, not
        // the default O(n^3) reference regression.
        for n in [1, 7, 16, 17, 31, 32, 33, 66, 132, 264, 330, 396, 528] {
            let mut v: Vec<f64> = (0..n).map(|i| ((i * 17 + 3) % 31) as f64 - 15.0).collect();
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            for x in &mut v {
                *x /= norm;
            }
            let diagonal: Vec<f64> = (0..n)
                .map(|i| -1.0 + 2.0 * (i / 2) as f64 / n as f64)
                .collect();
            let moment: f64 = diagonal.iter().zip(&v).map(|(d, x)| d * x * x).sum();
            let mut source = vec![0.0_f32; n * n];
            for i in 0..n {
                for j in 0..n {
                    source[i * n + j] = ((if i == j { diagonal[i] } else { 0.0 })
                        + v[i] * v[j] * (4.0 * moment - 2.0 * diagonal[i] - 2.0 * diagonal[j]))
                        as f32;
                }
            }
            let matrix = context
                .create_mutable_readback_storage("block-Jacobi test matrix", &source)
                .unwrap();
            let vectors = context
                .create_output::<f32>("block-Jacobi test vectors", n * n)
                .unwrap();
            let sorted = context
                .create_output::<f32>("block-Jacobi test sorted", n * n)
                .unwrap();
            let eigenvalues = context
                .create_output::<f32>("block-Jacobi test values", n)
                .unwrap();
            let scope = context
                .device
                .push_error_scope(wgpu::ErrorFilter::Validation);
            let graph = BlockJacobiGraph::new(
                &context,
                &matrix,
                &vectors,
                &sorted,
                &eigenvalues,
                n,
                resident_block_jacobi_sweep_budget(n),
                1.0e-6,
            )
            .unwrap();
            let mut encoder = context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let started = std::time::Instant::now();
            graph.encode_with_cursor(
                &context,
                &mut encoder,
                &mut ResidentDispatchCursor::direct(),
            );
            let ticket = context
                .begin_readback_many(
                    encoder,
                    &[
                        (&sorted, n * n * 4),
                        (&eigenvalues, n * 4),
                        (&graph.state, size_of::<BlockJacobiState>()),
                        (&matrix, n * n * 4),
                    ],
                    "block-Jacobi test outputs",
                )
                .unwrap();
            assert!(
                pollster::block_on(scope.pop()).is_none(),
                "block-Jacobi validation n={n}"
            );
            let (u, e, state, transformed) = ticket
                .wait_decode(|s| {
                    Ok((
                        pod_vec_from_bytes::<f32>(s[0], n * n, "vectors")?,
                        pod_vec_from_bytes::<f32>(s[1], n, "eigenvalues")?,
                        pod_slice_from_bytes::<BlockJacobiState>(s[2], 1, "state")?[0],
                        pod_vec_from_bytes::<f32>(s[3], n * n, "transformed matrix")?,
                    ))
                })
                .unwrap();
            for row in 0..n {
                for col in 0..row {
                    assert_eq!(
                        transformed[row * n + col],
                        transformed[col * n + row],
                        "n={n}: symmetric Jacobi transform at ({row},{col})"
                    );
                }
            }
            assert!(
                u.iter().chain(&e).all(|value| value.is_finite()),
                "n={n} nonfinite eigensolve output"
            );
            assert!(
                state.norms.iter().all(|value| value.is_finite()),
                "n={n} nonfinite eigensolve norms"
            );
            assert_eq!(state.flags[0], 0, "n={n} norms={:?}", state.norms);
            assert_eq!(state.flags[3], 1, "n={n}");
            let eigen_error = e
                .iter()
                .zip(&diagonal)
                .map(|(&x, &y)| (f64::from(x) - y).abs())
                .fold(0.0_f64, f64::max);
            let vectors = ArrayView2::from_shape((n, n), &u).unwrap().mapv(f64::from);
            let av = ArrayView2::from_shape((n, n), &source)
                .unwrap()
                .mapv(f64::from)
                .dot(&vectors);
            let gram = vectors.t().dot(&vectors);
            assert!(eigen_error <= 2.0e-5, "n={n} spectral={eigen_error:e}");
            let mut residual = 0.0_f64;
            let mut orthogonal = 0.0_f64;
            for col in 0..n {
                for row in 0..n {
                    residual = residual
                        .max((av[[row, col]] - f64::from(e[col]) * vectors[[row, col]]).abs());
                    orthogonal = orthogonal
                        .max((gram[[row, col]] - if col == row { 1.0 } else { 0.0 }).abs());
                }
            }
            eprintln!("BLOCK_JACOBI n={n} sweeps={} wall_ms={:.3} residual={residual:e} orthogonal={orthogonal:e} eigen={eigen_error:e}",state.flags[2],started.elapsed().as_secs_f64()*1.0e3);
            assert!(residual <= 2.0e-5, "n={n} residual={residual:e}");
            assert!(orthogonal <= 2.0e-5, "n={n} orthogonal={orthogonal:e}");
        }
    }
}
