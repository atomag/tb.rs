//! Occupied-subspace (OV) update between full warm eigensolves.
//!
//! Closed-shell SCF cycles need only the occupied invariant subspace of each
//! Fock matrix. From the previous S-orthonormal basis, GEMM-only Riccati
//! sweeps on the virtual-by-occupied block replace the block-Jacobi solve,
//! its sort, the materialization product and the compensated metric repair
//! (spectral_ov_riccati.wgsl; CPU counterpart
//! crates/algebra/src/lapack/occupied_update.rs). A device decision falls
//! back to the full solve in the same cycle whenever the update is not
//! engaged or not accepted, and every cycle that may converge (density
//! criterion met, energy criterion met or within reach) solves fully, so
//! accepted SCF states keep canonical orbitals and eigenvalues.
//!
//! The accepted rotation is applied in delta form, C = B + B W, with
//! W = [[T_o - I, -X^T T_v], [X T_o, T_v - I]], T_o = (I + X^T X)^(-1/2) and
//! T_v = (I + X X^T)^(-1/2). Rounding then scales with the small W rather
//! than with C, so C is as S-orthonormal as its f32 storage allows and needs
//! no metric repair.
use super::resident_dispatch::{resident_dispatch, ResidentDispatch};
use super::*;

/// Fock-DIIS residual below which updates replace full solves.
const ENGAGE_RESIDUAL: f32 = 3.0e-3;
/// A previous-cycle energy rise above this forces a full solve.
const ENERGY_RISE: f32 = 1.0e-6;
/// Once the density criterion holds, an energy change below this multiple of
/// the energy threshold marks the cycle as a possible final one.
const ENERGY_SETTLE: f32 = 4.0;
/// Minimum diagonal HOMO-LUMO estimate (Hartree).
const MIN_GAP: f32 = 1.0e-2;
/// Taylor coefficients of (1 + g)^(-1/2) after the constant term. The
/// fourth-order normalization leaves a metric defect of about
/// 2 (63/256) ||G||_2^5 <= 0.49 ||X||_F^10.
const NORMALIZATION: [f32; 4] = [-0.5, 0.375, -0.3125, 0.2734375];
/// Largest accepted ||X||_F: 0.49 * 0.2^10 = 5e-8, below f32 resolution.
const MAX_ROTATION: f32 = 0.2;
/// Riccati sweeps after the first-order start.
const MAX_SWEEPS: usize = 6;
const TILE: u32 = 64;

// Gate records, three u32 each: Riccati, full solve, then accepted rotation.
const START: u64 = 0;
const PRODUCT: u64 = 1;
const RESIDUAL: u64 = 2;
const UPDATE: u64 = 3;
const RICCATI_RECORDS: u32 = 4;
const JACOBI_INIT: u64 = 4;
const JACOBI_SORT: u64 = 5;
/// Materialization, three metric-repair stages and the density.
const FULL_TAIL: u64 = 6;
const FULL_RECORDS: u32 = 7;
const ROTATION: u64 = 11;
/// Two normalized block columns of W (Gram, three Horner steps, block copy,
/// off-diagonal block), C = B + B W and the density.
const ROTATION_RECORDS: usize = 14;
const RECORDS: usize = 25;

fn record(index: u64) -> u64 {
    index * DISPATCH_INDIRECT_ARGUMENT_BYTES
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct OccupiedUpdateParamsGpu {
    n: u32,
    occupied: u32,
    virtuals: u32,
    max_evals: u32,
    adaptive_scale: f32,
    engage: f32,
    density_threshold: f32,
    energy_rise: f32,
    min_gap: f32,
    max_rotation: f32,
    energy_settle: f32,
    partial_count: u32,
    warm: u32,
    records: u32,
    riccati_records: u32,
    full_records: u32,
}

/// `out = alpha L R + beta src + gamma I`; operands are
/// `[offset, row stride, column stride, 0]` (k is L's column and R's row).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct OvGemmGpu {
    rows: u32,
    cols: u32,
    depth: u32,
    flags: u32,
    left: [u32; 4],
    right: [u32; 4],
    src: [u32; 4],
    out: [u32; 4],
    alpha: f32,
    beta: f32,
    gamma: f32,
    reserved: f32,
}

const SRC: u32 = 1;

impl OvGemmGpu {
    fn groups(&self) -> [u32; 3] {
        [div_ceil(self.cols, TILE), div_ceil(self.rows, TILE), 1]
    }
}

pub(super) fn identity_dispatch(
    context: &WebGpuContext,
    n: u32,
    output: &wgpu::Buffer,
    unused: &wgpu::Buffer,
) -> Result<ResidentDispatch> {
    // Zero depth skips both factors. With SRC clear, only gamma I remains.
    // The layout still requires all three read bindings, separate from output.
    let spec = OvGemmGpu {
        rows: n,
        cols: n,
        out: [0, n, 1, 0],
        gamma: 1.0,
        ..OvGemmGpu::zeroed()
    };
    let uniform = context.create_uniform("terminal identity parameters", &spec);
    resident_dispatch(
        context,
        "terminal identity rotation",
        "spectral_ov_gemm_main",
        &[(20, &uniform), (21, unused), (22, unused), (23, unused), (24, output)],
        spec.groups(),
    )
}

struct Bound {
    /// Cold and warm decisions; cold cycles always take the full solve.
    init: [ResidentDispatch; 2],
    start: ResidentDispatch,
    product: ResidentDispatch,
    residual: ResidentDispatch,
    update: ResidentDispatch,
    control: ResidentDispatch,
    decide: ResidentDispatch,
    /// Full-solve materialization from the orthogonalizer (cold) or basis
    /// (warm), followed by the shared repair and density stages.
    materialize: [ResidentDispatch; 2],
    full: Vec<ResidentDispatch>,
    rotation: Vec<ResidentDispatch>,
    disarm: ResidentDispatch,
}

pub(super) struct OccupiedUpdateGraph {
    n: usize,
    occupied: usize,
    status: wgpu::Buffer,
    gate: wgpu::Buffer,
    x: wgpu::Buffer,
    r: wgpu::Buffer,
    /// Square scratch of side max(occupied, virtual): Y = A + Bt^T X during
    /// the sweeps, then the Gram matrices and Horner steps of the rotation.
    scratch: [wgpu::Buffer; 3],
    partials: wgpu::Buffer,
    partial_count: usize,
    bound: Option<Bound>,
}

impl OccupiedUpdateGraph {
    /// Restricted, integer-occupation, metric-repaired frames large enough
    /// for the GEMM update to beat a warm block-Jacobi solve.
    pub(super) fn eligible(spectral: &ScfSpectralResident) -> bool {
        let occupied = spectral.electron_counts[0];
        spectral.nspin == 1
            && spectral.metric_repair.is_some()
            && ScfSpectralResident::precision_aware_dimension(spectral.n)
            && spectral.electron_counts[1] == occupied
            && occupied.fract() == 0.0
            && occupied >= 1.0
            && (occupied as usize) < spectral.n
    }

    pub(super) fn matches(&self, spectral: &ScfSpectralResident) -> bool {
        self.n == spectral.n && self.occupied == spectral.electron_counts[0] as usize
    }

    pub(super) fn new(context: &WebGpuContext, spectral: &ScfSpectralResident) -> Result<Self> {
        let n = spectral.n;
        let occupied = spectral.electron_counts[0] as usize;
        let virtuals = n - occupied;
        let side = occupied.max(virtuals);
        let partial_count =
            (div_ceil(occupied as u32, TILE) * div_ceil(virtuals as u32, TILE)) as usize;
        let scratch = |label| context.create_output::<f32>(label, side * side);
        Ok(Self {
            n,
            occupied,
            status: context.create_mutable_readback_storage("spectral OV status", &[0_u32; 16])?,
            gate: context.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spectral OV gate records"),
                size: RECORDS as u64 * DISPATCH_INDIRECT_ARGUMENT_BYTES,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            x: context.create_output::<f32>("spectral OV rotation", virtuals * occupied)?,
            r: context.create_output::<f32>("spectral OV residual", virtuals * occupied)?,
            scratch: [
                scratch("spectral OV scratch 0")?,
                scratch("spectral OV scratch 1")?,
                scratch("spectral OV scratch 2")?,
            ],
            partials: context.create_output::<[f32; 4]>("spectral OV partials", partial_count)?,
            partial_count,
            bound: None,
        })
    }

    /// Bind the per-SCF DIIS state and controller.
    pub(super) fn bind(
        &mut self,
        context: &WebGpuContext,
        spectral: &ScfSpectralResident,
        diis_state: &wgpu::Buffer,
        control: &wgpu::Buffer,
        [energy_threshold, density_threshold]: [f32; 2],
    ) -> Result<()> {
        let n = to_u32(self.n, "OV dimension")?;
        let no = to_u32(self.occupied, "OV occupied count")?;
        let nv = n - no;
        let channel = &spectral.channels[0];
        let repair = spectral.metric_repair.as_ref().ok_or_else(|| {
            Error::InvalidInput("spectral OV update requires the SCF metric repair".into())
        })?;
        let params = OccupiedUpdateParamsGpu {
            n,
            occupied: no,
            virtuals: nv,
            max_evals: to_u32(1 + MAX_SWEEPS, "OV evaluation budget")?,
            adaptive_scale: super::block_jacobi::ADAPTIVE_SCALE,
            engage: ENGAGE_RESIDUAL,
            density_threshold,
            energy_rise: ENERGY_RISE,
            min_gap: MIN_GAP,
            max_rotation: MAX_ROTATION,
            energy_settle: ENERGY_SETTLE * energy_threshold,
            partial_count: to_u32(self.partial_count, "OV partial count")?,
            warm: 1,
            records: RECORDS as u32,
            riccati_records: RICCATI_RECORDS,
            full_records: FULL_RECORDS,
        };
        let warm = context.create_uniform("spectral OV warm parameters", &params);
        let cold = context.create_uniform(
            "spectral OV cold parameters",
            &OccupiedUpdateParamsGpu { warm: 0, ..params },
        );
        let gemm = |label: &'static str,
                    spec: OvGemmGpu,
                    [left, right, src, out]: [&wgpu::Buffer; 4]| {
            let uniform = context.create_uniform("spectral OV GEMM", &spec);
            resident_dispatch(
                context,
                label,
                "spectral_ov_gemm_main",
                &[(20, &uniform), (21, left), (22, right), (23, src), (24, out)],
                spec.groups(),
            )
        };
        // Dense row-major operands and their transposes.
        let dense = |offset: u32, width: u32| [offset, width, 1, 0];
        let transposed = |width: u32| [0, 1, width, 0];
        let base = OvGemmGpu { alpha: 1.0, ..OvGemmGpu::zeroed() };
        let square = |side: u32| OvGemmGpu { rows: side, cols: side, depth: side, ..base };
        let x = &self.x;
        let w = &channel.sorted_vectors;
        let [p0, p1, p2] = &self.scratch;
        // Y = A + Bt^T X.
        let product = gemm(
            "spectral OV product",
            OvGemmGpu {
                rows: no,
                cols: no,
                depth: nv,
                flags: SRC,
                left: [no * n, 1, n, 0],
                right: dense(0, no),
                src: dense(0, n),
                out: dense(0, no),
                beta: 1.0,
                ..base
            },
            [&channel.projected, x, &channel.projected, p0],
        )?;
        let [c1, c2, c3, c4] = NORMALIZATION;
        let mut rotation = Vec::with_capacity(ROTATION_RECORDS);
        // Block columns of W. For side m and Gram K (X^T X, then X X^T):
        // T - I = K (c1 + K (c2 + K (c3 + c4 K))) by Horner steps into p1,
        // copied into its diagonal block of W, then the off-diagonal block
        // X T_o = X + X (T_o - I) or -X^T T_v = -X^T - X^T (T_v - I).
        for (side, gram, diagonal, off) in [
            (
                no,
                OvGemmGpu { rows: no, cols: no, depth: nv, left: transposed(no), right: dense(0, no), ..base },
                dense(0, n),
                OvGemmGpu {
                    rows: nv,
                    cols: no,
                    depth: no,
                    flags: SRC,
                    left: dense(0, no),
                    right: dense(0, no),
                    src: dense(0, no),
                    out: dense(no * n, n),
                    beta: 1.0,
                    ..base
                },
            ),
            (
                nv,
                OvGemmGpu { rows: nv, cols: nv, depth: no, left: dense(0, no), right: transposed(no), ..base },
                dense(no * n + no, n),
                OvGemmGpu {
                    rows: no,
                    cols: nv,
                    depth: nv,
                    flags: SRC,
                    left: transposed(no),
                    right: dense(0, nv),
                    src: transposed(no),
                    out: dense(no, n),
                    alpha: -1.0,
                    beta: -1.0,
                    ..base
                },
            ),
        ] {
            let packed = dense(0, side);
            let horner = |alpha: f32, beta: f32| OvGemmGpu {
                flags: SRC,
                left: packed,
                right: packed,
                src: packed,
                out: packed,
                alpha,
                beta,
                ..square(side)
            };
            rotation.push(gemm("spectral OV Gram", OvGemmGpu { out: packed, ..gram }, [x, x, x, p0])?);
            rotation.push(gemm("spectral OV normalization", horner(c4, c3), [p0, p0, p0, p1])?);
            rotation.push(gemm("spectral OV normalization", horner(1.0, c2), [p0, p1, p0, p2])?);
            rotation.push(gemm("spectral OV normalization", horner(1.0, c1), [p0, p2, p0, p1])?);
            rotation.push(gemm(
                "spectral OV normalization block",
                OvGemmGpu { depth: 0, out: diagonal, beta: 1.0, ..horner(0.0, 1.0) },
                [p1, p1, p1, w],
            )?);
            rotation.push(gemm("spectral OV rotation block", off, [x, p1, x, w])?);
        }
        // C = B + B W.
        rotation.push(gemm(
            "spectral OV rotation",
            OvGemmGpu { flags: SRC, left: dense(0, n), right: dense(0, n), src: dense(0, n), out: dense(0, n), beta: 1.0, ..square(n) },
            [&channel.basis, w, &channel.basis, &channel.coefficients],
        )?);
        let square_groups = [div_ceil(n, 16), div_ceil(n, 16), 1];
        let density = |coefficients: &wgpu::Buffer, rollover: &wgpu::Buffer| {
            resident_dispatch(
                context,
                "spectral OV density",
                "density_compensated_rollover_main",
                &[
                    (0, &spectral.matrix_params),
                    (1, coefficients),
                    (4, &spectral.logical0_occupation),
                    (10, &channel.density),
                    (11, rollover),
                ],
                square_groups,
            )
        };
        rotation.push(density(&channel.coefficients, &channel.basis)?);
        debug_assert_eq!(rotation.len(), ROTATION_RECORDS);
        let metric = &spectral.scf_metric_params;
        let full = vec![
            resident_dispatch(
                context,
                "spectral OV metric product",
                "spectral_metric_product_main",
                &[(0, metric), (1, &channel.coefficients), (2, &repair.overlap), (3, &repair.product)],
                square_groups,
            )?,
            resident_dispatch(
                context,
                "spectral OV metric error",
                "spectral_metric_error_main",
                &[(0, metric), (1, &channel.coefficients), (3, &repair.product), (4, &repair.error)],
                square_groups,
            )?,
            resident_dispatch(
                context,
                "spectral OV metric correction",
                "spectral_metric_correct_main",
                &[(0, metric), (1, &channel.coefficients), (4, &repair.error), (5, &channel.basis)],
                square_groups,
            )?,
            density(&channel.basis, &channel.coefficients)?,
        ];
        let residual_groups = [div_ceil(no, TILE), div_ceil(nv, TILE), 1];
        let [init_groups, sort_groups] = channel.jacobi.gated_groups();
        let mut groups = vec![
            residual_groups,
            product.workgroups,
            residual_groups,
            linear_workgroups_2d(div_ceil(nv * no, 256)),
            init_groups,
            sort_groups,
            square_groups,
        ];
        groups.extend(full.iter().chain(&rotation).map(|stage| stage.workgroups));
        debug_assert_eq!(groups.len(), RECORDS);
        let templates: Vec<u32> = groups.iter().flatten().copied().collect();
        let templates = context.create_storage("spectral OV gate templates", &templates)?;
        let one = [1, 1, 1];
        let init = |uniform: &wgpu::Buffer| {
            resident_dispatch(
                context,
                "spectral OV decision",
                "spectral_ov_init_main",
                &[
                    (0, uniform),
                    (1, &channel.projected),
                    (7, &self.status),
                    (8, &self.gate),
                    (9, diis_state),
                    (10, control),
                    (13, &templates),
                ],
                one,
            )
        };
        let materialize = |basis: &wgpu::Buffer| {
            resident_dispatch(
                context,
                "spectral OV full-solve materialization",
                "spectral_terminal_frame_materialize_main",
                &[
                    (0, &spectral.matrix_params),
                    (1, basis),
                    (2, &channel.sorted_vectors),
                    (3, &channel.coefficients),
                ],
                one,
            )
        };
        self.bound = Some(Bound {
            init: [init(&cold)?, init(&warm)?],
            start: resident_dispatch(
                context,
                "spectral OV start",
                "spectral_ov_start_main",
                &[(0, &warm), (1, &channel.projected), (2, x), (6, &self.partials)],
                one,
            )?,
            product,
            residual: resident_dispatch(
                context,
                "spectral OV residual",
                "spectral_ov_residual_main",
                &[
                    (0, &warm),
                    (1, &channel.projected),
                    (2, x),
                    (3, p0),
                    (4, &self.r),
                    (6, &self.partials),
                ],
                one,
            )?,
            update: resident_dispatch(
                context,
                "spectral OV update",
                "spectral_ov_update_main",
                &[(0, &warm), (1, &channel.projected), (2, x), (4, &self.r)],
                one,
            )?,
            control: resident_dispatch(
                context,
                "spectral OV control",
                "spectral_ov_control_main",
                &[(0, &warm), (6, &self.partials), (7, &self.status), (8, &self.gate)],
                one,
            )?,
            decide: resident_dispatch(
                context,
                "spectral OV acceptance",
                "spectral_ov_decide_main",
                &[
                    (0, &warm),
                    (7, &self.status),
                    (8, &self.gate),
                    (12, &channel.jacobi.state),
                    (13, &templates),
                ],
                one,
            )?,
            materialize: [materialize(&spectral.orthogonalizer)?, materialize(&channel.basis)?],
            full,
            rotation,
            disarm: resident_dispatch(
                context,
                "spectral OV disarm",
                "spectral_ov_disarm_main",
                &[(0, &warm), (7, &self.status), (8, &self.gate)],
                one,
            )?,
        });
        Ok(())
    }

    /// Parent slots: decision, acceptance and disarm.
    pub(super) fn append_dispatches(target: &mut Vec<ResidentDispatchIndirectArgs>) {
        for _ in 0..3 {
            target.push([1, 1, 1].into());
        }
    }

    fn parent(
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
        stage: &ResidentDispatch,
    ) {
        pass.set_pipeline(&stage.pipeline);
        pass.set_bind_group(0, &stage.bind_group, &[]);
        cursor.dispatch(pass, [1, 1, 1]);
        context.telemetry.record_dispatch();
    }

    fn gated(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        stage: &ResidentDispatch,
        index: u64,
    ) {
        pass.set_pipeline(&stage.pipeline);
        pass.set_bind_group(0, &stage.bind_group, &[]);
        pass.dispatch_workgroups_indirect(&self.gate, record(index));
        context.telemetry.record_dispatch();
    }

    fn direct(context: &WebGpuContext, pass: &mut wgpu::ComputePass<'_>, stage: &ResidentDispatch) {
        pass.set_pipeline(&stage.pipeline);
        pass.set_bind_group(0, &stage.bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        context.telemetry.record_dispatch();
    }

    /// OV update or full solve of channel 0's projected matrix, through the
    /// density and the next warm basis.
    pub(super) fn encode(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
        jacobi: &BlockJacobiGraph,
        warm: bool,
    ) -> Result<()> {
        let bound = self.bound.as_ref().ok_or_else(|| {
            Error::InvalidInput("spectral OV update was encoded before its SCF binding".into())
        })?;
        Self::parent(context, pass, cursor, &bound.init[usize::from(warm)]);
        if warm {
            self.gated(context, pass, &bound.start, START);
            Self::direct(context, pass, &bound.control);
            for _ in 0..MAX_SWEEPS {
                self.gated(context, pass, &bound.product, PRODUCT);
                self.gated(context, pass, &bound.residual, RESIDUAL);
                self.gated(context, pass, &bound.update, UPDATE);
                Self::direct(context, pass, &bound.control);
            }
        }
        Self::parent(context, pass, cursor, &bound.decide);
        jacobi.encode_gated_solve_in_pass(
            context,
            pass,
            warm,
            &self.gate,
            [record(JACOBI_INIT), record(JACOBI_SORT)],
        );
        let tail = std::iter::once(&bound.materialize[usize::from(warm)]).chain(&bound.full);
        for (index, stage) in tail.enumerate() {
            self.gated(context, pass, stage, FULL_TAIL + index as u64);
        }
        if warm {
            for (index, stage) in bound.rotation.iter().enumerate() {
                self.gated(context, pass, stage, ROTATION + index as u64);
            }
        }
        Self::parent(context, pass, cursor, &bound.disarm);
        Ok(())
    }
}

