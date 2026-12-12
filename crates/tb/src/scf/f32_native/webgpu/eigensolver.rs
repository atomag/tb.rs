#[cfg(test)]
use super::super::{GeneralizedEigenOutputF32, GxtbMullikenInputF32, ScfSpectralOutputF32};
use super::block_jacobi::{BlockJacobiGraph, MAX_BLOCK_JACOBI_N};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[cfg(test)]
const MAX_JACOBI_N: usize = 256;

/// Local polar refinement of an approximate S-orthonormal orbital basis.
/// For E=C^T S C-I, C'=C(I-E/2) gives E'=-3E^2/4+E^3/4 in exact arithmetic.
/// The twofold product and residual avoid cancellation at the identity.
struct MetricRepairGraph {
    overlap: wgpu::Buffer,
    product: wgpu::Buffer,
    error: wgpu::Buffer,
    n: usize,
}

impl MetricRepairGraph {
    fn new(
        context: &WebGpuContext,
        overlap: &wgpu::Buffer,
        n: usize,
        residual: Option<&wgpu::Buffer>,
    ) -> Result<Self> {
        let square = n
            .checked_mul(n)
            .ok_or_else(|| Error::InvalidInput("metric extent overflow".into()))?;
        if n == 0 || n > MAX_BLOCK_JACOBI_N || overlap.size() != (square * size_of::<f32>()) as u64
        {
            return Err(Error::InvalidInput("invalid spectral metric extent".into()));
        }
        if residual.is_some_and(|buffer| {
            buffer.size() != (square * size_of::<f32>()) as u64 || buffer == overlap
        }) {
            return Err(Error::InvalidInput(
                "invalid spectral residual scratch".into(),
            ));
        }
        let error = match residual {
            Some(buffer) => buffer.clone(),
            None => context.create_output::<f32>("spectral metric residual", square)?,
        };
        Ok(Self {
            overlap: overlap.clone(),
            product: context.create_output::<[f32; 2]>("spectral compensated S C", square)?,
            error,
            n,
        })
    }

    fn project(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
        params: &wgpu::Buffer,
        basis: &wgpu::Buffer,
        fock: &wgpu::Buffer,
        output: &wgpu::Buffer,
    ) -> Result<()> {
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_metric_product_main")?,
            &[(0, params), (1, basis), (2, fock), (3, &self.product)],
            groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_rayleigh_main")?,
            &[(0, params), (1, basis), (3, &self.product), (5, output)],
            groups,
            cursor,
        );
        Ok(())
    }

    fn encode(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
        params: &wgpu::Buffer,
        coefficients: &wgpu::Buffer,
        output: &wgpu::Buffer,
    ) -> Result<()> {
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_metric_product_main")?,
            &[
                (0, params),
                (1, coefficients),
                (2, &self.overlap),
                (3, &self.product),
            ],
            groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_metric_error_main")?,
            &[
                (0, params),
                (1, coefficients),
                (3, &self.product),
                (4, &self.error),
            ],
            groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_metric_correct_main")?,
            &[
                (0, params),
                (1, coefficients),
                (4, &self.error),
                (5, output),
            ],
            groups,
            cursor,
        );
        Ok(())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn flat_dispatches_beyond_one_dimension_cover_every_element() {
    // n^2 / 64 = 68908 > 65535 workgroups: a flat 1D dispatch would be invalid.
    let n = 2100_usize;
    let flat = div_ceil((n * n) as u32, 64);
    assert!(flat > PORTABLE_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION);
    assert!(check_workgroup_dimensions("flat", [flat, 1, 1]).is_err());
    let groups = linear_workgroups_2d(flat);
    assert!(check_workgroup_dimensions("tiled", groups).is_ok());
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let source: Vec<f32> = (0..n * n).map(|i| (i % 4093) as f32 + 1.0).collect();
    let input = context.create_storage("flat dispatch input", &source).unwrap();
    let output = context
        .create_mutable_readback_storage("flat dispatch output", &vec![0.0_f32; n * n])
        .unwrap();
    let params = context.create_uniform("flat dispatch params", &MatrixParamsGpu {
        n: n as u32, m: n as u32, inner: 1, cols: 0, diagonal_floor: 0.0,
        reserved0: 0.0, reserved1: 0.0, reserved2: 0.0,
    });
    let mut encoder = context.device.create_command_encoder(&Default::default());
    context.encode_dispatch(
        &mut encoder,
        find_kernel("spectral_terminal_frame_copy_main").unwrap(),
        &[(0, &params), (1, &input), (3, &output)],
        groups,
    );
    // Force a second workgroup row in the response shader without allocating
    // two more full AO matrices. The last group also has inactive lanes.
    let side = 13usize;
    let entries = side * side;
    let shape = context.create_uniform("exchange copy shape", &[side as u32, 0, 0, 0, 0, 0, 0, 0]);
    let density = context.create_output::<[f32; 2]>("exchange density", entries).unwrap();
    let overlap = context.create_output::<[f32; 2]>("exchange overlap", entries).unwrap();
    let status = context.create_output::<u32>("exchange copy status", 1).unwrap();
    super::gxtb_resident_response::Step::new(&context, "gxtb_response_exchange_copy_main", &[
        (0, &shape), (1, &input), (2, &output), (3, &density), (4, &overlap), (5, &status),
    ], [2, 2, 1]).unwrap().encode(&context, &mut encoder);
    let copied = context
        .begin_readback_many(encoder, &[(&output, n * n * 4), (&overlap, entries * 8), (&status, 4)], "flat dispatch copy")
        .unwrap()
        .wait_decode(|b| {
            let packed = pod_slice_from_bytes::<[f32; 2]>(b[1], entries, "exchange overlap")?;
            assert!(packed.iter().zip(&source).all(|(pair, &x)| *pair == [x, 0.0]));
            assert_eq!(pod_slice_from_bytes::<u32>(b[2], 1, "exchange copy status")?[0], 0);
            pod_vec_from_bytes::<f32>(b[0], n * n, "flat dispatch copy")
        })
        .unwrap();
    assert!(copied == source, "every element of a 2D-tiled flat dispatch is copied");
    // Indirect dispatches are not rejected by the host check: probe what the
    // device does with an over-limit X count.
    let indirect = context.create_buffer(&wgpu::BufferDescriptor {
        label: Some("flat dispatch indirect"),
        size: 12,
        usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    context.write_buffer(&indirect, 0, bytemuck::cast_slice(&[flat, 1_u32, 1]));
    context.write_buffer(&output, 0, bytemuck::cast_slice(&vec![0.0_f32; n * n]));
    let pipeline = context.pipeline(find_kernel("spectral_terminal_frame_copy_main").unwrap());
    let bind_group = context.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("flat dispatch indirect"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: input.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: output.as_entire_binding() },
        ],
    });
    let mut encoder = context.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups_indirect(&indirect, 0);
    }
    let indirect_copy = context
        .begin_readback_many(encoder, &[(&output, n * n * 4)], "flat dispatch indirect copy")
        .unwrap()
        .wait_decode(|b| pod_vec_from_bytes::<f32>(b[0], n * n, "flat dispatch indirect copy"))
        .unwrap();
    let copied_elements = indirect_copy.iter().zip(&source).filter(|(a, b)| a == b).count();
    eprintln!("INDIRECT_OVER_LIMIT groups={flat} copied={copied_elements} of {}", n * n);
}

#[cfg(test)]
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct JacobiParamsGpu {
    n: u32,
    rounds: u32,
    pairs_per_round: u32,
    max_sweeps: u32,
    tolerance: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct OccupationParamsGpu {
    n: u32,
    nspin: u32,
    reserved0: u32,
    reserved1: u32,
    alpha_electrons: f32,
    beta_electrons: f32,
    reserved2: f32,
    reserved3: f32,
}

#[cfg(test)]
fn round_robin_schedule(n: usize) -> Result<(usize, usize, Vec<[u32; 2]>, Vec<[u32; 2]>)> {
    if n == 0 || n > MAX_JACOBI_N {
        return Err(Error::InvalidInput(format!(
            "WebGPU Jacobi dimension must be in 1..={MAX_JACOBI_N}, got {n}"
        )));
    }
    let participant_count = if n % 2 == 0 { n } else { n + 1 };
    let rounds = participant_count - 1;
    let pairs_per_round = participant_count / 2;
    let mut participants = (0..participant_count).collect::<Vec<_>>();
    let mut pairs = Vec::with_capacity(rounds * pairs_per_round);
    let mut mapping = vec![[u32::MAX, 0]; rounds * n];
    for round in 0..rounds {
        for pair_index in 0..pairs_per_round {
            let first = participants[pair_index];
            let second = participants[participant_count - 1 - pair_index];
            pairs.push([
                u32::try_from(first).map_err(|_| {
                    Error::InvalidInput("Jacobi pair index exceeds u32".to_string())
                })?,
                u32::try_from(second).map_err(|_| {
                    Error::InvalidInput("Jacobi pair index exceeds u32".to_string())
                })?,
            ]);
            if first < n && second < n {
                mapping[round * n + first] = [second as u32, pair_index as u32];
                mapping[round * n + second] = [first as u32, (pair_index as u32) | (1u32 << 31)];
            }
        }
        let last = participants
            .pop()
            .expect("nonempty Jacobi participant ring");
        participants.insert(1, last);
    }
    Ok((rounds, pairs_per_round, pairs, mapping))
}

#[path = "canonical.rs"]
mod canonical;
#[path = "ov_update.rs"]
mod ov_update;

pub(super) struct TerminalFrame {
    rotation: wgpu::Buffer,
    occupied_first: wgpu::Buffer,
    pub(super) identity: super::resident_dispatch::ResidentDispatch,
}

impl TerminalFrame {
    pub(super) fn new(
        context: &WebGpuContext, n: usize, occupied: usize, partials: &wgpu::Buffer,
    ) -> Result<Self> {
        let rotation = context.create_output::<f32>("terminal local coordinates Q", n * n)?;
        let n = to_u32(n, "terminal frame dimension")?;
        let identity = ov_update::identity_dispatch(context, n, &rotation, partials)?;
        // Keep reserved2 zero for compensated products in both physical passes.
        let occupied_first = context.create_uniform(
            "terminal occupied-first metric",
            &MatrixParamsGpu {
                n,
                m: n,
                inner: to_u32(occupied, "terminal occupied count")?,
                reserved1: 1.0,
                ..MatrixParamsGpu::zeroed()
            },
        );
        Ok(Self { rotation, occupied_first, identity })
    }
}

pub(super) struct ScfSpectralChannelResident {
    fock: wgpu::Buffer,
    basis: wgpu::Buffer,
    temp: wgpu::Buffer,
    projected: wgpu::Buffer,
    jacobi: BlockJacobiGraph,
    jacobi_vectors: wgpu::Buffer,
    sorted_vectors: wgpu::Buffer,
    eigenvalues: wgpu::Buffer,
    coefficients: wgpu::Buffer,
    density: wgpu::Buffer,
    weighted_density: Option<wgpu::Buffer>,
}

pub(super) struct ScfSpectralResident {
    n: usize,
    nspin: usize,
    electron_counts: [f32; 2],
    max_sweeps: usize,
    tolerance: f32,
    matrix_params: wgpu::Buffer,
    /// SCF metric graph: occupied-first block correction (`reserved1`) and
    /// symmetric products with an uncompensated small-defect correction
    /// (`reserved2`), see spectral_metric_repair.wgsl.
    scf_metric_params: wgpu::Buffer,
    occupation_params: wgpu::Buffer,
    orthogonalizer: wgpu::Buffer,
    alpha_occupation: wgpu::Buffer,
    beta_occupation: wgpu::Buffer,
    logical0_occupation: wgpu::Buffer,
    logical1_occupation: wgpu::Buffer,
    channels: Vec<ScfSpectralChannelResident>,
    metric_repair: Option<MetricRepairGraph>,
    canonical: Option<canonical::CanonicalizationGraph>,
    /// Occupied-subspace Riccati update replacing warm full solves.
    occupied_update: Option<ov_update::OccupiedUpdateGraph>,
    pub(super) terminal_scratch: Option<super::gxtb_resident_scf::TerminalRefinementGraph>,
}

impl ScfSpectralResident {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_with_fock_buffers(
        context: &WebGpuContext,
        fock_channels: &[&wgpu::Buffer],
        orthogonalizer: &[f32],
        electron_counts: [f32; 2],
        nspin: usize,
        n: usize,
        max_sweeps: usize,
        tolerance: f32,
    ) -> Result<Self> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("resident WebGPU spectral SCF shape overflows usize".to_string())
        })?;
        if orthogonalizer.len() != square || !orthogonalizer.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "resident spectral orthogonalizer is invalid".into(),
            ));
        }
        let orthogonalizer =
            context.create_mutable_storage("resident spectral orthogonalizer", orthogonalizer)?;
        Self::new_with_device_buffers(
            context,
            fock_channels,
            &orthogonalizer,
            electron_counts,
            nspin,
            n,
            max_sweeps,
            tolerance,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_with_device_buffers(
        context: &WebGpuContext,
        fock_channels: &[&wgpu::Buffer],
        orthogonalizer: &wgpu::Buffer,
        electron_counts: [f32; 2],
        nspin: usize,
        n: usize,
        max_sweeps: usize,
        tolerance: f32,
    ) -> Result<Self> {
        let square = n
            .checked_mul(n)
            .ok_or_else(|| Error::InvalidInput("resident spectral extent overflows".into()))?;
        let matrix_bytes = square
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| Error::InvalidInput("resident spectral byte extent overflows".into()))?
            as u64;
        if !(1..=2).contains(&nspin)
            || fock_channels.len() != nspin
            || n == 0
            || n > MAX_BLOCK_JACOBI_N
            || orthogonalizer.size() != matrix_bytes
            || max_sweeps == 0
            || !tolerance.is_finite()
            || tolerance <= 0.0
            || !electron_counts
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0 && *value <= n as f32)
            || fock_channels
                .iter()
                .any(|buffer| buffer.size() < matrix_bytes)
        {
            return Err(Error::InvalidInput(
                "resident WebGPU spectral SCF graph received inconsistent device inputs"
                    .to_string(),
            ));
        }

        let matrix_params = MatrixParamsGpu {
            n: to_u32(n, "resident spectral SCF dimension")?,
            m: to_u32(n, "resident spectral SCF orbital count")?,
            inner: electron_counts[0].max(electron_counts[1]).ceil() as u32,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let occupation_params = OccupationParamsGpu {
            n: matrix_params.n,
            nspin: to_u32(nspin, "resident spectral SCF spin count")?,
            reserved0: 0,
            reserved1: 0,
            alpha_electrons: electron_counts[0],
            beta_electrons: electron_counts[1],
            reserved2: 0.0,
            reserved3: 0.0,
        };
        let channels = fock_channels
            .iter()
            .enumerate()
            .map(|(spin, fock)| {
                let projected = context.create_output::<f32>(
                    &format!("resident spectral projected Fock {spin}"),
                    square,
                )?;
                let vectors = context.create_output::<f32>(
                    &format!("resident spectral Jacobi vectors {spin}"),
                    square,
                )?;
                let sorted_vectors = context.create_output::<f32>(
                    &format!("resident spectral sorted vectors {spin}"),
                    square,
                )?;
                let eigenvalues = context
                    .create_output::<f32>(&format!("resident spectral eigenvalues {spin}"), n)?;
                let jacobi = BlockJacobiGraph::new(
                    context,
                    &projected,
                    &vectors,
                    &sorted_vectors,
                    &eigenvalues,
                    n,
                    max_sweeps,
                    tolerance,
                )?;
                Ok(ScfSpectralChannelResident {
                    fock: (*fock).clone(),
                    basis: context.create_output::<f32>(
                        &format!("resident spectral warm basis {spin}"),
                        square,
                    )?,
                    // F*X is consumed before Jacobi starts; sorted eigenvectors
                    // are produced only after it ends. Neither value persists.
                    temp: sorted_vectors.clone(),
                    projected,
                    jacobi,
                    jacobi_vectors: vectors,
                    sorted_vectors,
                    eigenvalues,
                    coefficients: context.create_output::<f32>(
                        &format!("resident spectral coefficients {spin}"),
                        square,
                    )?,
                    density: context.create_output::<f32>(
                        &format!("resident spectral density {spin}"),
                        square,
                    )?,
                    weighted_density: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            n,
            nspin,
            electron_counts,
            max_sweeps,
            tolerance,
            matrix_params: context
                .create_uniform("resident spectral matrix params", &matrix_params),
            scf_metric_params: context.create_uniform(
                "resident spectral SCF metric params",
                &MatrixParamsGpu {
                    reserved1: 1.0,
                    reserved2: 1.0,
                    ..matrix_params
                },
            ),
            occupation_params: context
                .create_uniform("resident spectral occupation params", &occupation_params),
            orthogonalizer: orthogonalizer.clone(),
            alpha_occupation: context
                .create_output::<f32>("resident spectral alpha occupation", n)?,
            beta_occupation: context
                .create_output::<f32>("resident spectral beta occupation", n)?,
            logical0_occupation: context
                .create_output::<f32>("resident spectral logical occupation 0", n)?,
            logical1_occupation: context
                .create_output::<f32>("resident spectral logical occupation 1", n)?,
            channels,
            metric_repair: None,
            canonical: None,
            occupied_update: None,
            terminal_scratch: None,
        })
    }

    // Large-system acceptance is separate from the stricter small-system gate.
    // Keep the established small-matrix route until its numerical gate closes.
    pub(super) const fn precision_aware_dimension(n: usize) -> bool {
        n > 528
    }

    pub(super) fn precision_reconditioned(&self) -> bool {
        self.metric_repair.is_some()
    }

    /// Only explicit orbital materialization needs a canonical gauge. Keep the
    /// energy-only recurrence and its persistent density/basis untouched.
    pub(super) fn prepare_canonicalization(&mut self, context: &WebGpuContext) -> Result<()> {
        if self.canonical.is_none() {
            self.canonical = Some(canonical::CanonicalizationGraph::new(context, self)?);
        }
        Ok(())
    }

    pub(super) fn encode_canonicalization(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        fock: &wgpu::Buffer,
        control: &wgpu::Buffer,
    ) -> Result<()> {
        self.canonical
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("canonical workspace missing".into()))?
            .encode(context, encoder, self, fock, control)
    }

    pub(super) fn multisecant_state_len(n: usize) -> Result<usize> {
        n.checked_mul(n).and_then(|square| square.checked_mul(9))
            .and_then(|values| values.checked_add(12))
            .ok_or_else(|| Error::InvalidInput("terminal multisecant history extent overflow".into()))
    }

    pub(super) fn encode_terminal_frame_finish(&self, encoder: &mut wgpu::CommandEncoder) {
        let channel = &self.channels[0];
        encoder.copy_buffer_to_buffer(
            &channel.coefficients, 0, &channel.basis, 0, channel.coefficients.size(),
        );
    }

    fn encode_terminal_frame_update(
        &self, context: &WebGpuContext, pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>, frame: &TerminalFrame,
    ) -> Result<()> {
        let channel = &self.channels[0];
        // The Fock build consumed the old density. The projection consumed
        // the old C. Both planes are free until publication of the new state.
        let trial_q = &channel.coefficients;
        let trial_c = &channel.jacobi_vectors;
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        // The skew rotation needs both OV blocks, even for occupied-first repair.
        context.encode_dispatch_in_pass_with_cursor(
            pass, find_kernel("spectral_metric_correct_main")?,
            &[(0, &self.matrix_params), (1, &frame.rotation), (4, &channel.sorted_vectors),
              (5, trial_q)], groups, cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            pass, find_kernel("spectral_terminal_frame_materialize_main")?,
            &[(0, &self.matrix_params), (1, &channel.basis),
              (2, trial_q), (3, trial_c)], groups, cursor,
        );
        let repair = self.metric_repair.as_ref().expect("terminal frame metric");
        // For a filled occupied block, correct the entire OV defect in the
        // virtual columns. Virtual rounding must not rotate the occupied space.
        // Fractional occupations retain the symmetric correction.
        let [alpha, beta] = self.electron_counts;
        let metric = if alpha == beta && alpha.fract() == 0.0 {
            &frame.occupied_first
        } else {
            &self.matrix_params
        };
        // Q has metric B^T S B. Each pass measures the defect on the rounded
        // C = B Q and applies the same right factor to C and Q. Normalizing
        // Q in the Euclidean metric would undo the correction for B.
        let first_c = &channel.density;
        let first_q = &channel.jacobi_vectors;
        for (c, q, next_c, next_q) in [
            (trial_c, trial_q, first_c, first_q),
            (first_c, first_q, &channel.coefficients, &frame.rotation),
        ] {
            repair.encode(context, pass, cursor, metric, c, next_c)?;
            context.encode_dispatch_in_pass_with_cursor(
                pass, find_kernel("spectral_metric_correct_main")?,
                &[(0, metric), (1, q), (4, &repair.error), (5, next_q)], groups, cursor,
            );
        }
        Ok(())
    }

    pub(super) fn encode_terminal_multisecant_with_cursor(
        &self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder,
        raw_fock: Option<&wgpu::Buffer>, history: &wgpu::Buffer,
        partials: &wgpu::Buffer, cursor: &mut ResidentDispatchCursor<'_>,
        frame: &TerminalFrame,
    ) -> Result<()> {
        if history.size() < (Self::multisecant_state_len(self.n)? as u64) * 4 {
            return Err(Error::InvalidInput("terminal multisecant history buffer is too small".into()));
        }
        self.encode_terminal_correction_with_cursor(context, encoder, raw_fock, history, partials, cursor, true, Some(frame))
    }

    /// Near-stationary scalar secant correction retained as a reference algorithm.
    /// None reuses the preceding full stationarity projection; its Fock and
    /// coefficients must be unchanged and the quality check preserves it.
    pub(super) fn encode_terminal_secant_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        raw_fock: Option<&wgpu::Buffer>,
        secant: &wgpu::Buffer,
        partials: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        self.encode_terminal_correction_with_cursor(context, encoder, raw_fock, secant, partials, cursor, false, None)
    }

    fn encode_terminal_correction_with_cursor(
        &self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder,
        raw_fock: Option<&wgpu::Buffer>, secant: &wgpu::Buffer,
        partials: &wgpu::Buffer, cursor: &mut ResidentDispatchCursor<'_>, multisecant: bool,
        frame: Option<&TerminalFrame>,
    ) -> Result<()> {
        let repair = self
            .metric_repair
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("terminal metric missing".into()))?;
        if self.nspin != 1 {
            return Err(Error::InvalidInput(
                "terminal Newton correction requires one restricted channel".into(),
            ));
        }
        let channel = &self.channels[0];
        let n = self.n as u32;
        let groups = [div_ceil(n, 16), div_ceil(n, 16), 1];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        if let Some(raw_fock) = raw_fock {
            repair.project(
                context,
                &mut pass,
                cursor,
                &self.matrix_params,
                &channel.coefficients,
                raw_fock,
                &channel.projected,
            )?;
        }
        if multisecant {
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass, find_kernel("spectral_terminal_multisecant_tangent_main")?,
                &[(0, &self.matrix_params), (1, &channel.projected), (2, &channel.sorted_vectors), (4, secant)],
                [div_ceil(n * n, 256), 1, 1], cursor,
            );
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass, find_kernel("spectral_terminal_multisecant_reduce_main")?,
                &[(0, &self.matrix_params), (4, secant)], [1, 1, 1], cursor,
            );
        } else {
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass, find_kernel("spectral_terminal_secant_tangent_main")?,
                &[(0, &self.matrix_params), (1, &channel.projected), (2, &channel.sorted_vectors), (3, partials), (4, secant)],
                [div_ceil(n * n, 256), 1, 1], cursor,
            );
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass, find_kernel("spectral_terminal_secant_reduce_main")?,
                &[(0, &self.matrix_params), (3, partials), (4, secant)], [1, 1, 1], cursor,
            );
        }
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel(if multisecant { "spectral_terminal_multisecant_scale_main" } else { "spectral_terminal_secant_scale_main" })?,
            &[
                (0, &self.matrix_params),
                (2, &channel.sorted_vectors),
                (4, secant),
            ],
            linear_workgroups_2d(div_ceil(n * n, 64)),
            cursor,
        );
        if let Some(frame) = frame {
            self.encode_terminal_frame_update(context, &mut pass, cursor, frame)?;
        } else {
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("spectral_metric_correct_main")?,
                &[
                    (0, &self.matrix_params),
                    (1, &channel.coefficients),
                    (4, &channel.sorted_vectors),
                    (5, &channel.basis),
                ],
                groups,
                cursor,
            );
            repair.encode(
                context,
                &mut pass,
                cursor,
                &self.matrix_params,
                &channel.basis,
                &channel.coefficients,
            )?;
        }
        let bindings = [
            (0, &self.matrix_params),
            (1, &channel.coefficients),
            (4, &self.logical0_occupation),
            (10, &channel.density),
            (11, &channel.basis),
        ];
        // The local frame keeps B fixed and publishes the warm basis once at exit.
        let (kernel, inputs) = if frame.is_some() {
            ("density_compensated_main", &bindings[..4])
        } else {
            ("density_compensated_rollover_main", &bindings[..])
        };
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass, find_kernel(kernel)?, inputs, groups, cursor,
        );
        Ok(())
    }

    /// One four-stage certificate schedule for all dimensions and occupations.
    /// Matrix extents choose the algebraically smaller contraction axis.
    pub(super) fn terminal_ov_dispatches(n: u32, occupied: u32) -> [[u32; 3]; 4] {
        let inner = occupied.min(n - occupied);
        let outer = n - inner;
        let matrix = [div_ceil(n, 16), div_ceil(n, 16), 1];
        [
            [matrix[0] + div_ceil(inner, 16), matrix[1], 1],
            [div_ceil(inner, 16), div_ceil(outer, 16), 1],
            matrix,
            [1, 1, 1],
        ]
    }

    /// Initial physical certificate without constructing the full projected Fock.
    /// One producer dispatch covers full S*C and the smaller F*C block.
    /// Each workgroup evaluates one tile with one live twofold accumulator.
    /// Twofold F*C needs 2*N*min(Nocc,Nvirt) floats and fits in the dead Jacobi
    /// plane. Projection consumes it before the AO reduction reuses that plane.
    /// The full twofold S*C remains available for the physical quality checks;
    /// sorted_vectors retains live secant history throughout.
    pub(super) fn encode_terminal_ov_stationarity(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        fock: &wgpu::Buffer,
        partials: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let repair = self
            .metric_repair
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("terminal metric missing".into()))?;
        let channel = &self.channels[0];
        let occupied = self.electron_counts[0].ceil() as u32;
        let n = self.n as u32;
        let nvirt = n.checked_sub(occupied).ok_or_else(|| {
            Error::InvalidInput("terminal occupied count exceeds dimension".into())
        })?;
        if occupied == 0 || nvirt == 0 {
            return Err(Error::InvalidInput(
                "terminal occupied-virtual certificate requires both subspaces".into(),
            ));
        }
        let [product_groups, projection_groups, _, _] = Self::terminal_ov_dispatches(n, occupied);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_terminal_products_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (2, fock),
                (3, &repair.product),
                (4, &channel.jacobi_vectors),
                (6, &repair.overlap),
            ],
            product_groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_terminal_projection_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (4, &channel.jacobi_vectors),
                (5, &channel.projected),
            ],
            projection_groups,
            cursor,
        );
        self.encode_terminal_ao_bound_from_metric(context, &mut pass, partials, cursor)?;
        Ok(())
    }

    /// Certify the density-changing part of the physical stationarity equation.
    /// Rebuild the full compensated Fock projection and certify each
    /// occupation block without touching the live secant direction.
    pub(super) fn encode_terminal_stationarity(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        fock: &wgpu::Buffer,
        partials: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let repair = self
            .metric_repair
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("terminal metric missing".into()))?;
        let channel = &self.channels[0];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        repair.project(
            context,
            &mut pass,
            cursor,
            &self.matrix_params,
            &channel.coefficients,
            fock,
            &channel.projected,
        )?;
        self.encode_terminal_ao_bound(context, &mut pass, partials, cursor)?;
        Ok(())
    }

    fn encode_terminal_ao_bound(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        partials: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let channel = &self.channels[0];
        let repair = self
            .metric_repair
            .as_ref()
            .expect("terminal metric validated");
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_metric_product_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (2, &repair.overlap),
                (3, &repair.product),
            ],
            groups,
            cursor,
        );
        self.encode_terminal_ao_bound_from_metric(context, pass, partials, cursor)
    }

    // Consume the current full twofold S*C after either projection producer.
    fn encode_terminal_ao_bound_from_metric(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        partials: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let channel = &self.channels[0];
        let repair = self.metric_repair.as_ref().expect("terminal metric validated");
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_ao_stationarity_product_main")?,
            &[
                (0, &self.matrix_params),
                (1, &repair.product),
                (2, &channel.projected),
                (3, &channel.jacobi_vectors),
            ],
            groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_ao_stationarity_reduce_main")?,
            &[
                (0, &self.matrix_params),
                (3, &channel.jacobi_vectors),
                (4, partials),
            ],
            [1, 1, 1],
            cursor,
        );
        Ok(())
    }

    /// Certify normalization and particle count immediately after stationarity.
    /// The preceding certificate leaves the current twofold S*C in product.
    /// Its row reduction and the intervening diagonal publication preserve it.
    /// Coefficients and product must remain unchanged until this call.
    /// Row partials are dead now: their Jacobi-vector plane holds the metric
    /// defect, preserving projected Fock and the live secant tangent separately.
    pub(super) fn encode_terminal_quality_from_stationarity(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        partials: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let repair = self
            .metric_repair
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("terminal metric missing".into()))?;
        let channel = &self.channels[0];
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_metric_error_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (3, &repair.product),
                (4, &channel.jacobi_vectors),
            ],
            groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_terminal_invariants_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.jacobi_vectors),
                (2, &channel.density),
                (3, &repair.overlap),
                (4, partials),
            ],
            groups,
            cursor,
        );
        Ok(())
    }

    /// Publish Rayleigh diagonal values from the most recent compensated H projection.
    pub(super) fn encode_terminal_projected_diagonal(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let channel = &self.channels[0];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_terminal_diagonal_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.projected),
                (3, &channel.eigenvalues),
            ],
            [div_ceil(self.n as u32, 64), 1, 1],
            cursor,
        );
        Ok(())
    }

    pub(super) fn encode_terminal_residual(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        fock: &wgpu::Buffer,
        partials: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let repair = self
            .metric_repair
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("terminal metric missing".into()))?;
        let channel = &self.channels[0];
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_metric_product_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (2, fock),
                (3, &repair.product),
            ],
            groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_terminal_residual_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (2, &repair.overlap),
                (3, &repair.product),
                (4, &channel.eigenvalues),
                (5, partials),
            ],
            groups,
            cursor,
        );
        // The certificate kernel retained S*C after consuming F*C. Reuse it
        // for the full metric, without another product or square allocation.
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_metric_error_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (3, &repair.product),
                (4, &repair.error),
            ],
            groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_terminal_invariants_main")?,
            &[
                (0, &self.matrix_params),
                (1, &repair.error),
                (2, &channel.density),
                (3, &repair.overlap),
                (4, partials),
            ],
            groups,
            cursor,
        );
        Ok(())
    }

    pub(super) fn enable_metric_repair(
        &mut self,
        context: &WebGpuContext,
        overlap: &wgpu::Buffer,
    ) -> Result<()> {
        if let Some(repair) = &mut self.metric_repair {
            if overlap.size() != (self.n * self.n * size_of::<f32>()) as u64
                || overlap == &repair.error
            {
                return Err(Error::InvalidInput("changed spectral metric extent".into()));
            }
            repair.overlap = overlap.clone();
        } else {
            // Projection/Jacobi A is dead after sorting and backtransformation.
            // Metric repair begins afterwards, so reuse its plane. Spin channels
            // execute serially and may share this residual scratch, not their C/P.
            self.metric_repair = Some(MetricRepairGraph::new(
                context,
                overlap,
                self.n,
                Some(&self.channels[0].projected),
            )?);
        }
        Ok(())
    }

    /// Couple every channel's Jacobi stopping test to the resident DIIS residual.
    pub(super) fn bind_adaptive_residual(
        &mut self,
        context: &WebGpuContext,
        diis_state: &wgpu::Buffer,
    ) -> Result<()> {
        for channel in &mut self.channels {
            channel.jacobi.bind_adaptive_residual(context, diis_state)?;
        }
        Ok(())
    }

    /// Prepare the occupied-subspace update for eligible SCF frames; call
    /// after metric repair and before the dispatch template is assembled.
    pub(super) fn prepare_occupied_update(&mut self, context: &WebGpuContext) -> Result<()> {
        if !ov_update::OccupiedUpdateGraph::eligible(self) {
            self.occupied_update = None;
        } else if !self.occupied_update.as_ref().is_some_and(|graph| graph.matches(self)) {
            self.occupied_update = Some(ov_update::OccupiedUpdateGraph::new(context, self)?);
        }
        Ok(())
    }

    /// Bind the occupied-subspace update to this SCF's DIIS state,
    /// controller and `[energy, density]` thresholds (no-op when the frame
    /// is not eligible).
    pub(super) fn bind_occupied_update(
        &mut self,
        context: &WebGpuContext,
        diis_state: &wgpu::Buffer,
        control: &wgpu::Buffer,
        thresholds: [f32; 2],
    ) -> Result<()> {
        if let Some(mut graph) = self.occupied_update.take() {
            let bound = graph.bind(context, self, diis_state, control, thresholds);
            self.occupied_update = Some(graph);
            bound?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rebind_device_buffers(
        &mut self,
        fock_channels: &[&wgpu::Buffer],
        orthogonalizer: &wgpu::Buffer,
        electron_counts: [f32; 2],
        nspin: usize,
        n: usize,
        max_sweeps: usize,
        tolerance: f32,
    ) -> bool {
        if self.n != n
            || self.nspin != nspin
            || self.electron_counts != electron_counts
            || self.max_sweeps != max_sweeps
            || self.tolerance.to_bits() != tolerance.to_bits()
            || fock_channels.len() != nspin
            || orthogonalizer.size() != (n * n * size_of::<f32>()) as u64
            || fock_channels
                .iter()
                .any(|buffer| buffer.size() < (n * n * size_of::<f32>()) as u64)
        {
            return false;
        }
        self.orthogonalizer = orthogonalizer.clone();
        for (channel, fock) in self.channels.iter_mut().zip(fock_channels) {
            channel.fock = (*fock).clone();
        }
        true
    }

    pub(super) fn append_dispatches(
        &self,
        target: &mut Vec<ResidentDispatchIndirectArgs>,
    ) -> Result<()> {
        let n = to_u32(self.n, "resident spectral dispatch dimension")?;
        target.push([div_ceil(n, 64), 1, 1].into());
        for channel in &self.channels {
            target.push([div_ceil(n, 16), div_ceil(n, 16), 1].into());
            target.push([div_ceil(n, 16), div_ceil(n, 16), 1].into());
            if self.occupied_update.is_some() {
                // The update graph gates its solve, repair and density itself.
                ov_update::OccupiedUpdateGraph::append_dispatches(target);
                continue;
            }
            channel.jacobi.append_dispatches(target);
            target.push([div_ceil(n, 16), div_ceil(n, 16), 1].into());
            if self.metric_repair.is_some() {
                for _ in 0..3 {
                    target.push([div_ceil(n, 16), div_ceil(n, 16), 1].into());
                }
            }
            target.push([div_ceil(n, 16), div_ceil(n, 16), 1].into());
        }
        Ok(())
    }

    pub(super) fn encode_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident spectral update"),
            ..Default::default()
        });
        self.encode_in_pass_with_cursor(context, &mut pass, cursor)
    }

    pub(super) fn encode_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        self.encode_in_pass_with_cursor_from_basis(context, pass, cursor, false)
    }

    pub(super) fn encode_warm_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        self.encode_in_pass_with_cursor_from_basis(context, pass, cursor, true)
    }

    fn encode_in_pass_with_cursor_from_basis(
        &self,
        context: &WebGpuContext,
        mut pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
        warm_start: bool,
    ) -> Result<()> {
        let n = to_u32(self.n, "resident spectral dispatch dimension")?;
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("aufbau_occupation_main")?,
            &[
                (0, &self.occupation_params),
                (1, &self.alpha_occupation),
                (2, &self.beta_occupation),
                (3, &self.logical0_occupation),
                (4, &self.logical1_occupation),
            ],
            [div_ceil(n, 64), 1, 1],
            cursor,
        );
        for (spin, channel) in self.channels.iter().enumerate() {
            let basis = if warm_start {
                &channel.basis
            } else {
                &self.orthogonalizer
            };
            if let Some(repair) = self.metric_repair.as_ref() {
                repair.project(
                    context,
                    &mut pass,
                    cursor,
                    &self.scf_metric_params,
                    basis,
                    &channel.fock,
                    &channel.projected,
                )?;
            } else {
                context.encode_dispatch_in_pass_with_cursor(
                    &mut pass,
                    find_kernel("square_matmul_tiled_main")?,
                    &[
                        (0, &self.matrix_params),
                        (1, &channel.fock),
                        (2, basis),
                        (7, &channel.temp),
                    ],
                    [div_ceil(n, 16), div_ceil(n, 16), 1],
                    cursor,
                );
                context.encode_dispatch_in_pass_with_cursor(
                    &mut pass,
                    find_kernel("transpose_left_matmul_tiled_main")?,
                    &[
                        (0, &self.matrix_params),
                        (1, basis),
                        (2, &channel.temp),
                        (7, &channel.projected),
                    ],
                    [div_ceil(n, 16), div_ceil(n, 16), 1],
                    cursor,
                );
            }
            if let Some(update) = &self.occupied_update {
                update.encode(context, pass, cursor, &channel.jacobi, warm_start)?;
                continue;
            }
            channel
                .jacobi
                .encode_solve_in_pass(context, &mut pass, cursor, warm_start);
            if self.metric_repair.is_some() {
                context.encode_dispatch_in_pass_with_cursor(
                    &mut pass,
                    find_kernel("spectral_terminal_frame_materialize_main")?,
                    &[
                        (0, &self.matrix_params),
                        (1, basis),
                        (2, &channel.sorted_vectors),
                        (3, &channel.coefficients),
                    ],
                    [div_ceil(n, 16), div_ceil(n, 16), 1],
                    cursor,
                );
            } else {
                context.encode_dispatch_in_pass_with_cursor(
                    &mut pass,
                    find_kernel("square_matmul_tiled_main")?,
                    &[
                        (0, &self.matrix_params),
                        (1, basis),
                        (2, &channel.sorted_vectors),
                        (7, &channel.coefficients),
                    ],
                    [div_ceil(n, 16), div_ceil(n, 16), 1],
                    cursor,
                );
            }
            let occupation = if spin == 0 {
                &self.logical0_occupation
            } else {
                &self.logical1_occupation
            };
            let (density_coefficients, rollover) = if let Some(repair) = &self.metric_repair {
                repair.encode(
                    context,
                    &mut pass,
                    cursor,
                    &self.scf_metric_params,
                    &channel.coefficients,
                    &channel.basis,
                )?;
                (&channel.basis, &channel.coefficients)
            } else {
                (&channel.coefficients, &channel.basis)
            };
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("density_compensated_rollover_main")?,
                &[
                    (0, &self.matrix_params),
                    (1, density_coefficients),
                    (4, occupation),
                    (10, &channel.density),
                    (11, rollover),
                ],
                [div_ceil(n, 16), div_ceil(n, 16), 1],
                cursor,
            );
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn encode(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_with_cursor(context, encoder, &mut cursor)
    }

    pub(super) fn decomposition_state(&self, spin: usize) -> Option<&wgpu::Buffer> {
        self.channels.get(spin).map(|channel| &channel.jacobi.state)
    }

    #[cfg(test)]
    pub(super) fn fock(&self, spin: usize) -> Option<&wgpu::Buffer> {
        self.channels.get(spin).map(|channel| &channel.fock)
    }

    pub(super) fn eigenvalues(&self, spin: usize) -> Option<&wgpu::Buffer> {
        self.channels.get(spin).map(|channel| &channel.eigenvalues)
    }

    #[cfg(test)]
    pub(super) fn terminal_diagnostic_buffers(&self) -> [&wgpu::Buffer; 4] {
        [&self.metric_repair.as_ref().expect("terminal metric").overlap,
         &self.channels[0].projected, &self.channels[0].sorted_vectors,
         &self.orthogonalizer]
    }

    pub(super) fn coefficients(&self, spin: usize) -> Option<&wgpu::Buffer> {
        self.channels.get(spin).map(|channel| &channel.coefficients)
    }

    pub(super) fn density(&self, spin: usize) -> Option<&wgpu::Buffer> {
        self.channels.get(spin).map(|channel| &channel.density)
    }

    pub(super) fn weighted_density(&self, spin: usize) -> Option<&wgpu::Buffer> {
        self.channels
            .get(spin)
            .and_then(|channel| channel.weighted_density.as_ref())
    }

    pub(super) fn prepare_weighted_density(&mut self, context: &WebGpuContext) -> Result<()> {
        for (spin, channel) in self.channels.iter_mut().enumerate() {
            if channel.weighted_density.is_none() {
                channel.weighted_density = Some(context.create_output::<f32>(
                    &format!("resident spectral weighted density {spin}"),
                    self.n * self.n,
                )?);
            }
        }
        Ok(())
    }

    pub(super) fn encode_weighted_density(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let n = to_u32(self.n, "weighted density dimension")?;
        for (spin, channel) in self.channels.iter().enumerate() {
            let output = channel.weighted_density.as_ref().ok_or_else(|| {
                Error::InvalidInput(
                    "weighted density was requested before storage preparation".into(),
                )
            })?;
            let occupation = if spin == 0 {
                &self.logical0_occupation
            } else {
                &self.logical1_occupation
            };
            context.encode_dispatch(
                encoder,
                find_kernel("energy_weighted_density_main")?,
                &[
                    (0, &self.matrix_params),
                    (1, &channel.coefficients),
                    (2, &channel.eigenvalues),
                    (4, occupation),
                    (10, output),
                ],
                [div_ceil(n, 8), div_ceil(n, 8), 1],
            );
        }
        Ok(())
    }

    pub(super) fn alpha_occupation(&self) -> &wgpu::Buffer {
        &self.alpha_occupation
    }

    pub(super) fn beta_occupation(&self) -> &wgpu::Buffer {
        &self.beta_occupation
    }
}

#[derive(Debug)]
pub(super) struct OverlapMetric {
    jacobi: BlockJacobiGraph,
    overlap: wgpu::Buffer,
    matrix: wgpu::Buffer,
    pub(super) result: wgpu::Buffer,
    pub(super) status: wgpu::Buffer,
    stages: [super::gxtb_resident_response::Step;4],
    #[cfg(feature="runtime-diagnostics")]
    spectrum: wgpu::Buffer,
}
impl OverlapMetric {
    pub(super) fn encode(&self, context:&WebGpuContext, encoder:&mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.overlap,0,&self.matrix,0,self.matrix.size());
        self.jacobi.encode_with_cursor(context,encoder,&mut ResidentDispatchCursor::direct());
        for stage in &self.stages {stage.encode(context,encoder);}
    }
}
impl WebGpuContext {
    pub(super) fn overlap_metric(&self,overlap:&wgpu::Buffer,n:usize)->Result<OverlapMetric> {
        let square = n
            .checked_mul(n)
            .ok_or_else(|| Error::InvalidInput("Löwdin extent overflows".into()))?;
        if n == 0 || n > MAX_BLOCK_JACOBI_N || overlap.size() != (square * size_of::<f32>()) as u64
        {
            return Err(Error::InvalidInput(
                "device Löwdin requires a supported square overlap".into(),
            ));
        }
        let matrix = self.create_output::<f32>("Löwdin Jacobi matrix", square)?;
        let vectors = self.create_output::<f32>("Löwdin Jacobi vectors", square)?;
        let sorted = self.create_output::<f32>("Löwdin sorted vectors", square)?;
        let eigenvalues = self.create_output::<f32>("Löwdin overlap eigenvalues", n)?;
        let output = self.create_output::<f32>("Löwdin orthogonalizer", square)?;
        let status = self.create_output::<u32>("Löwdin status and rank", 2)?;
        let params = self.create_uniform(
            "Löwdin params",
            &MatrixParamsGpu {
                n: to_u32(n, "Löwdin dimension")?,
                m: 0,
                inner: 0,
                cols: 0,
                diagonal_floor: 1.0e-12,
                reserved0: 0.0,
                reserved1: 0.0,
                reserved2: 0.0,
            },
        );
        let transpose_params = self.create_uniform(
            "Löwdin transpose product params",
            &MatrixParamsGpu {
                n: to_u32(n, "Löwdin dimension")?,
                m: 1,
                inner: 0,
                cols: 0,
                diagonal_floor: 1.0e-12,
                reserved0: 0.0,
                reserved1: 0.0,
                reserved2: 0.0,
            },
        );
        // Nearly repeated fragment spectra need more block sweeps than an SCF
        // Fock matrix. The device still stops at the unchanged residual bound.
        let jacobi = BlockJacobiGraph::new(
            self,
            &matrix,
            &vectors,
            &sorted,
            &eigenvalues,
            n,
            32,
            1.0e-7,
        )?;
        use super::gxtb_resident_response::Step;
        let groups=[div_ceil(n as u32,8),div_ceil(n as u32,8),1];
        let stages=[
            Step::new(self,"lowdin_main",&[(0,&params),(1,&sorted),(2,&eigenvalues),(3,&jacobi.state),(4,&output),(5,&status)],groups)?,
            Step::new(self,"lowdin_metric_main",&[(0,&params),(1,overlap),(2,&output),(7,&matrix)],groups)?,
            Step::new(self,"lowdin_metric_main",&[(0,&transpose_params),(1,&output),(2,&matrix),(7,&vectors)],groups)?,
            Step::new(self,"lowdin_refine_main",&[(0,&params),(1,&output),(2,&vectors),(3,&status),(7,&sorted)],groups)?,
        ];
        Ok(OverlapMetric{jacobi,overlap:overlap.clone(),matrix,result:sorted,status,stages,
            #[cfg(feature="runtime-diagnostics")] spectrum:eigenvalues})
    }
    pub(super) fn submit_metric(&self,metric:&OverlapMetric)->Result<()> {
        let mut encoder=self.device.create_command_encoder(&Default::default());
        metric.encode(self,&mut encoder);
        self.submit(encoder.finish());
        #[cfg(feature="runtime-diagnostics")]
        if std::env::var_os("TB_DEBUG_RESIDENT_PARITY").is_some() {
            let n=metric.spectrum.size() as usize/4;
            let state=self.readback::<u32>(&metric.jacobi.state,8,"Löwdin spectral diagnostic")?;
            let spectrum=self.readback::<f32>(&metric.spectrum,n,"Löwdin spectrum diagnostic")?;
            eprintln!("DEVICE_LOWDIN_SPECTRUM n={n} flags={:?} norms={:?} min={} max={}",&state[..4],
                state[4..].iter().copied().map(f32::from_bits).collect::<Vec<_>>(),spectrum[0],spectrum[n-1]);
        }
        Ok(())
    }
    pub(super) fn lowdin_from_overlap_f32(&self,overlap:&wgpu::Buffer,n:usize)->Result<(wgpu::Buffer,wgpu::Buffer)> {
        let metric=self.overlap_metric(overlap,n)?;
        self.submit_metric(&metric)?;
        Ok((metric.result,metric.status))
    }
}

#[test]
fn resident_spectral_reuse_replaces_fock_and_orthogonalizer() {
    let context = WebGpuContext::request_blocking().expect("WebGPU required");
    // Diagonal powers of two keep Xᵀ F X and the occupied density exact in f32.
    // Both calls have identical dimensions and use the same resident buffers.
    for (f, x, energy, population) in [(-2.0, 1.0, -2.0, 2.0), (-4.0, 0.5, -1.0, 0.5)] {
        let fock = [f, 0.0, 0.0, 1.0];
        let basis = [x, 0.0, 0.0, 1.0];
        let eigen = context
            .generalized_eigh_with_orthogonalizer_f32(&fock, &basis, 2, 2, 1.0e-6)
            .unwrap();
        let direct = context
            .generalized_scf_spectral_step_f32(&[&fock], &basis, [1.0; 2], 1, 2, 2, 1.0e-6, None)
            .unwrap();
        let resident = context
            .generalized_scf_spectral_step_resident_f32(&[&fock], &basis, [1.0; 2], 1, 2, 2, 1.0e-6)
            .unwrap();
        assert_eq!(eigen.eigenvalues, [energy, 1.0]);
        assert_eq!(direct.eigenvalues[0], eigen.eigenvalues);
        assert_eq!(direct.coefficients[0], eigen.coefficients);
        assert_eq!(resident.eigenvalues, direct.eigenvalues);
        assert_eq!(resident.densities[0], [population, 0.0, 0.0, 0.0]);
        assert_eq!(resident.densities, direct.densities);
        assert_eq!(resident.weighted_densities, direct.weighted_densities);
    }
}

#[cfg(test)]
impl WebGpuContext {
    /// Solve `F C = S C ε` with a static host-prepared `X = S⁻¹ᐟ²` and a
    /// storage-resident cyclic Jacobi diagonalization of `Xᵀ F X`.
    pub(crate) fn generalized_eigh_with_orthogonalizer_f32(
        &self,
        fock: &[f32],
        orthogonalizer: &[f32],
        n: usize,
        max_sweeps: usize,
        tolerance: f32,
    ) -> Result<GeneralizedEigenOutputF32> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("WebGPU generalized eigensolver shape overflows usize".to_string())
        })?;
        if n == 0
            || n > MAX_JACOBI_N
            || fock.len() != square
            || orthogonalizer.len() != square
            || max_sweeps == 0
            || !tolerance.is_finite()
            || tolerance <= 0.0
            || !fock
                .iter()
                .chain(orthogonalizer)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU generalized eigensolver requires finite square F/X arrays, positive sweeps/tolerance, and n <= 256"
                    .to_string(),
            ));
        }
        let (rounds, pairs_per_round, pairs, mapping) = round_robin_schedule(n)?;
        let matrix_params = MatrixParamsGpu {
            n: to_u32(n, "generalized eigensolver dimension")?,
            m: 0,
            inner: 0,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let jacobi_params = JacobiParamsGpu {
            n: matrix_params.n,
            rounds: to_u32(rounds, "Jacobi round count")?,
            pairs_per_round: to_u32(pairs_per_round, "Jacobi pair count")?,
            max_sweeps: to_u32(max_sweeps, "Jacobi sweep count")?,
            tolerance,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let matrix_params_buffer =
            self.create_uniform("generalized eigensolver matrix params", &matrix_params);
        let jacobi_params_buffer =
            self.create_uniform("generalized eigensolver Jacobi params", &jacobi_params);
        let fock_buffer = self.create_storage("generalized eigensolver Fock", fock)?;
        let orthogonalizer_buffer =
            self.create_storage("generalized eigensolver orthogonalizer", orthogonalizer)?;
        let temp = self.create_output::<f32>("generalized eigensolver F X", square)?;
        let projected = self.create_output::<f32>("generalized eigensolver X^T F X", square)?;
        let scratch =
            self.create_output::<f32>("generalized eigensolver Jacobi scratch", square)?;
        let vectors =
            self.create_output::<f32>("generalized eigensolver Jacobi vectors", square)?;
        let sorted_vectors =
            self.create_output::<f32>("generalized eigensolver sorted vectors", square)?;
        let coefficients =
            self.create_output::<f32>("generalized eigensolver AO coefficients", square)?;
        let eigenvalues = self.create_output::<f32>("generalized eigensolver eigenvalues", n)?;
        let pairs_buffer = self.create_storage("generalized eigensolver Jacobi pairs", &pairs)?;
        let mapping_buffer =
            self.create_storage("generalized eigensolver Jacobi vertex map", &mapping)?;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("generalized eigensolver graph"),
            });
        self.encode_dispatch(
            &mut encoder,
            find_kernel("square_matmul_main")?,
            &[
                (0, &matrix_params_buffer),
                (1, &fock_buffer),
                (2, &orthogonalizer_buffer),
                (7, &temp),
            ],
            [
                div_ceil(matrix_params.n, 8),
                div_ceil(matrix_params.n, 8),
                1,
            ],
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel("transpose_left_matmul_main")?,
            &[
                (0, &matrix_params_buffer),
                (1, &orthogonalizer_buffer),
                (2, &temp),
                (7, &projected),
            ],
            [
                div_ceil(matrix_params.n, 8),
                div_ceil(matrix_params.n, 8),
                1,
            ],
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel("jacobi_eigensolve_main")?,
            &[
                (0, &jacobi_params_buffer),
                (1, &projected),
                (2, &scratch),
                (3, &vectors),
                (4, &sorted_vectors),
                (5, &eigenvalues),
                (6, &pairs_buffer),
                (7, &mapping_buffer),
            ],
            [1, 1, 1],
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel("square_matmul_main")?,
            &[
                (0, &matrix_params_buffer),
                (1, &orthogonalizer_buffer),
                (2, &sorted_vectors),
                (7, &coefficients),
            ],
            [
                div_ceil(matrix_params.n, 8),
                div_ceil(matrix_params.n, 8),
                1,
            ],
        );
        self.submit(encoder.finish());
        self.readback_many(
            &[
                (&eigenvalues, n * size_of::<f32>()),
                (&coefficients, square * size_of::<f32>()),
            ],
            "generalized eigensolver outputs",
            |slices| {
                Ok(GeneralizedEigenOutputF32 {
                    eigenvalues: pod_vec_from_bytes::<f32>(
                        slices[0],
                        n,
                        "generalized eigensolver eigenvalues",
                    )?,
                    coefficients: pod_vec_from_bytes::<f32>(
                        slices[1],
                        square,
                        "generalized eigensolver coefficients",
                    )?,
                })
            },
        )
    }

    /// Execute the bounded spectral SCF graph using session-resident static and
    /// channel work buffers. This first resident boundary excludes the optional
    /// Mulliken tail; that tail is integrated after the spectral state is pinned.
    pub(crate) fn generalized_scf_spectral_step_resident_f32(
        &self,
        fock_channels: &[&[f32]],
        orthogonalizer: &[f32],
        electron_counts: [f32; 2],
        nspin: usize,
        n: usize,
        max_sweeps: usize,
        tolerance: f32,
    ) -> Result<ScfSpectralOutputF32> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("resident WebGPU spectral SCF shape overflows usize".to_string())
        })?;
        if !(1..=2).contains(&nspin)
            || fock_channels.len() != nspin
            || n == 0
            || n > MAX_BLOCK_JACOBI_N
            || orthogonalizer.len() != square
            || max_sweeps == 0
            || !tolerance.is_finite()
            || tolerance <= 0.0
            || !orthogonalizer.iter().all(|value| value.is_finite())
            || !electron_counts
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0 && *value <= n as f32)
            || fock_channels.iter().any(|channel| {
                channel.len() != square || !channel.iter().all(|value| value.is_finite())
            })
        {
            return Err(Error::InvalidInput(
                "resident WebGPU spectral SCF received inconsistent finite inputs".to_string(),
            ));
        }

        let mut resident_guard = self
            .spectral_resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rebuild = resident_guard
            .as_ref()
            .map(|resident| {
                // This standalone API receives X without S. A graph carrying
                // another owner's physical metric cannot be reused here.
                resident.metric_repair.is_some()
                    || resident.n != n
                    || resident.nspin != nspin
                    || resident.electron_counts != electron_counts
                    || resident.max_sweeps != max_sweeps
                    || resident.tolerance.to_bits() != tolerance.to_bits()
            })
            .unwrap_or(true);
        if rebuild {
            let fock_buffers = fock_channels
                .iter()
                .enumerate()
                .map(|(spin, fock)| {
                    self.create_mutable_storage(&format!("resident spectral Fock {spin}"), fock)
                })
                .collect::<Result<Vec<_>>>()?;
            let fock_buffer_refs = fock_buffers.iter().collect::<Vec<_>>();
            *resident_guard = Some(ScfSpectralResident::new_with_fock_buffers(
                self,
                &fock_buffer_refs,
                orthogonalizer,
                electron_counts,
                nspin,
                n,
                max_sweeps,
                tolerance,
            )?);
        } else {
            let resident = resident_guard
                .as_ref()
                .expect("resident spectral state exists above");
            // Fixed dimensions do not imply an unchanged overlap metric.
            self.write_buffer(
                &resident.orthogonalizer,
                0,
                bytemuck::cast_slice(orthogonalizer),
            );
            for (spin, fock) in fock_channels.iter().enumerate() {
                let buffer = resident.fock(spin).ok_or_else(|| {
                    Error::InvalidInput(
                        "resident spectral Fock channel disappeared after preparation".to_string(),
                    )
                })?;
                self.write_buffer(buffer, 0, bytemuck::cast_slice(fock));
            }
        }
        let resident = resident_guard
            .as_mut()
            .expect("resident spectral state initialized above");
        resident.prepare_weighted_density(self)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident spectral SCF graph"),
            });
        resident.encode(self, &mut encoder)?;
        resident.encode_weighted_density(self, &mut encoder)?;
        let mut sources = Vec::with_capacity(2 + 4 * nspin);
        sources.push((&resident.alpha_occupation, n * size_of::<f32>()));
        sources.push((&resident.beta_occupation, n * size_of::<f32>()));
        for channel in &resident.channels {
            sources.push((&channel.eigenvalues, n * size_of::<f32>()));
            sources.push((&channel.coefficients, square * size_of::<f32>()));
            sources.push((&channel.density, square * size_of::<f32>()));
            sources.push((
                channel
                    .weighted_density
                    .as_ref()
                    .expect("weighted density prepared above"),
                square * size_of::<f32>(),
            ));
        }
        self.begin_readback_many(encoder, &sources, "resident spectral SCF outputs")?
            .wait_decode(|slices| {
                let occupations = [
                    pod_vec_from_bytes::<f32>(slices[0], n, "resident spectral alpha occupation")?,
                    pod_vec_from_bytes::<f32>(slices[1], n, "resident spectral beta occupation")?,
                ];
                let mut eigenvalues = Vec::with_capacity(nspin);
                let mut coefficients = Vec::with_capacity(nspin);
                let mut densities = Vec::with_capacity(nspin);
                let mut weighted_densities = Vec::with_capacity(nspin);
                for spin in 0..nspin {
                    let offset = 2 + 4 * spin;
                    eigenvalues.push(pod_vec_from_bytes::<f32>(
                        slices[offset],
                        n,
                        "resident spectral eigenvalues",
                    )?);
                    coefficients.push(pod_vec_from_bytes::<f32>(
                        slices[offset + 1],
                        square,
                        "resident spectral coefficients",
                    )?);
                    densities.push(pod_vec_from_bytes::<f32>(
                        slices[offset + 2],
                        square,
                        "resident spectral density",
                    )?);
                    weighted_densities.push(pod_vec_from_bytes::<f32>(
                        slices[offset + 3],
                        square,
                        "resident spectral weighted density",
                    )?);
                }
                Ok(ScfSpectralOutputF32 {
                    occupations,
                    eigenvalues,
                    coefficients,
                    densities,
                    weighted_densities,
                    mulliken: None,
                })
            })
    }

    /// Execute generalized diagonalization, zero-temperature Aufbau occupation,
    /// density construction, and energy-weighted density construction as one
    /// WebGPU submission.  The only readback contains final SCF observables.
    pub(crate) fn generalized_scf_spectral_step_f32(
        &self,
        fock_channels: &[&[f32]],
        orthogonalizer: &[f32],
        electron_counts: [f32; 2],
        nspin: usize,
        n: usize,
        max_sweeps: usize,
        tolerance: f32,
        mulliken_input: Option<GxtbMullikenInputF32<'_>>,
    ) -> Result<ScfSpectralOutputF32> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("WebGPU spectral SCF shape overflows usize".to_string())
        })?;
        if !(1..=2).contains(&nspin)
            || fock_channels.len() != nspin
            || n == 0
            || n > MAX_JACOBI_N
            || orthogonalizer.len() != square
            || max_sweeps == 0
            || !tolerance.is_finite()
            || tolerance <= 0.0
            || !orthogonalizer.iter().all(|value| value.is_finite())
            || !electron_counts
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0 && *value <= n as f32)
            || fock_channels.iter().any(|channel| {
                channel.len() != square || !channel.iter().all(|value| value.is_finite())
            })
        {
            return Err(Error::InvalidInput(
                "WebGPU spectral SCF requires one or two finite square Fock channels, finite X, valid electron counts, and n <= 256"
                    .to_string(),
            ));
        }
        let (rounds, pairs_per_round, pairs, mapping) = round_robin_schedule(n)?;
        let matrix_params = MatrixParamsGpu {
            n: to_u32(n, "spectral SCF dimension")?,
            m: to_u32(n, "spectral SCF orbital count")?,
            inner: 0,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let jacobi_params = JacobiParamsGpu {
            n: matrix_params.n,
            rounds: to_u32(rounds, "spectral Jacobi round count")?,
            pairs_per_round: to_u32(pairs_per_round, "spectral Jacobi pair count")?,
            max_sweeps: to_u32(max_sweeps, "spectral Jacobi sweep count")?,
            tolerance,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let occupation_params = OccupationParamsGpu {
            n: matrix_params.n,
            nspin: to_u32(nspin, "spectral SCF spin count")?,
            reserved0: 0,
            reserved1: 0,
            alpha_electrons: electron_counts[0],
            beta_electrons: electron_counts[1],
            reserved2: 0.0,
            reserved3: 0.0,
        };
        let matrix_params_buffer =
            self.create_uniform("spectral SCF matrix params", &matrix_params);
        let jacobi_params_buffer =
            self.create_uniform("spectral SCF Jacobi params", &jacobi_params);
        let occupation_params_buffer =
            self.create_uniform("spectral SCF occupation params", &occupation_params);
        let orthogonalizer_buffer =
            self.create_storage("spectral SCF orthogonalizer", orthogonalizer)?;
        let pairs_buffer = self.create_storage("spectral SCF Jacobi pairs", &pairs)?;
        let mapping_buffer = self.create_storage("spectral SCF Jacobi map", &mapping)?;
        let alpha_occupation = self.create_output::<f32>("spectral alpha occupation", n)?;
        let beta_occupation = self.create_output::<f32>("spectral beta occupation", n)?;
        let logical0_occupation = self.create_output::<f32>("spectral logical occupation 0", n)?;
        let logical1_occupation = self.create_output::<f32>("spectral logical occupation 1", n)?;

        struct ChannelBuffers {
            fock: wgpu::Buffer,
            temp: wgpu::Buffer,
            projected: wgpu::Buffer,
            scratch: wgpu::Buffer,
            vectors: wgpu::Buffer,
            sorted_vectors: wgpu::Buffer,
            eigenvalues: wgpu::Buffer,
            coefficients: wgpu::Buffer,
            density: wgpu::Buffer,
            weighted_density: wgpu::Buffer,
        }
        let mut channels = Vec::with_capacity(nspin);
        for (spin, fock) in fock_channels.iter().enumerate() {
            channels.push(ChannelBuffers {
                fock: self.create_storage(&format!("spectral Fock {spin}"), fock)?,
                temp: self.create_output::<f32>(&format!("spectral F X {spin}"), square)?,
                projected: self
                    .create_output::<f32>(&format!("spectral projected Fock {spin}"), square)?,
                scratch: self
                    .create_output::<f32>(&format!("spectral Jacobi scratch {spin}"), square)?,
                vectors: self
                    .create_output::<f32>(&format!("spectral Jacobi vectors {spin}"), square)?,
                sorted_vectors: self
                    .create_output::<f32>(&format!("spectral sorted vectors {spin}"), square)?,
                eigenvalues: self
                    .create_output::<f32>(&format!("spectral eigenvalues {spin}"), n)?,
                coefficients: self
                    .create_output::<f32>(&format!("spectral coefficients {spin}"), square)?,
                density: self.create_output::<f32>(&format!("spectral density {spin}"), square)?,
                weighted_density: self
                    .create_output::<f32>(&format!("spectral weighted density {spin}"), square)?,
            });
        }

        let mulliken_graph = mulliken_input
            .map(|input| self.prepare_gxtb_mulliken_graph(input, nspin, n))
            .transpose()?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spectral SCF graph"),
            });
        self.encode_dispatch(
            &mut encoder,
            find_kernel("aufbau_occupation_main")?,
            &[
                (0, &occupation_params_buffer),
                (1, &alpha_occupation),
                (2, &beta_occupation),
                (3, &logical0_occupation),
                (4, &logical1_occupation),
            ],
            [div_ceil(matrix_params.n, 64), 1, 1],
        );
        for (spin, channel) in channels.iter().enumerate() {
            self.encode_dispatch(
                &mut encoder,
                find_kernel("square_matmul_main")?,
                &[
                    (0, &matrix_params_buffer),
                    (1, &channel.fock),
                    (2, &orthogonalizer_buffer),
                    (7, &channel.temp),
                ],
                [
                    div_ceil(matrix_params.n, 8),
                    div_ceil(matrix_params.n, 8),
                    1,
                ],
            );
            self.encode_dispatch(
                &mut encoder,
                find_kernel("transpose_left_matmul_main")?,
                &[
                    (0, &matrix_params_buffer),
                    (1, &orthogonalizer_buffer),
                    (2, &channel.temp),
                    (7, &channel.projected),
                ],
                [
                    div_ceil(matrix_params.n, 8),
                    div_ceil(matrix_params.n, 8),
                    1,
                ],
            );
            self.encode_dispatch(
                &mut encoder,
                find_kernel("jacobi_eigensolve_main")?,
                &[
                    (0, &jacobi_params_buffer),
                    (1, &channel.projected),
                    (2, &channel.scratch),
                    (3, &channel.vectors),
                    (4, &channel.sorted_vectors),
                    (5, &channel.eigenvalues),
                    (6, &pairs_buffer),
                    (7, &mapping_buffer),
                ],
                [1, 1, 1],
            );
            self.encode_dispatch(
                &mut encoder,
                find_kernel("square_matmul_main")?,
                &[
                    (0, &matrix_params_buffer),
                    (1, &orthogonalizer_buffer),
                    (2, &channel.sorted_vectors),
                    (7, &channel.coefficients),
                ],
                [
                    div_ceil(matrix_params.n, 8),
                    div_ceil(matrix_params.n, 8),
                    1,
                ],
            );
            let occupation = if spin == 0 {
                &logical0_occupation
            } else {
                &logical1_occupation
            };
            self.encode_dispatch(
                &mut encoder,
                find_kernel("density_main")?,
                &[
                    (0, &matrix_params_buffer),
                    (1, &channel.coefficients),
                    (4, occupation),
                    (10, &channel.density),
                ],
                [
                    div_ceil(matrix_params.n, 8),
                    div_ceil(matrix_params.n, 8),
                    1,
                ],
            );
            self.encode_dispatch(
                &mut encoder,
                find_kernel("energy_weighted_density_main")?,
                &[
                    (0, &matrix_params_buffer),
                    (1, &channel.coefficients),
                    (2, &channel.eigenvalues),
                    (4, occupation),
                    (10, &channel.weighted_density),
                ],
                [
                    div_ceil(matrix_params.n, 8),
                    div_ceil(matrix_params.n, 8),
                    1,
                ],
            );
        }
        if let Some(graph) = &mulliken_graph {
            let density1 = if nspin == 2 {
                &channels[1].density
            } else {
                &channels[0].density
            };
            self.encode_gxtb_mulliken_graph(&mut encoder, graph, &channels[0].density, density1)?;
        }
        self.submit(encoder.finish());

        let mut sources =
            Vec::with_capacity(2 + 4 * nspin + 2 * usize::from(mulliken_graph.is_some()));
        sources.push((&alpha_occupation, n * size_of::<f32>()));
        sources.push((&beta_occupation, n * size_of::<f32>()));
        for channel in &channels {
            sources.push((&channel.eigenvalues, n * size_of::<f32>()));
            sources.push((&channel.coefficients, square * size_of::<f32>()));
            sources.push((&channel.density, square * size_of::<f32>()));
            sources.push((&channel.weighted_density, square * size_of::<f32>()));
        }
        if let Some(graph) = &mulliken_graph {
            sources.push((
                &graph.shell_output,
                graph.shell_count * size_of::<[f32; 4]>(),
            ));
            sources.push((
                &graph.atom_output,
                graph.atom_count * size_of::<super::gxtb_mulliken::AtomMullikenStateGpu>(),
            ));
        }
        self.readback_many(&sources, "spectral SCF outputs", |slices| {
            let occupations = [
                pod_vec_from_bytes::<f32>(slices[0], n, "spectral alpha occupation")?,
                pod_vec_from_bytes::<f32>(slices[1], n, "spectral beta occupation")?,
            ];
            let mut eigenvalues = Vec::with_capacity(nspin);
            let mut coefficients = Vec::with_capacity(nspin);
            let mut densities = Vec::with_capacity(nspin);
            let mut weighted_densities = Vec::with_capacity(nspin);
            for spin in 0..nspin {
                let offset = 2 + 4 * spin;
                eigenvalues.push(pod_vec_from_bytes::<f32>(
                    slices[offset],
                    n,
                    "spectral eigenvalues",
                )?);
                coefficients.push(pod_vec_from_bytes::<f32>(
                    slices[offset + 1],
                    square,
                    "spectral coefficients",
                )?);
                densities.push(pod_vec_from_bytes::<f32>(
                    slices[offset + 2],
                    square,
                    "spectral density",
                )?);
                weighted_densities.push(pod_vec_from_bytes::<f32>(
                    slices[offset + 3],
                    square,
                    "spectral weighted density",
                )?);
            }
            let mulliken = if let Some(graph) = &mulliken_graph {
                let offset = 2 + 4 * nspin;
                Some(super::gxtb_mulliken::decode_mulliken_state(
                    slices[offset],
                    slices[offset + 1],
                    graph.shell_count,
                    graph.atom_count,
                )?)
            } else {
                None
            };
            Ok(ScfSpectralOutputF32 {
                eigenvalues,
                coefficients,
                occupations,
                densities,
                weighted_densities,
                mulliken,
            })
        })
    }
}
