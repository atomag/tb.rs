use super::super::{GeneralizedEigenOutputF32, GxtbMullikenInputF32, ScfSpectralOutputF32};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

const MAX_JACOBI_N: usize = 256;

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

pub(super) struct ScfSpectralChannelResident {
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

pub(super) struct ScfSpectralResident {
    n: usize,
    nspin: usize,
    electron_counts: [f32; 2],
    max_sweeps: usize,
    tolerance: f32,
    matrix_params: wgpu::Buffer,
    jacobi_params: wgpu::Buffer,
    occupation_params: wgpu::Buffer,
    orthogonalizer: wgpu::Buffer,
    pairs: wgpu::Buffer,
    mapping: wgpu::Buffer,
    alpha_occupation: wgpu::Buffer,
    beta_occupation: wgpu::Buffer,
    logical0_occupation: wgpu::Buffer,
    logical1_occupation: wgpu::Buffer,
    channels: Vec<ScfSpectralChannelResident>,
}

#[cfg(not(target_arch = "wasm32"))]
impl ScfSpectralResident {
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
        let matrix_bytes = square.checked_mul(size_of::<f32>()).ok_or_else(|| {
            Error::InvalidInput(
                "resident WebGPU spectral SCF byte extent overflows usize".to_string(),
            )
        })? as u64;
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
            || fock_channels
                .iter()
                .any(|buffer| buffer.size() < matrix_bytes)
        {
            return Err(Error::InvalidInput(
                "resident WebGPU spectral SCF graph received inconsistent device inputs"
                    .to_string(),
            ));
        }

        let (rounds, pairs_per_round, pairs, mapping) = round_robin_schedule(n)?;
        let matrix_params = MatrixParamsGpu {
            n: to_u32(n, "resident spectral SCF dimension")?,
            m: to_u32(n, "resident spectral SCF orbital count")?,
            inner: 0,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let jacobi_params = JacobiParamsGpu {
            n: matrix_params.n,
            rounds: to_u32(rounds, "resident spectral Jacobi round count")?,
            pairs_per_round: to_u32(pairs_per_round, "resident spectral Jacobi pair count")?,
            max_sweeps: to_u32(max_sweeps, "resident spectral Jacobi sweep count")?,
            tolerance,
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
                Ok(ScfSpectralChannelResident {
                    fock: (*fock).clone(),
                    temp: context
                        .create_output::<f32>(&format!("resident spectral F X {spin}"), square)?,
                    projected: context.create_output::<f32>(
                        &format!("resident spectral projected Fock {spin}"),
                        square,
                    )?,
                    scratch: context.create_output::<f32>(
                        &format!("resident spectral Jacobi scratch {spin}"),
                        square,
                    )?,
                    vectors: context.create_output::<f32>(
                        &format!("resident spectral Jacobi vectors {spin}"),
                        square,
                    )?,
                    sorted_vectors: context.create_output::<f32>(
                        &format!("resident spectral sorted vectors {spin}"),
                        square,
                    )?,
                    eigenvalues: context.create_output::<f32>(
                        &format!("resident spectral eigenvalues {spin}"),
                        n,
                    )?,
                    coefficients: context.create_output::<f32>(
                        &format!("resident spectral coefficients {spin}"),
                        square,
                    )?,
                    density: context.create_output::<f32>(
                        &format!("resident spectral density {spin}"),
                        square,
                    )?,
                    weighted_density: context.create_output::<f32>(
                        &format!("resident spectral weighted density {spin}"),
                        square,
                    )?,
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
            jacobi_params: context
                .create_uniform("resident spectral Jacobi params", &jacobi_params),
            occupation_params: context
                .create_uniform("resident spectral occupation params", &occupation_params),
            orthogonalizer: context
                .create_storage("resident spectral orthogonalizer", orthogonalizer)?,
            pairs: context.create_storage("resident spectral Jacobi pairs", &pairs)?,
            mapping: context.create_storage("resident spectral Jacobi map", &mapping)?,
            alpha_occupation: context
                .create_output::<f32>("resident spectral alpha occupation", n)?,
            beta_occupation: context
                .create_output::<f32>("resident spectral beta occupation", n)?,
            logical0_occupation: context
                .create_output::<f32>("resident spectral logical occupation 0", n)?,
            logical1_occupation: context
                .create_output::<f32>("resident spectral logical occupation 1", n)?,
            channels,
        })
    }

    pub(super) fn append_dispatches(
        &self,
        target: &mut Vec<ResidentDispatchIndirectArgs>,
    ) -> Result<()> {
        let n = to_u32(self.n, "resident spectral dispatch dimension")?;
        target.push([div_ceil(n, 64), 1, 1].into());
        for _ in &self.channels {
            target.push([div_ceil(n, 8), div_ceil(n, 8), 1].into());
            target.push([div_ceil(n, 8), div_ceil(n, 8), 1].into());
            target.push([1, 1, 1].into());
            target.push([div_ceil(n, 8), div_ceil(n, 8), 1].into());
            target.push([div_ceil(n, 8), div_ceil(n, 8), 1].into());
            target.push([div_ceil(n, 8), div_ceil(n, 8), 1].into());
        }
        Ok(())
    }

    pub(super) fn encode_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let n = to_u32(self.n, "resident spectral dispatch dimension")?;
        context.encode_dispatch_with_cursor(
            encoder,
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
            context.encode_dispatch_with_cursor(
                encoder,
                find_kernel("square_matmul_main")?,
                &[
                    (0, &self.matrix_params),
                    (1, &channel.fock),
                    (2, &self.orthogonalizer),
                    (7, &channel.temp),
                ],
                [div_ceil(n, 8), div_ceil(n, 8), 1],
                cursor,
            );
            context.encode_dispatch_with_cursor(
                encoder,
                find_kernel("transpose_left_matmul_main")?,
                &[
                    (0, &self.matrix_params),
                    (1, &self.orthogonalizer),
                    (2, &channel.temp),
                    (7, &channel.projected),
                ],
                [div_ceil(n, 8), div_ceil(n, 8), 1],
                cursor,
            );
            context.encode_dispatch_with_cursor(
                encoder,
                find_kernel("jacobi_eigensolve_main")?,
                &[
                    (0, &self.jacobi_params),
                    (1, &channel.projected),
                    (2, &channel.scratch),
                    (3, &channel.vectors),
                    (4, &channel.sorted_vectors),
                    (5, &channel.eigenvalues),
                    (6, &self.pairs),
                    (7, &self.mapping),
                ],
                [1, 1, 1],
                cursor,
            );
            context.encode_dispatch_with_cursor(
                encoder,
                find_kernel("square_matmul_main")?,
                &[
                    (0, &self.matrix_params),
                    (1, &self.orthogonalizer),
                    (2, &channel.sorted_vectors),
                    (7, &channel.coefficients),
                ],
                [div_ceil(n, 8), div_ceil(n, 8), 1],
                cursor,
            );
            let occupation = if spin == 0 {
                &self.logical0_occupation
            } else {
                &self.logical1_occupation
            };
            context.encode_dispatch_with_cursor(
                encoder,
                find_kernel("density_main")?,
                &[
                    (0, &self.matrix_params),
                    (1, &channel.coefficients),
                    (4, occupation),
                    (10, &channel.density),
                ],
                [div_ceil(n, 8), div_ceil(n, 8), 1],
                cursor,
            );
            context.encode_dispatch_with_cursor(
                encoder,
                find_kernel("energy_weighted_density_main")?,
                &[
                    (0, &self.matrix_params),
                    (1, &channel.coefficients),
                    (2, &channel.eigenvalues),
                    (4, occupation),
                    (10, &channel.weighted_density),
                ],
                [div_ceil(n, 8), div_ceil(n, 8), 1],
                cursor,
            );
        }
        Ok(())
    }

    pub(super) fn encode(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_with_cursor(context, encoder, &mut cursor)
    }

    pub(super) fn fock(&self, spin: usize) -> Option<&wgpu::Buffer> {
        self.channels.get(spin).map(|channel| &channel.fock)
    }

    pub(super) fn eigenvalues(&self, spin: usize) -> Option<&wgpu::Buffer> {
        self.channels.get(spin).map(|channel| &channel.eigenvalues)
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
            .map(|channel| &channel.weighted_density)
    }

    pub(super) fn alpha_occupation(&self) -> &wgpu::Buffer {
        &self.alpha_occupation
    }

    pub(super) fn beta_occupation(&self) -> &wgpu::Buffer {
        &self.beta_occupation
    }
}

impl WebGpuContext {
    /// Solve `F C = S C ε` with a static host-prepared `X = S⁻¹ᐟ²` and a
    /// storage-resident cyclic Jacobi diagonalization of `Xᵀ F X`.
    #[cfg(not(target_arch = "wasm32"))]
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

    /// Execute the n<=256 spectral SCF graph using session-resident static and
    /// channel work buffers. This first resident boundary excludes the optional
    /// Mulliken tail; that tail is integrated after the spectral state is pinned.
    #[cfg(not(target_arch = "wasm32"))]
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
                resident.n != n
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
            .as_ref()
            .expect("resident spectral state initialized above");
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident spectral SCF graph"),
            });
        resident.encode(self, &mut encoder)?;
        let mut sources = Vec::with_capacity(2 + 4 * nspin);
        sources.push((&resident.alpha_occupation, n * size_of::<f32>()));
        sources.push((&resident.beta_occupation, n * size_of::<f32>()));
        for channel in &resident.channels {
            sources.push((&channel.eigenvalues, n * size_of::<f32>()));
            sources.push((&channel.coefficients, square * size_of::<f32>()));
            sources.push((&channel.density, square * size_of::<f32>()));
            sources.push((&channel.weighted_density, square * size_of::<f32>()));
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
    #[cfg(not(target_arch = "wasm32"))]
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
