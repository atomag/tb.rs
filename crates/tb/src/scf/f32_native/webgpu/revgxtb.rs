//! Resident revgxtb electronic calculations on the existing gxtb WebGPU runtime.
//! Double-single arithmetic preserves small matched-energy differences.
//! The default zero-field solve retains WB97M-V, VV10, orbital optimization,
//! RCCSD(T) and density corrections on device. Geometry/native-anchor preparation
//! precedes the graph; integer checkpoints and final results use shared readback.

use super::*;

type Ds = [f32; 2];

// Matched by the split-K branch in revgxtb_matmul_main.
const GRID_CONTRACTION_CHUNK: usize = 512;

mod bfgs;
mod cayley;
mod ccsd;
mod commands;
mod gate;
mod matched;
mod physical;
#[cfg(test)]
mod tests;
mod vv10;
mod vv10_resident;
mod xc;
pub(crate) use ccsd::{CcFragment, ResidentCcInput, ResidentCcOutput};
use commands::{CommandSink, RecordedCommands};
pub(crate) use matched::{ResidentMatched, ResidentMatchedInput, ResidentMatchedResult};
pub(crate) use physical::ResidentPhysicalInput;

fn invalid(message: &str) -> Error {
    Error::InvalidInput(format!("revgxtb WebGPU: {message}"))
}

fn pack(values: &[f64]) -> Result<Vec<Ds>> {
    values
        .iter()
        .map(|&value| {
            let hi = value as f32;
            let lo = (value - f64::from(hi)) as f32;
            if !hi.is_finite() || !lo.is_finite() {
                return Err(invalid("input exceeds finite double-single range"));
            }
            Ok([hi, lo])
        })
        .collect()
}

fn unpack(bytes: &[u8], len: usize) -> Result<Vec<f64>> {
    let values = pod_vec_from_bytes::<Ds>(bytes, len, "revgxtb double-single")?;
    values
        .into_iter()
        .map(|[hi, lo]| {
            let value = f64::from(hi) + f64::from(lo);
            if !value.is_finite() {
                return Err(Error::Numerical(
                    "revgxtb WebGPU: nonfinite contraction".into(),
                ));
            }
            Ok(value)
        })
        .collect()
}

/// Immutable geometry buffers; each evaluation owns its transient orbital buffers.
pub(crate) struct RevgxtbGpu {
    context: WebGpuContext,
    arithmetic: wgpu::Buffer,
    val_grad: wgpu::Buffer,
    g_kernel: wgpu::Buffer,
    wb97mv_constants: wgpu::Buffer,
    n: usize,
    grids: usize,
    pairs: usize,
}

impl std::fmt::Debug for RevgxtbGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RevgxtbGpu")
            .field("n", &self.n)
            .field("grids", &self.grids)
            .field("adapter", &self.adapter_name())
            .finish()
    }
}

pub(crate) struct RevgxtbGridEvaluation<'a> {
    gpu: &'a RevgxtbGpu,
    mo: wgpu::Buffer,
    occupied: usize,
    /// Grid-major rho, grad-rho xyz, sigma and tau.
    pub(crate) moments: Vec<f64>,
    /// Lower-triangular Coulomb and range-separated exchange action.
    pub(crate) packed_fock: Vec<f64>,
}

impl RevgxtbGpu {
    fn check_len(context: &WebGpuContext, rows: usize, cols: usize) -> Result<usize> {
        let len = rows
            .checked_mul(cols)
            .ok_or_else(|| invalid("matrix size overflow"))?;
        let bytes = len
            .checked_mul(size_of::<Ds>())
            .ok_or_else(|| invalid("buffer size overflow"))?;
        let limits = context.limits();
        if len == 0
            || len > u32::MAX as usize
            || bytes as u64 > u64::from(limits.max_storage_buffer_binding_size)
            || bytes as u64 > limits.max_buffer_size
        {
            return Err(invalid(
                "matrix exceeds device storage or WGSL indexing limits",
            ));
        }
        Ok(len)
    }

    pub(crate) fn new(n: usize, grids: usize, val_grad: &[f64], g_kernel: &[f64]) -> Result<Self> {
        if n == 0 || grids == 0 {
            return Err(invalid("empty AO basis or quadrature grid"));
        }
        let pairs = n
            .checked_add(1)
            .and_then(|v| n.checked_mul(v))
            .map(|v| v / 2)
            .ok_or_else(|| invalid("AO pair count overflow"))?;
        let rows = grids
            .checked_mul(4)
            .ok_or_else(|| invalid("grid size overflow"))?;
        let context = WebGpuContext::request_blocking()?;
        if val_grad.len() != Self::check_len(&context, rows, n)?
            || g_kernel.len() != Self::check_len(&context, pairs, pairs)?
        {
            return Err(invalid("geometry buffer shape mismatch"));
        }
        Self::check_len(&context, grids, 6)?;
        let arithmetic = context.create_uniform("revgxtb double-single arithmetic", &[0u32; 4]);
        let val_grad = context.create_storage("revgxtb AO grid", &pack(val_grad)?)?;
        let g_kernel =
            context.create_storage("revgxtb Coulomb-exchange kernel", &pack(g_kernel)?)?;
        let wb97mv_constants = context.create_storage(
            "revgxtb omegaB97M-V constants",
            &pack(&crate::xtb::revgxtb::wb97mv_xc::shader_constants())?,
        )?;
        Ok(Self {
            context,
            arithmetic,
            wb97mv_constants,
            val_grad,
            g_kernel,
            n,
            grids,
            pairs,
        })
    }

    pub(crate) fn adapter_name(&self) -> &str {
        &self.context.adapter_info().name
    }

    #[cfg(test)]
    pub(crate) fn execution_telemetry(&self) -> WebGpuTelemetrySnapshot {
        self.context.telemetry_snapshot()
    }

    fn encode(
        &self,
        encoder: &mut impl CommandSink,
        entry: &str,
        shape: [usize; 4],
        left: &wgpu::Buffer,
        right: Option<&wgpu::Buffer>,
        output: &wgpu::Buffer,
    ) -> Result<()> {
        let shape = [
            to_u32(shape[0], "revgxtb rows")?,
            to_u32(shape[1], "revgxtb cols")?,
            to_u32(shape[2], "revgxtb inner")?,
            to_u32(shape[3], "revgxtb flags")?,
        ];
        let groups = if entry == "revgxtb_grid_density_main" {
            [div_ceil(shape[0], 64), 1, 1]
        } else if entry == "revgxtb_grid_reduce_main" {
            [div_ceil(shape[0] * shape[1], 64), 1, 1]
        } else {
            let chunks = if shape[3] & 4 != 0 {
                div_ceil(shape[2], GRID_CONTRACTION_CHUNK as u32)
            } else {
                1
            };
            [div_ceil(shape[1], 8), div_ceil(shape[0], 8), chunks]
        };
        if groups
            .iter()
            .any(|&v| v > self.context.limits().max_compute_workgroups_per_dimension)
        {
            return Err(invalid("dispatch exceeds device workgroup limits"));
        }
        let rect = self
            .context
            .create_uniform("revgxtb rectangular shape", &shape);
        let mut bindings = vec![(0, &self.arithmetic), (1, left), (3, output), (4, &rect)];
        if let Some(right) = right {
            bindings.push((2, right));
        }
        encoder.dispatch(&self.context, find_kernel(entry)?, &bindings, groups);
        Ok(())
    }

    /// C is column-major (AO, occupied); density is packed with doubled off-diagonals.
    pub(crate) fn begin(
        &self,
        c: &[f64],
        occupied: usize,
        density: &[f64],
    ) -> Result<RevgxtbGridEvaluation<'_>> {
        if occupied == 0
            || occupied > self.n
            || density.len() != self.pairs
            || c.len() != Self::check_len(&self.context, self.n, occupied)?
        {
            return Err(invalid("orbital or packed density shape mismatch"));
        }
        let mo_len = Self::check_len(&self.context, 4 * self.grids, occupied)?;
        let c = self
            .context
            .create_storage("revgxtb occupied orbitals", &pack(c)?)?;
        let p = self
            .context
            .create_storage("revgxtb packed density", &pack(density)?)?;
        let mo = self
            .context
            .create_output::<Ds>("revgxtb grid orbitals", mo_len)?;
        let moments = self
            .context
            .create_output::<Ds>("revgxtb grid moments", 6 * self.grids)?;
        let fock = self
            .context
            .create_output::<Ds>("revgxtb packed Fock", self.pairs)?;
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("revgxtb forward contractions"),
                });
        self.encode(
            &mut encoder,
            "revgxtb_matmul_main",
            [4 * self.grids, occupied, self.n, 2],
            &self.val_grad,
            Some(&c),
            &mo,
        )?;
        self.encode(
            &mut encoder,
            "revgxtb_grid_density_main",
            [self.grids, occupied, 0, 0],
            &mo,
            None,
            &moments,
        )?;
        self.encode(
            &mut encoder,
            "revgxtb_matmul_main",
            [self.pairs, 1, self.pairs, 0],
            &self.g_kernel,
            Some(&p),
            &fock,
        )?;
        let (moments, packed_fock) = self
            .context
            .begin_readback_many(
                encoder,
                &[
                    (&moments, 6 * self.grids * size_of::<Ds>()),
                    (&fock, self.pairs * size_of::<Ds>()),
                ],
                "revgxtb forward readback",
            )?
            .finish(|slices| {
                Ok((
                    unpack(slices[0], 6 * self.grids)?,
                    unpack(slices[1], self.pairs)?,
                ))
            })?;
        Ok(RevgxtbGridEvaluation {
            gpu: self,
            mo,
            occupied,
            moments,
            packed_fock,
        })
    }
}

impl RevgxtbGridEvaluation<'_> {
    /// Return the XC action as column-major (AO, occupied), matching nalgebra.
    pub(crate) fn finish(self, factors: &[f64]) -> Result<Vec<f64>> {
        let gpu = self.gpu;
        if factors.len() != 5 * gpu.grids {
            return Err(invalid("XC factor shape mismatch"));
        }
        RevgxtbGpu::check_len(&gpu.context, gpu.grids, 5)?;
        let factors = gpu
            .context
            .create_storage("revgxtb XC factors", &pack(factors)?)?;
        let weighted = gpu
            .context
            .create_output::<Ds>("revgxtb weighted orbitals", 4 * gpu.grids * self.occupied)?;
        let len = RevgxtbGpu::check_len(&gpu.context, gpu.n, self.occupied)?;
        let action = gpu
            .context
            .create_output::<Ds>("revgxtb occupied XC action", len)?;
        // Small occupied/AO output matrices otherwise launch too few workgroups.
        let chunks = (4 * gpu.grids).div_ceil(GRID_CONTRACTION_CHUNK);
        let partials = if chunks > 1 {
            let partial_len = RevgxtbGpu::check_len(&gpu.context, len, chunks)?;
            Some(
                gpu.context
                    .create_output::<Ds>("revgxtb XC partial sums", partial_len)?,
            )
        } else {
            None
        };
        let mut encoder =
            gpu.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("revgxtb backward contractions"),
                });
        gpu.encode(
            &mut encoder,
            "revgxtb_grid_weight_main",
            [gpu.grids, self.occupied, 0, 0],
            &self.mo,
            Some(&factors),
            &weighted,
        )?;
        gpu.encode(
            &mut encoder,
            "revgxtb_matmul_main",
            [
                self.occupied,
                gpu.n,
                4 * gpu.grids,
                if chunks > 1 { 5 } else { 1 },
            ],
            &weighted,
            Some(&gpu.val_grad),
            partials.as_ref().unwrap_or(&action),
        )?;
        if let Some(partials) = &partials {
            gpu.encode(
                &mut encoder,
                "revgxtb_grid_reduce_main",
                [self.occupied, gpu.n, chunks, 0],
                partials,
                None,
                &action,
            )?;
        }
        gpu.context
            .begin_readback_many(
                encoder,
                &[(&action, len * size_of::<Ds>())],
                "revgxtb backward readback",
            )?
            .finish(|slices| unpack(slices[0], len))
    }
}
