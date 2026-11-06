//! Resident wgxtb electronic calculations on the existing gxtb WebGPU runtime.
//! Double-single arithmetic preserves small matched-energy differences.
//! The default zero-field solve retains WB97M-V, VV10, orbital optimization,
//! RCCSD(T) and density corrections on device. Geometry/native-anchor preparation
//! precedes the graph; integer checkpoints and final results use shared readback.

use super::*;

type Ds = [f32; 2];

// Matched by the split-K branch in wgxtb_matmul_main.
const GRID_CONTRACTION_CHUNK: usize = 512;
const UPLOAD_BATCH_BYTES: usize = 64 * 1024 * 1024;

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
    Error::InvalidInput(format!("wgxtb WebGPU: {message}"))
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

fn upload_ds(context: &WebGpuContext, label: &str, values: &[f64]) -> Result<wgpu::Buffer> {
    if values.is_empty() {
        return context.create_storage(label, &[[0.0f32; 2]]);
    }
    if values.len() <= 8192 {
        return context.create_storage(label, &pack(values)?);
    }
    let bytes = values.len().checked_mul(size_of::<Ds>())
        .ok_or_else(|| invalid("buffer size overflow"))?;
    let buffer = context.allocate_buffer(&wgpu::BufferDescriptor {
        label: Some(label), size: bytes as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    context.telemetry.record_initialization(bytes);
    const CHUNK_LEN: usize = UPLOAD_BATCH_BYTES / size_of::<Ds>();
    let mut staging = Vec::with_capacity(CHUNK_LEN.min(values.len()));
    let mut offset = 0u64;
    for chunk in values.chunks(CHUNK_LEN) {
        let bytes = chunk.len() * size_of::<Ds>();
        staging.clear();
        for &value in chunk {
            let hi = value as f32;
            let lo = (value - f64::from(hi)) as f32;
            if !hi.is_finite() || !lo.is_finite() {
                return Err(invalid("input exceeds finite double-single range"));
            }
            staging.push([hi, lo]);
        }
        context.queue.write_buffer(&buffer, offset, bytemuck::cast_slice(&staging));
        context.queue.submit([]);
        offset += bytes as u64;
    }
    Ok(buffer)
}

fn upload_ao_grid(
    context: &WebGpuContext,
    ao_grid: &crate::xtb::wgxtb::AoGridEvaluation,
) -> Result<wgpu::Buffer> {
    let total_elems = ao_grid.ngrids.checked_mul(4).and_then(|r| r.checked_mul(ao_grid.nao))
        .ok_or_else(|| invalid("grid size overflow"))?;
    if total_elems == 0 {
        return context.create_storage("wgxtb AO grid", &[[0.0f32; 2]]);
    }
    let bytes = total_elems.checked_mul(size_of::<Ds>()).ok_or_else(|| invalid("buffer size overflow"))?;
    let buffer = context.allocate_buffer(&wgpu::BufferDescriptor {
        label: Some("wgxtb AO grid"), size: bytes as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    context.telemetry.record_initialization(bytes);
    const GRID_CHUNK: usize = 512;
    let point_bytes = 4 * ao_grid.nao * size_of::<Ds>();
    let batch_points = (UPLOAD_BATCH_BYTES / point_bytes / GRID_CHUNK).max(1) * GRID_CHUNK;
    let mut chunk_f64 = vec![0.0_f64; 4 * GRID_CHUNK.min(ao_grid.ngrids) * ao_grid.nao];
    let mut staging = vec![[0.0f32; 2]; batch_points.min(ao_grid.ngrids) * 4 * ao_grid.nao];
    for first in (0..ao_grid.ngrids).step_by(batch_points) {
        let last = (first + batch_points).min(ao_grid.ngrids);
        for g0 in (first..last).step_by(GRID_CHUNK) {
                let g1 = (g0 + GRID_CHUNK).min(last);
                let elems = 4 * (g1 - g0) * ao_grid.nao;
                ao_grid.evaluate_chunk(g0, g1, &mut chunk_f64[..elems]);
                let offset = (g0 - first) * 4 * ao_grid.nao;
                for (dst, &value) in staging[offset..offset + elems].iter_mut().zip(&chunk_f64) {
                    let hi = value as f32;
                    let lo = (value - f64::from(hi)) as f32;
                    if !hi.is_finite() || !lo.is_finite() {
                        return Err(invalid("input exceeds finite double-single range"));
                    }
                    *dst = [hi, lo];
                }
        }
        context.queue.write_buffer(&buffer, (first * point_bytes) as u64,
            bytemuck::cast_slice(&staging[..(last - first) * 4 * ao_grid.nao]));
        context.queue.submit([]);
    }
    Ok(buffer)
}

fn unpack(bytes: &[u8], len: usize) -> Result<Vec<f64>> {
    let values = pod_vec_from_bytes::<Ds>(bytes, len, "wgxtb double-single")?;
    values
        .into_iter()
        .map(|[hi, lo]| {
            let value = f64::from(hi) + f64::from(lo);
            if !value.is_finite() {
                return Err(Error::Numerical(
                    "wgxtb WebGPU: nonfinite contraction".into(),
                ));
            }
            Ok(value)
        })
        .collect()
}

/// Immutable geometry buffers; each evaluation owns its transient orbital buffers.
pub(crate) struct WgxtbGpu {
    arithmetic: wgpu::Buffer,
    val_grad: wgpu::Buffer,
    g_kernel: wgpu::Buffer,
    ao_eri: Option<wgpu::Buffer>,
    eri_source: Option<std::sync::Arc<crate::xtb::wgxtb::EriSource>>,
    wb97mv_constants: wgpu::Buffer,
    n: usize,
    grids: usize,
    pairs: usize,
    quartets: usize,
    context: WebGpuContext,
}

impl Drop for WgxtbGpu {
    fn drop(&mut self) {
        self.arithmetic.destroy();
        self.val_grad.destroy();
        self.g_kernel.destroy();
        if let Some(ao_eri) = &self.ao_eri {
            ao_eri.destroy();
        }
        self.wb97mv_constants.destroy();
    }
}

impl std::fmt::Debug for WgxtbGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgxtbGpu")
            .field("n", &self.n)
            .field("grids", &self.grids)
            .field("adapter", &self.adapter_name())
            .finish()
    }
}

pub(crate) struct WgxtbGridEvaluation<'a> {
    gpu: &'a WgxtbGpu,
    mo: wgpu::Buffer,
    occupied: usize,
    /// Grid-major rho, grad-rho xyz, sigma and tau.
    pub(crate) moments: Vec<f64>,
    /// Lower-triangular Coulomb and range-separated exchange action.
    pub(crate) packed_fock: Vec<f64>,
}

impl WgxtbGpu {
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

    pub(crate) fn from_host(
        n: usize,
        grids: usize,
        ao_grid: &crate::xtb::wgxtb::AoGridEvaluation,
        g_kernel_host: &mut std::sync::Arc<Vec<f64>>,
        eri_host: &mut std::sync::Arc<Vec<f64>>,
        eri_source: Option<std::sync::Arc<crate::xtb::wgxtb::EriSource>>,
        progress: Option<&crate::xtb::wgxtb::WgxtbProgressCallback>,
    ) -> Result<Self> {
        if n == 0 || grids == 0 {
            return Err(invalid("empty AO basis or quadrature grid"));
        }
        let pairs = n
            .checked_add(1)
            .and_then(|v| n.checked_mul(v))
            .map(|v| v / 2)
            .ok_or_else(|| invalid("AO pair count overflow"))?;
        let quartets = pairs
            .checked_add(1)
            .and_then(|v| pairs.checked_mul(v))
            .map(|v| v / 2)
            .ok_or_else(|| invalid("AO quartet count overflow"))?;
        let rows = grids
            .checked_mul(4)
            .ok_or_else(|| invalid("grid size overflow"))?;
        let context = WebGpuContext::request_blocking()?;
        Self::check_len(&context, rows, n)?;
        let expected_quartets = Self::check_len(&context, quartets, 1)?;
        if ao_grid.nao != n
            || ao_grid.ngrids != grids
            || g_kernel_host.len() != expected_quartets
            || (eri_source.is_none() && eri_host.len() != expected_quartets)
        {
            return Err(invalid("geometry buffer shape mismatch"));
        }
        Self::check_len(&context, grids, 6)?;
        let arithmetic = context.create_uniform("wgxtb double-single arithmetic", &[0u32; 4]);
        if let Some(p) = progress { p.stage("upload-grid", 0, 1); }
        let val_grad = upload_ao_grid(&context, ao_grid)?;
        if let Some(p) = progress { p.stage("upload-grid", 1, 1); p.stage("upload-kernel", 0, 1); }
        let g_kernel = upload_ds(&context, "wgxtb Coulomb-exchange kernel", g_kernel_host)?;
        *g_kernel_host = std::sync::Arc::new(Vec::new());
        if let Some(p) = progress { p.stage("upload-kernel", 1, 1); }
        let ao_eri = if eri_source.is_none() {
            Some(upload_ds(&context, "wgxtb resident CC AO integrals", eri_host)?)
        } else { None };
        *eri_host = std::sync::Arc::new(Vec::new());
        let wb97mv_constants = context.create_storage(
            "wgxtb omegaB97M-V constants",
            &pack(&crate::xtb::wgxtb::wb97mv_xc::shader_constants())?,
        )?;
        let encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgxtb geometry upload flush"),
            });
        let submission = context.queue.submit(Some(encoder.finish()));
        context.wait_submission(submission)?;
        context.reclaim_resources();
        Ok(Self {
            arithmetic,
            wb97mv_constants,
            val_grad,
            g_kernel,
            ao_eri,
            eri_source,
            n,
            grids,
            pairs,
            quartets,
            context,
        })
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
        let quartets = pairs
            .checked_add(1)
            .and_then(|v| pairs.checked_mul(v))
            .map(|v| v / 2)
            .ok_or_else(|| invalid("AO quartet count overflow"))?;
        let rows = grids
            .checked_mul(4)
            .ok_or_else(|| invalid("grid size overflow"))?;
        let context = WebGpuContext::request_blocking()?;
        if val_grad.len() != Self::check_len(&context, rows, n)?
            || g_kernel.len() != Self::check_len(&context, quartets, 1)?
        {
            return Err(invalid("geometry buffer shape mismatch"));
        }
        Self::check_len(&context, grids, 6)?;
        let arithmetic = context.create_uniform("wgxtb double-single arithmetic", &[0u32; 4]);
        let val_grad = upload_ds(&context, "wgxtb AO grid", val_grad)?;
        let g_kernel = upload_ds(&context, "wgxtb Coulomb-exchange kernel", g_kernel)?;
        let wb97mv_constants = context.create_storage(
            "wgxtb omegaB97M-V constants",
            &pack(&crate::xtb::wgxtb::wb97mv_xc::shader_constants())?,
        )?;
        let encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgxtb geometry upload flush"),
            });
        let _ = context.queue.submit(Some(encoder.finish()));
        context.reclaim_resources();
        Ok(Self {
            arithmetic,
            wb97mv_constants,
            val_grad,
            g_kernel,
            ao_eri: None,
            eri_source: None,
            n,
            grids,
            pairs,
            quartets,
            context,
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
            to_u32(shape[0], "wgxtb rows")?,
            to_u32(shape[1], "wgxtb cols")?,
            to_u32(shape[2], "wgxtb inner")?,
            to_u32(shape[3], "wgxtb flags")?,
        ];
        let groups = if entry == "wgxtb_matmul_main" && shape[3] == 2 && shape[1] <= 4 {
            [1, div_ceil(shape[0], 64), 1]
        } else if entry == "wgxtb_matmul_main" && shape[3] & 3 == 1
            && shape[3] & 16 == 0 && shape[0] <= 4 {
            let chunks = if shape[3] & 4 != 0 { div_ceil(shape[2], GRID_CONTRACTION_CHUNK as u32) } else { 1 };
            [div_ceil(shape[0] * shape[1], 64), 1, chunks]
        } else if entry == "wgxtb_grid_density_main" {
            [div_ceil(shape[0], 64), 1, 1]
        } else if entry == "wgxtb_grid_reduce_main" {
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
            .create_uniform("wgxtb rectangular shape", &shape);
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
    ) -> Result<WgxtbGridEvaluation<'_>> {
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
            .create_storage("wgxtb occupied orbitals", &pack(c)?)?;
        let p = self
            .context
            .create_storage("wgxtb packed density", &pack(density)?)?;
        let mo = self
            .context
            .create_output::<Ds>("wgxtb grid orbitals", mo_len)?;
        let moments = self
            .context
            .create_output::<Ds>("wgxtb grid moments", 6 * self.grids)?;
        let fock = self
            .context
            .create_output::<Ds>("wgxtb packed Fock", self.pairs)?;
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgxtb forward contractions"),
                });
        self.encode(
            &mut encoder,
            "wgxtb_matmul_main",
            [4 * self.grids, occupied, self.n, 2],
            &self.val_grad,
            Some(&c),
            &mo,
        )?;
        self.encode(
            &mut encoder,
            "wgxtb_grid_density_main",
            [self.grids, occupied, 0, 0],
            &mo,
            None,
            &moments,
        )?;
        self.encode(
            &mut encoder,
            "wgxtb_matmul_main",
            [self.pairs, 1, self.pairs, 16],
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
                "wgxtb forward readback",
            )?
            .finish(|slices| {
                Ok((
                    unpack(slices[0], 6 * self.grids)?,
                    unpack(slices[1], self.pairs)?,
                ))
            })?;
        Ok(WgxtbGridEvaluation {
            gpu: self,
            mo,
            occupied,
            moments,
            packed_fock,
        })
    }
}

impl WgxtbGridEvaluation<'_> {
    /// Return the XC action as column-major (AO, occupied), matching nalgebra.
    pub(crate) fn finish(self, factors: &[f64]) -> Result<Vec<f64>> {
        let gpu = self.gpu;
        if factors.len() != 5 * gpu.grids {
            return Err(invalid("XC factor shape mismatch"));
        }
        WgxtbGpu::check_len(&gpu.context, gpu.grids, 5)?;
        let factors = gpu
            .context
            .create_storage("wgxtb XC factors", &pack(factors)?)?;
        let len = WgxtbGpu::check_len(&gpu.context, gpu.n, self.occupied)?;
        let action = gpu
            .context
            .create_output::<Ds>("wgxtb occupied XC action", len)?;
        // Small occupied/AO output matrices otherwise launch too few workgroups.
        let chunks = (4 * gpu.grids).div_ceil(GRID_CONTRACTION_CHUNK);
        let partials = if chunks > 1 {
            let partial_len = WgxtbGpu::check_len(&gpu.context, len, chunks)?;
            Some(
                gpu.context
                    .create_output::<Ds>("wgxtb XC partial sums", partial_len)?,
            )
        } else {
            None
        };
        let mut encoder =
            gpu.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgxtb backward contractions"),
                });
        gpu.encode(
            &mut encoder,
            "wgxtb_grid_weight_main",
            [gpu.grids, self.occupied, 0, 0],
            &factors,
            None,
            &self.mo,
        )?;
        gpu.encode(
            &mut encoder,
            "wgxtb_matmul_main",
            [
                self.occupied,
                gpu.n,
                4 * gpu.grids,
                if chunks > 1 { 5 } else { 1 },
            ],
            &self.mo,
            Some(&gpu.val_grad),
            partials.as_ref().unwrap_or(&action),
        )?;
        if let Some(partials) = &partials {
            gpu.encode(
                &mut encoder,
                "wgxtb_grid_reduce_main",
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
                "wgxtb backward readback",
            )?
            .finish(|slices| unpack(slices[0], len))
    }
}
