//! Resident wgxtb electronic calculations on the existing gxtb WebGPU runtime.
//! Double-single arithmetic preserves small matched-energy differences.
//! The default zero-field solve retains WB97M-V, VV10, orbital optimization,
//! RCCSD(T) and density corrections on device. Geometry/native-anchor preparation
//! precedes the graph; integer checkpoints and final results use shared readback.

use super::*;

pub use algebra::float_float::Ds;

// Matched by the split-K branch in wgxtb_matmul_main.
const GRID_CONTRACTION_CHUNK: usize = 512;
const UPLOAD_BATCH_BYTES: usize = 1024 * 1024;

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
    algebra::float_float::try_pack_f64_words(values)
        .map_err(|_| invalid("input exceeds finite double-single range"))
}

fn upload_ds(context: &WebGpuContext, label: &str, values: &[f64]) -> Result<wgpu::Buffer> {
    if values.is_empty() {
        return context.create_storage(label, &[[0.0f32; 2]]);
    }
    if values.len() <= 8192 {
        return context.create_storage(label, &pack(values)?);
    }
    let bytes = values
        .len()
        .checked_mul(size_of::<Ds>())
        .ok_or_else(|| invalid("buffer size overflow"))?;
    let buffer = context.allocate_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    context.telemetry.record_initialization(bytes);
    const CHUNK_LEN: usize = UPLOAD_BATCH_BYTES / size_of::<Ds>();
    let mut staging = Vec::with_capacity(CHUNK_LEN.min(values.len()));
    let mut offset = 0u64;
    for chunk in values.chunks(CHUNK_LEN) {
        let bytes = chunk.len() * size_of::<Ds>();
        algebra::float_float::try_pack_f64_words_into(chunk, &mut staging)
            .map_err(|_| invalid("input exceeds finite double-single range"))?;
        context
            .queue
            .write_buffer(&buffer, offset, bytemuck::cast_slice(&staging));
        context.queue.submit([]);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = context.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }
        offset += bytes as u64;
    }
    Ok(buffer)
}

fn upload_ao_grid(
    context: &WebGpuContext,
    ao_grid: &crate::xtb::wgxtb::AoGridEvaluation,
) -> Result<(wgpu::Buffer, wgpu::Buffer)> {
    let mut meta = vec![0u32; 1 + 4 * ao_grid.nao];
    let nshells = ao_grid.shells.len();
    let nprims: usize = ao_grid.shells.iter().map(|s| s.exponents.len()).sum();
    let mut params_f64 = Vec::with_capacity(4 * nshells + 2 * nprims + 3 * ao_grid.ngrids);
    for sh in ao_grid.shells.iter() {
        let min_exp = sh.exponents.iter().copied().fold(f64::INFINITY, f64::min);
        params_f64.extend_from_slice(&[sh.center[0], sh.center[1], sh.center[2], min_exp]);
    }
    for (sh_idx, sh) in ao_grid.shells.iter().enumerate() {
        let prim_base = params_f64.len() as u32;
        for (&alpha, &coeff) in sh.exponents.iter().zip(&sh.coefficients) {
            params_f64.extend_from_slice(&[alpha, coeff]);
        }
        for (comp_idx, &[lx, ly, lz]) in sh.components.iter().enumerate() {
            let ao = sh.ao_offset + comp_idx;
            let base = 1 + 4 * ao;
            meta[base] = sh_idx as u32;
            meta[base + 1] = prim_base;
            meta[base + 2] = sh.exponents.len() as u32;
            meta[base + 3] = (lx as u32) | ((ly as u32) << 8) | ((lz as u32) << 16);
        }
    }
    meta[0] = params_f64.len() as u32;
    for &[px, py, pz] in ao_grid.coords.iter() {
        params_f64.extend_from_slice(&[px, py, pz]);
    }
    let ao_meta = context.create_storage("wgxtb AO meta", &meta)?;
    let ao_params = upload_ds(context, "wgxtb AO params", &params_f64)?;
    Ok((ao_meta, ao_params))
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

fn upload_f32_as_ds(context: &WebGpuContext, label: &str, values: &[f32]) -> Result<wgpu::Buffer> {
    let len = values.len().max(1);
    let bytes = len
        .checked_mul(size_of::<Ds>())
        .ok_or_else(|| invalid("buffer size overflow"))?;
    let buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    context.telemetry.record_initialization(bytes);
    if values.is_empty() {
        return Ok(buffer);
    }
    const CHUNK_LEN: usize = UPLOAD_BATCH_BYTES / size_of::<Ds>();
    let mut staging = Vec::with_capacity(CHUNK_LEN.min(values.len()));
    let mut offset = 0u64;
    for chunk in values.chunks(CHUNK_LEN) {
        let bytes = chunk.len() * size_of::<Ds>();
        staging.clear();
        for &value in chunk {
            if !value.is_finite() {
                return Err(invalid("input exceeds finite double-single range"));
            }
            staging.push([value, 0.0]);
        }
        context
            .queue
            .write_buffer(&buffer, offset, bytemuck::cast_slice(&staging));
        context.queue.submit([]);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = context.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }
        offset += bytes as u64;
    }
    Ok(buffer)
}

pub(crate) struct GpuRiOperator {
    pub(crate) n_sig: usize,
    pub(crate) naux_full: usize,
    pub(crate) naux_lr: usize,
    pub(crate) ri_meta: wgpu::Buffer,
    pub(crate) b_full: wgpu::Buffer,
    pub(crate) b_lr: wgpu::Buffer,
    pub(crate) p_sig: wgpu::Buffer,
    pub(crate) v_aux: wgpu::Buffer,
    pub(crate) j_sig: wgpu::Buffer,
    pub(crate) zero_n2: wgpu::Buffer,
}

impl Drop for GpuRiOperator {
    fn drop(&mut self) {
        self.ri_meta.destroy();
        self.b_full.destroy();
        self.b_lr.destroy();
        self.p_sig.destroy();
        self.v_aux.destroy();
        self.j_sig.destroy();
        self.zero_n2.destroy();
    }
}

fn upload_ri_operator(
    context: &WebGpuContext,
    ri: &mut std::sync::Arc<crate::xtb::wgxtb::RiOperator>,
) -> Result<GpuRiOperator> {
    let n = ri.n;
    let npairs = n * (n + 1) / 2;
    let n_sig = ri.sig_pairs.len();
    let naux_full = ri.naux_full;
    let naux_lr = ri.naux_lr;

    let mut adj: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
    for (s, pair) in ri.sig_pairs.iter().enumerate() {
        let mu = pair.mu as usize;
        let nu = pair.nu as usize;
        adj[mu].push((nu as u32, s as u32));
        if mu != nu {
            adj[nu].push((mu as u32, s as u32));
        }
    }
    let pairs_off = 4usize;
    let map_off = pairs_off + 2 * n_sig;
    let csr_row_off = map_off + npairs;
    let nnz: usize = adj.iter().map(|v| v.len()).sum();
    let mut meta = Vec::with_capacity(csr_row_off + (n + 1) + 2 * nnz);
    meta.push(n_sig as u32);
    meta.push(pairs_off as u32);
    meta.push(map_off as u32);
    meta.push(csr_row_off as u32);
    for pair in &ri.sig_pairs {
        meta.push((pair.mu as u32) | ((pair.nu as u32) << 16));
        meta.push(pair.packed_idx);
    }
    meta.extend_from_slice(&ri.pair_to_sig);
    let mut cur = 0u32;
    for list in &adj {
        meta.push(cur);
        cur += list.len() as u32;
    }
    meta.push(cur);
    for list in &adj {
        for &(nu, s) in list {
            meta.push(nu);
            meta.push(s);
        }
    }
    let ri_meta = context.create_storage("wgxtb RI meta", &meta)?;
    drop(meta);
    drop(adj);
    let b_full = upload_ds(context, "wgxtb RI B_full", &ri.b_full)?;
    let b_lr = upload_ds(context, "wgxtb RI B_lr", &ri.b_lr)?;
    let p_sig = context.create_output::<Ds>("wgxtb RI p_sig", n_sig.max(1))?;
    let v_aux = context.create_output::<Ds>("wgxtb RI v_aux", naux_full.max(naux_lr).max(1))?;
    let j_sig = context.create_output::<Ds>("wgxtb RI j_sig", n_sig.max(1))?;
    let zero_n2 = upload_f32_as_ds(context, "wgxtb RI zero n^2", &vec![0.0_f32; (n * n).max(1)])?;
    Ok(GpuRiOperator {
        n_sig,
        naux_full,
        naux_lr,
        ri_meta,
        b_full,
        b_lr,
        p_sig,
        v_aux,
        j_sig,
        zero_n2,
    })
}

/// Immutable geometry buffers; each evaluation owns its transient orbital buffers.
pub(crate) struct WgxtbGpu {
    density_snapshot: Mutex<Option<crate::fields::ResidentDensity>>,
    arithmetic: wgpu::Buffer,
    ao_meta: wgpu::Buffer,
    ao_params: wgpu::Buffer,
    g_kernel: wgpu::Buffer,
    ao_eri: Option<wgpu::Buffer>,
    eri_source: Option<std::sync::Arc<crate::xtb::wgxtb::EriSource>>,
    pub(crate) ri: Option<GpuRiOperator>,
    wb97mv_constants: wgpu::Buffer,
    n: usize,
    grids: usize,
    pairs: usize,
    quartets: usize,
    context: WebGpuContext,
}

impl Drop for WgxtbGpu {
    fn drop(&mut self) {
        self.ao_meta.destroy();
        self.ao_params.destroy();
        self.g_kernel.destroy();
        if let Some(ao_eri) = &self.ao_eri {
            ao_eri.destroy();
        }
        self.wb97mv_constants.destroy();
    }
}

impl Drop for WgxtbGridEvaluation<'_> {
    fn drop(&mut self) {
        self.val_grad_tile.destroy();
        self.mo.destroy();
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
    val_grad_tile: wgpu::Buffer,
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
        ri_host: &mut std::sync::Arc<crate::xtb::wgxtb::RiOperator>,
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
            .unwrap_or(1);
        let rows = grids
            .checked_mul(4)
            .ok_or_else(|| invalid("grid size overflow"))?;
        let context = WebGpuContext::request_blocking()?;
        Self::check_len(&context, rows, n)?;
        if ao_grid.nao != n || ao_grid.ngrids != grids || ri_host.n != n || ri_host.is_empty() {
            return Err(invalid("geometry buffer shape mismatch"));
        }
        Self::check_len(&context, grids, 6)?;
        let arithmetic = context.create_uniform("wgxtb double-single arithmetic", &[0u32; 4]);
        if let Some(p) = progress {
            p.stage("upload-grid", 0, 1);
        }
        let (ao_meta, ao_params) = upload_ao_grid(&context, ao_grid)?;
        if let Some(p) = progress {
            p.stage("upload-grid", 1, 1);
            p.stage("upload-kernel", 0, 1);
        }
        let ri = upload_ri_operator(&context, ri_host)?;
        let g_kernel = upload_ds(&context, "wgxtb dummy kernel", &[0.0])?;
        if let Some(p) = progress {
            p.stage("upload-kernel", 1, 1);
        }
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
            density_snapshot: Mutex::new(None),
            arithmetic,
            wb97mv_constants,
            ao_meta,
            ao_params,
            g_kernel,
            ao_eri: None,
            eri_source: None,
            ri: Some(ri),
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
        let ao_meta = context.create_storage("wgxtb AO meta", &[0xffff_ffffu32])?;
        let ao_params = upload_ds(&context, "wgxtb AO grid", val_grad)?;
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
            density_snapshot: Mutex::new(None),
            arithmetic,
            wb97mv_constants,
            ao_meta,
            ao_params,
            g_kernel,
            ao_eri: None,
            eri_source: None,
            ri: None,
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

    pub(crate) fn density_snapshot(&self) -> Option<crate::fields::ResidentDensity> {
        self.density_snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn clear_density_snapshot(&self) {
        self.density_snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
    }

    pub(crate) fn upload_density(
        &self,
        density: &ndarray::Array2<f64>,
    ) -> Result<crate::fields::ResidentDensity> {
        if density.dim() != (self.n, self.n) {
            return Err(invalid("corrected density dimensions differ"));
        }
        let words = pack(
            density
                .as_slice()
                .ok_or_else(|| invalid("corrected density is not contiguous"))?,
        )?;
        // The analysis allocator imports this accepted matrix with a device copy.
        let matrix = self
            .context
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("host-produced corrected density"),
                contents: bytemuck::cast_slice(&words),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        Ok(crate::fields::ResidentDensity {
            device: self.context.device.clone(),
            queue: self.context.queue.clone(),
            adapter: self.context.adapter_info.clone(),
            device_local_bytes: self.context.device_local_bytes(),
            matrices: vec![matrix],
            nao: self.n,
            interleaved: true,
        })
    }

    #[cfg(test)]
    pub(crate) fn execution_telemetry(&self) -> WebGpuTelemetrySnapshot {
        self.context.telemetry_snapshot()
    }

    pub(super) fn encode_ao_tile(
        &self,
        encoder: &mut impl CommandSink,
        point_offset: usize,
        tile_points: usize,
        val_grad_tile: &wgpu::Buffer,
    ) -> Result<()> {
        let shape = [
            to_u32(self.n, "AO count")?,
            to_u32(tile_points, "tile grid count")?,
            to_u32(point_offset, "tile grid offset")?,
            0,
        ];
        let groups = (self.n * tile_points).div_ceil(64) as u32;
        if groups > self.context.limits().max_compute_workgroups_per_dimension {
            return Err(invalid("AO tile dispatch exceeds device workgroup limits"));
        }
        let tile_params = self.context.create_uniform("wgxtb AO tile shape", &shape);
        encoder.dispatch(
            &self.context,
            find_kernel("wgxtb_ao_tile_main")?,
            &[
                (0, &tile_params),
                (1, &self.ao_params),
                (6, val_grad_tile),
                (9, &self.ao_meta),
            ],
            [groups, 1, 1],
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_ri_fock_1e2e<E: CommandSink>(
        &self,
        encoder: &mut E,
        ri: &GpuRiOperator,
        occupied: &wgpu::Buffer,
        nocc: usize,
        p_packed: &wgpu::Buffer,
        geometry: &wgpu::Buffer,
        perturbation: &wgpu::Buffer,
        x_tile_scratch: &wgpu::Buffer,
        aux_tile: usize,
        fock_out: &wgpu::Buffer,
        rounding_mask: u32,
    ) -> Result<()> {
        let n = self.n;
        let n_sig = ri.n_sig;
        if n_sig > 0 && ri.naux_full > 0 {
            let gather_params = self.context.create_uniform(
                "wgxtb RI gather params",
                &[n_sig as u32, 0, 0, rounding_mask],
            );
            encoder.dispatch(
                &self.context,
                find_kernel("wgxtb_ri_gather_density_main")?,
                &[
                    (0, &gather_params),
                    (1, p_packed),
                    (6, &ri.p_sig),
                    (9, &ri.ri_meta),
                ],
                [(n_sig.div_ceil(64)) as u32, 1, 1],
            );
            self.encode(
                encoder,
                "wgxtb_matmul_main",
                [ri.naux_full, 1, n_sig, 1],
                &ri.b_full,
                Some(&ri.p_sig),
                &ri.v_aux,
            )?;
            self.encode(
                encoder,
                "wgxtb_matmul_main",
                [n_sig, 1, ri.naux_full, 0],
                &ri.b_full,
                Some(&ri.v_aux),
                &ri.j_sig,
            )?;
        }
        let init_params = self.context.create_uniform(
            "wgxtb RI fock init params",
            &[n as u32, 0, 0, rounding_mask],
        );
        encoder.dispatch(
            &self.context,
            find_kernel("wgxtb_ri_fock_init_main")?,
            &[
                (0, &init_params),
                (1, &ri.j_sig),
                (2, perturbation),
                (5, geometry),
                (6, fock_out),
                (9, &ri.ri_meta),
            ],
            [((n * n).div_ceil(64)) as u32, 1, 1],
        );

        let encode_k =
            |encoder: &mut E, b_mat: &wgpu::Buffer, naux: usize, scale_flag: usize| -> Result<()> {
                if nocc == 0 || naux == 0 || n_sig == 0 {
                    return Ok(());
                }
                let tile = aux_tile.max(1).min(naux);
                for a0 in (0..naux).step_by(tile) {
                    let alen = (a0 + tile).min(naux) - a0;
                    let ncols = nocc * alen;
                    let total = n * ncols;
                    let groups = total.div_ceil(64) as u32;
                    if groups > self.context.limits().max_compute_workgroups_per_dimension {
                        return Err(invalid(
                            "RI-K tile dispatch exceeds device workgroup limits",
                        ));
                    }
                    let x_params = self.context.create_uniform(
                        "wgxtb RI X tile params",
                        &[
                            (n as u32) | ((nocc as u32) << 16),
                            naux as u32,
                            (a0 as u32) | ((alen as u32) << 16),
                            rounding_mask,
                        ],
                    );
                    encoder.dispatch(
                        &self.context,
                        find_kernel("wgxtb_ri_build_x_tile_main")?,
                        &[
                            (0, &x_params),
                            (1, occupied),
                            (2, b_mat),
                            (6, x_tile_scratch),
                            (9, &ri.ri_meta),
                        ],
                        [groups, 1, 1],
                    );
                    self.encode(
                        encoder,
                        "wgxtb_matmul_main",
                        [n, n, ncols, 2 | 32 | scale_flag],
                        x_tile_scratch,
                        Some(x_tile_scratch),
                        fock_out,
                    )?;
                }
                Ok(())
            };

        encode_k(encoder, &ri.b_full, ri.naux_full, 128)?;
        encode_k(encoder, &ri.b_lr, ri.naux_lr, 256)?;
        Ok(())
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
        } else if entry == "wgxtb_matmul_main"
            && shape[3] & 3 == 1
            && shape[3] & 16 == 0
            && shape[0] <= 4
        {
            let chunks = if shape[3] & 4 != 0 {
                div_ceil(shape[2], GRID_CONTRACTION_CHUNK as u32)
            } else {
                1
            };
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
        let vg_len = Self::check_len(&self.context, 4 * self.grids, self.n)?;
        let mo_len = Self::check_len(&self.context, 4 * self.grids, occupied)?;
        let c = self
            .context
            .create_storage("wgxtb occupied orbitals", &pack(c)?)?;
        let p = self
            .context
            .create_storage("wgxtb packed density", &pack(density)?)?;
        let val_grad_tile = self
            .context
            .create_output::<Ds>("wgxtb AO grid tile", vg_len)?;
        let mo = self
            .context
            .create_output::<Ds>("wgxtb grid orbitals", mo_len)?;
        let moments = self
            .context
            .create_output::<Ds>("wgxtb grid moments", 6 * self.grids)?;
        let fock_len = if self.ri.is_some() {
            self.n * self.n
        } else {
            self.pairs
        };
        let fock = self
            .context
            .create_output::<Ds>("wgxtb packed Fock", fock_len)?;
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgxtb forward contractions"),
                });
        if let Some(ri) = &self.ri {
            let aux_tile = (4 * self.grids / occupied.max(1)).clamp(1, 64);
            self.encode_ri_fock_1e2e(
                &mut encoder,
                ri,
                &c,
                occupied,
                &p,
                &ri.zero_n2,
                &ri.zero_n2,
                &val_grad_tile,
                aux_tile,
                &fock,
                0,
            )?;
        } else {
            self.encode(
                &mut encoder,
                "wgxtb_matmul_main",
                [self.pairs, 1, self.pairs, 16],
                &self.g_kernel,
                Some(&p),
                &fock,
            )?;
        }
        self.encode_ao_tile(&mut encoder, 0, self.grids, &val_grad_tile)?;
        self.encode(
            &mut encoder,
            "wgxtb_matmul_main",
            [4 * self.grids, occupied, self.n, 2],
            &val_grad_tile,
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
        let n = self.n;
        let pairs = self.pairs;
        let has_ri = self.ri.is_some();
        let readback = self
            .context
            .begin_readback_many(
                encoder,
                &[
                    (&moments, 6 * self.grids * size_of::<Ds>()),
                    (&fock, fock_len * size_of::<Ds>()),
                ],
                "wgxtb forward readback",
            )?
            .finish(|slices| {
                let moments = unpack(slices[0], 6 * self.grids)?;
                let raw_fock = unpack(slices[1], fock_len)?;
                let packed_fock = if has_ri {
                    let mut packed = Vec::with_capacity(pairs);
                    for i in 0..n {
                        for j in 0..=i {
                            packed.push(raw_fock[i * n + j]);
                        }
                    }
                    packed
                } else {
                    raw_fock
                };
                Ok((moments, packed_fock))
            });
        c.destroy();
        p.destroy();
        moments.destroy();
        fock.destroy();
        let (moments, packed_fock) = readback?;
        Ok(WgxtbGridEvaluation {
            gpu: self,
            val_grad_tile,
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
            Some(&self.val_grad_tile),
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
        let out = gpu
            .context
            .begin_readback_many(
                encoder,
                &[(&action, len * size_of::<Ds>())],
                "wgxtb backward readback",
            )?
            .finish(|slices| unpack(slices[0], len));
        factors.destroy();
        action.destroy();
        if let Some(partials) = &partials {
            partials.destroy();
        }
        out
    }
}
