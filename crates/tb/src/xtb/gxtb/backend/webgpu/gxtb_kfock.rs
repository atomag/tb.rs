use super::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct KfockParamsGpu {
    n: u32,
    shell_count: u32,
    atom_count: u32,
    nspin: u32,
    spin_scale: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct KfockScalarParamsGpu {
    n: u32,
    shell_count: u32,
    max_local_shells: u32,
    nspin: u32,
    spin_scale: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq)]
pub(crate) struct GxtbKfockShellMetaF32 {
    pub(crate) owner_local: [u32; 2],
    pub(crate) ao_range: [u32; 2],
    pub(crate) angular_pad: [u32; 2],
    pub(crate) reserved: [u32; 2],
}

#[cfg(all(test, not(target_arch = "wasm32")))]
fn validate_square_inputs(left: &[f32], right: &[f32], n: usize) -> Result<usize> {
    let square = n.checked_mul(n).ok_or_else(|| {
        Error::InvalidInput("WebGPU square-matmul shape overflows usize".to_string())
    })?;
    if n == 0
        || left.len() != square
        || right.len() != square
        || !left.iter().chain(right).all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "WebGPU square matmul requires finite equally-sized square matrices".to_string(),
        ));
    }
    Ok(square)
}

#[inline]
fn square_matmul_entry_for_dimension(n: usize) -> &'static str {
    match n {
        0..=96 => "square_matmul_tiled_16x16_main",
        97..=256 => "square_matmul_tiled_16x8_main",
        _ => "square_matmul_tiled_main",
    }
}

fn square_params(n: usize) -> Result<MatrixParamsGpu> {
    Ok(MatrixParamsGpu {
        n: to_u32(n, "square-matmul dimension")?,
        m: to_u32(n, "square-matmul dimension")?,
        inner: 0,
        cols: 0,
        diagonal_floor: 0.0,
        reserved0: 0.0,
        reserved1: 0.0,
        reserved2: 0.0,
    })
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum KfockPairBase<'a> {
    Host(&'a [[f32;2]]),
    Device(&'a wgpu::Buffer),
    Molecular {
        numbers: &'a [usize],
        basis: &'a crate::basis::BasisSet,
        positions: &'a wgpu::Buffer,
        status: &'a wgpu::Buffer,
    },
}

impl<'a> KfockPairBase<'a> {
    pub(crate) fn molecular(
        model: &'a crate::xtb::gxtb::Model,
        prepared: &'a crate::xtb::gxtb::PreparedSystem,
    ) -> Result<Self> {
        let geometry = prepared.device_one_electron.as_ref()
            .and_then(|owner| owner.periodic_geometry.as_deref())
            .filter(|g| g.finite_ranges.is_some() && g.gamma.is_none())
            .ok_or_else(|| Error::InvalidInput("missing isolated exchange geometry".into()))?;
        Ok(Self::Molecular {
            numbers: model.atomic_numbers(),
            basis: &prepared.acp_basis,
            positions: &geometry.data,
            status: &geometry.descriptors.status,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GxtbKfockResidentCoefficientInputF32<'a> {
    pub(crate) pair_base_sp: KfockPairBase<'a>,
    pub(crate) pair_prefactor: &'a [f32],
    pub(crate) ao_shell: &'a [u32],
    pub(crate) ao_coefficients: &'a [[f32; 2]],
    pub(crate) charge_derivative: &'a [f32],
    pub(crate) rotational_derivative: &'a [f32],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct KfockCoefficientParamsGpu {
    n: u32,
    shell_count: u32,
    reserved0: u32,
    reserved1: u32,
}

struct KfockResidentPass {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    workgroups: [u32; 3],
}

pub(super) struct GxtbKfockCoefficientResident {
    pub(super) molecular: Option<MolecularExchange>,
    _params: wgpu::Buffer,
    _pair_base_sp: wgpu::Buffer,
    _pair_prefactor: wgpu::Buffer,
    _shell_coefficients: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    workgroups: [u32; 3],
}

pub(super) struct MolecularExchange {
    pub(super) atoms: wgpu::Buffer,
    pub(super) shells: wgpu::Buffer,
    pub(super) positions: wgpu::Buffer,
    pub(super) pairs: wgpu::Buffer,
    pub(super) nat: usize,
    setup: super::gxtb_resident_response::Step,
}

// Energy pass indices are recorded when the resident graph is built.
pub(super) struct GxtbKfockResident {
    pub(super) n: usize,
    pub(super) shell_count: usize,
    max_local_shells: usize,
    _params: wgpu::Buffer,
    _params_accumulate: Option<wgpu::Buffer>,
    _scalar_params: wgpu::Buffer,
    _scalar_params_accumulate: Option<wgpu::Buffer>,
    _matrix_params: wgpu::Buffer,
    density: wgpu::Buffer,
    _density_beta: Option<wgpu::Buffer>,
    _overlap: wgpu::Buffer,
    _overlap_tiles: wgpu::Buffer,
    _overlap_counts: wgpu::Buffer,
    pub(super) invariant_scale: wgpu::Buffer,
    // Response kernels borrow the accepted coefficient generation directly.
    pub(super) shell_scales: wgpu::Buffer,
    pub(super) shell_metadata: wgpu::Buffer,
    #[cfg(test)]
    _shell_meta: wgpu::Buffer,
    #[cfg(test)]
    _atom_shells: wgpu::Buffer,
    #[cfg(test)]
    _source_shells: wgpu::Buffer,
    charge_derivative: wgpu::Buffer,
    rotational_derivative: wgpu::Buffer,
    pub(super) ao_to_shell: wgpu::Buffer,
    _density_overlap: wgpu::Buffer,
    _overlap_density_overlap: wgpu::Buffer,
    _product_source: wgpu::Buffer,
    _overlap_density_terms: wgpu::Buffer,
    _sandwiched_density_terms: wgpu::Buffer,
    _onsite_vectors: wgpu::Buffer,
    _overlap_product_source: wgpu::Buffer,
    _source_accumulator: wgpu::Buffer,
    _source_overlap: wgpu::Buffer,
    pub(super) raw_fock: wgpu::Buffer,
    pub(super) raw_fock_beta: Option<wgpu::Buffer>,
    pub(super) scalar_response: wgpu::Buffer,
    pub(super) energy: wgpu::Buffer,
    pub(super) combined_fock: wgpu::Buffer,
    pub(super) combined_fock_beta: Option<wgpu::Buffer>,
    passes: Vec<KfockResidentPass>,
    zero_density_passes: Vec<KfockResidentPass>,
    energy_pass: usize,
    beta_energy_pass: Option<usize>,
}

// The prepared geometry owns both parts; every spin and SCF graph reuses them.
#[derive(Clone)]
pub(super) struct KfockOverlapSupport {
    tiles: wgpu::Buffer,
    counts: wgpu::Buffer,
}

pub(super) fn kfock_overlap_support(
    context: &WebGpuContext,
    n: usize,
    packed: &[u32],
) -> Result<KfockOverlapSupport> {
    let counts = kfock_overlap_counts(packed, n)?;
    Ok(KfockOverlapSupport {
        tiles: context.create_storage("resident KFOCK overlap support", packed)?,
        counts: context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("resident KFOCK overlap counts"),
            contents: bytemuck::cast_slice(&counts),
            usage: wgpu::BufferUsages::UNIFORM,
        }),
    })
}

fn kfock_overlap_counts(packed: &[u32], n: usize) -> Result<Vec<u32>> {
    let square = n.checked_mul(n).ok_or_else(|| {
        Error::InvalidInput("resident KFOCK AO-square extent overflows usize".into())
    })?;
    // Existing AO indexing requires N² to fit u32: at most 4,096 tiles.
    // Each word packs column/row counts and tail flags in separate 16-bit fields.
    to_u32(square, "resident KFOCK AO-square")?;
    let tiles = n.div_ceil(16);
    let mut counts = vec![0u32; 4096];
    for orientation in 0..2 {
        for outer in 0..tiles {
            let offset = orientation * 2 * tiles + 2 * outer;
            let begin = packed[offset];
            let end = packed[offset + 1];
            let tail = n % 16 != 0 && begin < end
                && packed[end as usize - 1] >> 12 == tiles as u32;
            let total: u32 = packed[begin as usize..end as usize].iter()
                .map(|&run| (run >> 12) - (run & 0xfff)).sum();
            let complete = total - u32::from(tail);
            counts[outer] |= (complete | (u32::from(tail) << 13)) << (16 * orientation);
        }
    }
    Ok(counts)
}

// Every overlap product uses the same exact-support directory. Column and row
// descriptors are distinct, including for diagnostic nonsymmetric overlaps.

// The integral producer leaves every absent tile exactly zero. Consume its
// directory directly; no temporary mask, density scan, or selection is needed.
pub(super) fn kfock_sparse_integral_tiles(
    integral: &super::gxtb_prepared::integral_tiles::IntegralTiles,
) -> Result<Vec<u32>> {
    kfock_pack_overlap_tiles(integral.n,
        |row, col| integral.offsets[row * integral.tiles_per_row + col] != 0)
}

pub(super) fn kfock_full_overlap_tiles(n: usize) -> Result<Vec<u32>> {
    let tiles = n.div_ceil(16);
    if tiles == 0 { return Ok(Vec::new()); }
    if tiles > 4096 {
        return Err(Error::InvalidInput("KFOCK run extent exceeds AO indexing capacity".into()));
    }
    let start = to_u32(4 * tiles, "KFOCK full tile list start")?;
    let end = start + 1;
    let mut packed = Vec::with_capacity(4 * tiles + 1);
    for _ in 0..2 * tiles {
        packed.extend_from_slice(&[start, end]);
    }
    packed.push((tiles as u32) << 12);
    Ok(packed)
}

fn kfock_pack_overlap_tiles(n: usize, active: impl Fn(usize, usize) -> bool) -> Result<Vec<u32>> {
    let tiles = n.div_ceil(16);
    if tiles > 4096 {
        return Err(Error::InvalidInput("KFOCK run extent exceeds AO indexing capacity".into()));
    }
    // Each payload word packs a maximal run: first12 bits, exclusive end13 bits.
    // Adjacent equal supports reuse their list; dense support needs one run.
    let mut packed = Vec::with_capacity(6 * tiles);
    packed.resize(4 * tiles, 0u32);
    let mut previous: Option<(usize, usize)> = None;
    for orientation in 0..2 {
        for outer in 0..tiles {
            let start = packed.len();
            let mut run_start = None;
            for inner in 0..tiles {
                let (row, col) = if orientation == 0 { (inner, outer) } else { (outer, inner) };
                if active(row, col) {
                    if run_start.is_none() { run_start = Some(inner); }
                } else if let Some(first) = run_start.take() {
                    packed.push(first as u32 | ((inner as u32) << 12));
                }
            }
            if let Some(first) = run_start {
                packed.push(first as u32 | ((tiles as u32) << 12));
            }
            let end = packed.len();
            let span = if let Some((old_start, old_end)) = previous {
                if packed[old_start..old_end] == packed[start..end] {
                    packed.truncate(start);
                    (old_start, old_end)
                } else { (start, end) }
            } else { (start, end) };
            let offset = orientation * 2 * tiles + 2 * outer;
            packed[offset] = to_u32(span.0, "KFOCK tile list start")?;
            packed[offset + 1] = to_u32(span.1, "KFOCK tile list end")?;
            previous = Some(span);
        }
    }
    Ok(packed)
}

fn resident_bind_group(
    context: &WebGpuContext,
    label: &'static str,
    pipeline: &wgpu::ComputePipeline,
    bindings: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let layout = pipeline.get_bind_group_layout(0);
    let entries = bindings
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect::<Vec<_>>();
    context
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &layout,
            entries: &entries,
        })
}

fn resident_kfock_pass(
    context: &WebGpuContext,
    entry_point: &'static str,
    bindings: &[(u32, &wgpu::Buffer)],
    workgroups: [u32; 3],
) -> Result<KfockResidentPass> {
    let pipeline = context.pipeline(find_kernel(entry_point)?);
    let bind_group = resident_bind_group(context, entry_point, &pipeline, bindings);
    Ok(KfockResidentPass {
        pipeline,
        bind_group,
        workgroups,
    })
}

impl GxtbKfockCoefficientResident {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        context: &WebGpuContext,
        shell_state: &wgpu::Buffer,
        invariant_scale: &wgpu::Buffer,
        shell_scales: &wgpu::Buffer,
        input: GxtbKfockResidentCoefficientInputF32<'_>,
        n: usize,
        shell_count: usize,
    ) -> Result<Self> {
        let shell_square = shell_count.checked_mul(shell_count).ok_or_else(|| {
            Error::InvalidInput("resident KFOCK coefficient shell-square overflows usize".into())
        })?;
        if n == 0
            || shell_count == 0
            || match input.pair_base_sp {
                KfockPairBase::Host(values)=>values.len()!=shell_square||values.iter().flatten().any(|v|!v.is_finite()),
                KfockPairBase::Device(buffer)=>buffer.size()!=8*shell_square as u64||!buffer.usage().contains(wgpu::BufferUsages::STORAGE),
                KfockPairBase::Molecular { .. } => true,
            }
            || input.pair_prefactor.len() != shell_square
            || input.ao_shell.len() != n
            || input.ao_coefficients.len() != n
            || input
                .ao_shell
                .iter()
                .any(|&shell| shell as usize >= shell_count)
            || !input.pair_prefactor.iter()
                .chain(input.ao_coefficients.iter().flatten())
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "resident KFOCK coefficient inputs are inconsistent or non-finite".to_string(),
            ));
        }
        let params = KfockCoefficientParamsGpu {
            n: to_u32(n, "resident KFOCK coefficient AO dimension")?,
            shell_count: to_u32(shell_count, "resident KFOCK coefficient shell dimension")?,
            reserved0: 0,
            reserved1: 0,
        };
        let mut shell_coefficients = vec![[f32::NAN; 2]; shell_count];
        for (&shell, &values) in input.ao_shell.iter().zip(input.ao_coefficients) {
            let entry = &mut shell_coefficients[shell as usize];
            if entry[0].is_finite() && *entry != values {
                return Err(Error::InvalidInput("KFOCK coefficients differ within a shell".into()));
            }
            *entry = values;
        }
        if shell_coefficients.iter().any(|entry| !entry[0].is_finite()) {
            return Err(Error::InvalidInput("KFOCK coefficient shell has no AOs".into()));
        }
        let params_buffer = context.create_uniform("resident KFOCK coefficient params", &params);
        let pair_base_sp=match input.pair_base_sp {
            KfockPairBase::Host(values)=>context.create_storage("resident KFOCK coefficient pair base/SP",values)?,
            KfockPairBase::Device(buffer)=>buffer.clone(),
            KfockPairBase::Molecular { .. } => unreachable!("validated bulk or host pair base"),
        };
        let pair_prefactor = context.create_geometry_static_storage_with(
            "resident KFOCK coefficient pair prefactor",
            bytemuck::cast_slice(input.pair_prefactor),
            input.pair_prefactor.len(),
            || Ok(input.pair_prefactor.to_vec()),
        )?;
        let shell_coefficients =
            context.create_storage("resident KFOCK shell coefficients", &shell_coefficients)?;
        let pipeline = context.pipeline(find_kernel("gxtb_kfock_coefficients_resident_main")?);
        let bind_group = resident_bind_group(
            context,
            "resident KFOCK coefficient regeneration",
            &pipeline,
            &[
                (0, &params_buffer),
                (1, shell_state),
                (2, &pair_base_sp),
                (3, &pair_prefactor),
                (4, &shell_coefficients),
                (5, invariant_scale),
                (6, shell_scales),
            ],
        );
        Ok(Self {
            molecular: None,
            _params: params_buffer,
            _pair_base_sp: pair_base_sp,
            _pair_prefactor: pair_prefactor,
            _shell_coefficients: shell_coefficients,
            pipeline,
            bind_group,
            workgroups: linear_workgroups_2d(div_ceil(
                to_u32(shell_square, "resident KFOCK coefficient shell-square")?,
                64,
            )),
        })
    }

    /// Record once per geometry before the initial Fock and the status copy.
    pub(super) fn encode_geometry(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        if let Some(molecule) = &self.molecular {
            molecule.setup.encode(context, encoder);
        }
    }

    pub(super) fn append_dispatches(&self, target: &mut Vec<ResidentDispatchIndirectArgs>) {
        target.push(self.workgroups.into());
    }

    pub(super) fn encode_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        cursor.dispatch(pass, self.workgroups);
        context.telemetry.record_dispatch();
    }

    pub(super) fn encode_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident KFOCK coefficient regeneration"),
            ..Default::default()
        });
        self.encode_in_pass_with_cursor(context, &mut pass, cursor);
    }
}

impl GxtbKfockResident {

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_with_spin_buffers(
        context: &WebGpuContext,
        base_fock: &wgpu::Buffer,
        beta_base_fock: Option<&wgpu::Buffer>,
        density: &wgpu::Buffer,
        density_beta: Option<&wgpu::Buffer>,
        overlap: &wgpu::Buffer,
        shell_meta_values: &[GxtbKfockShellMetaF32],
        ao_to_shell_values: &[u32],
        atom_count: usize,
        max_local_shells: usize,
        n: usize,
        pair_prefactor: Option<&[f32]>,
        overlap_support: KfockOverlapSupport,
    ) -> Result<Self> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("resident KFOCK AO-square extent overflows usize".to_string())
        })?;
        let shell_count = shell_meta_values.len();
        let derivative_len = max_local_shells
            .checked_mul(max_local_shells)
            .and_then(|value| value.checked_mul(shell_count))
            .ok_or_else(|| {
                Error::InvalidInput("resident KFOCK derivative extent overflows usize".to_string())
            })?;
        let rotational_len = max_local_shells.checked_mul(shell_count).ok_or_else(|| {
            Error::InvalidInput(
                "resident KFOCK rotational derivative extent overflows usize".to_string(),
            )
        })?;
        let nspin = if density_beta.is_some() { 2 } else { 1 };
        if n == 0
            || atom_count == 0
            || shell_count == 0
            || max_local_shells == 0
            || overlap.size() != (square * size_of::<f32>()) as u64
            || density.size() != (square * size_of::<f32>()) as u64
            || base_fock.size() != (square * size_of::<f32>()) as u64
            || beta_base_fock.is_some() != density_beta.is_some()
            || beta_base_fock
                .is_some_and(|buf| buf.size() != (square * size_of::<f32>()) as u64)
            || density_beta
                .is_some_and(|buf| buf.size() != (square * size_of::<f32>()) as u64)
            || ao_to_shell_values.len() != n
            || ao_to_shell_values
                .iter()
                .any(|&shell| shell as usize >= shell_count)
        {
            return Err(Error::InvalidInput(
                "resident KFOCK static inputs are inconsistent".to_string(),
            ));
        }
        let mut covered = 0usize;
        for (shell, meta) in shell_meta_values.iter().enumerate() {
            let atom = meta.owner_local[0] as usize;
            let local = meta.owner_local[1] as usize;
            let start = meta.ao_range[0] as usize;
            let count = meta.ao_range[1] as usize;
            if atom >= atom_count
                || local >= max_local_shells
                || count == 0
                || start.checked_add(count).is_none_or(|end| end > n)
                || ao_to_shell_values[start..start + count].iter().any(|&owner| owner as usize != shell)
            {
                return Err(Error::InvalidInput(format!(
                    "resident KFOCK shell metadata {shell} is out of range"
                )));
            }
            covered += count;
        }
        if covered != n {
            return Err(Error::InvalidInput("resident KFOCK shell ranges must cover every AO".into()));
        }
        let KfockOverlapSupport { tiles: overlap_tiles, counts: overlap_counts } = overlap_support;
        let spin_scale = if nspin == 1 { 0.5_f32 } else { 1.0_f32 };
        let params = KfockParamsGpu {
            n: to_u32(n, "resident KFOCK AO dimension")?,
            shell_count: to_u32(shell_count, "resident KFOCK shell count")?,
            atom_count: to_u32(atom_count, "resident KFOCK atom count")?,
            nspin: nspin as u32,
            spin_scale,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let scalar_params = KfockScalarParamsGpu {
            n: params.n,
            shell_count: params.shell_count,
            max_local_shells: to_u32(max_local_shells, "resident KFOCK local-shell extent")?,
            nspin: nspin as u32,
            spin_scale,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let matrix_params = square_params(n)?;
        let params_buffer = context.create_uniform("resident KFOCK params", &params);
        let params_accumulate = (nspin == 2).then(|| {
            context.create_uniform(
                "resident KFOCK accumulate params",
                &KfockParamsGpu {
                    reserved1: 1.0,
                    ..params
                },
            )
        });
        let scalar_params_buffer =
            context.create_uniform("resident KFOCK scalar params", &scalar_params);
        let scalar_params_accumulate = (nspin == 2).then(|| {
            context.create_uniform(
                "resident KFOCK scalar accumulate params",
                &KfockScalarParamsGpu {
                    reserved0: 1.0,
                    ..scalar_params
                },
            )
        });
        let matrix_params_buffer =
            context.create_uniform("resident KFOCK matrix params", &matrix_params);
        let density = density.clone();
        let density_beta = density_beta.cloned();
        let overlap = overlap.clone();
        // The resident coefficient kernel covers every shell pair before
        // the first KFOCK consumer, so these outputs need no host zero fill.
        let shell_square = shell_count.checked_mul(shell_count)
            .ok_or_else(|| Error::InvalidInput("KFOCK shell-square overflow".into()))?;
        // A zero prefactor stays zero for every SCF charge. Store source shells
        // in AO order to retain the original FMA order within each contraction.
        // The molecular topology has no host pair table. Its onsite shells
        // are contiguous and in AO order. None retains unrestricted support.
        let molecular = pair_prefactor.is_some_and(|p| p.is_empty());
        if !molecular && pair_prefactor.is_some_and(|p| p.len() != shell_square) {
            return Err(Error::InvalidInput("invalid KFOCK shell-pair support".into()));
        }
        let mut source_order = Vec::new();
        if !molecular {
            source_order.extend(0..shell_count);
            source_order.sort_unstable_by_key(|&s| shell_meta_values[s].ao_range[0]);
        }
        let mut source_shells = vec![0u32; shell_count + 1];
        for row in 0..shell_count {
            source_shells[row] = to_u32(source_shells.len(), "KFOCK shell support")?;
            if molecular {
                let [atom, local] = shell_meta_values[row].owner_local;
                let start = row.checked_sub(local as usize)
                    .ok_or_else(|| Error::InvalidInput("invalid molecular shell index".into()))?;
                if shell_meta_values[start].owner_local != [atom, 0]
                    || (row > 0 && (shell_meta_values[row - 1].owner_local[0] == atom) != (local != 0))
                {
                    return Err(Error::InvalidInput("noncontiguous molecular shell support".into()));
                }
                source_shells.extend((start..shell_count)
                    .take_while(|&s| shell_meta_values[s].owner_local[0] == atom)
                    .map(|s| s as u32));
            } else {
                source_shells.extend(source_order.iter().copied()
                    .filter(|&col| pair_prefactor.is_none_or(|p| p[row * shell_count + col] != 0.0))
                    .map(|col| col as u32));
            }
        }
        source_shells[shell_count] = to_u32(source_shells.len(), "KFOCK shell support")?;
        let invariant_scale =
            context.create_output::<f32>("resident KFOCK invariant scale", shell_square)?;
        let shell_scales = context.create_output::<[f32; 2]>("resident KFOCK SP scale and Lambda", shell_square)?;
        // Preserve global shell order within each atom, including interleaved owners.
        let mut atom_shells = vec![0_u32; atom_count + 1];
        for meta in shell_meta_values {
            atom_shells[meta.owner_local[0] as usize + 1] += 1;
        }
        atom_shells[0] = to_u32(atom_count + 1, "KFOCK atom-shell offsets")?;
        for atom in 1..=atom_count {
            atom_shells[atom] = atom_shells[atom]
                .checked_add(atom_shells[atom - 1])
                .ok_or_else(|| {
                    Error::InvalidInput("KFOCK atom-shell extent overflows u32".to_string())
                })?;
        }
        let mut shell_order: Vec<u32> = (0..params.shell_count).collect();
        shell_order.sort_unstable_by_key(|&shell| {
            (shell_meta_values[shell as usize].owner_local[0], shell)
        });
        atom_shells.extend_from_slice(&shell_order);
        // One immutable arena replaces three bindings without changing any
        // shell or CSR index order. The header stores offsets in u32 words.
        let mut shell_metadata = vec![3_u32, 0, 0];
        shell_metadata.extend_from_slice(bytemuck::cast_slice(shell_meta_values));
        shell_metadata[1] = to_u32(shell_metadata.len(), "KFOCK atom metadata offset")?;
        shell_metadata.extend_from_slice(&atom_shells);
        shell_metadata[2] = to_u32(shell_metadata.len(), "KFOCK source metadata offset")?;
        shell_metadata.extend_from_slice(&source_shells);
        to_u32(shell_metadata.len(), "KFOCK packed metadata extent")?;
        let shell_metadata =
            context.create_storage("resident KFOCK packed shell metadata", &shell_metadata)?;
        // Separate metadata is retained only for unchanged shader oracles.
        #[cfg(test)]
        let shell_meta =
            context.create_storage("reference KFOCK shell metadata", shell_meta_values)?;
        #[cfg(test)]
        let atom_shells =
            context.create_storage("reference KFOCK atom-shell indices", &atom_shells)?;
        #[cfg(test)]
        let source_shells =
            context.create_storage("reference KFOCK onsite source shells", &source_shells)?;
        let charge_derivative = context.create_output::<f32>(
            "resident KFOCK charge derivative", derivative_len,
        )?;
        let rotational_derivative = context.create_output::<f32>(
            "resident KFOCK rotational derivative", rotational_len,
        )?;
        let ao_to_shell =
            context.create_storage("resident KFOCK AO-to-shell", ao_to_shell_values)?;

        let density_overlap = context.create_output::<f32>("resident KFOCK P*S", square)?;
        let overlap_density_overlap =
            context.create_output::<f32>("resident KFOCK S*P*S", square)?;
        let product_source =
            context.create_output::<f32>("resident KFOCK invariant source", square)?;
        let overlap_density_terms =
            context.create_output::<f32>("resident KFOCK cluster 1", square)?;
        let sandwiched_density_terms =
            context.create_output::<f32>("resident KFOCK cluster 2", square)?;
        let onsite_vectors =
            context.create_output::<[f32; 4]>("resident KFOCK onsite vectors", n)?;
        // Five physical planes implement ten logical values. Scalar response
        // must consume P*S and S*P*S before the late exchange products begin.
        // Each reuse is between dispatches, never a GEMM input/output alias:
        // A: P*S -> S*source; B: S*P*S -> accumulator -> complete Fock;
        // C: product source -> source*S; D: cluster 1 -> raw Fock;
        // E: cluster 2 survives through finalization.
        let overlap_product_source = density_overlap.clone();
        let source_accumulator = overlap_density_overlap.clone();
        let source_overlap = product_source.clone();
        let raw_fock = overlap_density_terms.clone();
        let raw_fock_beta = if nspin == 2 {
            Some(context.create_output::<f32>("resident KFOCK beta raw Fock", square)?)
        } else {
            None
        };
        let scalar_response =
            context.create_output::<f32>("resident KFOCK scalar response", shell_count)?;
        let energy = context.create_output::<f32>("resident KFOCK energy", 2)?;
        let combined_fock = overlap_density_overlap.clone();
        let combined_fock_beta = if nspin == 2 {
            Some(context.create_output::<f32>("resident KFOCK beta complete Fock", square)?)
        } else {
            None
        };

        let matrix_groups = [div_ceil(params.n, 16), div_ceil(params.n, 16), 1];
        let square_matmul_entry = "gxtb_kfock_sparse_right_main";
        let transpose_entry = "gxtb_kfock_sparse_transpose_right_main";
        let transpose_groups = matrix_groups;
        let square_groups = linear_workgroups_2d(div_ceil(
            to_u32(square, "resident KFOCK AO-square")?,
            64,
        ));
        let scalar_onsite_groups = linear_workgroups_2d(2 * div_ceil(params.shell_count, 64));
        let mut passes = Vec::with_capacity(if nspin == 2 { 17 } else { 8 });
        let mut push_spin_channel_passes = |channel_density: &wgpu::Buffer,
                                            channel_cluster1_and_raw: &wgpu::Buffer,
                                            channel_scalar_params: &wgpu::Buffer,
                                            channel_energy_params: &wgpu::Buffer,
                                            completion: Option<(&wgpu::Buffer, &wgpu::Buffer)>|
         -> Result<usize> {
            passes.push(resident_kfock_pass(
                context,
                square_matmul_entry,
                &[
                    (0, &matrix_params_buffer),
                    (1, channel_density),
                    (2, &overlap),
                    (5, &overlap_counts),
                    (6, &overlap_tiles),
                    (7, &density_overlap),
                ],
                matrix_groups,
            )?);
            passes.push(resident_kfock_pass(
                context,
                transpose_entry,
                &[
                    (0, &matrix_params_buffer),
                    (1, &density_overlap),
                    (2, &overlap),
                    (5, &overlap_counts),
                    (6, &overlap_tiles),
                    (7, &overlap_density_overlap),
                ],
                transpose_groups,
            )?);
            passes.push(resident_kfock_pass(
                context,
                "gxtb_kfock_hadamard_shell_main",
                &[
                    (0, &params_buffer),
                    (1, channel_density),
                    (2, &density_overlap),
                    (3, &overlap_density_overlap),
                    (4, &invariant_scale),
                    (6, &product_source),
                    (7, channel_cluster1_and_raw),
                    (8, &sandwiched_density_terms),
                    (10, &ao_to_shell),
                    (11, &shell_scales),
                ],
                square_groups,
            )?);
            // Both job families read only the early products and write separate
            // outputs. Their shared dispatch releases both product planes.
            passes.push(resident_kfock_pass(
                context,
                "gxtb_kfock_scalar_onsite_main",
                &[
                    (0, channel_scalar_params),
                    (1, channel_density),
                    (2, &density_overlap),
                    (3, &overlap_density_overlap),
                    (4, &charge_derivative),
                    (5, &rotational_derivative),
                    (6, &shell_metadata),
                    (7, &scalar_response),
                    (8, &shell_scales),
                    (9, &onsite_vectors),
                ],
                scalar_onsite_groups,
            )?);
            // Every dimension consumes the overlap product in registers.
            // The opaque rounding boundary preserves the stored-product epilogue.
            passes.push(resident_kfock_pass(
                context,
                "gxtb_kfock_sparse_source_main",
                &[
                    (0, &matrix_params_buffer),
                    (1, &overlap),
                    (2, &product_source),
                    (3, channel_cluster1_and_raw),
                    (4, &onsite_vectors),
                    (5, &overlap_counts),
                    (6, &overlap_tiles),
                    (7, &source_accumulator),
                ],
                matrix_groups,
            )?);
            passes.push(resident_kfock_pass(
                context,
                square_matmul_entry,
                &[
                    (0, &matrix_params_buffer),
                    (1, &source_accumulator),
                    (2, &overlap),
                    (5, &overlap_counts),
                    (6, &overlap_tiles),
                    (7, &source_overlap),
                ],
                matrix_groups,
            )?);
            // Complete lowering is ready only after the last physical channel
            // has accumulated scalar response. Its product scratch is now dead.
            let finalize = if let Some((channel_base, channel_complete)) = completion {
                resident_kfock_pass(
                    context,
                    "gxtb_kfock_finalize_complete_main",
                    &[
                        // Finalization uses the baseline physical-channel coefficients.
                        (0, &params_buffer),
                        (1, &sandwiched_density_terms),
                        (2, &source_overlap),
                        (3, &overlap),
                        (4, &onsite_vectors),
                        (5, channel_cluster1_and_raw),
                        (6, channel_base),
                        (7, &ao_to_shell),
                        (8, &scalar_response),
                        (9, channel_complete),
                    ],
                    square_groups,
                )
            } else {
                resident_kfock_pass(
                    context,
                    "gxtb_kfock_finalize_main",
                    &[
                        (0, &params_buffer),
                        (1, &sandwiched_density_terms),
                        (2, &source_overlap),
                        (3, &overlap),
                        (4, &onsite_vectors),
                        (5, channel_cluster1_and_raw),
                    ],
                    square_groups,
                )
            }?;
            passes.push(finalize);
            let channel_energy_pass = passes.len();
            passes.push(resident_kfock_pass(
                context,
                "gxtb_kfock_energy_pair_main",
                &[
                    (0, channel_energy_params),
                    (1, channel_cluster1_and_raw),
                    (2, channel_density),
                    (3, &energy),
                ],
                [1, 1, 1],
            )?);
            Ok(channel_energy_pass)
        };

        let energy_pass = push_spin_channel_passes(
            &density,
            &raw_fock,
            &scalar_params_buffer,
            &params_buffer,
            (nspin == 1).then_some((base_fock, &combined_fock)),
        )?;
        let beta_energy_pass = if let (
            Some(density_beta),
            Some(raw_fock_beta),
            Some(scalar_params_accumulate),
            Some(params_accumulate),
            Some(beta_base_fock),
            Some(combined_fock_beta),
        ) = (
            density_beta.as_ref(),
            raw_fock_beta.as_ref(),
            scalar_params_accumulate.as_ref(),
            params_accumulate.as_ref(),
            beta_base_fock,
            combined_fock_beta.as_ref(),
        ) {
            Some(push_spin_channel_passes(
                density_beta,
                raw_fock_beta,
                scalar_params_accumulate,
                params_accumulate,
                Some((beta_base_fock, combined_fock_beta)),
            )?)
        } else {
            None
        };
        if nspin == 2 {
            // Alpha completion waits for beta response and beta's last use of
            // the shared S*P*S/source-accumulator/complete-alpha plane.
            passes.push(resident_kfock_pass(
                context,
                "gxtb_scf_kfock_combine_main",
                &[
                    (0, &params_buffer),
                    (1, base_fock),
                    (2, &raw_fock),
                    (3, &overlap),
                    (4, &ao_to_shell),
                    (5, &scalar_response),
                    (6, &combined_fock),
                ],
                square_groups,
            )?);
        }

        // For P = 0 both K[P] and the shell response vanish. Use the zero
        // density for both read-only inputs. The combine kernel still mirrors
        // the upper triangle before DIIS. Each shell owns at least one AO.
        let mut zero_density_passes = Vec::with_capacity(nspin);
        for (base, output) in std::iter::once((base_fock, &combined_fock))
            .chain(beta_base_fock.zip(combined_fock_beta.as_ref()))
        {
            zero_density_passes.push(resident_kfock_pass(
                context,
                "gxtb_scf_kfock_combine_main",
                &[
                    (0, &params_buffer),
                    (1, base),
                    (2, &density),
                    (3, &overlap),
                    (4, &ao_to_shell),
                    (5, &density),
                    (6, output),
                ],
                square_groups,
            )?);
        }

        Ok(Self {
            n,
            shell_count,
            max_local_shells,
            _params: params_buffer,
            _params_accumulate: params_accumulate,
            _scalar_params: scalar_params_buffer,
            _scalar_params_accumulate: scalar_params_accumulate,
            _matrix_params: matrix_params_buffer,
            density,
            _density_beta: density_beta,
            _overlap: overlap,
            _overlap_tiles: overlap_tiles,
            _overlap_counts: overlap_counts,
            invariant_scale,
            shell_scales,
            shell_metadata,
            #[cfg(test)]
            _shell_meta: shell_meta,
            #[cfg(test)]
            _atom_shells: atom_shells,
            #[cfg(test)]
            _source_shells: source_shells,
            charge_derivative,
            rotational_derivative,
            ao_to_shell,
            _density_overlap: density_overlap,
            _overlap_density_overlap: overlap_density_overlap,
            _product_source: product_source,
            _overlap_density_terms: overlap_density_terms,
            _sandwiched_density_terms: sandwiched_density_terms,
            _onsite_vectors: onsite_vectors,
            _overlap_product_source: overlap_product_source,
            _source_accumulator: source_accumulator,
            _source_overlap: source_overlap,
            raw_fock,
            raw_fock_beta,
            scalar_response,
            energy,
            combined_fock,
            combined_fock_beta,
            passes,
            zero_density_passes,
            energy_pass,
            beta_energy_pass,
        })
    }

    pub(super) fn complete_fock(&self) -> &wgpu::Buffer {
        &self.combined_fock
    }

    pub(super) fn complete_fock_beta(&self) -> Option<&wgpu::Buffer> {
        self.combined_fock_beta.as_ref()
    }

    pub(super) fn scalar_response(&self) -> &wgpu::Buffer {
        &self.scalar_response
    }

    pub(super) fn energy(&self) -> &wgpu::Buffer {
        &self.energy
    }

    pub(super) fn append_dispatches(&self, target: &mut Vec<ResidentDispatchIndirectArgs>) {
        target.extend(
            self.passes
                .iter()
                .map(|pass| ResidentDispatchIndirectArgs::from(pass.workgroups)),
        );
    }

    pub(super) fn encode_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident g-xTB KFOCK graph"),
            ..Default::default()
        });
        self.encode_passes_with_cursor(context, &mut pass, cursor);
    }

    pub(super) fn prepare_resident_coefficients(
        &self,
        context: &WebGpuContext,
        shell_state: &wgpu::Buffer,
        input: GxtbKfockResidentCoefficientInputF32<'_>,
    ) -> Result<GxtbKfockCoefficientResident> {
        if let KfockPairBase::Molecular { numbers, basis, positions, status } = input.pair_base_sp {
            use crate::xtb::gxtb::exchange::kernel::dense_fock::MolecularKfockTables;
            use super::gxtb_resident_response::Step;
            let nat = numbers.len();
            if self.n != basis.nao || self.shell_count != basis.nsh || input.ao_shell.len() != self.n
                || !input.pair_prefactor.is_empty() || !input.ao_coefficients.is_empty()
                || !input.charge_derivative.is_empty() || !input.rotational_derivative.is_empty()
                || positions.size() < 16 * (1 + 3 * nat as u64) || status.size() < 4
            {
                return Err(Error::InvalidInput("inconsistent isolated KFOCK inputs".into()));
            }
            let tables = MolecularKfockTables::pack(numbers, basis, self.max_local_shells)?;
            for (shell, &[_, _, first, count]) in tables.shells.iter().enumerate() {
                if input.ao_shell[first as usize..(first + count) as usize].iter()
                    .any(|&owner| owner as usize != shell)
                {
                    return Err(Error::InvalidInput("inconsistent molecular AO ownership".into()));
                }
            }
            let atoms = context.create_storage("molecular KFOCK atoms", &tables.atoms)?;
            let shells = context.create_storage("molecular KFOCK shells", &tables.shells)?;
            let constants = context.create_storage("molecular KFOCK tables", &tables.constants)?;
            let count = self.shell_count * self.shell_count;
            let groups = linear_workgroups_2d(div_ceil(to_u32(count, "exchange pairs")?, 64));
            let pairs = context.create_output::<[f32; 2]>("molecular KFOCK pairs", count)?;
            let coefficients = context.create_output::<[f32; 2]>("molecular KFOCK shells", self.shell_count)?;
            let shape = context.create_uniform("molecular exchange shape", &[
                self.shell_count as u32, self.max_local_shells as u32, nat as u32, 0,
            ]);
            let setup = Step::new(context, "gxtb_molecular_exchange_main", &[
                (0, &shape), (1, &constants), (2, &atoms), (5, status), (6, positions),
                (8, &pairs), (9, &coefficients), (11, &shells),
                (12, &self.charge_derivative), (13, &self.rotational_derivative),
            ], linear_workgroups_2d(div_ceil(to_u32(nat * nat, "exchange atom pairs")?, 64)))?;
            let params = context.create_uniform("molecular KFOCK coefficients", &KfockCoefficientParamsGpu {
                n: self.n as u32, shell_count: self.shell_count as u32, reserved0: 0, reserved1: 0,
            });
            let pipeline = context.pipeline(find_kernel("gxtb_kfock_molecular_coefficients_main")?);
            let bind_group = resident_bind_group(context, "molecular KFOCK coefficients", &pipeline, &[
                (0, &params), (1, shell_state), (2, &pairs), (4, &coefficients),
                (5, &self.invariant_scale), (6, &self.shell_scales), (7, &shells),
            ]);
            return Ok(GxtbKfockCoefficientResident {
                molecular: Some(MolecularExchange {
                    atoms, shells: shells.clone(), positions: positions.clone(), pairs: pairs.clone(), nat, setup,
                }),
                _params: params, _pair_base_sp: pairs, _pair_prefactor: shells,
                _shell_coefficients: coefficients, pipeline, bind_group, workgroups: groups,
            });
        }
        let derivative_len = self.max_local_shells * self.max_local_shells * self.shell_count;
        let rotational_len = self.max_local_shells * self.shell_count;
        if input.charge_derivative.len() != derivative_len
            || input.rotational_derivative.len() != rotational_len
            || !input
                .charge_derivative
                .iter()
                .chain(input.rotational_derivative)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "resident KFOCK static derivative inputs are inconsistent or non-finite"
                    .to_string(),
            ));
        }
        context.write_buffer(
            &self.charge_derivative,
            0,
            bytemuck::cast_slice(input.charge_derivative),
        );
        context.write_buffer(
            &self.rotational_derivative,
            0,
            bytemuck::cast_slice(input.rotational_derivative),
        );
        GxtbKfockCoefficientResident::new(
            context,
            shell_state,
            &self.invariant_scale,
            &self.shell_scales,
            input,
            self.n,
            self.shell_count,
        )
    }

    pub(super) fn encode_passes_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        for resident_pass in &self.passes {
            pass.set_pipeline(&resident_pass.pipeline);
            pass.set_bind_group(0, &resident_pass.bind_group, &[]);
            cursor.dispatch(pass, resident_pass.workgroups);
            context.telemetry.record_dispatch();
        }
    }

    pub(super) fn encode_zero_density_fock(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
    ) {
        for stage in &self.zero_density_passes {
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &stage.bind_group, &[]);
            let [x, y, z] = stage.workgroups;
            pass.dispatch_workgroups(x, y, z);
            context.telemetry.record_dispatch();
        }
    }

    pub(super) fn encode_bootstrap_fock_passes(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
    ) {
        for (index, resident_pass) in self.passes.iter().enumerate() {
            if index == self.energy_pass || Some(index) == self.beta_energy_pass {
                continue;
            }
            pass.set_pipeline(&resident_pass.pipeline);
            pass.set_bind_group(0, &resident_pass.bind_group, &[]);
            pass.dispatch_workgroups(
                resident_pass.workgroups[0],
                resident_pass.workgroups[1],
                resident_pass.workgroups[2],
            );
            context.telemetry.record_dispatch();
        }
    }

    pub(super) fn encode_spin_overlap_trace(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<&wgpu::Buffer> {
        let density_beta = self._density_beta.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "resident spin overlap trace requires an unrestricted beta density buffer".into(),
            )
        })?;
        let n = to_u32(self.n, "resident KFOCK spin overlap trace AO dimension")?;
        let matrix_groups = [div_ceil(n, 16), div_ceil(n, 16), 1];
        let square_matmul_entry = square_matmul_entry_for_dimension(self.n);
        let pass_pa_s = resident_kfock_pass(
            context,
            square_matmul_entry,
            &[
                (0, &self._matrix_params),
                (1, &self.density),
                (2, &self._overlap),
                (7, &self._density_overlap),
            ],
            matrix_groups,
        )?;
        let pass_s_pb = resident_kfock_pass(
            context,
            square_matmul_entry,
            &[
                (0, &self._matrix_params),
                (1, &self._overlap),
                (2, density_beta),
                (7, &self._overlap_density_overlap),
            ],
            matrix_groups,
        )?;
        let pass_trace = resident_kfock_pass(
            context,
            "gxtb_kfock_energy_pair_main",
            &[
                (0, &self._params),
                (1, &self._density_overlap),
                (2, &self._overlap_density_overlap),
                (3, &self.energy),
            ],
            [1, 1, 1],
        )?;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident g-xTB spin overlap trace"),
            ..Default::default()
        });
        for resident_pass in [&pass_pa_s, &pass_s_pb, &pass_trace] {
            pass.set_pipeline(&resident_pass.pipeline);
            pass.set_bind_group(0, &resident_pass.bind_group, &[]);
            pass.dispatch_workgroups(
                resident_pass.workgroups[0],
                resident_pass.workgroups[1],
                resident_pass.workgroups[2],
            );
            context.telemetry.record_dispatch();
        }
        Ok(&self.energy)
    }
}

impl WebGpuContext {

    /// Contract the Cartesian mixed derivatives with their solved orbital
    /// amplitudes, BᵀU. Inputs use (pair, displacement) row-major order.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn nuclear_relaxation(
        &self,
        mixed: &ndarray::Array2<f64>,
        amplitudes: &ndarray::Array2<f64>,
    ) -> Result<ndarray::Array2<f64>> {
        let (pairs, dof) = mixed.dim();
        if amplitudes.dim() != (pairs, dof) || pairs == 0 || dof == 0 {
            return Err(Error::InvalidInput("invalid nuclear response panel".into()));
        }
        let mut params = square_params(dof)?;
        params.n = to_u32(pairs, "orbital pair count")?;
        let uniform = self.create_uniform("nuclear relaxation dimensions", &params);
        let upload = |label, panel: &ndarray::Array2<f64>| {
            let data: Vec<f32> = panel.iter().map(|&x| x as f32).collect();
            self.create_storage(label, &data)
        };
        let left = upload("nuclear mixed derivatives", mixed)?;
        let right = upload("nuclear orbital amplitudes", amplitudes)?;
        let len = dof * dof;
        let output = self.create_output::<f32>("orbital relaxation Hessian", len)?;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("g-xTB nuclear relaxation"),
        });
        let groups = div_ceil(params.m, 8);
        self.encode_dispatch(
            &mut encoder,
            find_kernel("thin_gram_main")?,
            &[(0, &uniform), (1, &left), (2, &right), (9, &output)],
            [groups, groups, 1],
        );
        self.begin_readback_many(
            encoder,
            &[(&output, len * size_of::<f32>())],
            "orbital relaxation Hessian",
        )?.wait_decode(|slices| {
            let values = pod_vec_from_bytes::<f32>(slices[0], len, "orbital relaxation Hessian")?;
            if values.iter().any(|x| !x.is_finite()) {
                return Err(Error::Numerical("nonfinite device orbital relaxation".into()));
            }
            // The stationary relaxation term is symmetric. Average the
            // independent native-f32 reductions before adding the f64 terms.
            Ok(ndarray::Array2::from_shape_fn((dof, dof), |(i, j)| {
                0.5 * (f64::from(values[i * dof + j]) + f64::from(values[j * dof + i]))
            }))
        })
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    fn square_matmul_kernel_f32(
        &self,
        left: &[f32],
        right: &[f32],
        n: usize,
        entry_point: &'static str,
        tile: u32,
    ) -> Result<Vec<f32>> {
        let square = validate_square_inputs(left, right, n)?;
        let params = square_params(n)?;
        let params_buffer = self.create_uniform("square matmul params", &params);
        let left_buffer = self.create_storage("square matmul left", left)?;
        let right_buffer = self.create_storage("square matmul right", right)?;
        let output = self.create_output::<f32>("square matmul output", square)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(entry_point),
            });
        self.encode_dispatch(
            &mut encoder,
            find_kernel(entry_point)?,
            &[
                (0, &params_buffer),
                (1, &left_buffer),
                (2, &right_buffer),
                (7, &output),
            ],
            [div_ceil(params.n, tile), div_ceil(params.n, tile), 1],
        );
        self.begin_readback_many(
            encoder,
            &[(&output, square * size_of::<f32>())],
            "square matmul output",
        )?
        .wait_decode(|slices| pod_vec_from_bytes::<f32>(slices[0], square, "square matmul output"))
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn square_matmul_variant_f32(
        &self,
        left: &[f32],
        right: &[f32],
        n: usize,
        entry_point: &'static str,
    ) -> Result<Vec<f32>> {
        self.square_matmul_kernel_f32(left, right, n, entry_point, 16)
    }

}

impl WebGpuContext {
}
