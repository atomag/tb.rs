use super::*;
use std::ops::Range;

struct ProjectionAtom {
    blocks: Range<usize>,
    auxiliary: Range<usize>,
    output: Range<usize>,
    rows: Vec<usize>,
}

/// Dense `(k x R)` overlap panel of one auxiliary group over its AO support.
struct AuxiliaryPanel {
    /// Contiguous AO runs `(first AO, length, first panel column)`, ascending.
    runs: Vec<(usize, usize, usize)>,
    overlap: Array2<Real>,
}

impl AuxiliaryPanel {
    fn width(&self) -> usize {
        self.overlap.ncols()
    }

    fn column(&self, ao: usize) -> usize {
        let run = self.runs.partition_point(|run| run.0 + run.1 <= ao);
        let (first_ao, _, first_column) = self.runs[run];
        first_column + ao - first_ao
    }
}

/// Auxiliary functions per merged projection group.
const PROJECTION_GROUP_MAX_AUXILIARY: usize = 192;
/// Largest growth of a group's GEMM work, in percent, accepted for a merge.
const PROJECTION_GROUP_MAX_WORK_PERCENT: usize = 160;

/// Merge consecutive auxiliary atoms whose AO supports nearly coincide into
/// one projection group.  A group gathers one density panel over the union
/// support and runs one taller GEMM; the extra support columns multiply zero
/// overlap entries.  The grouping depends only on the support pattern.
fn merge_projection_atoms(atoms: Vec<ProjectionAtom>) -> Vec<ProjectionAtom> {
    let work = |atom: &ProjectionAtom| atom.auxiliary.len() * atom.rows.len() * atom.rows.len();
    let mut groups: Vec<ProjectionAtom> = Vec::with_capacity(atoms.len());
    let mut separate_work = 0usize;
    let mut union = Vec::new();
    for atom in atoms {
        if let Some(group) = groups.last_mut() {
            if group.auxiliary.len() + atom.auxiliary.len() <= PROJECTION_GROUP_MAX_AUXILIARY {
                union.clear();
                let (mut left, mut right) = (group.rows.iter().peekable(), atom.rows.iter().peekable());
                loop {
                    let next = match (left.peek(), right.peek()) {
                        (Some(&&a), Some(&&b)) if a < b => { left.next(); a }
                        (Some(&&a), Some(&&b)) if b < a => { right.next(); b }
                        (Some(&&a), Some(_)) => { left.next(); right.next(); a }
                        (Some(&&a), None) => { left.next(); a }
                        (None, Some(&&b)) => { right.next(); b }
                        (None, None) => break,
                    };
                    union.push(next);
                }
                let merged_work = (group.auxiliary.len() + atom.auxiliary.len()) * union.len() * union.len();
                let separate = separate_work + work(&atom);
                if merged_work * 100 <= separate * PROJECTION_GROUP_MAX_WORK_PERCENT {
                    group.blocks.end = atom.blocks.end;
                    group.auxiliary.end = atom.auxiliary.end;
                    group.output.end = atom.output.end;
                    std::mem::swap(&mut group.rows, &mut union);
                    separate_work = separate;
                    continue;
                }
            }
        }
        separate_work = work(&atom);
        groups.push(atom);
    }
    groups
}

fn is_sorted_subset(subset: &[usize], superset: &[usize]) -> bool {
    let mut candidates = superset.iter();
    subset
        .iter()
        .all(|value| candidates.any(|candidate| candidate == value))
}

/// Add the rows `rows` of every group product into `output` (those rows of H).
fn accumulate_hamiltonian_rows(
    panels: &[(AuxiliaryPanel, Array2<Real>)],
    nao: usize,
    rows: Range<usize>,
    output: &mut [Real],
) -> Result<()> {
    let mut product = Vec::new();
    for (panel, weighted) in panels {
        // Panel columns whose AO lies in `rows`: one contiguous range.
        let mut first = usize::MAX;
        let mut last = 0;
        for &(ao, len, column) in &panel.runs {
            let start = ao.max(rows.start);
            let end = (ao + len).min(rows.end);
            if start < end {
                first = first.min(column + start - ao);
                last = column + end - ao;
            }
        }
        if first >= last {
            continue;
        }
        let width = panel.width();
        product.clear();
        product.resize((last - first) * width, 0.0);
        let product_view = ndarray::ArrayViewMut2::from_shape((last - first, width), &mut product)
            .expect("ACP Hamiltonian panel shape");
        algebra::blas::gemm_sequential(
            panel.overlap.slice(ndarray::s![.., first..last]).t(),
            weighted.view(),
            product_view,
        )
        .expect("ACP Hamiltonian panel shapes are consistent");
        for &(row_ao, row_len, row_column) in &panel.runs {
            let start = row_ao.max(rows.start);
            let end = (row_ao + row_len).min(rows.end);
            for ao in start..end {
                let local = row_column + ao - row_ao - first;
                let product_row = &product[local * width..(local + 1) * width];
                let output_row = &mut output[(ao - rows.start) * nao..(ao - rows.start + 1) * nao];
                for &(col_ao, col_len, col_column) in &panel.runs {
                    for (target, value) in output_row[col_ao..col_ao + col_len]
                        .iter_mut()
                        .zip(&product_row[col_column..col_column + col_len])
                    {
                        *target += value;
                    }
                }
            }
        }
    }
    Ok(())
}

impl AcpProjectorSource {
    fn projection_atoms(&self, auxiliary_atom_counts: &[usize]) -> Result<Vec<ProjectionAtom>> {
        let mut atoms = Vec::with_capacity(auxiliary_atom_counts.len());
        let mut first_block = 0;
        let mut first_auxiliary = 0;
        let mut first_output = 0;
        // Last AO (exclusive) covered by a block starting at each AO, stamped
        // with the atom that wrote it; an ascending scan yields sorted rows.
        let mut shell_end = vec![(usize::MAX, 0usize); self.nao];
        for (atom, &auxiliary_count) in auxiliary_atom_counts.iter().enumerate() {
            let last_auxiliary = first_auxiliary + auxiliary_count;
            let mut last_block = first_block;
            let mut last_output = first_output;
            let mut span = usize::MAX..0;
            while let Some(block) = self.overlap_blocks.get(last_block) {
                if block.aux_offset >= last_auxiliary {
                    break;
                }
                if block.aux_offset < first_auxiliary
                    || block.aux_offset + block.values.nrows() > last_auxiliary
                    || block.ao_offset + block.values.ncols() > self.nao
                {
                    return Err(Error::InvalidInput(
                        "ACP projection blocks do not match auxiliary atom groups".to_string(),
                    ));
                }
                let end = block.ao_offset + block.values.ncols();
                let entry = &mut shell_end[block.ao_offset];
                *entry = if entry.0 == atom { (atom, entry.1.max(end)) } else { (atom, end) };
                span = span.start.min(block.ao_offset)..span.end.max(end);
                last_output += block.values.len();
                last_block += 1;
            }
            let mut rows = Vec::new();
            let mut covered = 0;
            for ao in span {
                let (stamp, end) = shell_end[ao];
                if stamp == atom {
                    rows.extend(ao.max(covered)..end.max(covered));
                    covered = covered.max(end);
                }
            }
            atoms.push(ProjectionAtom {
                blocks: first_block..last_block,
                auxiliary: first_auxiliary..last_auxiliary,
                output: first_output..last_output,
                rows,
            });
            first_block = last_block;
            first_auxiliary = last_auxiliary;
            first_output = last_output;
        }
        if first_auxiliary != self.naux
            || first_block != self.overlap_blocks.len()
            || first_output != self.projection_terms_per_target
        {
            return Err(Error::InvalidInput(
                "ACP projection blocks do not match auxiliary atom groups".to_string(),
            ));
        }
        Ok(atoms)
    }

    pub(super) fn project_density_on_support(
        &self,
        density: ArrayView2<'_, Real>,
        auxiliary_atom_counts: &[usize],
    ) -> Result<Vec<Real>> {
        let started =
            diagnostic_env_var_os!("TB_DEBUG_GRAD_STAGE").map(|_| crate::time::Instant::now());
        if density.dim() != (self.nao, self.nao) {
            return Err(Error::InvalidInput(format!(
                "ACP supported projection needs density shape ({}, {}), got {:?}",
                self.nao,
                self.nao,
                density.dim()
            )));
        }
        if !density.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "ACP supported projection density contains non-finite values".to_string(),
            ));
        }
        let atoms = merge_projection_atoms(self.projection_atoms(auxiliary_atom_counts)?);
        // Each group gathers a `R x R` density panel and multiplies it by its
        // `k x R` overlap panel.
        let flops: usize = atoms
            .iter()
            .map(|atom| (atom.auxiliary.len() + 1) * atom.rows.len() * atom.rows.len())
            .sum();
        let mut projected = vec![0.0; self.projection_terms_per_target];
        let workers =
            crate::parallel::thread_count(atoms.len(), flops, ACP_PROJECT_MIN_TERMS_PER_WORKER);
        let density = density.as_standard_layout();
        let density = density.as_slice().expect("standard-layout ACP density");
        if workers == 1 {
            self.project_density_atoms(density, &atoms, &mut projected)?;
        } else {
            self.project_density_atoms_parallel(density, &atoms, &mut projected, workers)?;
        }
        if !projected.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "ACP supported projection contains non-finite values".to_string(),
            ));
        }
        if let Some(started) = started {
            eprintln!(
                "DBG_ACP_PROJECTION output_bytes={} workers={} total_ms={:.3}",
                projected.len() * size_of::<Real>(),
                workers,
                1.0e3 * started.elapsed().as_secs_f64(),
            );
        }
        Ok(projected)
    }

    fn project_density_atoms_parallel(
        &self,
        density: &[Real],
        atoms: &[ProjectionAtom],
        projected: &mut [Real],
        workers: usize,
    ) -> Result<()> {
        // Atoms own disjoint output ranges, so dynamic claiming is bitwise
        // identical to the serial loop.
        let mut items = Vec::with_capacity(atoms.len());
        let mut remaining = projected;
        for atom in atoms.chunks(1) {
            let (output, rest) = remaining.split_at_mut(atom[0].output.len());
            remaining = rest;
            items.push((atom, output));
        }
        crate::parallel::map_dynamic(items, workers, |_, (atom, output)| {
            self.project_density_atoms(density, atom, output)
        })
        .into_iter()
        .collect()
    }

    /// Project one auxiliary group at a time as `S_A (k x R) * P[R, R]^T`,
    /// where `R` is the group's AO support.  Blocks missing from the support
    /// of one channel are zero in the panel, so the product equals the
    /// per-block sums; the requested per-block entries are then copied out.
    /// The GEMM goes through the BLAS backend (Accelerate on macOS), whose
    /// result for fixed operands does not depend on the calling thread.
    fn project_density_atoms(
        &self,
        density: &[Real],
        atoms: &[ProjectionAtom],
        projected: &mut [Real],
    ) -> Result<()> {
        let first_output = atoms.first().map_or(0, |atom| atom.output.start);
        let mut gathered = Vec::new();
        let mut product = Vec::new();
        for atom in atoms {
            if atom.rows.is_empty() {
                continue;
            }
            let panel = self.auxiliary_panel(atom.blocks.clone(), atom.auxiliary.clone())?;
            let width = panel.width();
            // The runs tile all `width` columns, so every gathered entry is
            // overwritten below and only new capacity needs initializing.
            gathered.resize(width * width, 0.0);
            for &(row_ao, row_len, row_col) in &panel.runs {
                for local_row in 0..row_len {
                    let row = row_ao + local_row;
                    let density_row = &density[row * self.nao..(row + 1) * self.nao];
                    let gathered_row = &mut gathered
                        [(row_col + local_row) * width..(row_col + local_row + 1) * width];
                    for &(col_ao, col_len, col_col) in &panel.runs {
                        gathered_row[col_col..col_col + col_len]
                            .copy_from_slice(&density_row[col_ao..col_ao + col_len]);
                    }
                }
            }
            let naux = atom.auxiliary.len();
            product.clear();
            product.resize(naux * width, 0.0);
            let gathered_view = ArrayView2::from_shape((width, width), &gathered)
                .expect("ACP gathered density panel shape");
            let product_view = ndarray::ArrayViewMut2::from_shape((naux, width), &mut product)
                .expect("ACP projection panel shape");
            algebra::blas::gemm_update_into(panel.overlap.view(), gathered_view.t(), product_view, 1.0, 0.0)
                .expect("ACP projection panel shapes are consistent");

            let mut offset = atom.output.start - first_output;
            for block in &self.overlap_blocks[atom.blocks.clone()] {
                let column = panel.column(block.ao_offset);
                let ncols = block.values.ncols();
                for local_aux in 0..block.values.nrows() {
                    let row = block.aux_offset - atom.auxiliary.start + local_aux;
                    let source = &product[row * width + column..row * width + column + ncols];
                    projected[offset..offset + ncols].copy_from_slice(source);
                    offset += ncols;
                }
            }
        }
        Ok(())
    }

    /// Gather the blocks of one auxiliary group into a dense `(k x R)` panel
    /// over the union `R` of their AO shells.
    fn auxiliary_panel(
        &self,
        blocks: Range<usize>,
        auxiliary: Range<usize>,
    ) -> Result<AuxiliaryPanel> {
        let blocks_slice = &self.overlap_blocks[blocks];
        // Shell width at each first AO, then the panel column of each shell,
        // found by one ascending AO scan instead of sorting the blocks.
        let mut shell_width = vec![0usize; self.nao];
        for block in blocks_slice {
            let ncols = block.values.ncols();
            match shell_width[block.ao_offset] {
                0 => shell_width[block.ao_offset] = ncols,
                width if width != ncols => {
                    return Err(Error::InvalidInput(
                        "ACP projector blocks disagree on an AO shell width".to_string(),
                    ))
                }
                _ => {}
            }
        }
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        let mut shell_column = shell_width;
        let mut width = 0;
        for ao_offset in 0..self.nao {
            let ncols = shell_column[ao_offset];
            if ncols == 0 {
                continue;
            }
            match runs.last_mut() {
                Some(run) if run.0 + run.1 == ao_offset => run.1 += ncols,
                Some(run) if run.0 + run.1 > ao_offset => {
                    return Err(Error::InvalidInput(
                        "ACP projector blocks overlap in AO space".to_string(),
                    ))
                }
                _ => runs.push((ao_offset, ncols, width)),
            }
            shell_column[ao_offset] = width;
            width += ncols;
        }
        let mut overlap = vec![0.0; auxiliary.len() * width];
        for block in blocks_slice {
            let column = shell_column[block.ao_offset];
            let row = block.aux_offset - auxiliary.start;
            let ncols = block.values.ncols();
            for (local, values) in block.values.rows().into_iter().enumerate() {
                let target = &mut overlap[(row + local) * width + column..][..ncols];
                for (target, &value) in target.iter_mut().zip(values.iter()) {
                    *target = value;
                }
            }
        }
        let overlap = Array2::from_shape_vec((auxiliary.len(), width), overlap)
            .expect("ACP panel shape matches its storage");
        Ok(AuxiliaryPanel { runs, overlap })
    }

    /// Group consecutive auxiliary channels whose AO shell supports are
    /// nested.  Channels of one atom share a center, so their screened
    /// supports nest and they form one panel; unrelated atoms rarely do.
    fn hamiltonian_groups(&self) -> Vec<(Range<usize>, Range<usize>)> {
        let mut groups: Vec<(Range<usize>, Range<usize>)> = Vec::new();
        let mut support: Vec<usize> = Vec::new();
        let mut first = 0;
        while first < self.overlap_blocks.len() {
            let aux_offset = self.overlap_blocks[first].aux_offset;
            let naux = self.overlap_blocks[first].values.nrows();
            let mut last = first + 1;
            while last < self.overlap_blocks.len()
                && self.overlap_blocks[last].aux_offset == aux_offset
            {
                last += 1;
            }
            let mut channel: Vec<usize> = self.overlap_blocks[first..last]
                .iter()
                .map(|block| block.ao_offset)
                .collect();
            channel.sort_unstable();
            channel.dedup();
            let merge = match groups.last() {
                Some((_, auxiliary)) if auxiliary.end == aux_offset => {
                    if is_sorted_subset(&channel, &support) {
                        true
                    } else if is_sorted_subset(&support, &channel) {
                        support = channel.clone();
                        true
                    } else {
                        false
                    }
                }
                _ => false,
            };
            if merge {
                let group = groups.last_mut().unwrap();
                group.0.end = last;
                group.1.end = aux_offset + naux;
            } else {
                groups.push((first..last, aux_offset..aux_offset + naux));
                support = channel;
            }
            first = last;
        }
        groups
    }

    /// Accumulate `S_ACP diag(c_ACP) S_ACP^T` as one GEMM per auxiliary group,
    /// scattered into contiguous AO runs.  Workers own disjoint row ranges of
    /// a standard-layout Hamiltonian.
    pub(super) fn accumulate_hamiltonian_panels(&self, hamiltonian: &mut Array2<Real>) -> Result<()> {
        if !hamiltonian.is_standard_layout() {
            let mut contribution = Array2::zeros(hamiltonian.dim());
            self.accumulate_hamiltonian_panels(&mut contribution)?;
            *hamiltonian += &contribution;
            return Ok(());
        }
        let mut panels = Vec::new();
        let mut flops = 0usize;
        for (blocks, auxiliary) in self.hamiltonian_groups() {
            let panel = self.auxiliary_panel(blocks, auxiliary.clone())?;
            let mut weighted = panel.overlap.clone();
            for (mut row, &weight) in weighted
                .rows_mut()
                .into_iter()
                .zip(self.weights.slice(ndarray::s![auxiliary.clone()]))
            {
                row *= weight;
            }
            flops = flops.saturating_add(panel.width() * panel.width() * auxiliary.len());
            panels.push((panel, weighted));
        }
        let nao = self.nao;
        let data = hamiltonian
            .as_slice_mut()
            .expect("standard-layout ACP Hamiltonian");
        let workers = crate::parallel::thread_count(nao, flops, ACP_PROJECT_MIN_TERMS_PER_WORKER);
        if workers == 1 {
            return accumulate_hamiltonian_rows(&panels, nao, 0..nao, data);
        }
        // Disjoint row blocks, claimed dynamically; each output row sees the
        // same panel order as the serial pass.
        let chunk_rows = nao.div_ceil(4 * workers);
        let items: Vec<_> = data.chunks_mut(chunk_rows * nao).collect();
        crate::parallel::map_dynamic(items, workers, |index, chunk| {
            let start = index * chunk_rows;
            accumulate_hamiltonian_rows(&panels, nao, start..start + chunk.len() / nao, chunk)
        })
        .into_iter()
        .collect()
    }
    /// `dE/dCN_A = sum_k dc_k/dCN_A * (S^T P S)_kk` over the auxiliary
    /// functions `k` of atom `A`; `weight_derivatives[k]` is `dc_k/dCN` of the
    /// function's own atom, the only atom its weight depends on.
    pub(super) fn energy_cn_derivative_from_supported_projection(
        &self,
        projected: &[Real],
        weight_derivatives: &[Real],
        auxiliary_atom_counts: &[usize],
    ) -> Result<Array1<Real>> {
        let invalid =
            || Error::InvalidInput("ACP supported CN derivative needs finite, compatible inputs".to_string());
        if projected.len() != self.projection_terms_per_target
            || weight_derivatives.len() != self.naux
            || auxiliary_atom_counts.iter().sum::<usize>() != self.naux
            || !projected.iter().all(|value| value.is_finite())
            || !weight_derivatives.iter().all(|value| value.is_finite())
        {
            return Err(invalid());
        }
        // Blocks are ordered by auxiliary offset, so each atom owns one block
        // range and one projected range.
        let natoms = auxiliary_atom_counts.len();
        let mut atom_blocks = Vec::with_capacity(natoms + 1);
        let mut atom_offsets = Vec::with_capacity(natoms + 1);
        let (mut block, mut offset, mut auxiliary_end) = (0usize, 0usize, 0usize);
        for &count in auxiliary_atom_counts {
            atom_blocks.push(block);
            atom_offsets.push(offset);
            auxiliary_end += count;
            while let Some(next) = self.overlap_blocks.get(block) {
                if next.aux_offset >= auxiliary_end {
                    break;
                }
                offset += next.values.len();
                block += 1;
            }
        }
        atom_blocks.push(block);
        atom_offsets.push(offset);
        if block != self.overlap_blocks.len() || offset != projected.len() {
            return Err(invalid());
        }
        let mut auxiliary_starts = Vec::with_capacity(natoms + 1);
        auxiliary_starts.push(0usize);
        for &count in auxiliary_atom_counts {
            auxiliary_starts.push(auxiliary_starts.last().unwrap() + count);
        }
        let chunks = natoms.min(ACP_ATOM_CHUNKS);
        let workers = crate::parallel::thread_count(chunks, projected.len(), ACP_PROJECT_MIN_TERMS_PER_WORKER);
        // Each atom accumulates its own populations in block order, exactly
        // as one pass over all blocks would.
        let parts = crate::parallel::map_chunks(chunks, workers, |chunk| -> Result<Vec<Real>> {
            let atoms = crate::parallel::chunk_range(natoms, chunks, chunk);
            let mut derivative = Vec::with_capacity(atoms.len());
            let mut populations = Vec::new();
            for atom in atoms {
                let auxiliary = auxiliary_starts[atom]..auxiliary_starts[atom + 1];
                populations.clear();
                populations.resize(auxiliary.len(), 0.0);
                let mut offset = atom_offsets[atom];
                for block in &self.overlap_blocks[atom_blocks[atom]..atom_blocks[atom + 1]] {
                    if block.aux_offset < auxiliary.start
                        || block.aux_offset + block.values.nrows() > auxiliary.end
                    {
                        return Err(invalid());
                    }
                    for local in 0..block.values.nrows() {
                        let population = &mut populations[block.aux_offset - auxiliary.start + local];
                        for local_ao in 0..block.values.ncols() {
                            *population += block.values[[local, local_ao]] * projected[offset];
                            offset += 1;
                        }
                    }
                }
                let mut value = 0.0;
                for (&population, &weight) in populations.iter().zip(&weight_derivatives[auxiliary]) {
                    if !population.is_finite() {
                        return Err(Error::InvalidInput(
                            "ACP supported CN derivative contains non-finite values".to_string(),
                        ));
                    }
                    if population != 0.0 {
                        value += weight * population;
                    }
                }
                derivative.push(value);
            }
            Ok(derivative)
        });
        let mut derivative = Vec::with_capacity(natoms);
        for part in parts {
            derivative.extend(part?);
        }
        if !derivative.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "ACP supported CN derivative contains non-finite values".to_string(),
            ));
        }
        Ok(Array1::from(derivative))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn screened_cn_gradient_matches_projected_response() {
        use crate::xtb::gxtb::environment::gxtb_internal_coordination_numbers_with_derivatives;
        use mctc::io::Element;
        use nalgebra::Point3;

        let structure = Structure::new(
            vec![Element::Hydrogen; 3],
            vec![
                Point3::origin(),
                Point3::new(1.2, 0.4, 0.2),
                Point3::new(12.0, 0.3, -0.1),
            ],
        )
        .unwrap();
        let shell = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![0.8],
            coefficients: vec![1.0],
            gamma: 0.0,
        };
        let atom_shells = vec![vec![shell]; 3];
        let basis = BasisSet::from_atom_cgtos(&structure, atom_shells.clone()).unwrap();
        let model = AcpModel::new(AcpParameters {
            global: AcpGlobalParameters {
                coefficient_cn_scale: 0.15,
            },
            elements: vec![AcpElementParameters {
                atomic_number: 1,
                average_coordination_number: 1.0,
                channels: vec![
                    AcpChannelParameters {
                        angular: 0,
                        coefficient: 0.4,
                        exponent: 0.2,
                    },
                    AcpChannelParameters {
                        angular: 1,
                        coefficient: -0.3,
                        exponent: 2.0,
                    },
                    AcpChannelParameters {
                        angular: 2,
                        coefficient: 0.2,
                        exponent: 0.5,
                    },
                ],
            }],
        })
        .unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let (cn, dcndr, _) =
            gxtb_internal_coordination_numbers_with_derivatives(&structure, translations.view())
                .unwrap();
        let source = model.projector_source(&structure, &basis, &cn).unwrap();
        let mut supports = vec![0; source.naux];
        for block in &source.overlap_blocks {
            for auxiliary in block.aux_offset..block.aux_offset + block.values.nrows() {
                supports[auxiliary] += block.values.ncols();
            }
        }
        assert!(supports.iter().max() > supports.iter().min());
        let density = array![[0.8, 0.03, -0.02], [0.03, 0.6, 0.04], [-0.02, 0.04, 0.5]];
        let actual = model
            .fixed_density_gradient_components_and_basis_derivative_impl(
                &structure,
                &basis,
                &cn,
                &source,
                density.view(),
                dcndr.view(),
                None,
            )
            .unwrap();
        let full_projection = source.project_density(density.view()).unwrap();
        let weight_derivatives = model.auxiliary_weight_cn_derivatives(&structure).unwrap();
        let cn_response = source
            .energy_cn_derivative_from_projected(full_projection.view(), weight_derivatives.view())
            .unwrap();
        let mut largest_cn: Real = 0.0;
        for atom in 0..3 {
            for axis in 0..3 {
                let expected: Real = (0..3)
                    .map(|cn_atom| cn_response[cn_atom] * dcndr[[axis, atom, cn_atom]])
                    .sum();
                largest_cn = largest_cn.max(expected.abs());
                assert!(
                    (actual.fixed_density.cn_coefficient[[atom, axis]] - expected).abs() < 1e-13
                );
            }
        }
        assert!(largest_cn > 1.0e-8);
    }
}
