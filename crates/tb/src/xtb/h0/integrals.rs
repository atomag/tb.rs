// xTB H0 integral generation and materialization algorithms.


#[derive(Debug, Clone, PartialEq, Eq)]
struct H0PreparedMetadataKey {
    natoms: usize,
    elements: Vec<Element>,
    element_map: Vec<Element>,
    h0_ptr: usize,
    mshell: usize,
    ntyp: usize,
    nsh: usize,
    nao: usize,
    intcut_bits: u64,
    nsh_at: Vec<usize>,
    ish_at: Vec<usize>,
    sh2type: Vec<usize>,
    nao_sh: Vec<usize>,
    iao_sh: Vec<usize>,
    nsh_id: Vec<usize>,
    cgtos_ptr: usize,
    cgtos_len: usize,
}

/// Reusable basis/element metadata for H0 forward and derivative kernels.
#[derive(Debug, Clone, Default)]
pub(crate) struct H0PreparedMetadata {
    key: Option<H0PreparedMetadataKey>,
    atom_type_indices: Vec<usize>,
    shell_cgto_indices: Vec<usize>,
    shell_meta: Vec<H0ShellMeta>,
    shell_pair_screening_cutoff2: Vec<Real>,
}

impl H0PreparedMetadata {
    fn ensure(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        h0: &CoreHamiltonian,
    ) -> Result<()> {
        let key = H0PreparedMetadataKey::from_inputs(structure, basis, h0);
        if self.key.as_ref() == Some(&key) {
            return Ok(());
        }

        prepare_atom_type_indices(structure, basis, h0, &mut self.atom_type_indices)?;
        prepare_shell_cgto_indices(basis, &mut self.shell_cgto_indices)?;
        prepare_shell_metadata(basis, h0, &self.atom_type_indices, &mut self.shell_meta)?;
        prepare_shell_pair_screening_cutoffs(
            basis,
            &self.shell_cgto_indices,
            basis.intcut,
            &mut self.shell_pair_screening_cutoff2,
        )?;
        self.key = Some(key);
        Ok(())
    }

    #[inline]
    fn atom_type_indices(&self) -> &[usize] {
        &self.atom_type_indices
    }

    #[inline]
    fn shell_cgto_indices(&self) -> &[usize] {
        &self.shell_cgto_indices
    }

    #[inline]
    fn shell_meta(&self) -> &[H0ShellMeta] {
        &self.shell_meta
    }

    #[inline]
    fn shell_pair_screening_cutoff2(&self) -> &[Real] {
        &self.shell_pair_screening_cutoff2
    }
}

impl H0PreparedMetadataKey {
    fn from_inputs(structure: &Structure, basis: &BasisSet, h0: &CoreHamiltonian) -> Self {
        Self {
            natoms: structure.natoms,
            elements: structure.elements.clone(),
            element_map: h0.element_map.clone(),
            h0_ptr: h0 as *const CoreHamiltonian as usize,
            mshell: h0.mshell,
            ntyp: h0.ntyp,
            nsh: basis.nsh,
            nao: basis.nao(),
            intcut_bits: basis.intcut.to_bits(),
            nsh_at: basis.nsh_at.clone(),
            ish_at: basis.ish_at.clone(),
            sh2type: basis.sh2type.clone(),
            nao_sh: basis.nao_sh.clone(),
            iao_sh: basis.iao_sh.clone(),
            nsh_id: basis.nsh_id.clone(),
            cgtos_ptr: basis.cgtos.as_ptr() as usize,
            cgtos_len: basis.cgtos.len(),
        }
    }
}

impl HamiltonianIntegrals {
    pub(crate) fn empty() -> Self {
        Self {
            overlap: Array2::zeros((0, 0)),
            overlap_shells: ShellColumnIndex::from_columns(Vec::new()),
            multipole_blocks: Vec::new(),
            multipole_values: Vec::new(),
            multipole_shells: ShellColumnIndex::from_columns(Vec::new()),
            multipole_fock_shells: ShellColumnIndex::from_columns(Vec::new()),
        }
    }

    /// Decode directed AO records directly into the final sparse representation.
    /// The component map is S, Dx, Dy, Dz and six native-order quadrupoles.
    /// Nonzero support and reverse-block semantics match `from_dense` exactly.
    #[cfg(any(feature = "webgpu", test))]
    pub(crate) fn from_interleaved_f32<const STRIDE: usize>(
        basis: &BasisSet,
        records: &[[f32; STRIDE]],
        components: [usize; 10],
    ) -> Result<Self> {
        let nao = basis.nao();
        let square = nao
            .checked_mul(nao)
            .ok_or_else(|| Error::InvalidInput("integral record extent overflows usize".into()))?;
        if records.len() != square || components.iter().any(|&c| c >= STRIDE) {
            return Err(Error::InvalidInput("invalid integral record extent or components".into()));
        }
        Self::from_record_reader(basis, |row, col, component| records[row * nao + col][components[component]])
    }

    /// Decode a dense or tile-backed record reader into final shell-block storage.
    #[cfg(any(feature = "webgpu", test))]
    pub(crate) fn from_record_reader(
        basis: &BasisSet,
        read: impl Fn(usize, usize, usize) -> f32,
    ) -> Result<Self> {
        let nao = basis.nao();
        if basis.iao_sh.len() < basis.nsh || basis.nao_sh.len() < basis.nsh {
            return Err(Error::InvalidInput(
                "integral records and basis have inconsistent extents".into(),
            ));
        }
        for shell in 0..basis.nsh {
            if basis.iao_sh[shell]
                .checked_add(basis.nao_sh[shell])
                .is_none_or(|end| end > nao)
            {
                return Err(Error::InvalidInput(
                    "integral shell span exceeds AO extent".into(),
                ));
            }
        }
        let overlap = Array2::from_shape_fn((nao, nao), |(row, col)| {
            Real::from(read(row, col, 0))
        });
        let mut overlap_shells = vec![Vec::new(); basis.nsh];
        let mut multipole_blocks = Vec::new();
        let mut value_len = 0usize;
        for col_shell in 0..basis.nsh {
            for row_shell in 0..basis.nsh {
                let span = AoShellBlockSpan {
                    row_shell,
                    col_shell,
                    row_start: basis.iao_sh[row_shell],
                    col_start: basis.iao_sh[col_shell],
                    nrows: basis.nao_sh[row_shell],
                    ncols: basis.nao_sh[col_shell],
                };
                if dense_overlap_block_nonzero(&overlap, span) {
                    overlap_shells[col_shell].push(span);
                }
                let active = (span.row_start..span.row_start + span.nrows).any(|row| {
                    (span.col_start..span.col_start + span.ncols)
                        .any(|col| (1..10).any(|c| read(row, col, c) != 0.0))
                });
                if active {
                    multipole_blocks.push(SparseMultipoleBlock {
                        span,
                        reverse_block: None,
                        value_start: value_len,
                    });
                    value_len = value_len
                        .checked_add(SparseMultipoleBlock::value_len_for_span(span))
                        .ok_or_else(|| {
                            Error::InvalidInput("sparse integral payload overflows usize".into())
                        })?;
                }
            }
        }
        // Allocate once after support discovery. No AO-square component arrays
        // or per-shell temporary vectors are needed, including for dense support.
        let mut multipole_values = vec![0.0; value_len];
        for block in &multipole_blocks {
            let span = block.span;
            let block_len = span.nrows * span.ncols;
            for component in 0..9 {
                let start = block.value_start + component * block_len;
                for (row_offset, dst) in multipole_values[start..start + block_len]
                    .chunks_exact_mut(span.ncols)
                    .enumerate()
                {
                    let row = span.row_start + row_offset;
                    for (col, dst) in dst.iter_mut().enumerate() {
                        *dst = Real::from(read(row, span.col_start + col, component + 1));
                    }
                }
            }
        }
        sort_and_dedup_overlap_columns(&mut overlap_shells);
        finalize_multipole_blocks(basis.nsh, &mut multipole_blocks);
        let multipole_shells = build_multipole_shell_index(basis.nsh, &multipole_blocks);
        let multipole_fock_shells = build_multipole_fock_index(basis.nsh, &multipole_blocks);
        Ok(Self {
            overlap,
            overlap_shells: ShellColumnIndex::from_columns(overlap_shells),
            multipole_blocks,
            multipole_values,
            multipole_shells,
            multipole_fock_shells,
        })
    }

    pub fn from_dense(
        basis: &BasisSet,
        overlap: Array2<Real>,
        dipole: [Array2<Real>; 3],
        quadrupole: [Array2<Real>; 6],
    ) -> Self {
        let mut overlap_shells = vec![Vec::new(); basis.nsh];
        let mut multipole_blocks = Vec::new();
        let mut multipole_values = Vec::new();

        for col_shell in 0..basis.nsh {
            let col_start = basis.iao_sh[col_shell];
            let ncols = basis.nao_sh[col_shell];
            for row_shell in 0..basis.nsh {
                let row_start = basis.iao_sh[row_shell];
                let nrows = basis.nao_sh[row_shell];
                let span = AoShellBlockSpan {
                    row_shell,
                    col_shell,
                    row_start,
                    col_start,
                    nrows,
                    ncols,
                };
                if dense_overlap_block_nonzero(&overlap, span) {
                    overlap_shells[col_shell].push(span);
                }
                if let Some(block) = sparse_multipole_block_from_dense(
                    span,
                    &dipole,
                    &quadrupole,
                    &mut multipole_values,
                ) {
                    multipole_blocks.push(block);
                }
            }
        }

        sort_and_dedup_overlap_columns(&mut overlap_shells);
        let mut multipole_blocks = multipole_blocks;
        finalize_multipole_blocks(basis.nsh, &mut multipole_blocks);
        let multipole_shells = build_multipole_shell_index(basis.nsh, &multipole_blocks);
        let multipole_fock_shells = build_multipole_fock_index(basis.nsh, &multipole_blocks);
        Self {
            overlap,
            overlap_shells: ShellColumnIndex::from_columns(overlap_shells),
            multipole_blocks,
            multipole_values,
            multipole_shells,
            multipole_fock_shells,
        }
    }

    pub(crate) fn from_shell_multipole_blocks(
        basis: &BasisSet,
        overlap: Array2<Real>,
        mut shell_multipoles: Vec<Option<Vec<Real>>>,
    ) -> Self {
        let nsh = basis.nsh;
        debug_assert_eq!(shell_multipoles.len(), nsh * nsh);
        // Fixed column-shell chunks own the column-major slice of shell
        // pairs `col * nsh + row`. Pass one indexes each chunk's overlap spans
        // and nonzero multipole blocks; pass two copies the kept buffers into
        // the chunk's disjoint slice of `multipole_values`. Concatenating in
        // chunk order reproduces the serial column-major traversal exactly.
        const COLUMN_CHUNKS: usize = 64;
        let chunks = COLUMN_CHUNKS.min(nsh.max(1));
        let column_range = |chunk: usize| crate::parallel::chunk_range(nsh, chunks, chunk);
        let workers = crate::parallel::thread_count(chunks, nsh * nsh, 1 << 12);
        let nao = overlap.ncols();
        let overlap_rows = overlap.as_slice();
        let block_nonzero = |span: AoShellBlockSpan| match overlap_rows {
            Some(data) => (span.row_start..span.row_start + span.nrows).any(|row| {
                let first = row * nao + span.col_start;
                data[first..first + span.ncols].iter().any(|&value| value != 0.0)
            }),
            None => dense_overlap_block_nonzero(&overlap, span),
        };
        let span_of = |row_shell: usize, col_shell: usize| AoShellBlockSpan {
            row_shell,
            col_shell,
            row_start: basis.iao_sh[row_shell],
            col_start: basis.iao_sh[col_shell],
            nrows: basis.nao_sh[row_shell],
            ncols: basis.nao_sh[col_shell],
        };
        let buffers = &shell_multipoles;
        let indexed = crate::parallel::map_chunks(chunks, workers, |chunk| {
            let mut columns = Vec::new();
            let mut blocks = Vec::new();
            let mut values = 0;
            for col_shell in column_range(chunk) {
                let mut spans = Vec::new();
                for row_shell in 0..nsh {
                    let span = span_of(row_shell, col_shell);
                    if block_nonzero(span) {
                        spans.push(span);
                    }
                    let Some(buf) = &buffers[col_shell * nsh + row_shell] else {
                        continue;
                    };
                    if span.nrows > 0 && span.ncols > 0 && buf.iter().any(|&v| v != 0.0) {
                        debug_assert_eq!(buf.len(), SparseMultipoleBlock::value_len_for_span(span));
                        blocks.push(SparseMultipoleBlock {
                            span,
                            reverse_block: None,
                            value_start: values,
                        });
                        values += buf.len();
                    }
                }
                spans.sort_by_key(|span| span.row_start);
                spans.dedup();
                columns.push(spans);
            }
            (columns, blocks, values)
        });

        let total_values = indexed.iter().map(|(_, _, values)| values).sum();
        let mut multipole_values = vec![0.0; total_values];
        let mut overlap_shells = Vec::with_capacity(nsh);
        let mut multipole_blocks =
            Vec::with_capacity(indexed.iter().map(|(_, blocks, _)| blocks.len()).sum());
        let mut copies = Vec::with_capacity(chunks);
        let mut values_rest = multipole_values.as_mut_slice();
        let mut buffers_rest = shell_multipoles.as_mut_slice();
        let mut offset = 0;
        for (chunk, (columns, blocks, values)) in indexed.into_iter().enumerate() {
            overlap_shells.extend(columns);
            let first_block = multipole_blocks.len();
            multipole_blocks.extend(blocks.into_iter().map(|mut block| {
                block.value_start += offset;
                block
            }));
            let (target, tail) = std::mem::take(&mut values_rest).split_at_mut(values);
            values_rest = tail;
            let (source, tail) =
                std::mem::take(&mut buffers_rest).split_at_mut(column_range(chunk).len() * nsh);
            buffers_rest = tail;
            let first_pair = column_range(chunk).start * nsh;
            copies.push((first_block..multipole_blocks.len(), offset, first_pair, target, source));
            offset += values;
        }
        let blocks = &multipole_blocks;
        crate::parallel::map_dynamic(copies, workers, |_, (kept, offset, first_pair, target, source)| {
            for block in &blocks[kept] {
                let pair = block.span.col_shell * nsh + block.span.row_shell - first_pair;
                let buf = source[pair].take().expect("indexed multipole block keeps its buffer");
                let first = block.value_start - offset;
                target[first..first + buf.len()].copy_from_slice(&buf);
            }
            // Free the remaining (all-zero or empty) buffers on this worker too.
            source.iter_mut().for_each(|buf| drop(buf.take()));
        });
        finalize_multipole_blocks(basis.nsh, &mut multipole_blocks);
        let multipole_shells = build_multipole_shell_index(basis.nsh, &multipole_blocks);
        let multipole_fock_shells = build_multipole_fock_index(basis.nsh, &multipole_blocks);
        Self {
            overlap,
            overlap_shells: ShellColumnIndex::from_columns(overlap_shells),
            multipole_blocks,
            multipole_values,
            multipole_shells,
            multipole_fock_shells,
        }
    }

    #[inline]
    pub(crate) fn dipole_value(
        &self,
        block: &SparseMultipoleBlock,
        component: usize,
        row_offset: usize,
        col_offset: usize,
    ) -> Real {
        block.dipole_value(&self.multipole_values, component, row_offset, col_offset)
    }

    #[inline]
    pub(crate) fn quadrupole_value(
        &self,
        block: &SparseMultipoleBlock,
        component: usize,
        row_offset: usize,
        col_offset: usize,
    ) -> Real {
        block.quadrupole_value(&self.multipole_values, component, row_offset, col_offset)
    }

    pub(crate) fn overlap_blocks(&self, col_shell: usize) -> &[AoShellBlockSpan] {
        self.overlap_shells.column(col_shell)
    }

    pub(crate) fn multipole_block_ids(&self, col_shell: usize) -> &[usize] {
        self.multipole_shells.column(col_shell)
    }

    pub(crate) fn multipole_fock_refs(&self, col_shell: usize) -> &[MultipoleFockRef] {
        self.multipole_fock_shells.column(col_shell)
    }

    pub(crate) fn multipole_fock_descriptor(
        &self,
        fock_ref: MultipoleFockRef,
    ) -> Option<SparseMultipoleFockDescriptor> {
        let block = self.multipole_blocks.get(fock_ref.block_idx)?;
        let (col_shell, row_shell, col_start, row_start, col_len, row_len) = if fock_ref.transposed
        {
            (
                block.span.row_shell,
                block.span.col_shell,
                block.span.row_start,
                block.span.col_start,
                block.span.nrows,
                block.span.ncols,
            )
        } else {
            (
                block.span.col_shell,
                block.span.row_shell,
                block.span.col_start,
                block.span.row_start,
                block.span.ncols,
                block.span.nrows,
            )
        };

        Some(SparseMultipoleFockDescriptor {
            block_idx: fock_ref.block_idx,
            reverse_idx: block.reverse_block,
            transposed: fock_ref.transposed,
            col_shell,
            row_shell,
            col_start,
            row_start,
            col_len,
            row_len,
        })
    }

    pub fn materialize_dipole_dense(&self, nao: usize) -> [Array2<Real>; 3] {
        let mut dense = std::array::from_fn(|_| Array2::zeros((nao, nao)));
        for block in &self.multipole_blocks {
            for row_offset in 0..block.span.nrows {
                let row = block.span.row_start + row_offset;
                for col_offset in 0..block.span.ncols {
                    let col = block.span.col_start + col_offset;
                    for (component, matrix) in dense.iter_mut().enumerate() {
                        matrix[[row, col]] +=
                            self.dipole_value(block, component, row_offset, col_offset);
                    }
                }
            }
        }
        dense
    }

    pub fn materialize_quadrupole_dense(&self, nao: usize) -> [Array2<Real>; 6] {
        let mut dense = std::array::from_fn(|_| Array2::zeros((nao, nao)));
        for block in &self.multipole_blocks {
            for row_offset in 0..block.span.nrows {
                let row = block.span.row_start + row_offset;
                for col_offset in 0..block.span.ncols {
                    let col = block.span.col_start + col_offset;
                    for (component, matrix) in dense.iter_mut().enumerate() {
                        matrix[[row, col]] +=
                            self.quadrupole_value(block, component, row_offset, col_offset);
                    }
                }
            }
        }
        dense
    }

    /// Materialize the AO-side multipole descriptors in the global origin
    /// convention used by the recovered closed-binary `addanisotropich1_`
    /// replay.
    ///
    /// Sparse multipole blocks are stored in the atom-centered convention used
    /// by the CAMM/Mulliken moment builder: for each AO pair the origin is the
    /// column AO atom.  The `setvsdq_` potential buffers recovered from g-xTB
    /// are already global-origin descriptor potentials.  Replaying
    /// `addanisotropich1_` therefore requires shifting the AO descriptors to
    /// the same global-origin convention without changing the stored local
    /// integrals consumed by CAMM construction.
    ///
    /// The quadrupole channel keeps the internal packed traceless descriptor
    /// ordering `[xx, xy, xz, yy, yz, zz]`, matching the packed values stored
    /// in `multipole_values`.
    pub fn materialize_global_origin_multipoles_dense(
        &self,
        basis: &BasisSet,
        structure: &Structure,
    ) -> Result<([Array2<Real>; 3], [Array2<Real>; 6])> {
        let nao = basis.nao();
        if self.overlap.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "global-origin multipole materialization overlap shape mismatch: got {:?}, expected ({nao}, {nao})",
                self.overlap.dim()
            )));
        }
        let ao_atom = h0_ao_atom_map(basis, structure.natoms)?;
        let mut dipole = std::array::from_fn(|_| Array2::zeros((nao, nao)));
        let mut quadrupole = std::array::from_fn(|_| Array2::zeros((nao, nao)));

        for block in &self.multipole_blocks {
            for row_offset in 0..block.span.nrows {
                let row = block.span.row_start + row_offset;
                for col_offset in 0..block.span.ncols {
                    let col = block.span.col_start + col_offset;
                    let col_atom = ao_atom[col];
                    let position = structure.positions[col_atom];
                    let r = [position.x, position.y, position.z];
                    let s = self.overlap[[row, col]];

                    let d_local = [
                        self.dipole_value(block, 0, row_offset, col_offset),
                        self.dipole_value(block, 1, row_offset, col_offset),
                        self.dipole_value(block, 2, row_offset, col_offset),
                    ];
                    for component in 0..3 {
                        dipole[component][[row, col]] += d_local[component] + r[component] * s;
                    }

                    let qxx_shift = 2.0 * r[0] * d_local[0] + r[0] * r[0] * s;
                    let qxy_shift = r[0] * d_local[1] + r[1] * d_local[0] + r[0] * r[1] * s;
                    let qxz_shift = r[0] * d_local[2] + r[2] * d_local[0] + r[0] * r[2] * s;
                    let qyy_shift = 2.0 * r[1] * d_local[1] + r[1] * r[1] * s;
                    let qyz_shift = r[1] * d_local[2] + r[2] * d_local[1] + r[1] * r[2] * s;
                    let qzz_shift = 2.0 * r[2] * d_local[2] + r[2] * r[2] * s;
                    let trace_shift = 0.5 * (qxx_shift + qyy_shift + qzz_shift);
                    let q_shift = [
                        1.5 * qxx_shift - trace_shift,
                        1.5 * qxy_shift,
                        1.5 * qxz_shift,
                        1.5 * qyy_shift - trace_shift,
                        1.5 * qyz_shift,
                        1.5 * qzz_shift - trace_shift,
                    ];

                    for component in 0..6 {
                        quadrupole[component][[row, col]] += self
                            .quadrupole_value(block, component, row_offset, col_offset)
                            + q_shift[component];
                    }
                }
            }
        }

        Ok((dipole, quadrupole))
    }

    pub(crate) fn debug_sparse_summary_if_requested(&self, label: &str) {
        if diagnostic_env_var_os!("TB_DEBUG_SPARSE_INTS").is_none() {
            return;
        }

        let nao = self.overlap.nrows();
        let overlap_spans = self.overlap_shells.total_entries();
        let multipole_refs = self.multipole_shells.total_entries();
        let multipole_fock_refs = self.multipole_fock_shells.total_entries();
        let block_entries = self
            .multipole_blocks
            .iter()
            .map(|block| block.span.nrows * block.span.ncols)
            .sum::<usize>();
        let value_count = self.multipole_values.len();
        let dense_multipole_values = 9usize.saturating_mul(nao).saturating_mul(nao);
        let dense_multipole_mib =
            (dense_multipole_values * size_of::<Real>()) as f64 / (1024.0 * 1024.0);
        let sparse_value_mib = (value_count * size_of::<Real>()) as f64 / (1024.0 * 1024.0);
        let overlap_index_mib = ((overlap_spans * size_of::<AoShellBlockSpan>())
            + (self.overlap_shells.offset_count() * size_of::<u32>()))
            as f64
            / (1024.0 * 1024.0);
        let multipole_ref_mib = ((multipole_refs * size_of::<usize>())
            + (self.multipole_shells.offset_count() * size_of::<u32>()))
            as f64
            / (1024.0 * 1024.0);
        let multipole_fock_ref_mib = ((multipole_fock_refs * size_of::<MultipoleFockRef>())
            + (self.multipole_fock_shells.offset_count() * size_of::<u32>()))
            as f64
            / (1024.0 * 1024.0);
        let multipole_meta_mib = (self.multipole_blocks.len() * size_of::<SparseMultipoleBlock>())
            as f64
            / (1024.0 * 1024.0);
        let sparse_total_mib = sparse_value_mib
            + overlap_index_mib
            + multipole_ref_mib
            + multipole_fock_ref_mib
            + multipole_meta_mib;

        eprintln!(
            "DBG_SPARSE_INTS label={} nao={} overlap_spans={} multipole_blocks={} multipole_refs={} multipole_fock_refs={} block_entries={} dense_mp_mib={:.3} sparse_values_mib={:.3} sparse_meta_mib={:.3} overlap_index_mib={:.3} multipole_ref_mib={:.3} multipole_fock_ref_mib={:.3} sparse_total_mib={:.3}",
            label,
            nao,
            overlap_spans,
            self.multipole_blocks.len(),
            multipole_refs,
            multipole_fock_refs,
            block_entries,
            dense_multipole_mib,
            sparse_value_mib,
            multipole_meta_mib,
            overlap_index_mib,
            multipole_ref_mib,
            multipole_fock_ref_mib,
            sparse_total_mib
        );
    }
}

fn sort_and_dedup_overlap_columns(columns: &mut [Vec<AoShellBlockSpan>]) {
    for spans in columns {
        spans.sort_by_key(|span| span.row_start);
        spans.dedup();
    }
}

fn translation_rows_from_view(translations: ArrayView2<'_, Real>) -> Result<Vec<[Real; 3]>> {
    if translations.ncols() != 3 {
        return Err(Error::InvalidInput(format!(
            "H0 translations must have 3 columns, got {}",
            translations.ncols()
        )));
    }
    if !translations.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "H0 translations contain non-finite values".to_string(),
        ));
    }
    Ok((0..translations.nrows())
        .map(|row| {
            [
                translations[[row, 0]],
                translations[[row, 1]],
                translations[[row, 2]],
            ]
        })
        .collect())
}

#[inline]
fn shell_pair_key(nsh: usize, row_shell: usize, col_shell: usize) -> usize {
    debug_assert!(row_shell < nsh);
    debug_assert!(col_shell < nsh);
    col_shell * nsh + row_shell
}

#[inline]
fn span_shell_pair_key(nsh: usize, span: AoShellBlockSpan) -> usize {
    shell_pair_key(nsh, span.row_shell, span.col_shell)
}

fn finalize_multipole_blocks(nsh: usize, blocks: &mut Vec<SparseMultipoleBlock>) {
    blocks.sort_by_key(|block| (block.span.col_shell, block.span.row_start));

    let mut block_by_shell_pair = vec![usize::MAX; nsh * nsh];
    for (idx, block) in blocks.iter().enumerate() {
        block_by_shell_pair[span_shell_pair_key(nsh, block.span)] = idx;
    }

    for block in blocks.iter_mut() {
        let reverse_span = AoShellBlockSpan {
            row_shell: block.span.col_shell,
            col_shell: block.span.row_shell,
            row_start: block.span.col_start,
            col_start: block.span.row_start,
            nrows: block.span.ncols,
            ncols: block.span.nrows,
        };
        let reverse_idx = block_by_shell_pair[span_shell_pair_key(nsh, reverse_span)];
        block.reverse_block = (reverse_idx != usize::MAX).then_some(reverse_idx);
    }
}

fn build_multipole_shell_index(
    nsh: usize,
    blocks: &[SparseMultipoleBlock],
) -> ShellColumnIndex<usize> {
    let mut columns = vec![Vec::new(); nsh];
    for (idx, block) in blocks.iter().enumerate() {
        columns[block.span.col_shell].push(idx);
    }
    ShellColumnIndex::from_columns(columns)
}

fn build_multipole_fock_index(
    nsh: usize,
    blocks: &[SparseMultipoleBlock],
) -> ShellColumnIndex<MultipoleFockRef> {
    let mut columns = vec![Vec::new(); nsh];
    for (idx, block) in blocks.iter().enumerate() {
        columns[block.span.col_shell].push(MultipoleFockRef {
            block_idx: idx,
            transposed: false,
        });
        if block.span.row_shell != block.span.col_shell && block.reverse_block.is_none() {
            columns[block.span.row_shell].push(MultipoleFockRef {
                block_idx: idx,
                transposed: true,
            });
        }
    }
    for refs in &mut columns {
        refs.sort_by_key(|entry| {
            let span = blocks[entry.block_idx].span;
            if entry.transposed {
                span.col_start
            } else {
                span.row_start
            }
        });
    }
    ShellColumnIndex::from_columns(columns)
}

#[cfg(test)]
#[test]
fn interleaved_integral_decoder_preserves_directed_blocks_and_components() {
    use nalgebra::Point3;
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Carbon, Element::Iodine],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.0, 0.0, 0.0),
            Point3::new(4.0, 0.0, 0.0),
        ],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let n = basis.nao();
    for dense in [false, true] {
        let records: Vec<[f32; 10]> = (0..n * n)
            .map(|index| {
                let (row, col) = (index / n, index % n);
                std::array::from_fn(|c| {
                    if dense || row.abs_diff(col) <= 1 {
                        ((row * 31 + col * 7 + c * 13) as f32 - 17.0) / 64.0
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        let reference = HamiltonianIntegrals::from_dense(
            &basis,
            Array2::from_shape_fn((n, n), |(r, c)| f64::from(records[r * n + c][0])),
            std::array::from_fn(|k| {
                Array2::from_shape_fn((n, n), |(r, c)| f64::from(records[r * n + c][1 + k]))
            }),
            std::array::from_fn(|k| {
                Array2::from_shape_fn((n, n), |(r, c)| f64::from(records[r * n + c][4 + k]))
            }),
        );
        let actual = HamiltonianIntegrals::from_interleaved_f32(
            &basis,
            &records,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        )
        .unwrap();
        assert_eq!(actual.overlap, reference.overlap);
        assert_eq!(actual.overlap_shells, reference.overlap_shells);
        assert_eq!(actual.multipole_values, reference.multipole_values);
        assert_eq!(actual.multipole_shells, reference.multipole_shells);
        assert_eq!(
            actual.multipole_fock_shells,
            reference.multipole_fock_shells
        );
        assert_eq!(
            actual.multipole_blocks.len(),
            reference.multipole_blocks.len()
        );
        for (a, b) in actual
            .multipole_blocks
            .iter()
            .zip(&reference.multipole_blocks)
        {
            assert_eq!(
                (a.span, a.reverse_block, a.value_start),
                (b.span, b.reverse_block, b.value_start)
            );
        }
    }
    assert!(HamiltonianIntegrals::from_interleaved_f32(
        &basis,
        &[[0.0; 10]],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    )
    .is_err());
    assert!(HamiltonianIntegrals::from_interleaved_f32(
        &basis,
        &vec![[0.0; 10]; n * n],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
    )
    .is_err());
}

fn dense_overlap_block_nonzero(overlap: &Array2<Real>, span: AoShellBlockSpan) -> bool {
    // One sliced view instead of a strided `[[row, col]]` lookup per element.
    // `ArrayView2::iter` walks the block in the same row-major order the nested
    // loops did, and `any` short-circuits at the same element.
    overlap
        .slice(ndarray::s![
            span.row_start..span.row_start + span.nrows,
            span.col_start..span.col_start + span.ncols
        ])
        .iter()
        .any(|&value| value != 0.0)
}

fn sparse_multipole_block_from_dense(
    span: AoShellBlockSpan,
    dipole: &[Array2<Real>; 3],
    quadrupole: &[Array2<Real>; 6],
    values: &mut Vec<Real>,
) -> Option<SparseMultipoleBlock> {
    if span.nrows == 0 || span.ncols == 0 {
        return None;
    }
    let mut dipole_values: [Vec<Real>; 3] =
        std::array::from_fn(|_| vec![0.0; span.nrows * span.ncols]);
    let mut quadrupole_values: [Vec<Real>; 6] =
        std::array::from_fn(|_| vec![0.0; span.nrows * span.ncols]);
    let mut any_nonzero = false;

    // Copy each component block through one sliced view rather than a strided
    // `[[row, col]]` lookup per element. Every destination element is written
    // exactly once and `any_nonzero` is a commutative OR, so visiting components
    // outermost instead of innermost produces identical results.
    let block = ndarray::s![
        span.row_start..span.row_start + span.nrows,
        span.col_start..span.col_start + span.ncols
    ];
    let mut copy_component = |source: &Array2<Real>, target: &mut Vec<Real>| {
        for (target_row, source_row) in target
            .chunks_exact_mut(span.ncols)
            .zip(source.slice(block).rows())
        {
            for (target_value, &value) in target_row.iter_mut().zip(source_row) {
                *target_value = value;
                any_nonzero |= value != 0.0;
            }
        }
    };
    for (source, target) in dipole.iter().zip(dipole_values.iter_mut()) {
        copy_component(source, target);
    }
    for (source, target) in quadrupole.iter().zip(quadrupole_values.iter_mut()) {
        copy_component(source, target);
    }

    any_nonzero.then(|| {
        SparseMultipoleBlock::from_component_arrays(span, dipole_values, quadrupole_values, values)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum H0MultipoleWriteSide {
    Forward,
    Reverse,
}

struct SparseMultipoleShellPairWriter<'a> {
    accumulator: &'a mut SparseIntegralAccumulator,
    span: AoShellBlockSpan,
    reverse_span: AoShellBlockSpan,
    forward_block_idx: Option<usize>,
    reverse_block_idx: Option<usize>,
}

impl<'a> SparseMultipoleShellPairWriter<'a> {
    fn new(
        accumulator: &'a mut SparseIntegralAccumulator,
        span: AoShellBlockSpan,
        reverse_span: AoShellBlockSpan,
    ) -> Self {
        Self {
            accumulator,
            span,
            reverse_span,
            forward_block_idx: None,
            reverse_block_idx: None,
        }
    }

    #[inline]
    fn add_forward(
        &mut self,
        row_offset: usize,
        col_offset: usize,
        dipole_values: [Real; 3],
        quadrupole_values: [Real; 6],
    ) {
        self.accumulator.add_multipole_entry_cached(
            &mut self.forward_block_idx,
            self.span,
            row_offset,
            col_offset,
            dipole_values,
            quadrupole_values,
        );
    }

    #[inline]
    fn add_reverse(
        &mut self,
        row_offset: usize,
        col_offset: usize,
        dipole_values: [Real; 3],
        quadrupole_values: [Real; 6],
    ) {
        self.accumulator.add_multipole_entry_cached(
            &mut self.reverse_block_idx,
            self.reverse_span,
            row_offset,
            col_offset,
            dipole_values,
            quadrupole_values,
        );
    }
}

enum H0MultipoleWriter<'a> {
    Dense {
        dipole: &'a mut [Array2<Real>; 3],
        quadrupole: &'a mut [Array2<Real>; 6],
    },
    Sparse(SparseMultipoleShellPairWriter<'a>),
}

impl<'a> H0MultipoleWriter<'a> {
    #[inline]
    fn add(
        &mut self,
        side: H0MultipoleWriteSide,
        row: usize,
        col: usize,
        row_offset: usize,
        col_offset: usize,
        dipole_values: [Real; 3],
        quadrupole_values: [Real; 6],
    ) {
        match self {
            H0MultipoleWriter::Dense { dipole, quadrupole } => {
                for component in 0..3 {
                    dipole[component][[row, col]] += dipole_values[component];
                }
                for component in 0..6 {
                    quadrupole[component][[row, col]] += quadrupole_values[component];
                }
            }
            H0MultipoleWriter::Sparse(writer) => match side {
                H0MultipoleWriteSide::Forward => {
                    writer.add_forward(row_offset, col_offset, dipole_values, quadrupole_values)
                }
                H0MultipoleWriteSide::Reverse => {
                    writer.add_reverse(row_offset, col_offset, dipole_values, quadrupole_values)
                }
            },
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_h0_shell_pair_generic(
    overlap: &mut Array2<Real>,
    hamiltonian: &mut Array2<Real>,
    multipole_writer: &mut H0MultipoleWriter<'_>,
    span: AoShellBlockSpan,
    hij: Real,
    reverse_shift: Option<&[Real; 3]>,
    s_block: &Array2<Real>,
    d_block: &[Array2<Real>; 3],
    q_block: &[Array2<Real>; 6],
) -> (bool, bool) {
    let mut overlap_nonzero = false;
    let mut reverse_overlap_nonzero = false;

    for row_offset in 0..span.nrows {
        let row = span.row_start + row_offset;
        for col_offset in 0..span.ncols {
            let col = span.col_start + col_offset;
            let s = s_block[[row_offset, col_offset]];
            overlap[[row, col]] += s;
            hamiltonian[[row, col]] += hij * s;
            overlap_nonzero |= s != 0.0;

            let d_values = [
                d_block[0][[row_offset, col_offset]],
                d_block[1][[row_offset, col_offset]],
                d_block[2][[row_offset, col_offset]],
            ];
            let q_values = [
                q_block[0][[row_offset, col_offset]],
                q_block[1][[row_offset, col_offset]],
                q_block[2][[row_offset, col_offset]],
                q_block[3][[row_offset, col_offset]],
                q_block[4][[row_offset, col_offset]],
                q_block[5][[row_offset, col_offset]],
            ];

            multipole_writer.add(
                H0MultipoleWriteSide::Forward,
                row,
                col,
                row_offset,
                col_offset,
                d_values,
                q_values,
            );

            if let Some(shift_vec) = reverse_shift {
                let (dj, qj) = shift_operator_values(shift_vec, s, &d_values, &q_values);
                overlap[[col, row]] += s;
                hamiltonian[[col, row]] += hij * s;
                reverse_overlap_nonzero |= s != 0.0;

                multipole_writer.add(
                    H0MultipoleWriteSide::Reverse,
                    col,
                    row,
                    col_offset,
                    row_offset,
                    dj,
                    qj,
                );
            }
        }
    }

    (overlap_nonzero, reverse_overlap_nonzero)
}

#[derive(Clone, Copy, Debug, Default)]
struct H0ForwardOneDimMoment {
    m0: Real,
    m1: Real,
    m2: Real,
}

const H0_FORWARD_ONE_DIM_CACHE_ANGULAR: usize = 3;
const H0_FORWARD_MULTIPOLE_COMPONENTS: usize = 10;
const H0_FORWARD_MAX_CART_BLOCK: usize = 36;
/// Cartesian functions in the largest shell this kernel accepts (`d`, six terms).
const H0_FORWARD_MAX_CART_ROWS: usize = 6;

/// The one-dimensional moment cube this kernel rebuilds per primitive pair,
/// indexed `[cartesian direction][li][lj]`.
type H0ForwardOneDimCube = [[[H0ForwardOneDimMoment; H0_FORWARD_ONE_DIM_CACHE_ANGULAR];
    H0_FORWARD_ONE_DIM_CACHE_ANGULAR]; 3];

/// Fetch the three one-dimensional moments selected by a Cartesian exponent pair.
///
/// The `min` calls are value-preserving: this kernel rejects shells above `l = 2`
/// up front, and a Cartesian exponent component of an angular-`L` shell never
/// exceeds `L` (`test_h0_forward_index_clamps_are_no_ops` pins that against
/// [`LX`]). They exist so the optimizer can prove the cube indices
/// are in range, since the exponents reach this point through a stack array that
/// loses their range.
#[inline(always)]
fn h0_forward_one_dim_moments(
    one_dim: &H0ForwardOneDimCube,
    li_cart: &[usize; 3],
    lj_cart: &[usize; 3],
) -> (
    H0ForwardOneDimMoment,
    H0ForwardOneDimMoment,
    H0ForwardOneDimMoment,
) {
    const LAST: usize = H0_FORWARD_ONE_DIM_CACHE_ANGULAR - 1;
    (
        one_dim[0][li_cart[0].min(LAST)][lj_cart[0].min(LAST)],
        one_dim[1][li_cart[1].min(LAST)][lj_cart[1].min(LAST)],
        one_dim[2][li_cart[2].min(LAST)][lj_cart[2].min(LAST)],
    )
}
#[cfg(test)]
const H0_FORWARD_MAX_SPH_BLOCK: usize = 25;

#[inline(always)]
fn h0_forward_1d_moments(
    li: usize,
    lj: usize,
    rpi: Real,
    rpj: Real,
    s1d: &[Real; MAXL2 + 3],
) -> H0ForwardOneDimMoment {
    let mut vv = [0.0; MAXL2 + 1];
    let mut vi = [0.0; MAXL + 1];
    let mut vj = [0.0; MAXL + 1];
    vi[li] = 1.0;
    vj[lj] = 1.0;

    horizontal_shift(rpi, li, &mut vi);
    horizontal_shift(rpj, lj, &mut vj);
    form_product(&vi, &vj, li, lj, &mut vv);

    let mut moment = H0ForwardOneDimMoment::default();
    for l in 0..=li + lj {
        let coeff = vv[l];
        moment.m0 += s1d[l] * coeff;
        moment.m1 += s1d[l + 1] * coeff;
        moment.m2 += s1d[l + 2] * coeff;
    }
    moment
}

#[inline]
fn h0_forward_fill_d_trafo_terms(
    row: usize,
    s3: Real,
    s3_4: Real,
    idx: &mut [usize; 3],
    coeff: &mut [Real; 3],
) -> usize {
    match row {
        0 => {
            idx[0] = 3;
            coeff[0] = s3;
            1
        }
        1 => {
            idx[0] = 5;
            coeff[0] = s3;
            1
        }
        2 => {
            idx[0] = 0;
            idx[1] = 1;
            idx[2] = 2;
            coeff[0] = -0.5;
            coeff[1] = -0.5;
            coeff[2] = 1.0;
            3
        }
        3 => {
            idx[0] = 4;
            coeff[0] = s3;
            1
        }
        4 => {
            idx[0] = 0;
            idx[1] = 1;
            coeff[0] = s3_4;
            coeff[1] = -s3_4;
            2
        }
        _ => 0,
    }
}

#[cfg(test)]
#[inline]
fn h0_forward_transform0_into(
    lj: usize,
    li: usize,
    cart: &[Real; H0_FORWARD_MAX_CART_BLOCK],
    sphr: &mut [Real; H0_FORWARD_MAX_SPH_BLOCK],
) {
    let rows = MSAO[lj];
    let cols = MSAO[li];
    let cart_cols = MLAO[li];
    for value in &mut sphr[..rows * cols] {
        *value = 0.0;
    }
    let out_idx = |row: usize, col: usize| row * cols + col;
    let cart_idx = |row: usize, col: usize| row * cart_cols + col;
    let s3: Real = 3.0f64.sqrt();
    let s3_4: Real = s3 * 0.5;

    match (li, lj) {
        (0 | 1, 0 | 1) => {
            for row in 0..rows {
                for col in 0..cols {
                    sphr[out_idx(row, col)] = cart[cart_idx(row, col)];
                }
            }
        }
        (0 | 1, 2) => {
            let n_i = if li == 0 { 1 } else { 3 };
            for i in 0..n_i {
                sphr[out_idx(0, i)] = s3 * cart[cart_idx(3, i)];
                sphr[out_idx(1, i)] = s3 * cart[cart_idx(5, i)];
                sphr[out_idx(2, i)] =
                    -0.5 * cart[cart_idx(0, i)] - 0.5 * cart[cart_idx(1, i)] + cart[cart_idx(2, i)];
                sphr[out_idx(3, i)] = s3 * cart[cart_idx(4, i)];
                sphr[out_idx(4, i)] = s3_4 * cart[cart_idx(0, i)] - s3_4 * cart[cart_idx(1, i)];
            }
        }
        (2, 0 | 1) => {
            let n_j = if lj == 0 { 1 } else { 3 };
            for j in 0..n_j {
                sphr[out_idx(j, 0)] = s3 * cart[cart_idx(j, 3)];
                sphr[out_idx(j, 1)] = s3 * cart[cart_idx(j, 5)];
                sphr[out_idx(j, 2)] =
                    -0.5 * cart[cart_idx(j, 0)] - 0.5 * cart[cart_idx(j, 1)] + cart[cart_idx(j, 2)];
                sphr[out_idx(j, 3)] = s3 * cart[cart_idx(j, 4)];
                sphr[out_idx(j, 4)] = s3_4 * cart[cart_idx(j, 0)] - s3_4 * cart[cart_idx(j, 1)];
            }
        }
        (2, 2) => {
            let mut j_idx = [0usize; 3];
            let mut j_coeff = [0.0; 3];
            let mut i_idx = [0usize; 3];
            let mut i_coeff = [0.0; 3];
            for j in 0..5 {
                let nj = h0_forward_fill_d_trafo_terms(j, s3, s3_4, &mut j_idx, &mut j_coeff);
                for i in 0..5 {
                    let ni = h0_forward_fill_d_trafo_terms(i, s3, s3_4, &mut i_idx, &mut i_coeff);
                    let mut sum = 0.0;
                    for jt in 0..nj {
                        let jj = j_idx[jt];
                        let dj = j_coeff[jt];
                        for it in 0..ni {
                            let ii = i_idx[it];
                            let di = i_coeff[it];
                            sum += dj * cart[cart_idx(jj, ii)] * di;
                        }
                    }
                    sphr[out_idx(j, i)] = sum;
                }
            }
        }
        _ => unreachable!("direct H0 forward path only supports s/p/d shell pairs"),
    }
}

#[inline]
fn cgto_pair_all_primitives_screened(cgto_j: &Cgto, cgto_i: &Cgto, r2: Real, intcut: Real) -> bool {
    for ip in 0..cgto_i.nprim {
        let ai = cgto_i.exponents[ip];
        for jp in 0..cgto_j.nprim {
            let aj = cgto_j.exponents[jp];
            let est = ai * aj * r2 / (ai + aj);
            if est <= intcut {
                return false;
            }
        }
    }
    true
}

#[derive(Clone, Copy, Debug, Default)]
struct H0ForwardTrafoTerms {
    n: usize,
    idx: [usize; 3],
    coeff: [Real; 3],
}

#[inline(always)]
fn h0_forward_spd_trafo_terms(
    angular: usize,
    spherical: usize,
    s3: Real,
    s3_4: Real,
) -> H0ForwardTrafoTerms {
    let mut terms = H0ForwardTrafoTerms::default();
    terms.n = if angular == 2 {
        h0_forward_fill_d_trafo_terms(spherical, s3, s3_4, &mut terms.idx, &mut terms.coeff)
    } else {
        terms.idx[0] = spherical;
        terms.coeff[0] = 1.0;
        1
    };
    terms
}

#[inline(always)]
fn h0_forward_fill_shell_trafo_terms(
    angular: usize,
    count: usize,
    out: &mut [H0ForwardTrafoTerms; 5],
) {
    let s3: Real = 3.0f64.sqrt();
    let s3_4: Real = 0.5 * s3;
    for (spherical, term) in out.iter_mut().enumerate().take(count) {
        *term = h0_forward_spd_trafo_terms(angular, spherical, s3, s3_4);
    }
}

/// Narrow a Cartesian block offset to the block's fixed capacity.
///
/// Every offset reaching this kernel is built from an s/p/d shell pair, so it is
/// at most `6 * 6 - 1 = 35` and the clamp preserves it. It is applied once per
/// offset so the ten per-component reads that follow need no bounds check.
#[inline(always)]
fn h0_forward_cart_index(index: usize) -> usize {
    debug_assert!(index < H0_FORWARD_MAX_CART_BLOCK);
    index.min(H0_FORWARD_MAX_CART_BLOCK - 1)
}

#[inline(always)]
fn h0_forward_transform_cart_block_values(
    cart_cols: usize,
    row_terms: &H0ForwardTrafoTerms,
    col_terms: &H0ForwardTrafoTerms,
    cart: &[[Real; H0_FORWARD_MAX_CART_BLOCK]; H0_FORWARD_MULTIPOLE_COMPONENTS],
    out: &mut [Real; H0_FORWARD_MULTIPOLE_COMPONENTS],
) {
    let r0 = row_terms.idx[0] * cart_cols;
    let c0 = col_terms.idx[0];
    match (row_terms.n, col_terms.n) {
        (1, 1) => {
            let idx0 = h0_forward_cart_index(r0 + c0);
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            for (value, cart_component) in out.iter_mut().zip(cart) {
                *value = scale0 * cart_component[idx0];
            }
        }
        (2, 1) => {
            let idx0 = h0_forward_cart_index(r0 + c0);
            let idx1 = h0_forward_cart_index(row_terms.idx[1] * cart_cols + c0);
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            let scale1 = row_terms.coeff[1] * col_terms.coeff[0];
            for (value, cart_component) in out.iter_mut().zip(cart) {
                *value = scale0 * cart_component[idx0] + scale1 * cart_component[idx1];
            }
        }
        (3, 1) => {
            let idx0 = h0_forward_cart_index(r0 + c0);
            let idx1 = h0_forward_cart_index(row_terms.idx[1] * cart_cols + c0);
            let idx2 = h0_forward_cart_index(row_terms.idx[2] * cart_cols + c0);
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            let scale1 = row_terms.coeff[1] * col_terms.coeff[0];
            let scale2 = row_terms.coeff[2] * col_terms.coeff[0];
            for (value, cart_component) in out.iter_mut().zip(cart) {
                *value = scale0 * cart_component[idx0]
                    + scale1 * cart_component[idx1]
                    + scale2 * cart_component[idx2];
            }
        }
        (1, 2) => {
            let idx0 = h0_forward_cart_index(r0 + c0);
            let idx1 = h0_forward_cart_index(r0 + col_terms.idx[1]);
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            let scale1 = row_terms.coeff[0] * col_terms.coeff[1];
            for (value, cart_component) in out.iter_mut().zip(cart) {
                *value = scale0 * cart_component[idx0] + scale1 * cart_component[idx1];
            }
        }
        (1, 3) => {
            let idx0 = h0_forward_cart_index(r0 + c0);
            let idx1 = h0_forward_cart_index(r0 + col_terms.idx[1]);
            let idx2 = h0_forward_cart_index(r0 + col_terms.idx[2]);
            let scale0 = row_terms.coeff[0] * col_terms.coeff[0];
            let scale1 = row_terms.coeff[0] * col_terms.coeff[1];
            let scale2 = row_terms.coeff[0] * col_terms.coeff[2];
            for (value, cart_component) in out.iter_mut().zip(cart) {
                *value = scale0 * cart_component[idx0]
                    + scale1 * cart_component[idx1]
                    + scale2 * cart_component[idx2];
            }
        }
        _ => {
            for (value, cart_component) in out.iter_mut().zip(cart) {
                let mut sum = 0.0;
                for (&jj, &dj) in row_terms
                    .idx
                    .iter()
                    .zip(row_terms.coeff.iter())
                    .take(row_terms.n)
                {
                    let row_start = jj * cart_cols;
                    for (&ii, &di) in col_terms
                        .idx
                        .iter()
                        .zip(col_terms.coeff.iter())
                        .take(col_terms.n)
                    {
                        sum += dj * cart_component[h0_forward_cart_index(row_start + ii)] * di;
                    }
                }
                *value = sum;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn accumulate_h0_shell_pair_direct_spd_from_cart(
    overlap: &mut Array2<Real>,
    hamiltonian: &mut Array2<Real>,
    multipole_writer: &mut H0MultipoleWriter<'_>,
    span: AoShellBlockSpan,
    hij: Real,
    reverse_shift: Option<&[Real; 3]>,
    lj: usize,
    li: usize,
    cart: &[[Real; H0_FORWARD_MAX_CART_BLOCK]; H0_FORWARD_MULTIPOLE_COMPONENTS],
) -> (bool, bool) {
    let mut overlap_nonzero = false;
    let mut reverse_overlap_nonzero = false;
    let mut values = [0.0; H0_FORWARD_MULTIPOLE_COMPONENTS];
    let cart_cols = MLAO[li];
    let direct_copy = lj <= 1 && li <= 1;
    let mut row_terms = [H0ForwardTrafoTerms::default(); 5];
    let mut col_terms = [H0ForwardTrafoTerms::default(); 5];
    if !direct_copy {
        h0_forward_fill_shell_trafo_terms(lj, span.nrows, &mut row_terms);
        h0_forward_fill_shell_trafo_terms(li, span.ncols, &mut col_terms);
    }

    for (row_offset, row_term) in row_terms.iter().enumerate().take(span.nrows) {
        let row = span.row_start + row_offset;
        for (col_offset, col_term) in col_terms.iter().enumerate().take(span.ncols) {
            let col = span.col_start + col_offset;
            if direct_copy {
                // `row_offset < nrows <= 6` and `col_offset < ncols <= 6` for the
                // s/p/d blocks this kernel handles, so the clamp preserves the
                // index; it lets the ten component reads below drop their checks.
                debug_assert!(row_offset * cart_cols + col_offset < H0_FORWARD_MAX_CART_BLOCK);
                let idx = (row_offset * cart_cols + col_offset).min(H0_FORWARD_MAX_CART_BLOCK - 1);
                for (value, component) in values.iter_mut().zip(cart) {
                    *value = component[idx];
                }
            } else {
                h0_forward_transform_cart_block_values(
                    cart_cols,
                    row_term,
                    col_term,
                    cart,
                    &mut values,
                );
            }

            let s = values[0];
            overlap[[row, col]] += s;
            hamiltonian[[row, col]] += hij * s;
            overlap_nonzero |= s != 0.0;

            let d_values = [values[1], values[2], values[3]];
            let qxx = values[4];
            let qxy = values[5];
            let qxz = values[6];
            let qyy = values[7];
            let qyz = values[8];
            let qzz = values[9];
            let tr = 0.5 * (qxx + qyy + qzz);
            let q_values = [
                1.5 * qxx - tr,
                1.5 * qxy,
                1.5 * qxz,
                1.5 * qyy - tr,
                1.5 * qyz,
                1.5 * qzz - tr,
            ];

            multipole_writer.add(
                H0MultipoleWriteSide::Forward,
                row,
                col,
                row_offset,
                col_offset,
                d_values,
                q_values,
            );

            if let Some(shift_vec) = reverse_shift {
                let (dj, qj) = shift_operator_values(shift_vec, s, &d_values, &q_values);
                overlap[[col, row]] += s;
                hamiltonian[[col, row]] += hij * s;
                reverse_overlap_nonzero |= s != 0.0;

                multipole_writer.add(
                    H0MultipoleWriteSide::Reverse,
                    col,
                    row,
                    col_offset,
                    row_offset,
                    dj,
                    qj,
                );
            }
        }
    }

    (overlap_nonzero, reverse_overlap_nonzero)
}

#[inline]
fn cgto_pair_screening_cutoff2(cgto_j: &Cgto, cgto_i: &Cgto, intcut: Real) -> Real {
    let mut min_factor = Real::INFINITY;
    // Slice the exponent tables to `nprim` once; traversal order is unchanged.
    let exponents_i = &cgto_i.exponents[..cgto_i.nprim];
    let exponents_j = &cgto_j.exponents[..cgto_j.nprim];
    for &ai in exponents_i {
        for &aj in exponents_j {
            let denom = ai + aj;
            if denom > 0.0 {
                min_factor = min_factor.min(ai * aj / denom);
            }
        }
    }

    if !min_factor.is_finite() {
        return Real::NEG_INFINITY;
    }
    if min_factor <= 0.0 {
        return Real::INFINITY;
    }
    intcut / min_factor
}

#[allow(clippy::too_many_arguments)]
fn accumulate_h0_shell_pair_direct_spd(
    overlap: &mut Array2<Real>,
    hamiltonian: &mut Array2<Real>,
    multipole_writer: &mut H0MultipoleWriter<'_>,
    span: AoShellBlockSpan,
    hij: Real,
    reverse_shift: Option<&[Real; 3]>,
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> Option<(bool, bool)> {
    if cgto_i.angular > 2 || cgto_j.angular > 2 {
        return None;
    }
    debug_assert!(!cgto_pair_all_primitives_screened(
        cgto_j, cgto_i, r2, intcut,
    ));

    let li = cgto_i.angular;
    let lj = cgto_j.angular;
    let rows = MSAO[lj];
    let cols = MSAO[li];
    let cart_rows = MLAO[lj];
    let cart_cols = MLAO[li];
    debug_assert_eq!(span.nrows, rows);
    debug_assert_eq!(span.ncols, cols);

    let mut cart = [[0.0; H0_FORWARD_MAX_CART_BLOCK]; H0_FORWARD_MULTIPOLE_COMPONENTS];
    let max_lsum = li + lj;
    let mut primitive_contributed = false;

    // The Cartesian exponent tables depend only on the shell angular momenta, so
    // hoist them out of the primitive loops. Values and order are unchanged.
    let mut li_cart_table = [[0usize; 3]; H0_FORWARD_MAX_CART_ROWS];
    let mut lj_cart_table = [[0usize; 3]; H0_FORWARD_MAX_CART_ROWS];
    for (cart_index, entry) in li_cart_table.iter_mut().enumerate().take(cart_cols) {
        let idx = cart_index + LMAP[li];
        *entry = [LX[0][idx], LX[1][idx], LX[2][idx]];
    }
    for (cart_index, entry) in lj_cart_table.iter_mut().enumerate().take(cart_rows) {
        let idx = cart_index + LMAP[lj];
        *entry = [LX[0][idx], LX[1][idx], LX[2][idx]];
    }

    // Slice the primitive tables to `nprim` once; traversal order is unchanged.
    let exponents_i = &cgto_i.exponents[..cgto_i.nprim];
    let coefficients_i = &cgto_i.coefficients[..cgto_i.nprim];
    let exponents_j = &cgto_j.exponents[..cgto_j.nprim];
    let coefficients_j = &cgto_j.coefficients[..cgto_j.nprim];

    for (&ai, &ci) in exponents_i.iter().zip(coefficients_i) {
        for (&aj, &cj) in exponents_j.iter().zip(coefficients_j) {
            let eab = ai + aj;
            let oab: Real = 1.0 / eab;
            let est = ai * aj * r2 * oab;
            if est > intcut {
                continue;
            }

            let oab_sqrt = oab.sqrt();
            let pre = (-est).exp() * SQRT_PI3 * oab_sqrt * oab_sqrt * oab_sqrt;
            primitive_contributed = true;
            let rpi = [-vec[0] * aj * oab, -vec[1] * aj * oab, -vec[2] * aj * oab];
            let rpj = [vec[0] * ai * oab, vec[1] * ai * oab, vec[2] * ai * oab];

            let mut s1d = [0.0; MAXL2 + 3];
            for (l, value) in s1d.iter_mut().enumerate().take(max_lsum + 3) {
                *value = overlap_1d(l, eab);
            }
            let cc = ci * cj * pre;

            let mut one_dim = [[[H0ForwardOneDimMoment::default(); H0_FORWARD_ONE_DIM_CACHE_ANGULAR];
                H0_FORWARD_ONE_DIM_CACHE_ANGULAR]; 3];
            for dim in 0..3 {
                for li_1d in 0..=li {
                    for lj_1d in 0..=lj {
                        one_dim[dim][li_1d][lj_1d] =
                            h0_forward_1d_moments(li_1d, lj_1d, rpi[dim], rpj[dim], &s1d);
                    }
                }
            }

            for (mlj, lj_cart) in lj_cart_table.iter().enumerate().take(cart_rows) {
                let row_offset = mlj * cart_cols;
                for (mli, li_cart) in li_cart_table.iter().enumerate().take(cart_cols) {
                    let (mx, my, mz) = h0_forward_one_dim_moments(&one_dim, li_cart, lj_cart);

                    let overlap_value = mx.m0 * my.m0 * mz.m0;
                    let mx1 = mx.m1 * my.m0 * mz.m0;
                    let my1 = mx.m0 * my.m1 * mz.m0;
                    let mz1 = mx.m0 * my.m0 * mz.m1;
                    let mxx = mx.m2 * my.m0 * mz.m0;
                    let myy = mx.m0 * my.m2 * mz.m0;
                    let mzz = mx.m0 * my.m0 * mz.m2;
                    let mxy = mx.m1 * my.m1 * mz.m0;
                    let mxz = mx.m1 * my.m0 * mz.m1;
                    let myz = mx.m0 * my.m1 * mz.m1;

                    let px = rpi[0];
                    let py = rpi[1];
                    let pz = rpi[2];

                    let dipole_x = (mx.m1 + px * mx.m0) * my.m0 * mz.m0;
                    let dipole_y = mx.m0 * (my.m1 + py * my.m0) * mz.m0;
                    let dipole_z = mx.m0 * my.m0 * (mz.m1 + pz * mz.m0);

                    let xx = px * px * overlap_value + 2.0 * px * mx1 + mxx;
                    let yy = py * py * overlap_value + 2.0 * py * my1 + myy;
                    let zz = pz * pz * overlap_value + 2.0 * pz * mz1 + mzz;
                    let xy = px * py * overlap_value + px * my1 + py * mx1 + mxy;
                    let xz = px * pz * overlap_value + px * mz1 + pz * mx1 + mxz;
                    let yz = py * pz * overlap_value + py * mz1 + pz * my1 + myz;

                    // `mlj < cart_rows <= 6` and `mli < cart_cols <= 6` for s/p/d
                    // shells, so `idx <= 35` and the clamp preserves the value; it
                    // is written this way so the ten component writes below need
                    // no bounds check.
                    debug_assert!(row_offset + mli < H0_FORWARD_MAX_CART_BLOCK);
                    let idx = (row_offset + mli).min(H0_FORWARD_MAX_CART_BLOCK - 1);
                    cart[0][idx] += cc * overlap_value;
                    cart[1][idx] += cc * dipole_x;
                    cart[2][idx] += cc * dipole_y;
                    cart[3][idx] += cc * dipole_z;
                    cart[4][idx] += cc * xx;
                    cart[5][idx] += cc * xy;
                    cart[6][idx] += cc * xz;
                    cart[7][idx] += cc * yy;
                    cart[8][idx] += cc * yz;
                    cart[9][idx] += cc * zz;
                }
            }
        }
    }

    if !primitive_contributed {
        return Some((false, false));
    }

    let result = accumulate_h0_shell_pair_direct_spd_from_cart(
        overlap,
        hamiltonian,
        multipole_writer,
        span,
        hij,
        reverse_shift,
        lj,
        li,
        &cart,
    );

    Some(result)
}

/// Result of a concrete Hamiltonian assembly.
#[derive(Debug, Clone)]
pub struct HamiltonianAssembly {
    /// Assembled Hamiltonian matrix.
    pub hamiltonian: Array2<Real>,
}

/// Dense Fortran-like H0 assembly outputs prior to Rust sparse materialization.
#[derive(Debug, Clone)]
struct DenseH0Assembly {
    overlap: Array2<Real>,
    #[cfg(test)]
    dipole: Option<[Array2<Real>; 3]>,
    #[cfg(test)]
    quadrupole: Option<[Array2<Real>; 6]>,
    hamiltonian: Array2<Real>,
}

#[derive(Debug)]
struct SparseIntegralAccumulator {
    nsh: usize,
    overlap_columns: Vec<Vec<AoShellBlockSpan>>,
    overlap_seen: Vec<bool>,
    multipole_blocks: Vec<SparseMultipoleBlock>,
    multipole_values: Vec<Real>,
    multipole_index: Vec<usize>,
}

impl SparseIntegralAccumulator {
    fn new(nsh: usize, nao: usize) -> Self {
        const PREALLOC_LIMIT_BYTES: usize = 1024 * 1024;

        let shell_pair_count = nsh
            .checked_mul(nsh)
            .expect("basis shell-pair index overflow");
        let dense_value_count = 9usize.saturating_mul(nao).saturating_mul(nao);
        let dense_value_bytes = dense_value_count.saturating_mul(size_of::<Real>());
        let initial_value_capacity = if dense_value_bytes <= PREALLOC_LIMIT_BYTES {
            dense_value_count
        } else {
            0
        };
        let block_metadata_bytes =
            shell_pair_count.saturating_mul(size_of::<SparseMultipoleBlock>());
        let initial_block_capacity = if block_metadata_bytes <= PREALLOC_LIMIT_BYTES {
            shell_pair_count
        } else {
            0
        };
        Self {
            nsh,
            overlap_columns: vec![Vec::new(); nsh],
            // A shell-pair span is uniquely identified by (column shell, row shell)
            // after construction, so dense tables avoid hashing every periodic hit.
            overlap_seen: vec![false; shell_pair_count],
            multipole_blocks: Vec::with_capacity(initial_block_capacity),
            multipole_values: Vec::with_capacity(initial_value_capacity),
            multipole_index: vec![usize::MAX; shell_pair_count],
        }
    }

    #[inline]
    fn key(&self, span: AoShellBlockSpan) -> usize {
        span_shell_pair_key(self.nsh, span)
    }

    fn reverse_span(span: AoShellBlockSpan) -> AoShellBlockSpan {
        AoShellBlockSpan {
            row_shell: span.col_shell,
            col_shell: span.row_shell,
            row_start: span.col_start,
            col_start: span.row_start,
            nrows: span.ncols,
            ncols: span.nrows,
        }
    }

    fn ensure_block(&mut self, span: AoShellBlockSpan) -> usize {
        let key = self.key(span);
        let existing = self.multipole_index[key];
        if existing != usize::MAX {
            return existing;
        }

        let idx = self.multipole_blocks.len();
        let reverse_span = Self::reverse_span(span);
        let mut block = SparseMultipoleBlock::zeroed(span, &mut self.multipole_values);
        if reverse_span == span {
            block.reverse_block = Some(idx);
        } else {
            let reverse_idx = self.multipole_index[self.key(reverse_span)];
            if reverse_idx != usize::MAX {
                block.reverse_block = Some(reverse_idx);
                self.multipole_blocks[reverse_idx].reverse_block = Some(idx);
            }
        }
        self.multipole_blocks.push(block);
        self.multipole_index[key] = idx;
        idx
    }

    fn add_multipole_entry_cached(
        &mut self,
        cached_block_idx: &mut Option<usize>,
        span: AoShellBlockSpan,
        row_offset: usize,
        col_offset: usize,
        dipole_values: [Real; 3],
        quadrupole_values: [Real; 6],
    ) {
        let any_nonzero = dipole_values.iter().any(|&value| value != 0.0)
            || quadrupole_values.iter().any(|&value| value != 0.0);
        if !any_nonzero {
            return;
        }

        let block_idx = match *cached_block_idx {
            Some(idx) => idx,
            None => {
                let idx = self.ensure_block(span);
                *cached_block_idx = Some(idx);
                idx
            }
        };
        self.multipole_blocks[block_idx].add_multipole_values(
            &mut self.multipole_values,
            row_offset,
            col_offset,
            dipole_values,
            quadrupole_values,
        );
    }

    fn record_overlap_span(&mut self, span: AoShellBlockSpan) {
        let key = self.key(span);
        if !self.overlap_seen[key] {
            self.overlap_seen[key] = true;
            self.overlap_columns[span.col_shell].push(span);
        }
    }

    fn into_integrals(self, overlap: Array2<Real>, nsh: usize) -> HamiltonianIntegrals {
        let multipole_shells = build_multipole_shell_index(nsh, &self.multipole_blocks);
        let multipole_fock_shells = build_multipole_fock_index(nsh, &self.multipole_blocks);
        HamiltonianIntegrals {
            overlap,
            overlap_shells: ShellColumnIndex::from_columns(self.overlap_columns),
            multipole_blocks: self.multipole_blocks,
            multipole_values: self.multipole_values,
            multipole_shells,
            multipole_fock_shells,
        }
    }
}
