use super::{
    upper_add, upper_mul, upper_sqrt, Eri3cBuilder, IntegralError, QuartetScratch,
    RijBlockSparseF32Block, RijBlockSparseF32Store, StoredRijTensor, StoredRijValues,
};

impl<'b> Eri3cBuilder<'b> {
    pub(super) fn shell_pair_local_coordinates(
        &self,
        i: usize,
        j: usize,
        mut local_row: usize,
    ) -> (usize, usize) {
        if i != j {
            return (local_row / self.nfunc[j], local_row % self.nfunc[j]);
        }
        let mut a = 0usize;
        while local_row >= a + 1 {
            local_row -= a + 1;
            a += 1;
        }
        (a, local_row)
    }

    /// Assemble the retained lower-triangular RI tensor in the selected
    /// storage precision.
    ///
    /// The `F32` path converts each value directly from [`QuartetScratch`] into
    /// its final binary32 slot. No full binary64 tensor is ever allocated.
    /// During that same write, the exact cast residual
    /// `|B_f64[pair,P] - widen(B_f32[pair,P])|²` is accumulated with outward
    /// rounding into one `r_P` auxiliary-column L2 norm and one `s_pair`
    /// AO-pair-row L2 norm. These `naux + npair` values are the complete
    /// Build the statically screened shell-block binary32 RI carrier.
    ///
    /// This is the retained form of the two `aosym='s2ij'` contractions in
    /// `pyscf/df/df_jk.py::get_j`. A shell triple is admitted exactly when its
    /// density-independent Schwarz product exceeds `screening_tau`. Admitted
    /// values are evaluated once, cast directly from shell scratch, and
    /// written into one contiguous payload. No dense binary64 or zero-filled
    /// pair-by-auxiliary tensor is materialized.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for incompatible bound
    /// arrays.
    pub fn block_sparse_f32_resident_bytes(
        &self,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        screening_tau: f64,
    ) -> Result<usize, IntegralError> {
        assert!(
            screening_tau.is_finite() && screening_tau >= 0.0,
            "RI screening threshold must be finite and non-negative"
        );
        self.validate_schwarz_bounds(schwarz_bounds, aux_schwarz_bounds)?;

        let npair = self.packed_pair_count();
        let nsh = self.main.len();
        let mut block_count = 0usize;
        let mut payload_values = 0usize;
        for &(i, j) in &self.pairs {
            let rows = {
                let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
                if i == j {
                    ni.saturating_mul(ni + 1) / 2
                } else {
                    ni.saturating_mul(nj)
                }
            };
            let qij = schwarz_bounds[i * nsh + j];
            for (p, shell) in self.aux.iter().enumerate() {
                if qij * aux_schwarz_bounds[p] <= screening_tau {
                    continue;
                }
                block_count = block_count.saturating_add(1);
                payload_values = payload_values.saturating_add(rows.saturating_mul(shell.n_func()));
            }
        }

        let payload_bytes = payload_values.saturating_mul(std::mem::size_of::<f32>());
        let certificate_bytes = npair
            .saturating_add(self.naux)
            .saturating_mul(std::mem::size_of::<f64>());
        let topology_bytes = block_count
            .saturating_mul(std::mem::size_of::<RijBlockSparseF32Block>())
            .saturating_add(block_count.saturating_mul(std::mem::size_of::<u32>()))
            .saturating_add(npair.saturating_mul(std::mem::size_of::<u32>()))
            .saturating_add((self.pairs.len() + 1).saturating_mul(std::mem::size_of::<usize>()))
            .saturating_add((self.aux.len() + 1).saturating_mul(std::mem::size_of::<usize>()));
        Ok(payload_bytes
            .saturating_add(certificate_bytes)
            .saturating_add(topology_bytes))
    }

    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for incompatible bound
    /// arrays.
    pub fn build_packed_block_sparse_f32(
        &self,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        screening_tau: f64,
    ) -> Result<StoredRijTensor, IntegralError> {
        assert!(
            screening_tau.is_finite() && screening_tau >= 0.0,
            "RI screening threshold must be finite and non-negative"
        );
        self.validate_schwarz_bounds(schwarz_bounds, aux_schwarz_bounds)?;

        let npair = self.packed_pair_count();
        let nsh = self.main.len();
        let mut pair_row_offsets = Vec::with_capacity(self.pairs.len() + 1);
        let mut pair_indices = Vec::with_capacity(npair);
        pair_row_offsets.push(0);
        for &(i, j) in &self.pairs {
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            for a in 0..ni {
                let b_end = if i == j { a + 1 } else { nj };
                for b in 0..b_end {
                    pair_indices.push(
                        u32::try_from(self.packed_pair_index(i, j, a, b))
                            .expect("packed RI pair index fits u32"),
                    );
                }
            }
            pair_row_offsets.push(pair_indices.len());
        }
        debug_assert_eq!(pair_indices.len(), npair);

        let mut blocks = Vec::new();
        let mut payload_len = 0usize;
        let mut screened_shell_triples = 0usize;
        for (pair_task, &(i, j)) in self.pairs.iter().enumerate() {
            let rows = pair_row_offsets[pair_task + 1] - pair_row_offsets[pair_task];
            let qij = schwarz_bounds[i * nsh + j];
            for (p, shell) in self.aux.iter().enumerate() {
                if qij * aux_schwarz_bounds[p] <= screening_tau {
                    screened_shell_triples += 1;
                    continue;
                }
                let columns = shell.n_func();
                blocks.push(RijBlockSparseF32Block {
                    pair_task: u32::try_from(pair_task).expect("RI shell-pair task fits u32"),
                    auxiliary_shell: u32::try_from(p).expect("RI auxiliary shell fits u32"),
                    auxiliary_start: u32::try_from(self.aux_offs[p])
                        .expect("RI auxiliary offset fits u32"),
                    rows: u32::try_from(rows).expect("RI block row count fits u32"),
                    columns: u32::try_from(columns).expect("RI block column count fits u32"),
                    payload_start: u64::try_from(payload_len)
                        .expect("RI sparse payload offset fits u64"),
                });
                payload_len = payload_len
                    .checked_add(rows.saturating_mul(columns))
                    .ok_or(IntegralError::RijPredictorSizeOverflow {
                        what: "block-sparse f32 payload values",
                        value: usize::MAX,
                    })?;
            }
        }

        let mut auxiliary_counts = vec![0usize; self.aux.len()];
        for block in &blocks {
            auxiliary_counts[block.auxiliary_shell as usize] += 1;
        }
        let mut auxiliary_block_offsets = Vec::with_capacity(self.aux.len() + 1);
        auxiliary_block_offsets.push(0);
        for count in auxiliary_counts {
            auxiliary_block_offsets.push(
                auxiliary_block_offsets
                    .last()
                    .copied()
                    .unwrap_or(0usize)
                    .saturating_add(count),
            );
        }
        let mut auxiliary_block_indices = vec![0_u32; blocks.len()];
        let mut auxiliary_cursors = auxiliary_block_offsets[..self.aux.len()].to_vec();
        for (block_index, block) in blocks.iter().enumerate() {
            let shell = block.auxiliary_shell as usize;
            let target = auxiliary_cursors[shell];
            auxiliary_block_indices[target] =
                u32::try_from(block_index).expect("RI sparse block index fits u32");
            auxiliary_cursors[shell] += 1;
        }
        blocks.shrink_to_fit();
        auxiliary_block_indices.shrink_to_fit();

        let mut values = vec![0.0_f32; payload_len];
        let mut aux_residual_square = vec![0.0_f64; self.naux];
        let mut pair_residual_square = vec![0.0_f64; npair];
        let mut scratch = QuartetScratch::default();
        for block in &blocks {
            let pair_task = block.pair_task as usize;
            let p = block.auxiliary_shell as usize;
            let (i, j) = self.pairs[pair_task];
            let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
            let columns = block.columns as usize;
            let len = self.evaluate_shell_triple(&mut scratch, i, j, p);
            debug_assert_eq!(len, ni.saturating_mul(nj).saturating_mul(columns));
            let pair_start = pair_row_offsets[pair_task];
            let mut local_row = 0usize;
            for a in 0..ni {
                let b_end = if i == j { a + 1 } else { nj };
                for b in 0..b_end {
                    let pair = pair_indices[pair_start + local_row] as usize;
                    let source = (a * nj + b) * columns;
                    let target = block.payload_start as usize + local_row * columns;
                    for column in 0..columns {
                        let exact = scratch.block[source + column];
                        let stored = exact as f32;
                        values[target + column] = stored;
                        let residual = (exact - f64::from(stored)).abs();
                        let residual_square = upper_mul(residual, residual);
                        let auxiliary = block.auxiliary_start as usize + column;
                        aux_residual_square[auxiliary] =
                            upper_add(aux_residual_square[auxiliary], residual_square);
                        pair_residual_square[pair] =
                            upper_add(pair_residual_square[pair], residual_square);
                    }
                    local_row += 1;
                }
            }
            debug_assert_eq!(local_row, block.rows as usize);
        }

        Ok(StoredRijTensor {
            values: StoredRijValues::BlockSparseF32(RijBlockSparseF32Store {
                blocks,
                pair_row_offsets,
                pair_indices,
                auxiliary_block_offsets,
                auxiliary_block_indices,
                values,
                screened_shell_triples,
                screening_tau,
            }),
            aux_residual_l2: aux_residual_square.into_iter().map(upper_sqrt).collect(),
            pair_residual_l2: pair_residual_square.into_iter().map(upper_sqrt).collect(),
            block_abs_max: Vec::new(),
            npair,
            naux: self.naux,
            main_shell_pairs: self.pairs.len(),
            aux_shells: self.aux.len(),
        })
    }
}
