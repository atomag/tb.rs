use super::{
    upper_add, upper_mul, upper_sqrt, DensityFittingPassDiagnostics,
    DensityFittingStreamingDiagnostics,
};

/// Storage type for a retained packed RI three-center tensor.
///
/// `F32` is a storage-only optimization: every value is widened to `f64`
/// before contraction, metric solve, projection, or energy accumulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RijStoragePrecision {
    /// Statically screened shell blocks in one contiguous binary32 payload.
    ///
    /// The two PySCF RI-J contractions traverse different indices over the
    /// same values; statically screened shell triples consume no payload.
    BlockSparseF32,
    /// Direct shell-scratch conversion to IEEE binary32.
    F32,
    /// Native IEEE binary64 oracle storage.
    F64,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum StoredRijValues {
    BlockSparseF32(RijBlockSparseF32Store),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct RijBlockSparseF32Store {
    /// Active shell triples ordered by main shell-pair, then auxiliary shell.
    pub(super) blocks: Vec<RijBlockSparseF32Block>,
    /// Prefix ranges into `pair_indices`, one range per main shell-pair task.
    pub(super) pair_row_offsets: Vec<usize>,
    /// Canonical packed `s2ij` pair index for each block-local pair row.
    pub(super) pair_indices: Vec<u32>,
    /// Prefix ranges into `auxiliary_block_indices`, one per auxiliary shell.
    pub(super) auxiliary_block_offsets: Vec<usize>,
    /// Block indices ordered by auxiliary shell for `B^T D`.
    pub(super) auxiliary_block_indices: Vec<u32>,
    /// Block-major, pair-row-major, auxiliary-column-minor binary32 values.
    pub(super) values: Vec<f32>,
    pub(super) screened_shell_triples: usize,
    pub(super) screening_tau: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RijBlockSparseF32Block {
    pub(super) pair_task: u32,
    pub(super) auxiliary_shell: u32,
    pub(super) auxiliary_start: u32,
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) payload_start: u64,
}

/// Pair-row extent of one device-predictor tile.
pub(super) const RI_MICROTILE_ROWS: usize = 32;
/// Auxiliary-column extent of one device-predictor tile.
pub(super) const RI_MICROTILE_COLUMNS: usize = 16;

pub(super) const RI_PREDICTOR_F32_OFFSET_FLAG: u32 = 1 << 31;
pub(super) const RI_PREDICTOR_OFFSET_MASK: u32 = RI_PREDICTOR_F32_OFFSET_FLAG - 1;
pub(super) const RI_PREDICTOR_RESIDUAL_VALUES_PER_WORD: usize = 4;

/// Device-ready prediction view with block-floating `i16` tiles and selected
/// binary32 exception tiles in one packed word stream.
///
/// Descriptor offsets use their high bit to identify binary32 payload. The
/// remaining bits index `payload_words`; `u32::MAX` remains the statically
/// screened zero sentinel. An `i16` word contains two values, while a
/// binary32 word contains one IEEE value.
#[derive(Debug, Clone, PartialEq)]
pub struct RijPredictorSnapshot {
    pub(super) npair: usize,
    pub(super) naux: usize,
    pub(super) pair_tile_count: usize,
    pub(super) auxiliary_tile_count: usize,
    pub(super) tile_payload_word_offsets: Vec<u32>,
    pub(super) scale_row_block_size: usize,
    pub(super) scale_column_block_size: usize,
    pub(super) tile_scales: Vec<f32>,
    pub(super) payload_words: Vec<u32>,
    pub(super) tile_residual_word_offsets: Vec<u32>,
    pub(super) tile_residual_scales: Vec<f32>,
    pub(super) residual_payload_words: Vec<u32>,
    pub(super) metric_whitened: bool,
    pub(super) f32_tile_count: usize,
}

impl RijPredictorSnapshot {
    #[must_use]
    pub fn npair(&self) -> usize {
        self.npair
    }

    #[must_use]
    pub fn naux(&self) -> usize {
        self.naux
    }

    #[must_use]
    pub fn pair_tile_count(&self) -> usize {
        self.pair_tile_count
    }

    #[must_use]
    pub fn auxiliary_tile_count(&self) -> usize {
        self.auxiliary_tile_count
    }

    #[must_use]
    pub fn tile_count(&self) -> usize {
        self.tile_payload_word_offsets.len()
    }

    #[must_use]
    pub fn tile_payload_word_offsets(&self) -> &[u32] {
        &self.tile_payload_word_offsets
    }

    #[must_use]
    pub fn tile_scales(&self) -> &[f32] {
        &self.tile_scales
    }

    #[must_use]
    pub fn scale_row_block_size(&self) -> usize {
        self.scale_row_block_size
    }

    #[must_use]
    pub fn scale_column_block_size(&self) -> usize {
        self.scale_column_block_size
    }

    #[must_use]
    pub fn scales_per_tile(&self) -> usize {
        RI_MICROTILE_ROWS
            .div_ceil(self.scale_row_block_size)
            .saturating_mul(RI_MICROTILE_COLUMNS.div_ceil(self.scale_column_block_size))
    }

    #[must_use]
    pub fn payload_words(&self) -> &[u32] {
        &self.payload_words
    }

    #[must_use]
    pub fn tile_residual_word_offsets(&self) -> &[u32] {
        &self.tile_residual_word_offsets
    }

    #[must_use]
    pub fn tile_residual_scales(&self) -> &[f32] {
        &self.tile_residual_scales
    }

    #[must_use]
    pub fn residual_payload_words(&self) -> &[u32] {
        &self.residual_payload_words
    }

    #[must_use]
    pub fn metric_whitened(&self) -> bool {
        self.metric_whitened
    }

    #[must_use]
    pub fn f32_tile_count(&self) -> usize {
        self.f32_tile_count
    }

    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.tile_payload_word_offsets
            .len()
            .saturating_mul(std::mem::size_of::<u32>())
            .saturating_add(
                self.tile_scales
                    .len()
                    .saturating_mul(std::mem::size_of::<f32>()),
            )
            .saturating_add(
                self.payload_words
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.tile_residual_word_offsets
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.tile_residual_scales
                    .len()
                    .saturating_mul(std::mem::size_of::<f32>()),
            )
            .saturating_add(
                self.residual_payload_words
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
    }

    /// Consume the prediction carrier for zero-copy device upload.
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn into_parts(
        self,
    ) -> (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        Vec<u32>,
        Vec<f32>,
        Vec<u32>,
        Vec<u32>,
        Vec<f32>,
        Vec<u32>,
        bool,
        usize,
    ) {
        (
            self.npair,
            self.naux,
            self.pair_tile_count,
            self.auxiliary_tile_count,
            self.scale_row_block_size,
            self.scale_column_block_size,
            self.tile_payload_word_offsets,
            self.tile_scales,
            self.payload_words,
            self.tile_residual_word_offsets,
            self.tile_residual_scales,
            self.residual_payload_words,
            self.metric_whitened,
            self.f32_tile_count,
        )
    }

    #[must_use]
    pub fn value(&self, pair: usize, auxiliary: usize) -> f64 {
        assert!(pair < self.npair, "RI predictor pair index out of bounds");
        assert!(
            auxiliary < self.naux,
            "RI predictor auxiliary index out of bounds"
        );
        let tile = (pair / RI_MICROTILE_ROWS) * self.auxiliary_tile_count
            + auxiliary / RI_MICROTILE_COLUMNS;
        let descriptor = self.tile_payload_word_offsets[tile];
        if descriptor == u32::MAX {
            return 0.0;
        }
        let auxiliary_start = (auxiliary / RI_MICROTILE_COLUMNS) * RI_MICROTILE_COLUMNS;
        let columns = (self.naux - auxiliary_start).min(RI_MICROTILE_COLUMNS);
        let linear = (pair % RI_MICROTILE_ROWS) * columns + auxiliary - auxiliary_start;
        let offset = (descriptor & RI_PREDICTOR_OFFSET_MASK) as usize;
        if descriptor & RI_PREDICTOR_F32_OFFSET_FLAG != 0 {
            return f64::from(f32::from_bits(self.payload_words[offset + linear]));
        }
        let word = self.payload_words[offset + linear / 2];
        let bits = if linear & 1 == 0 {
            word as u16
        } else {
            (word >> 16) as u16
        };
        let scale_column_block_count = RI_MICROTILE_COLUMNS.div_ceil(self.scale_column_block_size);
        let scale = self.tile_scales[tile * self.scales_per_tile()
            + (pair % RI_MICROTILE_ROWS) / self.scale_row_block_size * scale_column_block_count
            + (auxiliary - auxiliary_start) / self.scale_column_block_size];
        let mut value = f64::from(bits as i16) * f64::from(scale);
        let residual_offset = self.tile_residual_word_offsets[tile];
        if residual_offset != u32::MAX {
            let word = self.residual_payload_words
                [residual_offset as usize + linear / RI_PREDICTOR_RESIDUAL_VALUES_PER_WORD];
            let shift = (linear % RI_PREDICTOR_RESIDUAL_VALUES_PER_WORD) * 8;
            let bits = (word >> shift) & 0xff;
            let quantized = if bits >= 128 {
                bits as i32 - 256
            } else {
                bits as i32
            };
            value += f64::from(quantized)
                * f64::from(
                    self.tile_residual_scales[tile * self.scales_per_tile()
                        + (pair % RI_MICROTILE_ROWS) / self.scale_row_block_size
                            * scale_column_block_count
                        + (auxiliary - auxiliary_start) / self.scale_column_block_size],
                );
        }
        value
    }
}

/// Retained lower-AO-pair RI tensor plus its certificate metadata.
///
/// Values are pair-major `[nao(nao+1)/2, naux]`. For binary32 storage the
/// certificate metadata contains the actual cast residual L2 norms
///
/// `r[P] = sqrt(Σ_pair |B64[pair,P] - widen(B32[pair,P])|²)`
///
/// and
///
/// `s[pair] = sqrt(Σ_P |B64[pair,P] - widen(B32[pair,P])|²)`.
///
/// They are accumulated while the binary64 shell scratch is converted, so no
/// shell-block replay is needed to certify a later contraction. Binary64
/// storage retains one outward-rounded binary32 maximum per shell triple for
/// recursive delta certificates.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredRijTensor {
    pub(super) values: StoredRijValues,
    pub(super) aux_residual_l2: Vec<f64>,
    pub(super) pair_residual_l2: Vec<f64>,
    pub(super) block_abs_max: Vec<f32>,
    pub(super) npair: usize,
    pub(super) naux: usize,
    pub(super) main_shell_pairs: usize,
    pub(super) aux_shells: usize,
}

impl StoredRijTensor {
    /// Payload storage precision.
    #[must_use]
    pub fn precision(&self) -> RijStoragePrecision {
        match self.values {
            StoredRijValues::BlockSparseF32(_) => RijStoragePrecision::BlockSparseF32,
            StoredRijValues::F32(_) => RijStoragePrecision::F32,
            StoredRijValues::F64(_) => RijStoragePrecision::F64,
        }
    }

    /// Number of retained `(pair,P)` values.
    #[must_use]
    pub fn value_count(&self) -> usize {
        self.npair.saturating_mul(self.naux)
    }

    /// Number of binary32 payload values.
    #[must_use]
    pub fn f32_value_count(&self) -> usize {
        match &self.values {
            StoredRijValues::BlockSparseF32(store) => store.values.len(),
            StoredRijValues::F32(values) => values.len(),
            StoredRijValues::F64(_) => 0,
        }
    }

    /// Number of binary64 payload values.
    #[must_use]
    pub fn f64_value_count(&self) -> usize {
        match &self.values {
            StoredRijValues::BlockSparseF32(_) => 0,
            StoredRijValues::F32(_) => 0,
            StoredRijValues::F64(values) => values.len(),
        }
    }

    /// Bytes occupied by the retained three-center payload.
    #[must_use]
    pub fn value_bytes(&self) -> usize {
        match &self.values {
            StoredRijValues::BlockSparseF32(store) => store
                .values
                .len()
                .saturating_mul(std::mem::size_of::<f32>()),
            StoredRijValues::F32(values) => values.len().saturating_mul(std::mem::size_of::<f32>()),
            StoredRijValues::F64(values) => values.len().saturating_mul(std::mem::size_of::<f64>()),
        }
    }

    /// Bytes occupied by storage residuals and retained shell-triple
    /// magnitude certificates.
    #[must_use]
    pub fn certificate_metadata_bytes(&self) -> usize {
        let residuals = self
            .aux_residual_l2
            .len()
            .saturating_add(self.pair_residual_l2.len())
            .saturating_mul(std::mem::size_of::<f64>());
        let block_maxima = self
            .block_abs_max
            .len()
            .saturating_mul(std::mem::size_of::<f32>());
        let topology = match &self.values {
            StoredRijValues::BlockSparseF32(store) => store
                .blocks
                .capacity()
                .saturating_mul(std::mem::size_of::<RijBlockSparseF32Block>())
                .saturating_add(
                    store
                        .pair_row_offsets
                        .capacity()
                        .saturating_mul(std::mem::size_of::<usize>()),
                )
                .saturating_add(
                    store
                        .pair_indices
                        .capacity()
                        .saturating_mul(std::mem::size_of::<u32>()),
                )
                .saturating_add(
                    store
                        .auxiliary_block_offsets
                        .capacity()
                        .saturating_mul(std::mem::size_of::<usize>()),
                )
                .saturating_add(
                    store
                        .auxiliary_block_indices
                        .capacity()
                        .saturating_mul(std::mem::size_of::<u32>()),
                ),
            StoredRijValues::F32(_) | StoredRijValues::F64(_) => 0,
        };
        residuals
            .saturating_add(block_maxima)
            .saturating_add(topology)
    }

    /// Complete resident allocation charged to the caller's RI grant.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.value_bytes()
            .saturating_add(self.certificate_metadata_bytes())
    }

    /// Number of statically admitted shell blocks in a block-sparse carrier.
    #[must_use]
    pub fn block_count(&self) -> usize {
        match &self.values {
            StoredRijValues::BlockSparseF32(store) => store.blocks.len(),
            _ => 0,
        }
    }

    /// Number of shell triples removed by density-independent Schwarz
    /// screening from a block-sparse carrier.
    #[must_use]
    pub fn screened_shell_triple_count(&self) -> usize {
        match &self.values {
            StoredRijValues::BlockSparseF32(store) => store.screened_shell_triples,
            StoredRijValues::F32(_) | StoredRijValues::F64(_) => 0,
        }
    }

    #[inline]
    /// Stored three-center value for one packed AO pair and auxiliary AO.
    ///
    /// This accessor preserves the storage format's certified reconstruction
    /// and is primarily intended for validation and dense replay.
    #[must_use]
    pub fn value(&self, pair: usize, auxiliary: usize) -> f64 {
        let index = pair * self.naux + auxiliary;
        match &self.values {
            StoredRijValues::BlockSparseF32(store) => {
                let Some(flat_row) = store
                    .pair_indices
                    .iter()
                    .position(|&candidate| candidate as usize == pair)
                else {
                    return 0.0;
                };
                let pair_task = store
                    .pair_row_offsets
                    .partition_point(|&offset| offset <= flat_row)
                    .saturating_sub(1);
                let local_row = flat_row - store.pair_row_offsets[pair_task];
                for block in store
                    .blocks
                    .iter()
                    .skip_while(|block| (block.pair_task as usize) < pair_task)
                    .take_while(|block| block.pair_task as usize == pair_task)
                {
                    let start = block.auxiliary_start as usize;
                    let columns = block.columns as usize;
                    if (start..start + columns).contains(&auxiliary) {
                        let payload =
                            block.payload_start as usize + local_row * columns + auxiliary - start;
                        return f64::from(store.values[payload]);
                    }
                }
                0.0
            }
            StoredRijValues::F32(values) => f64::from(values[index]),
            StoredRijValues::F64(values) => values[index],
        }
    }

    #[inline]
    fn aux_residual_l2(&self, auxiliary: usize) -> f64 {
        self.aux_residual_l2.get(auxiliary).copied().unwrap_or(0.0)
    }

    #[inline]
    pub(super) fn pair_residual_l2(&self, pair: usize) -> f64 {
        self.pair_residual_l2.get(pair).copied().unwrap_or(0.0)
    }

    #[inline]
    pub(super) fn block_abs_max(&self, pair_task: usize, auxiliary_shell: usize) -> f64 {
        f64::from(self.block_abs_max[pair_task * self.aux_shells + auxiliary_shell])
    }

    pub(super) fn rhs_error_bounds(&self, packed_density: &[f64], nset: usize) -> Vec<f64> {
        let mut density_square = vec![0.0_f64; nset];
        for density in packed_density.chunks_exact(nset) {
            for set in 0..nset {
                let value = density[set].abs();
                density_square[set] = upper_add(density_square[set], upper_mul(value, value));
            }
        }
        let density_l2 = density_square
            .into_iter()
            .map(upper_sqrt)
            .collect::<Vec<_>>();
        let mut bounds = vec![0.0; self.naux.saturating_mul(nset)];
        for auxiliary in 0..self.naux {
            let residual_l2 = self.aux_residual_l2(auxiliary);
            for set in 0..nset {
                bounds[auxiliary * nset + set] = upper_mul(residual_l2, density_l2[set]);
            }
        }
        bounds
    }
}

/// Componentwise certificate for retained RI storage and recursive delta
/// updates.
#[derive(Debug, Clone, PartialEq)]
pub struct RijStorageCertificate {
    /// Bounds for the auxiliary RHS, row-major `[naux,nset]`.
    pub rhs_error_bound: Vec<f64>,
    /// Euclidean bounds for the auxiliary RHS, one per density set.
    pub rhs_error_l2_bound: Vec<f64>,
    /// Bounds after the Cholesky metric solve, `[naux,nset]`.
    pub coefficient_error_bound: Vec<f64>,
    /// Euclidean bounds after the metric solve, one per density set.
    pub coefficient_error_l2_bound: Vec<f64>,
    /// Certified upper bound for the regularized metric inverse 2-norm.
    pub metric_inverse_2_norm_bound: f64,
    /// Bounds for the full-current packed Coulomb matrix, `[npair,nset]`.
    pub packed_j_error_bound: Vec<f64>,
    /// Projection-recursion portion of `packed_j_error_bound`, one conservative
    /// value per main shell pair and density set, excluding the current
    /// coefficient-state enclosure.
    pub packed_j_recurrence_error_bound: Vec<f64>,
    /// Bounds for `0.5 * Σ_pair Dpacked[pair] J[pair]`, one per density set.
    pub coulomb_energy_error_bound: Vec<f64>,
}

/// Coherent result of a retained-tensor RI-J build.
#[derive(Debug, Clone, PartialEq)]
pub struct DensityFittingStoredState {
    /// Full-current auxiliary RHS.
    pub rhs: Vec<f64>,
    /// Metric solution for the full-current RHS.
    pub coefficients: Vec<f64>,
    /// Full-current packed Coulomb matrices.
    pub packed_j: Vec<f64>,
    /// Pass diagnostics for the density and coefficient contractions.
    pub diagnostics: DensityFittingStreamingDiagnostics,
    /// Propagated full-state error certificate.
    pub storage_certificate: RijStorageCertificate,
}

pub(super) fn retained_pass_diagnostics(
    stored: &StoredRijTensor,
    tau: f64,
) -> DensityFittingPassDiagnostics {
    if let StoredRijValues::BlockSparseF32(store) = &stored.values {
        let mut diagnostics =
            DensityFittingPassDiagnostics::new(store.screening_tau, stored.resident_bytes(), 0);
        diagnostics.blocks_evaluated = store.blocks.len();
        diagnostics.blocks_skipped = store.screened_shell_triples;
        diagnostics.batches = usize::from(!store.blocks.is_empty());
        diagnostics.max_batch_pairs = store
            .blocks
            .iter()
            .map(|block| block.rows as usize)
            .max()
            .unwrap_or(0);
        diagnostics.max_batch_bytes = stored.value_bytes();
        return diagnostics;
    }
    let mut diagnostics =
        DensityFittingPassDiagnostics::new(tau, stored.value_bytes(), stored.npair);
    diagnostics.batches = usize::from(stored.value_count() > 0);
    diagnostics.max_batch_pairs = stored.npair;
    diagnostics.max_batch_bytes = stored.value_bytes();
    diagnostics
}
