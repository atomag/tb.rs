use super::{
    ri_shell_ref, ri_topology_identity, Arc, DensityFittingPassDiagnostics, Eri3cBuilder,
    IntegralError, PairStore, Range, RiNearFarPlan, Shell, RI_PRIMITIVE_PRESELECTION_RATIO,
};
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

impl<'b> Eri3cBuilder<'b> {
    /// Build the density-independent shell-triple topology shared by both
    /// streamed PySCF `df.df_jk.get_j` passes.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if either bounds array
    /// has the wrong shape.
    pub fn streaming_topology(
        &self,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<RiStreamingTopology, IntegralError> {
        self.streaming_topology_impl(schwarz_bounds, aux_schwarz_bounds, tau, None)
    }

    /// Build a topology that reuses a tighter topology's primitive plan.
    pub fn streaming_topology_reusing_primitive_plan(
        &self,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        source: &RiStreamingTopology,
    ) -> Result<RiStreamingTopology, IntegralError> {
        let reusable = (source.builder_identity == self.replay_identity
            && source.tau <= tau
            && source.primitive_pairs.integral_cutoff <= tau * RI_PRIMITIVE_PRESELECTION_RATIO)
            .then_some(source)
            .filter(|source| {
                source.schwarz_bounds.len() == schwarz_bounds.len()
                    && source
                        .schwarz_bounds
                        .iter()
                        .zip(schwarz_bounds)
                        .all(|(left, right)| left.to_bits() == right.to_bits())
                    && source.aux_schwarz_bounds.len() == aux_schwarz_bounds.len()
                    && source
                        .aux_schwarz_bounds
                        .iter()
                        .zip(aux_schwarz_bounds)
                        .all(|(left, right)| left.to_bits() == right.to_bits())
            })
            .map(|source| Arc::clone(&source.primitive_pairs));
        self.streaming_topology_impl(schwarz_bounds, aux_schwarz_bounds, tau, reusable)
    }

    fn streaming_topology_impl(
        &self,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        reusable_primitive_pairs: Option<Arc<RiPrimitivePairPlan>>,
    ) -> Result<RiStreamingTopology, IntegralError> {
        assert!(
            tau.is_finite() && tau >= 0.0,
            "RI screening threshold must be finite and non-negative"
        );
        self.validate_schwarz_bounds(schwarz_bounds, aux_schwarz_bounds)?;
        let nsh = self.main.len();
        let mask_words = aux_schwarz_bounds.len().div_ceil(RI_TOPOLOGY_MASK_BITS);
        let mut pair_auxiliary_offsets = Vec::with_capacity(self.pairs.len() + 1);
        let mut pair_auxiliary_mask = vec![0u64; self.pairs.len().saturating_mul(mask_words)];
        let mut live_auxiliary = vec![false; self.aux.len()];
        let mut admitted_total = 0usize;
        pair_auxiliary_offsets.push(0);
        for (pair_task, &(i, j)) in self.pairs.iter().enumerate() {
            let qij = schwarz_bounds[i * nsh + j];
            let words =
                &mut pair_auxiliary_mask[pair_task * mask_words..(pair_task + 1) * mask_words];
            for (p, &auxiliary_bound) in aux_schwarz_bounds.iter().enumerate() {
                let q_product = qij * auxiliary_bound;
                if q_product <= tau {
                    continue;
                }
                words[p / RI_TOPOLOGY_MASK_BITS] |= 1u64 << (p % RI_TOPOLOGY_MASK_BITS);
                live_auxiliary[p] = true;
                admitted_total += 1;
            }
            pair_auxiliary_offsets.push(admitted_total);
        }
        let primitive_pairs = reusable_primitive_pairs.unwrap_or_else(|| {
            let primitive_cutoff = tau * RI_PRIMITIVE_PRESELECTION_RATIO;
            let mut orbital = PairStore::default();
            for (pair_task, &(i, j)) in self.pairs.iter().enumerate() {
                if pair_auxiliary_offsets[pair_task] == pair_auxiliary_offsets[pair_task + 1] {
                    orbital.push_empty();
                } else if self.main[j].l() > self.main[i].l() {
                    orbital.push_preselected_reversed(
                        ri_shell_ref(&self.main[i], &self.eff[i]),
                        ri_shell_ref(&self.main[j], &self.eff[j]),
                        primitive_cutoff,
                    );
                } else {
                    orbital.push_preselected(
                        ri_shell_ref(&self.main[i], &self.eff[i]),
                        ri_shell_ref(&self.main[j], &self.eff[j]),
                        primitive_cutoff,
                    );
                }
            }
            let mut auxiliary = PairStore::default();
            for (p, shell) in self.aux.iter().enumerate() {
                if live_auxiliary[p] {
                    auxiliary.push_preselected(
                        ri_shell_ref(shell, &self.aux_eff[p]),
                        ri_shell_ref(&self.dummies[p], &[1.0]),
                        primitive_cutoff,
                    );
                } else {
                    auxiliary.push_empty();
                }
            }
            // The per-pair retention diagnostic is captured before the run
            // envelope slots are appended so it keeps its historical meaning
            // (per-pair primitive pairs surviving preselection).
            let retained_orbital = orbital.pair_count();
            let (runs, run_start_of_pair_task) = detect_general_contraction_runs(
                &self.pairs,
                &self.main,
                &self.eff,
                &mut orbital,
                primitive_cutoff,
            );
            orbital.shrink_to_fit();
            auxiliary.shrink_to_fit();
            Arc::new(RiPrimitivePairPlan {
                integral_cutoff: primitive_cutoff,
                runs,
                run_start_of_pair_task,
                retained_orbital,
                retained_auxiliary: auxiliary.pair_count(),
                total_orbital: self
                    .pairs
                    .iter()
                    .map(|&(i, j)| {
                        self.main[i]
                            .exponents()
                            .len()
                            .saturating_mul(self.main[j].exponents().len())
                    })
                    .sum(),
                total_auxiliary: self.aux.iter().map(|shell| shell.exponents().len()).sum(),
                orbital,
                auxiliary,
            })
        });
        let topology_identity =
            ri_topology_identity(self.replay_identity, tau, &pair_auxiliary_mask);
        Ok(RiStreamingTopology {
            pair_auxiliary_offsets,
            pair_auxiliary_mask,
            mask_words,
            main_shell_count: nsh,
            schwarz_bounds: schwarz_bounds.to_vec(),
            aux_schwarz_bounds: aux_schwarz_bounds.to_vec(),
            tau,
            builder_identity: self.replay_identity,
            topology_identity,
            primitive_pairs,
        })
    }

    fn streaming_worker_ranges(&self, workers: usize) -> Vec<RiStreamingWorkerRange> {
        let nsh = self.main.len();
        if nsh == 0 {
            return Vec::new();
        }
        #[cfg(target_family = "wasm")]
        let workers = 1;
        let worker_count = workers.max(1).min(nsh);
        let triangular = |shells: usize| shells.saturating_mul(shells + 1) / 2;
        let mut ranges = Vec::with_capacity(worker_count);
        let mut shell_start = 0usize;
        for worker in 0..worker_count {
            let workers_left = worker_count - worker;
            let maximum_end = nsh - (workers_left - 1);
            let remaining_pairs = triangular(nsh) - triangular(shell_start);
            let target_pairs = remaining_pairs.div_ceil(workers_left);
            let mut shell_end = shell_start + 1;
            while shell_end < maximum_end
                && triangular(shell_end) - triangular(shell_start) < target_pairs
            {
                shell_end += 1;
            }
            let ao_start = self.offs[shell_start];
            let ao_end = if shell_end == nsh {
                self.nao
            } else {
                self.offs[shell_end]
            };
            ranges.push(RiStreamingWorkerRange {
                pair_tasks: triangular(shell_start)..triangular(shell_end),
                packed_pairs: ao_start * (ao_start + 1) / 2..ao_end * (ao_end + 1) / 2,
            });
            shell_start = shell_end;
        }
        debug_assert_eq!(shell_start, nsh);
        ranges
    }

    pub(super) fn streaming_output_ranges_with_workers(
        &self,
        workers: usize,
    ) -> Vec<RiStreamingWorkerRange> {
        #[cfg(target_family = "wasm")]
        let workers = 1;
        let worker_count = workers
            .max(1)
            .min(self.main.len().max(1))
            .min(rayon::current_num_threads());
        if worker_count == 1 || worker_count < rayon::current_num_threads() {
            self.streaming_worker_ranges(worker_count)
        } else {
            streaming_output_ranges(&self.offs, self.nao)
        }
    }

    pub(super) fn streaming_pass_one_ranges(&self) -> Vec<RiStreamingWorkerRange> {
        streaming_output_ranges(&self.offs, self.nao)
    }

    pub(super) fn streaming_pass_one_range_weight(
        &self,
        active: &RiActiveStreamingWork,
        range: &RiStreamingWorkerRange,
    ) -> u64 {
        range
            .pair_tasks
            .clone()
            .map(|pair_task| {
                let (i, j) = self.pairs[pair_task];
                let base = pair_task.saturating_mul(active.mask_words);
                let active_shells = active.pair_auxiliary_mask[base..base + active.mask_words]
                    .iter()
                    .map(|word| u64::from(word.count_ones()))
                    .sum::<u64>();
                let primitive_work = self.main[i]
                    .n_prim()
                    .saturating_mul(self.main[j].n_prim())
                    .saturating_mul(self.main[i].n_cart())
                    .saturating_mul(self.main[j].n_cart());
                let recurrence_degree = self.main[i]
                    .l()
                    .saturating_add(self.main[j].l())
                    .saturating_add(1);
                active_shells.saturating_mul(
                    primitive_work
                        .saturating_mul(recurrence_degree.saturating_mul(recurrence_degree))
                        .max(1) as u64,
                )
            })
            .sum::<u64>()
            .max(1)
    }

    pub(super) fn compact_active_streaming_work(
        &self,
        topology: &RiStreamingTopology,
        workers: usize,
        keep: impl Fn(usize, usize, f64) -> bool + Sync,
    ) -> RiActiveStreamingWork {
        let mask_words = topology.mask_words;
        let mut pair_auxiliary_mask = vec![0_u64; self.pairs.len().saturating_mul(mask_words)];
        if mask_words == 0 {
            return RiActiveStreamingWork {
                pair_auxiliary_mask,
                active_total: 0,
                mask_words,
                primitive_pairs: Arc::clone(&topology.primitive_pairs),
            };
        }
        let fill_pair = |pair_task: usize, words: &mut [u64]| {
            let (i, j) = self.pairs[pair_task];
            let mut active = 0usize;
            for p in topology.pair_auxiliary_shells(pair_task) {
                if keep(pair_task, p, topology.q_product(i, j, p)) {
                    words[p / RI_TOPOLOGY_MASK_BITS] |= 1_u64 << (p % RI_TOPOLOGY_MASK_BITS);
                    active += 1;
                }
            }
            active
        };
        #[cfg(target_family = "wasm")]
        let workers = 1;
        let minimum_pairs = self.pairs.len().div_ceil(workers.max(1)).max(1);
        let active_total = if workers > 1 {
            pair_auxiliary_mask
                .par_chunks_mut(mask_words)
                .with_min_len(minimum_pairs)
                .enumerate()
                .map(|(pair_task, words)| fill_pair(pair_task, words))
                .sum()
        } else {
            pair_auxiliary_mask
                .chunks_mut(mask_words)
                .enumerate()
                .map(|(pair_task, words)| fill_pair(pair_task, words))
                .sum()
        };
        RiActiveStreamingWork {
            pair_auxiliary_mask,
            active_total,
            mask_words,
            primitive_pairs: Arc::clone(&topology.primitive_pairs),
        }
    }

    pub(super) fn compact_active_near_work(
        &self,
        plan: &RiNearFarPlan,
        topology: &RiStreamingTopology,
        workers: usize,
        keep: impl Fn(usize, usize, f64) -> bool + Sync,
    ) -> RiActiveStreamingWork {
        let mask_words = topology.mask_words;
        let mut pair_auxiliary_mask = vec![0_u64; self.pairs.len().saturating_mul(mask_words)];
        if mask_words == 0 {
            return RiActiveStreamingWork {
                pair_auxiliary_mask,
                active_total: 0,
                mask_words,
                primitive_pairs: Arc::clone(&topology.primitive_pairs),
            };
        }
        let fill_pair = |pair_task: usize, words: &mut [u64]| {
            let (i, j) = self.pairs[pair_task];
            let mut active = 0usize;
            for p in topology.pair_auxiliary_shells(pair_task) {
                if plan.is_far(pair_task, p) {
                    continue;
                }
                let q_product = topology.q_product(i, j, p);
                if keep(pair_task, p, q_product) {
                    words[p / RI_TOPOLOGY_MASK_BITS] |= 1_u64 << (p % RI_TOPOLOGY_MASK_BITS);
                    active += 1;
                }
            }
            active
        };
        #[cfg(target_family = "wasm")]
        let workers = 1;
        let minimum_pairs = self.pairs.len().div_ceil(workers.max(1)).max(1);
        let active_total = if workers > 1 {
            pair_auxiliary_mask
                .par_chunks_mut(mask_words)
                .with_min_len(minimum_pairs)
                .enumerate()
                .map(|(pair_task, words)| fill_pair(pair_task, words))
                .sum()
        } else {
            pair_auxiliary_mask
                .chunks_mut(mask_words)
                .enumerate()
                .map(|(pair_task, words)| fill_pair(pair_task, words))
                .sum()
        };
        RiActiveStreamingWork {
            pair_auxiliary_mask,
            active_total,
            mask_words,
            primitive_pairs: Arc::clone(&topology.primitive_pairs),
        }
    }

    pub(super) fn merge_streaming_diagnostics(
        tau: f64,
        byte_budget: usize,
        pair_batch_capacity: usize,
        worker_count: usize,
        parts: &[DensityFittingPassDiagnostics],
    ) -> DensityFittingPassDiagnostics {
        let mut merged = DensityFittingPassDiagnostics::new(tau, byte_budget, pair_batch_capacity);
        merged.worker_count = worker_count.max(1);
        for part in parts {
            merged.blocks_evaluated += part.blocks_evaluated;
            merged.blocks_skipped += part.blocks_skipped;
            merged.batches += part.batches;
            merged.max_batch_pairs = merged.max_batch_pairs.max(part.max_batch_pairs);
            merged.max_batch_bytes = merged.max_batch_bytes.max(part.max_batch_bytes);
            merged.delta_density |= part.delta_density;
            merged.cache_fills += part.cache_fills;
            merged.cache_hits += part.cache_hits;
            merged.cache_resident_bytes =
                merged.cache_resident_bytes.max(part.cache_resident_bytes);
            merged.cache_ready_blocks = merged.cache_ready_blocks.max(part.cache_ready_blocks);
        }
        merged
    }
}

/// Immutable ORCA SHARK primitive-pair preselection for streamed RI-J.
#[derive(Debug, PartialEq)]
pub(super) struct RiPrimitivePairPlan {
    pub(super) integral_cutoff: f64,
    pub(super) orbital: PairStore,
    pub(super) auxiliary: PairStore,
    pub(super) retained_orbital: usize,
    pub(super) retained_auxiliary: usize,
    pub(super) total_orbital: usize,
    pub(super) total_auxiliary: usize,
    /// Within-row general-contraction runs (see
    /// [`RiGeneralContractionRun`]); empty when the basis has no expanded
    /// general contractions or runs are disabled.
    pub(super) runs: Vec<RiGeneralContractionRun>,
    /// `run_start_of_pair_task[pair_task]` is the index into `runs` of the
    /// run beginning at that pair task, or `u32::MAX`.
    pub(super) run_start_of_pair_task: Vec<u32>,
}

/// One within-row general-contraction run of streamed RI-J shell-pair tasks.
///
/// CP2K MOLOPT bases expand each general-contraction block into one shell per
/// contraction column, all carrying the block's shared exponent list. In the
/// canonical triangular pair order those columns appear as *consecutive* pair
/// tasks `(i, j), (i, j+1), ..` whose `j` shells differ only in contraction
/// coefficients - so the 3-center OS/HGP recurrence, which depends only on
/// exponents and geometry, is repeated once per column for identical inputs.
///
/// A run replaces those repeats with one sweep over a shared envelope
/// primitive-pair list (`slot` in the orbital [`PairStore`], built by
/// `push_preselected_envelope*` with the column-shell coefficient stored as
/// 1). Pass 1 combines the columns' transpose-HRR density weights per
/// column-shell primitive and extracts once (exact, by linearity of the RHS
/// in the density weights); pass 2 extracts one cumulative bra e-class per
/// column from the same sweep. Only the pair order within one bra row is
/// exploited - the canonical triangular pair order is load-bearing for the
/// streamed worker ranges (`streaming_output_ranges`) and is not reordered.
///
/// Runs are detected purely from shell structure (equal `l`, bitwise-equal
/// center and exponent list), never from basis-set names, so segmented bases
/// simply produce no runs.
#[derive(Debug, PartialEq)]
pub(super) struct RiGeneralContractionRun {
    /// The consecutive pair tasks this run covers (all share the bra shell
    /// `i`; the `j` shells are the run's contraction columns, in order).
    pub(super) pair_tasks: Range<usize>,
    /// Envelope slot in the orbital [`PairStore`] (appended after the
    /// per-pair slots, so per-pair fallbacks keep their `pair_task` slots).
    pub(super) slot: usize,
    /// Whether the stored pair geometry is reversed (`l(j) > l(i)`), which
    /// swaps the primitive-index fields (`reverse_pair_geometry`): the
    /// column-shell primitive index is `i1` when reversed, `i2` otherwise.
    pub(super) column_primitive_is_i1: bool,
    /// Primitive count of the shared column exponent list.
    pub(super) np_col: usize,
    /// `[ncol x np_col]` effective column-shell coefficients, row-major by
    /// column - the same effective coefficients the per-pair stores bake
    /// into their `PrimPair`s, applied at extraction instead.
    pub(super) column_coefficients: Vec<f64>,
}

impl RiGeneralContractionRun {
    #[inline]
    pub(super) fn ncol(&self) -> usize {
        self.pair_tasks.len()
    }
}

impl RiPrimitivePairPlan {
    pub(super) fn resident_bytes(&self) -> usize {
        self.orbital
            .resident_bytes()
            .saturating_add(self.auxiliary.resident_bytes())
            .saturating_add(
                self.runs
                    .iter()
                    .map(|run| {
                        std::mem::size_of::<RiGeneralContractionRun>()
                            + run.column_coefficients.capacity() * std::mem::size_of::<f64>()
                    })
                    .sum::<usize>(),
            )
            .saturating_add(self.run_start_of_pair_task.capacity() * std::mem::size_of::<u32>())
            .saturating_add(std::mem::size_of::<Self>())
    }

    /// The run starting at `pair_task` whose tasks all lie inside
    /// `range_end`, if any.
    #[inline]
    pub(super) fn run_starting_at(
        &self,
        pair_task: usize,
        range_end: usize,
    ) -> Option<&RiGeneralContractionRun> {
        let index = *self.run_start_of_pair_task.get(pair_task)?;
        if index == u32::MAX {
            return None;
        }
        let run = &self.runs[index as usize];
        (run.pair_tasks.end <= range_end).then_some(run)
    }
}

/// Detect within-row general-contraction runs and append their envelope
/// primitive-pair slots to the orbital [`PairStore`].
///
/// A run is a maximal span of consecutive pair tasks `(i, j), (i, j+1), ..`
/// whose `j` shells are structurally identical (same `l`, bitwise-equal
/// center and exponent list) - the signature of one expanded
/// general-contraction block. Detection is purely structural, so segmented
/// bases produce no runs and pay nothing beyond this one linear scan per
/// topology build. `QC_RI_GC_RUNS=0` disables detection for A/B comparison;
/// the run path is otherwise on by default because it is algebraically exact
/// (see [`RiGeneralContractionRun`]).
pub(super) fn detect_general_contraction_runs(
    pairs: &[(usize, usize)],
    main: &[Shell],
    eff: &[Vec<f64>],
    orbital: &mut PairStore,
    primitive_cutoff: f64,
) -> (Vec<RiGeneralContractionRun>, Vec<u32>) {
    let mut starts = vec![u32::MAX; pairs.len()];
    let mut runs = Vec::new();
    let same_structure = |a: usize, b: usize| {
        main[a].l() == main[b].l()
            && main[a].center() == main[b].center()
            && main[a].exponents() == main[b].exponents()
    };
    let mut task = 0usize;
    while task < pairs.len() {
        let (i, j0) = pairs[task];
        let mut end = task + 1;
        while end < pairs.len() {
            let (i_next, j_next) = pairs[end];
            if i_next != i || j_next != pairs[end - 1].1 + 1 || !same_structure(j0, j_next) {
                break;
            }
            end += 1;
        }
        let ncol = end - task;
        // A single-primitive column list has no recurrence to share: the
        // VRR cost already equals the extraction cost, so a run would only
        // add bookkeeping.
        let np_col = main[j0].exponents().len();
        if ncol >= 2 && np_col >= 2 {
            let mut envelope = vec![0.0_f64; np_col];
            let mut column_coefficients = vec![0.0_f64; ncol * np_col];
            for (col, pair_task) in (task..end).enumerate() {
                let (_, j) = pairs[pair_task];
                let coefficients = &eff[j];
                debug_assert_eq!(coefficients.len(), np_col);
                column_coefficients[col * np_col..(col + 1) * np_col].copy_from_slice(coefficients);
                for (bound, &coefficient) in envelope.iter_mut().zip(coefficients) {
                    *bound = bound.max(coefficient.abs());
                }
            }
            let reversed = main[j0].l() > main[i].l();
            let slot = if reversed {
                orbital.push_preselected_envelope_reversed(
                    ri_shell_ref(&main[i], &eff[i]),
                    ri_shell_ref(&main[j0], &eff[j0]),
                    &envelope,
                    primitive_cutoff,
                )
            } else {
                orbital.push_preselected_envelope(
                    ri_shell_ref(&main[i], &eff[i]),
                    ri_shell_ref(&main[j0], &eff[j0]),
                    &envelope,
                    primitive_cutoff,
                )
            };
            let index = u32::try_from(runs.len()).expect("run count fits u32");
            starts[task] = index;
            runs.push(RiGeneralContractionRun {
                pair_tasks: task..end,
                slot,
                column_primitive_is_i1: reversed,
                np_col,
                column_coefficients,
            });
        }
        task = end;
    }
    (runs, starts)
}

/// Density-independent shell-triple topology reused by bounded RI-J passes.
///
/// PySCF's `df.df_jk.get_j` applies a fixed Schwarz gate before its
/// density- or coefficient-dependent VHF prescreen. This carrier records the
/// admitted auxiliary shells once in canonical bra-shell-pair order, so every
/// streamed pass traverses only the live topology.
///
/// Admission is held as a per-pair bitmask over auxiliary shells rather than an
/// index list: at caffeine/def2-TZVP the list is ~4M `u32` records against ~250
/// KB of mask. [`RiStreamingTopology::pair_auxiliary_shells`] walks the words
/// low bit first, so consumers still see the auxiliary shells in the same
/// ascending order the list gave them and every `f64` accumulation keeps its
/// summation order.
///
/// The gate value `Q_ij Q_P` is *not* stored either: both factors are already
/// resident here, and every consumer has the shell pair `(i, j)` and the
/// auxiliary shell `p` in hand, so [`RiStreamingTopology::q_product`]
/// recomputes it with the same operand order as the build loop and therefore
/// the same bits.
#[derive(Debug, Clone, PartialEq)]
pub struct RiStreamingTopology {
    /// Prefix sums of the per-pair admitted counts; only the counts are read,
    /// but the running total also pins the mask population for validation.
    pub(super) pair_auxiliary_offsets: Vec<usize>,
    /// `pairs.len() * mask_words` words; bit `p` of pair `t` is set when the
    /// fixed Schwarz gate admitted auxiliary shell `p` for that pair.
    pub(super) pair_auxiliary_mask: Vec<u64>,
    pub(super) mask_words: usize,
    pub(super) main_shell_count: usize,
    pub(super) schwarz_bounds: Vec<f64>,
    pub(super) aux_schwarz_bounds: Vec<f64>,
    pub(super) tau: f64,
    pub(super) builder_identity: u64,
    pub(super) topology_identity: u64,
    pub(super) primitive_pairs: Arc<RiPrimitivePairPlan>,
}

/// Pass-specific shell triples that pass the exact PySCF dynamic screen.
pub(super) struct RiActiveStreamingWork {
    pub(super) pair_auxiliary_mask: Vec<u64>,
    pub(super) active_total: usize,
    pub(super) mask_words: usize,
    pub(super) primitive_pairs: Arc<RiPrimitivePairPlan>,
}

impl RiActiveStreamingWork {
    /// Heap bytes retained during one zero-cache streamed pass.
    #[cfg(test)]
    pub(super) fn resident_bytes(&self) -> usize {
        self.pair_auxiliary_mask
            .capacity()
            .saturating_mul(std::mem::size_of::<u64>())
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.active_total == 0
    }

    #[inline]
    pub(super) fn pair_auxiliary_shells(&self, pair_task: usize) -> RiAdmittedAuxiliaryShells<'_> {
        let base = pair_task * self.mask_words;
        RiAdmittedAuxiliaryShells {
            words: &self.pair_auxiliary_mask[base..base + self.mask_words],
            word: 0,
            next_word: 0,
        }
    }

    #[inline]
    pub(super) fn contains(&self, pair_task: usize, auxiliary_shell: usize) -> bool {
        let word = pair_task * self.mask_words + auxiliary_shell / RI_TOPOLOGY_MASK_BITS;
        self.pair_auxiliary_mask[word] & (1u64 << (auxiliary_shell % RI_TOPOLOGY_MASK_BITS)) != 0
    }
}

#[derive(Debug, Clone)]
pub(super) struct RiStreamingWorkerRange {
    pub(super) pair_tasks: Range<usize>,
    pub(super) packed_pairs: Range<usize>,
}

/// Split streamed work into one fixed range per outer AO shell.
pub(super) fn streaming_output_ranges(
    shell_offsets: &[usize],
    nao: usize,
) -> Vec<RiStreamingWorkerRange> {
    let triangular = |value: usize| value.saturating_mul(value.saturating_add(1)) / 2;
    shell_offsets
        .iter()
        .enumerate()
        .map(|(shell, &ao_start)| {
            let ao_end = shell_offsets.get(shell + 1).copied().unwrap_or(nao);
            RiStreamingWorkerRange {
                pair_tasks: triangular(shell)..triangular(shell + 1),
                packed_pairs: triangular(ao_start)..triangular(ao_end),
            }
        })
        .collect()
}

impl RiStreamingTopology {
    /// Resident topology bytes, excluding vector allocator bookkeeping.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.pair_auxiliary_offsets
            .len()
            .saturating_mul(std::mem::size_of::<usize>())
            .saturating_add(
                self.pair_auxiliary_mask
                    .len()
                    .saturating_mul(std::mem::size_of::<u64>()),
            )
            .saturating_add(
                self.schwarz_bounds
                    .len()
                    .saturating_mul(std::mem::size_of::<f64>()),
            )
            .saturating_add(
                self.aux_schwarz_bounds
                    .len()
                    .saturating_mul(std::mem::size_of::<f64>()),
            )
            .saturating_add(self.primitive_pairs.resident_bytes())
    }

    /// SHARK primitive preselection threshold derived from the shell threshold.
    #[must_use]
    pub fn primitive_pair_cutoff(&self) -> f64 {
        self.primitive_pairs.integral_cutoff
    }

    /// Orbital primitive pairs retained before three-center recurrence.
    #[must_use]
    pub fn retained_orbital_primitive_pairs(&self) -> usize {
        self.primitive_pairs.retained_orbital
    }

    /// Auxiliary primitive pairs retained before three-center recurrence.
    #[must_use]
    pub fn retained_auxiliary_primitive_pairs(&self) -> usize {
        self.primitive_pairs.retained_auxiliary
    }

    /// Orbital primitive pairs before SHARK preselection.
    #[must_use]
    pub fn total_orbital_primitive_pairs(&self) -> usize {
        self.primitive_pairs.total_orbital
    }

    /// Auxiliary primitive pairs before SHARK preselection.
    #[must_use]
    pub fn total_auxiliary_primitive_pairs(&self) -> usize {
        self.primitive_pairs.total_auxiliary
    }

    /// Report whether two topologies share one primitive allocation.
    #[must_use]
    pub fn shares_primitive_pair_plan_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.primitive_pairs, &other.primitive_pairs)
    }

    /// Number of auxiliary shells the fixed Schwarz gate admitted for
    /// `pair_task`.
    #[inline]
    pub(super) fn pair_admitted(&self, pair_task: usize) -> usize {
        self.pair_auxiliary_offsets[pair_task + 1] - self.pair_auxiliary_offsets[pair_task]
    }

    /// The admitted auxiliary shells of `pair_task`, ascending.
    #[inline]
    pub(super) fn pair_auxiliary_shells(&self, pair_task: usize) -> RiAdmittedAuxiliaryShells<'_> {
        let base = pair_task * self.mask_words;
        RiAdmittedAuxiliaryShells {
            words: &self.pair_auxiliary_mask[base..base + self.mask_words],
            word: 0,
            next_word: 0,
        }
    }

    /// The fixed Schwarz gate value `Q_ij Q_P` for main shell pair `(i, j)` and
    /// auxiliary shell `p`.
    ///
    /// Bit-identical to the value the build loop in
    /// [`Eri3cBuilder::streaming_topology`] tested against `tau`: the same two
    /// stored operands multiplied in the same order.
    #[inline]
    pub(super) fn q_product(&self, i: usize, j: usize, p: usize) -> f64 {
        self.schwarz_bounds[i * self.main_shell_count + j] * self.aux_schwarz_bounds[p]
    }
}

/// Bit width of one [`RiStreamingTopology`] admission-mask word.
pub(super) const RI_TOPOLOGY_MASK_BITS: usize = 64;

/// Ascending walk over the auxiliary shells admitted for one bra shell pair.
///
/// Yields exactly the sequence the old `auxiliary_indices` slice held for that
/// pair, so no consumer's `f64` accumulation order changes.
pub(super) struct RiAdmittedAuxiliaryShells<'a> {
    pub(super) words: &'a [u64],
    /// Remaining set bits of the word at `next_word - 1`.
    pub(super) word: u64,
    /// Index of the next unread word in `words`.
    pub(super) next_word: usize,
}

impl Iterator for RiAdmittedAuxiliaryShells<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        loop {
            if self.word != 0 {
                let bit = self.word.trailing_zeros() as usize;
                self.word &= self.word - 1;
                return Some((self.next_word - 1) * RI_TOPOLOGY_MASK_BITS + bit);
            }
            let word = *self.words.get(self.next_word)?;
            self.next_word += 1;
            self.word = word;
        }
    }
}
