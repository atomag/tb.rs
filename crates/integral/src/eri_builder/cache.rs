//! Binary64 rectangular Coulomb cache for unit-test comparisons.

use super::{
    gather_pair_weights, quartet_into_scratch, quartet_into_scratch_erf, scatter_8fold,
    scatter_pair_tile, shell_pair_bound, CoulombCacheRangeCounts, CoulombCacheRangeFill,
    CoulombContractSink, CoulombEriCache, CoulombScreeningStats, EriBuilder, EriKernel,
    IntegralError, QuartetScratch, Range,
};

impl EriBuilder<'_> {
    fn validate_coulomb_cache_range(&self, task_range: &Range<usize>) {
        assert!(
            task_range.start <= task_range.end && task_range.end <= self.plan.pairs.len(),
            "incore Coulomb task range {:?} is outside 0..{}",
            task_range,
            self.plan.pairs.len()
        );
    }

    /// Lower edge of the stored (hot) band: a quartet is stored iff its
    /// Cauchy-Schwarz bound is `≥ store_floor`.
    ///
    /// For a full store this is `tau` itself — the store keeps everything the
    /// screen keeps. For a banded (threshold-split) store it is the plan's
    /// `q_star ≥ tau`. `f64::INFINITY` stores nothing.
    ///
    /// The band test is `bound < floor` rather than `bound < tau`, which is the
    /// same test for a full store because `q_star ≥ tau` always holds.
    fn coulomb_store_floor(tau: f64, q_star: f64) -> f64 {
        if q_star > tau {
            q_star
        } else {
            tau
        }
    }

    pub(super) fn count_coulomb_cache_range(
        &self,
        schwarz_bounds: &[f64],
        store_floor: f64,
        task_range: Range<usize>,
    ) -> CoulombCacheRangeCounts {
        let nsh = self.shells.len();
        let mut entry_count = 0usize;
        let mut value_count = 0usize;
        for p in task_range {
            let (i, j) = self.plan.pairs[p];
            let qij = shell_pair_bound(schwarz_bounds, nsh, i, j);
            for &(k, l) in &self.plan.pairs[..=p] {
                if qij * shell_pair_bound(schwarz_bounds, nsh, k, l) < store_floor {
                    continue;
                }
                entry_count += 1;
                value_count += self.plan.nfunc[i]
                    * self.plan.nfunc[j]
                    * self.plan.nfunc[k]
                    * self.plan.nfunc[l];
            }
        }
        CoulombCacheRangeCounts {
            entry_count,
            value_count,
        }
    }

    pub(super) fn fill_coulomb_cache_range(
        &self,
        schwarz_bounds: &[f64],
        tau: f64,
        store_floor: f64,
        task_range: Range<usize>,
        global_value_offset: usize,
        entries: &mut [(u32, u32, usize)],
        values: &mut [f64],
    ) -> CoulombCacheRangeFill {
        let nsh = self.shells.len();
        let mut entry_count = 0usize;
        let mut value_count = 0usize;
        let mut total = 0usize;
        let mut skipped = 0usize;
        let mut scratch = QuartetScratch::default();
        let s = self.shells;
        for p in task_range {
            let (i, j) = self.plan.pairs[p];
            let (sa, sb) = (&s[i], &s[j]);
            let qij = shell_pair_bound(schwarz_bounds, nsh, i, j);
            for (q, &(k, l)) in self.plan.pairs[..=p].iter().enumerate() {
                total += 1;
                if qij * shell_pair_bound(schwarz_bounds, nsh, k, l) < store_floor {
                    skipped += 1;
                    continue;
                }
                let (sc, sd) = (&s[k], &s[l]);
                let quartet = [sa, sb, sc, sd];
                let eff = [
                    &self.plan.eff[i][..],
                    &self.plan.eff[j],
                    &self.plan.eff[k],
                    &self.plan.eff[l],
                ];
                let mats = [
                    self.plan.c2s[i].as_deref(),
                    self.plan.c2s[j].as_deref(),
                    self.plan.c2s[k].as_deref(),
                    self.plan.c2s[l].as_deref(),
                ];
                let len = match self.kernel {
                    EriKernel::Coulomb => {
                        quartet_into_scratch(&mut scratch, self.engine, quartet, eff, mats)
                    }
                    EriKernel::Erf { omega } => {
                        quartet_into_scratch_erf(&mut scratch, quartet, eff, mats, omega)
                    }
                    EriKernel::Erfc { omega } => crate::integrals::quartet_into_scratch_erfc(
                        &mut scratch,
                        quartet,
                        eff,
                        mats,
                        omega,
                    ),
                };
                entries[entry_count] = (p as u32, q as u32, global_value_offset + value_count);
                values[value_count..value_count + len].copy_from_slice(&scratch.block[..len]);
                entry_count += 1;
                value_count += len;
            }
        }
        assert_eq!(
            entry_count,
            entries.len(),
            "incore Coulomb counting/fill entry mismatch"
        );
        assert_eq!(
            value_count,
            values.len(),
            "incore Coulomb counting/fill value mismatch"
        );
        CoulombCacheRangeFill {
            entry_count,
            value_count,
            stats: CoulombScreeningStats {
                shell_pair_products_total: total,
                shell_pair_products_skipped: skipped,
                tau,
            },
        }
    }

    /// Build the incore Coulomb cache for the bra-pair tasks in `task_range`.
    ///
    /// The ket sweep is canonical (`ket pair index ≤ bra pair index`), so each
    /// unordered quartet is evaluated once. Chunks for disjoint ascending task
    /// ranges combine with [`CoulombEriCache::merge`].
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if
    /// `schwarz_bounds` is neither `n_shell²` nor `n_shell(n_shell+1)/2` long.
    ///
    /// # Panics
    /// Panics if `task_range` is not within `0..self.bra_pairs().len()`.
    pub fn build_coulomb_cache_range(
        &self,
        schwarz_bounds: &[f64],
        tau: f64,
        task_range: Range<usize>,
    ) -> Result<CoulombEriCache, IntegralError> {
        self.build_coulomb_cache_banded_range(schwarz_bounds, tau, tau, task_range)
    }

    /// Band-limited variant of [`EriBuilder::build_coulomb_cache_range`]: store
    /// only quartets whose Cauchy-Schwarz bound is `≥ q_star` (the hot band of a
    /// threshold split). `q_star = tau` reproduces the full store;
    /// `q_star = f64::INFINITY` stores nothing.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if
    /// `schwarz_bounds` is neither `n_shell²` nor `n_shell(n_shell+1)/2` long.
    ///
    /// # Panics
    /// Panics if `task_range` is not within `0..self.bra_pairs().len()`.
    pub fn build_coulomb_cache_banded_range(
        &self,
        schwarz_bounds: &[f64],
        tau: f64,
        q_star: f64,
        task_range: Range<usize>,
    ) -> Result<CoulombEriCache, IntegralError> {
        self.validate_coulomb_cache_bounds(schwarz_bounds)?;
        self.validate_coulomb_cache_range(&task_range);
        let store_floor = Self::coulomb_store_floor(tau, q_star);
        let counts =
            self.count_coulomb_cache_range(schwarz_bounds, store_floor, task_range.clone());
        let mut entries = vec![(0, 0, 0); counts.entry_count];
        let mut values = vec![0.0; counts.value_count];
        let written = self.fill_coulomb_cache_range(
            schwarz_bounds,
            tau,
            store_floor,
            task_range,
            0,
            &mut entries,
            &mut values,
        );
        Ok(CoulombEriCache {
            entries,
            values,
            stats: written.stats,
        })
    }

    /// Build one exact-size incore Coulomb cache by filling disjoint range
    /// slices concurrently.
    ///
    /// Phase 1 counts the surviving entries and values in each ascending task
    /// range. Phase 2 allocates the final vectors once, partitions them with
    /// safe mutable slices, and writes every range directly into its final
    /// location. Entry and value order is identical to building the same ranges
    /// with [`EriBuilder::build_coulomb_cache_range`] and merging them in
    /// boundary order with [`CoulombEriCache::merge`].
    ///
    /// Empty ranges from repeated adjacent boundary points are supported.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if
    /// `schwarz_bounds` is neither `n_shell²` nor `n_shell(n_shell+1)/2` long.
    ///
    /// # Panics
    /// Panics unless `boundaries` contains at least one range, begins at zero,
    /// ends at `self.bra_pairs().len()`, and is nondecreasing. A worker panic
    /// is propagated to the caller.
    pub fn build_coulomb_cache_parallel(
        &self,
        schwarz_bounds: &[f64],
        tau: f64,
        boundaries: &[usize],
    ) -> Result<CoulombEriCache, IntegralError> {
        self.build_coulomb_cache_banded(schwarz_bounds, tau, tau, boundaries)
    }

    /// Build the **hot band** of a threshold split with the two-phase
    /// disjoint-write parallel builder: identical to
    /// [`EriBuilder::build_coulomb_cache_parallel`] except that a quartet is
    /// stored only when its Cauchy-Schwarz bound is `≥ q_star`.
    ///
    /// Pass the `q_star` from [`EriBuilder::coulomb_threshold_split_plan`]; the
    /// resulting cache's [`CoulombEriCache::len_bytes`] then equals the plan's
    /// [`hot_bytes`](CoulombThresholdSplitPlan::hot_bytes) exactly, and its
    /// [`entry_count`](CoulombEriCache::entry_count) the plan's
    /// [`hot_entries`](CoulombThresholdSplitPlan::hot_entries). The complementary
    /// cold band is swept by
    /// [`EriBuilder::contract_coulomb_screened_banded_range`] with
    /// `bound_below = q_star`.
    ///
    /// `q_star = tau` degenerates to the full store (bit-identical to
    /// [`EriBuilder::build_coulomb_cache_parallel`]); `q_star = f64::INFINITY`
    /// yields an empty store, i.e. fully-direct evaluation.
    ///
    /// The counting and filling phases, the range partitioning, and the entry
    /// and value ordering are the same code as the unbanded builder — banding is
    /// one extra threshold compare inside the existing screening test, so the
    /// disjoint-write contract is unchanged.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if
    /// `schwarz_bounds` is neither `n_shell²` nor `n_shell(n_shell+1)/2` long.
    ///
    /// # Panics
    /// Panics unless `boundaries` contains at least one range, begins at zero,
    /// ends at `self.bra_pairs().len()`, and is nondecreasing. A worker panic
    /// is propagated to the caller.
    pub fn build_coulomb_cache_banded(
        &self,
        schwarz_bounds: &[f64],
        tau: f64,
        q_star: f64,
        boundaries: &[usize],
    ) -> Result<CoulombEriCache, IntegralError> {
        self.validate_coulomb_cache_bounds(schwarz_bounds)?;
        let store_floor = Self::coulomb_store_floor(tau, q_star);
        assert!(
            boundaries.len() >= 2,
            "incore Coulomb boundaries must contain at least one range"
        );
        assert_eq!(
            boundaries[0], 0,
            "incore Coulomb boundaries must begin at zero"
        );
        assert_eq!(
            boundaries[boundaries.len() - 1],
            self.plan.pairs.len(),
            "incore Coulomb boundaries must end at the bra-pair task count"
        );
        assert!(
            boundaries.windows(2).all(|range| range[0] <= range[1]),
            "incore Coulomb boundaries must be nondecreasing"
        );

        let task_ranges = boundaries
            .windows(2)
            .map(|range| range[0]..range[1])
            .collect::<Vec<_>>();
        let range_counts = crate::scoped::scope(|scope| {
            let handles = task_ranges
                .iter()
                .cloned()
                .map(|task_range| {
                    scope.spawn(move || {
                        self.count_coulomb_cache_range(schwarz_bounds, store_floor, task_range)
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .expect("parallel incore Coulomb counting worker panicked")
                })
                .collect::<Vec<_>>()
        });

        let entry_count = range_counts.iter().map(|count| count.entry_count).sum();
        let value_count = range_counts.iter().map(|count| count.value_count).sum();
        let mut entries = vec![(0, 0, 0); entry_count];
        let mut values = vec![0.0; value_count];

        let mut range_buffers = Vec::with_capacity(range_counts.len());
        let mut remaining_entries = entries.as_mut_slice();
        let mut remaining_values = values.as_mut_slice();
        let mut global_value_offset = 0usize;
        for &counts in &range_counts {
            let (range_entries, tail_entries) = remaining_entries.split_at_mut(counts.entry_count);
            remaining_entries = tail_entries;
            let (range_values, tail_values) = remaining_values.split_at_mut(counts.value_count);
            remaining_values = tail_values;
            range_buffers.push((range_entries, range_values, global_value_offset, counts));
            global_value_offset += counts.value_count;
        }
        assert!(remaining_entries.is_empty());
        assert!(remaining_values.is_empty());

        let range_writes = crate::scoped::scope(|scope| {
            let handles = task_ranges
                .into_iter()
                .zip(range_buffers)
                .map(
                    |(task_range, (range_entries, range_values, value_offset, counts))| {
                        scope.spawn(move || {
                            let written = self.fill_coulomb_cache_range(
                                schwarz_bounds,
                                tau,
                                store_floor,
                                task_range,
                                value_offset,
                                range_entries,
                                range_values,
                            );
                            assert_eq!(written.entry_count, counts.entry_count);
                            assert_eq!(written.value_count, counts.value_count);
                            written
                        })
                    },
                )
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .expect("parallel incore Coulomb fill worker panicked")
                })
                .collect::<Vec<_>>()
        });

        let mut stats = CoulombScreeningStats {
            shell_pair_products_total: 0,
            shell_pair_products_skipped: 0,
            tau,
        };
        for written in range_writes {
            stats.shell_pair_products_total += written.stats.shell_pair_products_total;
            stats.shell_pair_products_skipped += written.stats.shell_pair_products_skipped;
        }
        Ok(CoulombEriCache {
            entries,
            values,
            stats,
        })
    }

    /// Contract stored cache entries in `entry_range` with an AO density.
    ///
    /// Returns a full `nao²` partial Coulomb matrix; disjoint entry ranges can
    /// be contracted concurrently and reduced by addition, exactly like the
    /// direct path's task ranges. The returned partial is already in final
    /// (fully scattered) form — no post-reduction symmetrization step is
    /// implied, so the reduction in a driver stays a plain element-wise sum.
    ///
    /// ## Pair-space replay
    ///
    /// The stored block is *not* re-scattered element by element through the
    /// eight AO permutations (`scatter_8fold`, which re-reads the whole block
    /// once per surviving permutation and turns every element into a scattered
    /// `nao²` read-modify-write — the profiled bottleneck). Instead the 8-fold
    /// symmetry is folded into **shell-pair space** before the block is
    /// touched: the permutations only ever permute *within* the bra pair
    /// `(i, j)`, *within* the ket pair `(k, l)`, and exchange bra↔ket, and none
    /// of those act on the block's element index — they only decide which
    /// density element multiplies it and which output slot receives it. So each
    /// stored block is read exactly **once**, streaming, in one fused pass that
    /// simultaneously
    ///
    /// - contracts the ket axis into the bra-pair tile
    ///   `Jbra[a, b] = Σ_cd B[a, b, c, d] · Wket[c, d]`, and
    /// - contracts the bra axis into the ket-pair tile
    ///   `Jket[c, d] += B[a, b, c, d] · Wbra[a, b]` (only when the entry is an
    ///   off-diagonal quartet, `bra pair ≠ ket pair` — otherwise the exchange
    ///   permutations are duplicates of the bra-internal ones and contribute
    ///   nothing new).
    ///
    /// Both weight tiles and both output tiles are shell-pair sized, so the
    /// inner loop reads and writes cache-resident scratch instead of walking
    /// `nao²`. Adjacent entries with the same canonical bra pair form one
    /// replay unit: its density weights are gathered once and its accumulated
    /// bra tile is scattered once. Ket tiles are still scattered per entry
    /// because their shell-pair destinations differ.
    ///
    /// The weights reproduce the permutation dedup exactly, for an **arbitrary
    /// (not necessarily symmetric) density**:
    ///
    /// - `Wket[c, d] = P(λ_c, σ_d) + P(σ_d, λ_c)` when `k ≠ l`, else just
    ///   `P(λ_c, σ_d)` — with `k == l` the ket-swap permutation is a duplicate
    ///   and the `(c, d)` loop already visits both orderings.
    /// - `Jbra[a, b]` is added to `J(μ_a, ν_b)` and, when `i ≠ j`, also to
    ///   `J(ν_b, μ_a)` (the bra-swap permutation); with `i == j` that swap is a
    ///   duplicate and the `(a, b)` loop already covers both orderings.
    /// - `Wbra` / `Jket` are the same rule with bra and ket exchanged.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `density.len() != nao²`.
    ///
    /// # Panics
    /// Panics if `entry_range` is not within `0..cache.entry_count()`.
    pub fn contract_coulomb_cached_range(
        &self,
        cache: &CoulombEriCache,
        density: &[f64],
        entry_range: Range<usize>,
    ) -> Result<Vec<f64>, IntegralError> {
        let nao = self.nao;
        let expected = nao * nao;
        if density.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: density.len(),
            });
        }
        assert!(
            entry_range.start <= entry_range.end && entry_range.end <= cache.entries.len(),
            "incore Coulomb entry range {:?} is outside 0..{}",
            entry_range,
            cache.entries.len()
        );

        // Pair-space scratch, sized once for the largest shell-pair tile any
        // entry can need and reused across entries: a per-entry allocation
        // would show up directly in the replay time this path exists to cut.
        let nmax = self.plan.nfunc.iter().copied().max().unwrap_or(0);
        let mut ket_weights = vec![0.0; nmax * nmax];
        let mut bra_weights = vec![0.0; nmax * nmax];
        let mut ket_tile = vec![0.0; nmax * nmax];
        let mut bra_tile = vec![0.0; nmax * nmax];

        let mut out = vec![0.0; expected];
        let mut cursor = entry_range.start;
        while cursor < entry_range.end {
            let p = cache.entries[cursor].0;
            let (i, j) = self.plan.pairs[p as usize];
            let bra = (
                (self.plan.offs[i], self.plan.nfunc[i]),
                (self.plan.offs[j], self.plan.nfunc[j]),
            );
            let bra_len = self.plan.nfunc[i] * self.plan.nfunc[j];
            let mut group_end = cursor + 1;
            while group_end < entry_range.end && cache.entries[group_end].0 == p {
                group_end += 1;
            }
            let group_has_exchange = cache.entries[cursor..group_end]
                .iter()
                .any(|&(_, q, _)| q != p);
            if group_has_exchange {
                gather_pair_weights(density, nao, bra.0, bra.1, i != j, &mut bra_weights);
            }
            bra_tile[..bra_len].fill(0.0);

            for &(entry_p, q, offset) in &cache.entries[cursor..group_end] {
                debug_assert_eq!(entry_p, p);
                let (k, l) = self.plan.pairs[q as usize];
                let ket = (
                    (self.plan.offs[k], self.plan.nfunc[k]),
                    (self.plan.offs[l], self.plan.nfunc[l]),
                );
                let ket_len = self.plan.nfunc[k] * self.plan.nfunc[l];
                let block = &cache.values[offset..offset + bra_len * ket_len];
                // `bra pair == ket pair` collapses the four exchange
                // permutations onto the four bra/ket-internal ones.
                let exchange = p != q;

                gather_pair_weights(density, nao, ket.0, ket.1, k != l, &mut ket_weights);
                if exchange {
                    ket_tile[..ket_len].fill(0.0);
                }

                // One streaming pass over the stored block. `chunks_exact`
                // walks the row-major `(a,b) × (c,d)` layout in order.
                for (ab, tile) in block.chunks_exact(ket_len).enumerate() {
                    let mut acc = 0.0;
                    if exchange {
                        let weight = bra_weights[ab];
                        for ((&value, &ket_weight), ket_slot) in tile
                            .iter()
                            .zip(&ket_weights[..ket_len])
                            .zip(ket_tile[..ket_len].iter_mut())
                        {
                            acc += value * ket_weight;
                            *ket_slot += value * weight;
                        }
                    } else {
                        for (&value, &ket_weight) in tile.iter().zip(&ket_weights[..ket_len]) {
                            acc += value * ket_weight;
                        }
                    }
                    bra_tile[ab] += acc;
                }

                if exchange {
                    scatter_pair_tile(&mut out, nao, ket.0, ket.1, k != l, &ket_tile[..ket_len]);
                }
            }

            scatter_pair_tile(&mut out, nao, bra.0, bra.1, i != j, &bra_tile[..bra_len]);
            cursor = group_end;
        }
        Ok(out)
    }

    /// Reference replay: the AO-level 8-fold permutation scatter that
    /// [`EriBuilder::contract_coulomb_cached_range`] replaced.
    ///
    /// Kept as the semantic reference the pair-space replay is tested against
    /// (it derives the symmetry straight from the shared `PERMS8` table and the
    /// dedup-by-permuted-shell-tuple rule) and as the "before" leg of the
    /// replay profiling. It re-reads each stored block once per surviving
    /// permutation and writes every element through a scattered `nao²`
    /// read-modify-write, which is exactly the bandwidth cost the pair-space
    /// replay removes. Results agree to floating-point summation order only.
    ///
    /// Not part of the supported surface; use
    /// [`EriBuilder::contract_coulomb_cached_range`].
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if `density.len() != nao²`.
    ///
    /// # Panics
    /// Panics if `entry_range` is not within `0..cache.entry_count()`.
    #[doc(hidden)]
    pub fn contract_coulomb_cached_range_scatter8(
        &self,
        cache: &CoulombEriCache,
        density: &[f64],
        entry_range: Range<usize>,
    ) -> Result<Vec<f64>, IntegralError> {
        let expected = self.nao * self.nao;
        if density.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: density.len(),
            });
        }
        assert!(
            entry_range.start <= entry_range.end && entry_range.end <= cache.entries.len(),
            "incore Coulomb entry range {:?} is outside 0..{}",
            entry_range,
            cache.entries.len()
        );

        let mut out = vec![0.0; expected];
        let mut sink = CoulombContractSink {
            nao: self.nao,
            density,
            out: &mut out,
        };
        for &(p, q, offset) in &cache.entries[entry_range] {
            let (i, j) = self.plan.pairs[p as usize];
            let (k, l) = self.plan.pairs[q as usize];
            let n = [
                self.plan.nfunc[i],
                self.plan.nfunc[j],
                self.plan.nfunc[k],
                self.plan.nfunc[l],
            ];
            let len = n[0] * n[1] * n[2] * n[3];
            scatter_8fold(
                &mut sink,
                [i, j, k, l],
                &self.plan.offs,
                n,
                &cache.values[offset..offset + len],
            );
        }
        Ok(out)
    }
}
