use super::{
    collect_weighted_streaming_tasks_with_worker_limit, os_eri, quartet_into_scratch_pair_store,
    ri_shell_ref, DensityFittingPassDiagnostics, Eri3cBuilder, IntegralError, QuartetScratch,
    RiActiveStreamingWork, RiAdmittedAuxiliaryShells, RiNearFarPlan, RiPrimitivePairPlan,
    RiReplayBatchItem, RiStreamingTopology, RijBatch4Scratch, RI_TOPOLOGY_MASK_BITS,
};

#[cfg(test)]
thread_local! {
    static REPLAY_BATCH_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[path = "replay_tests.rs"]
mod tests;

impl<'b> Eri3cBuilder<'b> {
    /// Build caller-bounded AO-pair panels for repeated streamed RI-J passes.
    ///
    /// Shell triples are ranked by estimated recurrence work saved per stored
    /// byte. A selected triple uses one bit. Its dimensions and panel offset
    /// come from the immutable basis plan.
    ///
    /// Each selected triple fills its panel columns on its first active pass.
    /// Later active passes replay these columns. Per-shell readiness preserves
    /// PySCF dynamic screening without per-block descriptors.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] when `topology` belongs
    /// to a different basis pair.
    pub fn build_replay_cache(
        &self,
        topology: &RiStreamingTopology,
        byte_budget: usize,
    ) -> Result<RiReplayCache, IntegralError> {
        self.build_replay_cache_with_filter(topology, byte_budget, false, |_, _| true)
    }

    /// Build replay panels only for triples retained by the exact near field.
    ///
    /// Far triples use the immutable multipole operator. They must not consume
    /// replay capacity that can remove exact near recurrence work.
    ///
    /// # Errors
    /// Returns [`IntegralError::RijReplayIdentityMismatch`] when either plan
    /// belongs to a different three-center builder.
    pub fn build_near_replay_cache(
        &self,
        topology: &RiStreamingTopology,
        plan: &RiNearFarPlan,
        byte_budget: usize,
    ) -> Result<RiReplayCache, IntegralError> {
        if plan.builder_identity != self.replay_identity {
            return Err(IntegralError::RijReplayIdentityMismatch {
                what: "RI near-far plan",
            });
        }
        self.build_replay_cache_with_filter(
            topology,
            byte_budget,
            true,
            |pair_task, auxiliary_shell| !plan.is_far(pair_task, auxiliary_shell),
        )
    }

    fn build_replay_cache_with_filter(
        &self,
        topology: &RiStreamingTopology,
        byte_budget: usize,
        near_only: bool,
        keep: impl Fn(usize, usize) -> bool,
    ) -> Result<RiReplayCache, IntegralError> {
        let expected_offsets = self.pairs.len().saturating_add(1);
        if topology.builder_identity != self.replay_identity {
            return Err(IntegralError::RijReplayIdentityMismatch {
                what: "three-center builder",
            });
        }
        if topology.pair_auxiliary_offsets.len() != expected_offsets
            || topology.main_shell_count != self.main.len()
        {
            return Err(IntegralError::GammaLengthMismatch {
                expected: expected_offsets,
                got: topology.pair_auxiliary_offsets.len(),
            });
        }

        let mask_words = topology.mask_words;
        let selected_mask_bytes = self
            .pairs
            .len()
            .saturating_mul(mask_words)
            .saturating_mul(std::mem::size_of::<u64>());
        let ready_mask_bytes = self
            .pairs
            .len()
            .saturating_mul(mask_words)
            .saturating_mul(std::mem::size_of::<u64>());
        let base_bytes = expected_offsets
            .saturating_mul(std::mem::size_of::<usize>())
            .saturating_add(selected_mask_bytes)
            .saturating_add(ready_mask_bytes);
        if byte_budget < base_bytes {
            return Ok(RiReplayCache::disabled(byte_budget, near_only));
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
        struct ScoreClass {
            recompute_cost: u64,
            stored_bytes: usize,
        }

        let score_class = |rows: usize,
                           columns: usize,
                           pair_primitive_work: usize,
                           pair_angular_sum: usize,
                           p: usize| {
            let primitive_work = pair_primitive_work
                .saturating_mul(self.aux[p].n_prim())
                .saturating_mul(self.aux[p].n_cart());
            let recurrence_degree = pair_angular_sum
                .saturating_add(self.aux[p].l())
                .saturating_add(1);
            ScoreClass {
                recompute_cost: primitive_work
                    .saturating_mul(recurrence_degree.saturating_mul(recurrence_degree))
                    .max(1) as u64,
                stored_bytes: rows
                    .saturating_mul(columns)
                    .saturating_mul(std::mem::size_of::<f64>()),
            }
        };

        let mut main_profiles = self
            .pairs
            .iter()
            .map(|&(i, j)| {
                let rows = if i == j {
                    self.nfunc[i].saturating_mul(self.nfunc[i].saturating_add(1)) / 2
                } else {
                    self.nfunc[i].saturating_mul(self.nfunc[j])
                };
                let pair_primitive_work = self.main[i]
                    .n_prim()
                    .saturating_mul(self.main[j].n_prim())
                    .saturating_mul(self.main[i].n_cart())
                    .saturating_mul(self.main[j].n_cart());
                (
                    rows,
                    pair_primitive_work,
                    self.main[i].l() + self.main[j].l(),
                )
            })
            .collect::<Vec<_>>();
        main_profiles.sort_unstable();
        main_profiles.dedup();
        let mut auxiliary_profiles = self
            .aux
            .iter()
            .map(|shell| (shell.n_func(), shell.n_prim(), shell.n_cart(), shell.l()))
            .collect::<Vec<_>>();
        auxiliary_profiles.sort_unstable();
        auxiliary_profiles.dedup();
        let mut score_classes =
            Vec::with_capacity(main_profiles.len().saturating_mul(auxiliary_profiles.len()));
        for &(rows, pair_primitive_work, pair_angular_sum) in &main_profiles {
            for &(columns, auxiliary_primitives, auxiliary_cartesian, auxiliary_angular) in
                &auxiliary_profiles
            {
                let primitive_work = pair_primitive_work
                    .saturating_mul(auxiliary_primitives)
                    .saturating_mul(auxiliary_cartesian);
                let recurrence_degree = pair_angular_sum
                    .saturating_add(auxiliary_angular)
                    .saturating_add(1);
                score_classes.push(ScoreClass {
                    recompute_cost: primitive_work
                        .saturating_mul(recurrence_degree.saturating_mul(recurrence_degree))
                        .max(1) as u64,
                    stored_bytes: rows
                        .saturating_mul(columns)
                        .saturating_mul(std::mem::size_of::<f64>()),
                });
            }
        }
        score_classes.sort_unstable();
        score_classes.dedup();
        let mut class_counts = vec![0usize; score_classes.len()];
        for (pair_task, &(i, j)) in self.pairs.iter().enumerate() {
            let rows = if i == j {
                self.nfunc[i].saturating_mul(self.nfunc[i].saturating_add(1)) / 2
            } else {
                self.nfunc[i].saturating_mul(self.nfunc[j])
            };
            let pair_primitive_work = self.main[i]
                .n_prim()
                .saturating_mul(self.main[j].n_prim())
                .saturating_mul(self.main[i].n_cart())
                .saturating_mul(self.main[j].n_cart());
            let pair_angular_sum = self.main[i].l().saturating_add(self.main[j].l());
            for p in topology.pair_auxiliary_shells(pair_task) {
                if !keep(pair_task, p) {
                    continue;
                }
                let columns = self.aux[p].n_func();
                let class = score_class(rows, columns, pair_primitive_work, pair_angular_sum, p);
                let class_index = score_classes
                    .binary_search(&class)
                    .expect("RI replay score class was generated from shell profiles");
                class_counts[class_index] = class_counts[class_index].saturating_add(1);
            }
        }

        let mut ranked_classes = (0..score_classes.len()).collect::<Vec<_>>();
        ranked_classes.sort_unstable_by(|&left_index, &right_index| {
            let left = score_classes[left_index];
            let right = score_classes[right_index];
            let left_bytes = left.stored_bytes.max(1) as u128;
            let right_bytes = right.stored_bytes.max(1) as u128;
            let left_cross = (left.recompute_cost as u128).saturating_mul(right_bytes);
            let right_cross = (right.recompute_cost as u128).saturating_mul(left_bytes);
            right_cross
                .cmp(&left_cross)
                .then_with(|| right.recompute_cost.cmp(&left.recompute_cost))
                .then_with(|| left.stored_bytes.cmp(&right.stored_bytes))
        });

        let mut remaining_bytes = byte_budget.saturating_sub(base_bytes);
        let mut selected_per_class = vec![0usize; score_classes.len()];
        for class_index in ranked_classes {
            let stored_bytes = score_classes[class_index].stored_bytes.max(1);
            let selected = class_counts[class_index].min(remaining_bytes / stored_bytes);
            selected_per_class[class_index] = selected;
            remaining_bytes = remaining_bytes.saturating_sub(selected.saturating_mul(stored_bytes));
        }

        let mut pair_value_offsets = vec![0usize; expected_offsets];
        let mut selected_mask = vec![0u64; self.pairs.len().saturating_mul(mask_words)];
        let selected_total = selected_per_class.iter().copied().sum();
        let mut payload_start = 0usize;
        for (pair_task, &(i, j)) in self.pairs.iter().enumerate() {
            let rows = if i == j {
                self.nfunc[i].saturating_mul(self.nfunc[i].saturating_add(1)) / 2
            } else {
                self.nfunc[i].saturating_mul(self.nfunc[j])
            };
            let pair_primitive_work = self.main[i]
                .n_prim()
                .saturating_mul(self.main[j].n_prim())
                .saturating_mul(self.main[i].n_cart())
                .saturating_mul(self.main[j].n_cart());
            let pair_angular_sum = self.main[i].l().saturating_add(self.main[j].l());
            for p in topology.pair_auxiliary_shells(pair_task) {
                if !keep(pair_task, p) {
                    continue;
                }
                let columns = self.aux[p].n_func();
                let class = score_class(rows, columns, pair_primitive_work, pair_angular_sum, p);
                let class_index = score_classes
                    .binary_search(&class)
                    .expect("RI replay score class was generated from shell profiles");
                if selected_per_class[class_index] == 0 {
                    continue;
                }
                selected_per_class[class_index] -= 1;
                let word = pair_task * mask_words + p / RI_TOPOLOGY_MASK_BITS;
                selected_mask[word] |= 1u64 << (p % RI_TOPOLOGY_MASK_BITS);
                payload_start = payload_start.saturating_add(rows.saturating_mul(columns));
            }
            pair_value_offsets[pair_task + 1] = payload_start;
        }
        let ready_mask = vec![0u64; self.pairs.len().saturating_mul(mask_words)];
        let values = vec![0.0f64; payload_start];
        let cache = RiReplayCache {
            pair_value_offsets: pair_value_offsets.into_boxed_slice(),
            selected_mask: selected_mask.into_boxed_slice(),
            ready_mask: ready_mask.into_boxed_slice(),
            values: values.into_boxed_slice(),
            selected_count: selected_total,
            ready_count: 0,
            mask_words,
            byte_budget,
            builder_identity: self.replay_identity,
            near_only,
        };
        debug_assert!(cache.resident_bytes() <= byte_budget);
        Ok(cache)
    }

    fn fill_replay_cache_pair_values(
        &self,
        scratch: &mut RijBatch4Scratch,
        primitive_pairs: &RiPrimitivePairPlan,
        pair_task: usize,
        selected_words: &[u64],
        active_words: &[u64],
        ready_words: &mut [u64],
        target: &mut [f64],
    ) -> usize {
        let (i, j) = self.pairs[pair_task];
        let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
        let rows = if i == j { ni * (ni + 1) / 2 } else { ni * nj };
        let panel_columns = target.len() / rows.max(1);
        debug_assert_eq!(target.len(), rows.saturating_mul(panel_columns));
        let selected_shells = RiAdmittedAuxiliaryShells {
            words: selected_words,
            word: 0,
            next_word: 0,
        };
        let mut panel_column = 0usize;
        let mut fills = 0usize;
        let mut work = std::mem::take(&mut scratch.replay_pending);
        work.clear();
        let reverse_bra = self.main[j].l() > self.main[i].l();
        let (bra_i, bra_j) = if reverse_bra { (j, i) } else { (i, j) };
        for p in selected_shells {
            let columns = self.aux[p].n_func();
            let word = p / RI_TOPOLOGY_MASK_BITS;
            let bit = 1u64 << (p % RI_TOPOLOGY_MASK_BITS);
            if active_words[word] & bit == 0 || ready_words[word] & bit != 0 {
                panel_column += columns;
                continue;
            }
            let key = crate::integrals::batch_key(
                self.engine,
                [
                    &self.main[bra_i],
                    &self.main[bra_j],
                    &self.aux[p],
                    &self.dummies[p],
                ],
                [
                    primitive_pairs.orbital.len(pair_task),
                    primitive_pairs.auxiliary.len(p),
                ],
            );
            if let Some(key) = key {
                work.push(RiReplayBatchItem {
                    key,
                    shell: p,
                    column: panel_column,
                });
            } else {
                self.fill_replay_cache_group(
                    scratch,
                    primitive_pairs,
                    pair_task,
                    &[(p, panel_column)],
                    panel_columns,
                    target,
                    ready_words,
                );
            }
            panel_column += columns;
            fills += 1;
        }
        // Group all compatible live auxiliaries. Atom-major storage can put
        // other angular classes between lanes of the same recurrence. Only
        // evaluation order changes: each integral keeps its primitive sum and
        // writes its original disjoint panel columns before readiness is set.
        work.sort_unstable_by_key(|item| (item.key, item.shell));
        let mut start = 0;
        while start < work.len() {
            let mut end = start + 1;
            while end < work.len() && end - start < 4 && work[end].key == work[start].key {
                end += 1;
            }
            let mut pending = [(0usize, 0usize); 4];
            for (slot, item) in pending.iter_mut().zip(&work[start..end]) {
                *slot = (item.shell, item.column);
            }
            self.fill_replay_cache_group(
                scratch,
                primitive_pairs,
                pair_task,
                &pending[..end - start],
                panel_columns,
                target,
                ready_words,
            );
            start = end;
        }
        scratch.replay_pending = work;
        debug_assert_eq!(panel_column, panel_columns);
        fills
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_replay_cache_group(
        &self,
        scratch: &mut RijBatch4Scratch,
        primitive_pairs: &RiPrimitivePairPlan,
        pair_task: usize,
        pending: &[(usize, usize)],
        panel_columns: usize,
        target: &mut [f64],
        ready_words: &mut [u64],
    ) {
        if pending.len() == 4 {
            #[cfg(test)]
            REPLAY_BATCH_CALLS.with(|calls| calls.set(calls.get() + 1));
            let (i, j) = self.pairs[pair_task];
            let (bra_i, bra_j) = if self.main[j].l() > self.main[i].l() {
                (j, i)
            } else {
                (i, j)
            };
            let group: [usize; 4] = std::array::from_fn(|lane| pending[lane].0);
            let quartets = group.map(|p| {
                [
                    ri_shell_ref(&self.main[bra_i], &self.eff[bra_i]),
                    ri_shell_ref(&self.main[bra_j], &self.eff[bra_j]),
                    ri_shell_ref(&self.aux[p], &self.aux_eff[p]),
                    ri_shell_ref(&self.dummies[p], &[1.0]),
                ]
            });
            let dims = group.map(|p| {
                [
                    self.main[bra_i].n_cart(),
                    self.main[bra_j].n_cart(),
                    self.aux[p].n_cart(),
                    1,
                ]
            });
            let lengths: [usize; 4] = dims.map(|d| d.iter().product());
            for lane in 0..4 {
                if scratch.blocks[lane].len() < lengths[lane] {
                    scratch.blocks[lane].resize(lengths[lane], 0.0);
                }
                scratch.blocks[lane][..lengths[lane]].fill(0.0);
            }
            {
                let [b0, b1, b2, b3] = &mut scratch.blocks;
                let mut outputs = [
                    &mut b0[..lengths[0]],
                    &mut b1[..lengths[1]],
                    &mut b2[..lengths[2]],
                    &mut b3[..lengths[3]],
                ];
                os_eri::coulomb_shell_batch4_pair_store_into_scratch(
                    &mut scratch.batch,
                    &quartets,
                    &primitive_pairs.orbital,
                    pair_task,
                    &primitive_pairs.auxiliary,
                    group,
                    &mut outputs,
                );
            }
            for (lane, &(p, column)) in pending.iter().enumerate() {
                let mats = [
                    self.c2s[bra_i].as_deref(),
                    self.c2s[bra_j].as_deref(),
                    self.aux_c2s[p].as_deref(),
                    None,
                ];
                let len = crate::spherical::transform_block4_into(
                    &mut scratch.blocks[lane],
                    dims[lane],
                    &mats,
                    &mut scratch.scalar.block,
                );
                self.scatter_replay_cache_shell_values(
                    &scratch.blocks[lane][..len],
                    pair_task,
                    p,
                    column,
                    panel_columns,
                    target,
                );
            }
        } else {
            for &(p, column) in pending {
                self.fill_replay_cache_shell_values(
                    &mut scratch.scalar,
                    primitive_pairs,
                    pair_task,
                    p,
                    column,
                    panel_columns,
                    target,
                );
            }
        }
        for &(p, _) in pending {
            ready_words[p / RI_TOPOLOGY_MASK_BITS] |= 1u64 << (p % RI_TOPOLOGY_MASK_BITS);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_replay_cache_shell_values(
        &self,
        scratch: &mut QuartetScratch,
        primitive_pairs: &RiPrimitivePairPlan,
        pair_task: usize,
        p: usize,
        panel_column: usize,
        panel_columns: usize,
        target: &mut [f64],
    ) {
        let (i, j) = self.pairs[pair_task];
        let reverse_bra = self.main[j].l() > self.main[i].l();
        let (bra_i, bra_j) = if reverse_bra { (j, i) } else { (i, j) };
        let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
        let columns = self.aux[p].n_func();
        let len = quartet_into_scratch_pair_store(
            scratch,
            self.engine,
            [
                &self.main[bra_i],
                &self.main[bra_j],
                &self.aux[p],
                &self.dummies[p],
            ],
            [&self.eff[bra_i], &self.eff[bra_j], &self.aux_eff[p], &[1.0]],
            [
                self.c2s[bra_i].as_deref(),
                self.c2s[bra_j].as_deref(),
                self.aux_c2s[p].as_deref(),
                None,
            ],
            &primitive_pairs.orbital,
            pair_task,
            &primitive_pairs.auxiliary,
            p,
        );
        debug_assert_eq!(len, ni.saturating_mul(nj).saturating_mul(columns));
        self.scatter_replay_cache_shell_values(
            &scratch.block[..len],
            pair_task,
            p,
            panel_column,
            panel_columns,
            target,
        );
    }

    fn scatter_replay_cache_shell_values(
        &self,
        block: &[f64],
        pair_task: usize,
        p: usize,
        panel_column: usize,
        panel_columns: usize,
        target: &mut [f64],
    ) {
        let (i, j) = self.pairs[pair_task];
        let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
        let reverse_bra = self.main[j].l() > self.main[i].l();
        let rows = if i == j { ni * (ni + 1) / 2 } else { ni * nj };
        let columns = self.aux[p].n_func();
        for row in 0..rows {
            let (a, b) = self.shell_pair_local_coordinates(i, j, row);
            let source = if reverse_bra {
                (b * ni + a) * columns
            } else {
                (a * nj + b) * columns
            };
            let destination = row * panel_columns + panel_column;
            target[destination..destination + columns]
                .copy_from_slice(&block[source..source + columns]);
        }
    }

    pub(super) fn fill_active_replay_cache(
        &self,
        active: &RiActiveStreamingWork,
        cache: &mut RiReplayCache,
        workers: usize,
    ) -> usize {
        if cache.selected_count == 0 || cache.ready_count == cache.selected_count {
            return 0;
        }
        #[cfg(target_family = "wasm")]
        let workers = 1;
        let worker_count = workers
            .max(1)
            .min(self.main.len().max(1))
            .min(rayon::current_num_threads());
        let filled_parts = {
            let pair_value_offsets = &cache.pair_value_offsets;
            let selected_mask = &cache.selected_mask;
            let mask_words = cache.mask_words;
            let mut remaining_values = cache.values.as_mut();
            let mut remaining_ready = cache.ready_mask.as_mut();
            let mut value_cursor = 0usize;
            let mut ready_cursor = 0usize;
            let mut tasks = Vec::new();
            // A cache panel belongs to one shell pair, independently of the
            // packed-J row ownership needed by later contractions. Schedule
            // these disjoint panels separately so a costly outer shell cannot
            // leave the other workers idle at the end of the first fill.
            for pair_task in 0..self.pairs.len() {
                let value_end = pair_value_offsets[pair_task + 1];
                let ready_end = (pair_task + 1).saturating_mul(mask_words);
                let current_values = std::mem::replace(&mut remaining_values, &mut []);
                let (values, values_tail) = current_values.split_at_mut(value_end - value_cursor);
                remaining_values = values_tail;
                let current_ready = std::mem::replace(&mut remaining_ready, &mut []);
                let (ready, ready_tail) = current_ready.split_at_mut(ready_end - ready_cursor);
                remaining_ready = ready_tail;
                let selected_words = &selected_mask[ready_cursor..ready_end];
                let active_base = pair_task * active.mask_words;
                let active_words =
                    &active.pair_auxiliary_mask[active_base..active_base + active.mask_words];
                let (i, j) = self.pairs[pair_task];
                let bra_work = active
                    .primitive_pairs
                    .orbital
                    .len(pair_task)
                    .saturating_mul(self.main[i].n_cart())
                    .saturating_mul(self.main[j].n_cart())
                    .max(1) as u64;
                let mut weight = 0u64;
                for (word, ((&selected, &live), &done)) in selected_words
                    .iter()
                    .zip(active_words)
                    .zip(ready.iter())
                    .enumerate()
                {
                    let mut pending = selected & live & !done;
                    while pending != 0 {
                        let bit = pending.trailing_zeros() as usize;
                        let p = word * RI_TOPOLOGY_MASK_BITS + bit;
                        let degree = self.main[i].l() + self.main[j].l() + self.aux[p].l() + 1;
                        let auxiliary_work = active
                            .primitive_pairs
                            .auxiliary
                            .len(p)
                            .saturating_mul(self.aux[p].n_cart())
                            .saturating_mul(degree.saturating_mul(degree))
                            .max(1) as u64;
                        weight = weight.saturating_add(bra_work.saturating_mul(auxiliary_work));
                        pending &= pending - 1;
                    }
                }
                if weight != 0 {
                    tasks.push((weight, (pair_task, values, ready)));
                }
                value_cursor = value_end;
                ready_cursor = ready_end;
            }
            debug_assert!(remaining_values.is_empty());
            debug_assert!(remaining_ready.is_empty());
            collect_weighted_streaming_tasks_with_worker_limit(
                tasks,
                worker_count,
                RijBatch4Scratch::default,
                |scratch, (pair_task, values, ready_words)| {
                    let mask_base = pair_task * mask_words;
                    let selected_words = &selected_mask[mask_base..mask_base + mask_words];
                    let active_base = pair_task * active.mask_words;
                    let active_words =
                        &active.pair_auxiliary_mask[active_base..active_base + active.mask_words];
                    self.fill_replay_cache_pair_values(
                        scratch,
                        &active.primitive_pairs,
                        pair_task,
                        selected_words,
                        active_words,
                        ready_words,
                        values,
                    )
                },
            )
        };
        let fills = filled_parts.into_iter().sum::<usize>();
        cache.ready_count = cache.ready_count.saturating_add(fills);
        debug_assert!(cache.ready_count <= cache.selected_count);
        fills
    }

    pub(super) fn record_replay_cache_fills(
        diagnostics: &mut DensityFittingPassDiagnostics,
        cache: &RiReplayCache,
        fills: usize,
    ) {
        diagnostics.cache_fills = fills;
        diagnostics.cache_hits = diagnostics.cache_hits.saturating_sub(fills);
        diagnostics.blocks_evaluated = diagnostics.blocks_evaluated.saturating_add(fills);
        diagnostics.cache_resident_bytes = cache.resident_bytes();
        diagnostics.cache_ready_blocks = cache.ready_shell_triples();
    }

    fn for_each_active_replay_pair_span(
        &self,
        cache: &RiReplayCache,
        active: &RiActiveStreamingWork,
        pair_task: usize,
        mut consume: impl FnMut(usize, usize, usize),
    ) -> usize {
        let mut panel_column = 0usize;
        let mut run_panel_start = 0usize;
        let mut run_auxiliary_start = 0usize;
        let mut run_columns = 0usize;
        let mut replayed = 0usize;
        for p in cache.pair_selected_shells(pair_task) {
            let auxiliary_start = self.aux_offs[p];
            let columns = self.aux[p].n_func();
            if !active.contains(pair_task, p) || !cache.is_ready(pair_task, p) {
                if run_columns != 0 {
                    consume(run_panel_start, run_auxiliary_start, run_columns);
                    run_columns = 0;
                }
                panel_column += columns;
                continue;
            }
            replayed += 1;
            if run_columns == 0 {
                run_panel_start = panel_column;
                run_auxiliary_start = auxiliary_start;
                run_columns = columns;
            } else if panel_column == run_panel_start + run_columns
                && auxiliary_start == run_auxiliary_start + run_columns
            {
                run_columns += columns;
            } else {
                consume(run_panel_start, run_auxiliary_start, run_columns);
                run_panel_start = panel_column;
                run_auxiliary_start = auxiliary_start;
                run_columns = columns;
            }
            panel_column += columns;
        }
        if run_columns != 0 {
            consume(run_panel_start, run_auxiliary_start, run_columns);
        }
        replayed
    }

    #[allow(clippy::too_many_arguments)]
    fn contract_replay_panel_span(
        &self,
        values: &[f64],
        pair_task: usize,
        panel_columns: usize,
        panel_start: usize,
        auxiliary_start: usize,
        columns: usize,
        packed_density: &[f64],
        nset: usize,
        rhs: &mut [f64],
    ) {
        let (i, j) = self.pairs[pair_task];
        let rows = if i == j {
            self.nfunc[i] * (self.nfunc[i] + 1) / 2
        } else {
            self.nfunc[i] * self.nfunc[j]
        };
        if nset == 1 {
            for row in 0..rows {
                let (a, b) = self.shell_pair_local_coordinates(i, j, row);
                let pair = self.packed_pair_index(i, j, a, b);
                let density = packed_density[pair];
                let source = row * panel_columns + panel_start;
                for (target, &integral) in rhs[auxiliary_start..auxiliary_start + columns]
                    .iter_mut()
                    .zip(&values[source..source + columns])
                {
                    *target += integral * density;
                }
            }
            return;
        }
        for row in 0..rows {
            let (a, b) = self.shell_pair_local_coordinates(i, j, row);
            let pair = self.packed_pair_index(i, j, a, b);
            let density = &packed_density[pair * nset..(pair + 1) * nset];
            let source = row * panel_columns + panel_start;
            for column in 0..columns {
                let integral = values[source + column];
                let target = (auxiliary_start + column) * nset;
                for set in 0..nset {
                    rhs[target + set] += integral * density[set];
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn contract_or_fill_replay_cache_pair(
        &self,
        scratch: &mut RijBatch4Scratch,
        replay: &mut RiReplayTaskMut<'_>,
        active: &RiActiveStreamingWork,
        pair_task: usize,
        packed_density: &[f64],
        nset: usize,
        rhs: &mut [f64],
        direct_auxiliary: &mut Vec<usize>,
    ) -> (usize, usize, usize) {
        let (i, j) = self.pairs[pair_task];
        let rows = if i == j {
            self.nfunc[i] * (self.nfunc[i] + 1) / 2
        } else {
            self.nfunc[i] * self.nfunc[j]
        };
        let mask_base = pair_task * replay.mask_words;
        let selected_words = &replay.selected_mask[mask_base..mask_base + replay.mask_words];
        let ready_start = mask_base - replay.ready_base;
        let ready_words = &mut replay.ready_mask[ready_start..ready_start + replay.mask_words];
        let value_start = replay.pair_value_offsets[pair_task] - replay.value_base;
        let value_end = replay.pair_value_offsets[pair_task + 1] - replay.value_base;
        let values = &mut replay.values[value_start..value_end];
        let panel_columns = values.len() / rows.max(1);
        let active_base = pair_task * active.mask_words;
        let active_words =
            &active.pair_auxiliary_mask[active_base..active_base + active.mask_words];
        let needs_fill = selected_words
            .iter()
            .zip(active_words)
            .zip(&*ready_words)
            .any(|((&selected, &active), &ready)| selected & active & !ready != 0);
        let fills = if needs_fill {
            self.fill_replay_cache_pair_values(
                scratch,
                &active.primitive_pairs,
                pair_task,
                selected_words,
                active_words,
                ready_words,
                values,
            )
        } else {
            0
        };
        let mut panel_column = 0usize;
        let mut run_panel_start = 0usize;
        let mut run_auxiliary_start = 0usize;
        let mut run_columns = 0usize;
        let mut cached = 0usize;
        for p in (RiAdmittedAuxiliaryShells {
            words: selected_words,
            word: 0,
            next_word: 0,
        }) {
            let columns = self.aux[p].n_func();
            let word = p / RI_TOPOLOGY_MASK_BITS;
            let bit = 1u64 << (p % RI_TOPOLOGY_MASK_BITS);
            if !active.contains(pair_task, p) {
                if run_columns != 0 {
                    self.contract_replay_panel_span(
                        values,
                        pair_task,
                        panel_columns,
                        run_panel_start,
                        run_auxiliary_start,
                        run_columns,
                        packed_density,
                        nset,
                        rhs,
                    );
                    run_columns = 0;
                }
                panel_column += columns;
                continue;
            }
            let auxiliary_start = self.aux_offs[p];
            debug_assert_ne!(ready_words[word] & bit, 0);
            cached += 1;
            if run_columns == 0 {
                run_panel_start = panel_column;
                run_auxiliary_start = auxiliary_start;
                run_columns = columns;
            } else if panel_column == run_panel_start + run_columns
                && auxiliary_start == run_auxiliary_start + run_columns
            {
                run_columns += columns;
            } else {
                self.contract_replay_panel_span(
                    values,
                    pair_task,
                    panel_columns,
                    run_panel_start,
                    run_auxiliary_start,
                    run_columns,
                    packed_density,
                    nset,
                    rhs,
                );
                run_panel_start = panel_column;
                run_auxiliary_start = auxiliary_start;
                run_columns = columns;
            }
            panel_column += columns;
        }
        if run_columns != 0 {
            self.contract_replay_panel_span(
                values,
                pair_task,
                panel_columns,
                run_panel_start,
                run_auxiliary_start,
                run_columns,
                packed_density,
                nset,
                rhs,
            );
        }
        let mut active_count = 0usize;
        for p in active.pair_auxiliary_shells(pair_task) {
            active_count += 1;
            let word = p / RI_TOPOLOGY_MASK_BITS;
            let bit = 1u64 << (p % RI_TOPOLOGY_MASK_BITS);
            if selected_words[word] & bit == 0 {
                direct_auxiliary.push(p);
            }
        }
        (active_count, cached - fills, fills)
    }

    pub(super) fn project_replay_cache_pair(
        &self,
        cache: &RiReplayCache,
        active: &RiActiveStreamingWork,
        pair_task: usize,
        coefficients: &[f64],
        nset: usize,
        packed_pair_base: usize,
        packed_j: &mut [f64],
    ) -> usize {
        let (i, j) = self.pairs[pair_task];
        let rows = if i == j {
            self.nfunc[i] * (self.nfunc[i] + 1) / 2
        } else {
            self.nfunc[i] * self.nfunc[j]
        };
        let values = cache.pair_values(pair_task);
        let panel_columns = values.len() / rows.max(1);
        if nset == 1 {
            return self.for_each_active_replay_pair_span(
                cache,
                active,
                pair_task,
                |panel_start, auxiliary_start, columns| {
                    for row in 0..rows {
                        let (a, b) = self.shell_pair_local_coordinates(i, j, row);
                        let pair = self.packed_pair_index(i, j, a, b);
                        let target = pair.saturating_sub(packed_pair_base);
                        let source = row * panel_columns + panel_start;
                        for column in 0..columns {
                            packed_j[target] +=
                                values[source + column] * coefficients[auxiliary_start + column];
                        }
                    }
                },
            );
        }
        self.for_each_active_replay_pair_span(
            cache,
            active,
            pair_task,
            |panel_start, auxiliary_start, columns| {
                for row in 0..rows {
                    let (a, b) = self.shell_pair_local_coordinates(i, j, row);
                    let pair = self.packed_pair_index(i, j, a, b);
                    let target = pair.saturating_sub(packed_pair_base) * nset;
                    let source = row * panel_columns + panel_start;
                    for column in 0..columns {
                        let integral = values[source + column];
                        let coefficient = (auxiliary_start + column) * nset;
                        for set in 0..nset {
                            packed_j[target + set] += integral * coefficients[coefficient + set];
                        }
                    }
                }
            },
        )
    }
}

/// Caller-bounded binary64 AO-pair panels for repeated streamed RI-J work.
///
/// Values are row-major inside each AO-pair panel. Selected auxiliary shells
/// use one bit each. A second mask publishes each selected shell after its
/// single pair owner fills the corresponding panel columns.
#[derive(Debug)]
pub struct RiReplayCache {
    pub(super) pair_value_offsets: Box<[usize]>,
    pub(super) selected_mask: Box<[u64]>,
    pub(super) ready_mask: Box<[u64]>,
    pub(super) values: Box<[f64]>,
    pub(super) selected_count: usize,
    pub(super) ready_count: usize,
    pub(super) mask_words: usize,
    pub(super) byte_budget: usize,
    pub(super) builder_identity: u64,
    pub(super) near_only: bool,
}

pub(super) struct RiReplayTaskMut<'a> {
    pub(super) pair_value_offsets: &'a [usize],
    pub(super) selected_mask: &'a [u64],
    pub(super) values: &'a mut [f64],
    pub(super) ready_mask: &'a mut [u64],
    pub(super) value_base: usize,
    pub(super) ready_base: usize,
    pub(super) mask_words: usize,
}

impl RiReplayCache {
    pub(super) fn disabled(byte_budget: usize, near_only: bool) -> Self {
        Self {
            pair_value_offsets: Box::new([]),
            selected_mask: Box::new([]),
            ready_mask: Box::new([]),
            values: Box::new([]),
            selected_count: 0,
            ready_count: 0,
            mask_words: 0,
            byte_budget,
            builder_identity: 0,
            near_only,
        }
    }

    /// Complete resident allocation charged to the caller's budget.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.pair_value_offsets
            .len()
            .saturating_mul(std::mem::size_of::<usize>())
            .saturating_add(
                self.selected_mask
                    .len()
                    .saturating_mul(std::mem::size_of::<u64>()),
            )
            .saturating_add(
                self.ready_mask
                    .len()
                    .saturating_mul(std::mem::size_of::<u64>()),
            )
            .saturating_add(self.values.len().saturating_mul(std::mem::size_of::<f64>()))
    }

    /// Caller-supplied byte budget.
    #[must_use]
    pub fn byte_budget(&self) -> usize {
        self.byte_budget
    }

    /// Whether this cache reserves panels only for exact near triples.
    #[must_use]
    pub fn is_near_only(&self) -> bool {
        self.near_only
    }

    /// Number of shell triples selected for replay.
    #[must_use]
    pub fn selected_shell_triples(&self) -> usize {
        self.selected_count
    }

    /// Number of selected shell triples with published values.
    #[must_use]
    pub fn ready_shell_triples(&self) -> usize {
        self.ready_count
    }

    /// Whether the plan selected one shell triple.
    #[must_use]
    pub fn contains(&self, pair_task: usize, auxiliary_shell: usize) -> bool {
        if pair_task + 1 >= self.pair_value_offsets.len()
            || auxiliary_shell / RI_TOPOLOGY_MASK_BITS >= self.mask_words
        {
            return false;
        }
        let word = pair_task * self.mask_words + auxiliary_shell / RI_TOPOLOGY_MASK_BITS;
        self.selected_mask[word] & (1u64 << (auxiliary_shell % RI_TOPOLOGY_MASK_BITS)) != 0
    }

    #[inline]
    pub(super) fn pair_selected_shells(&self, pair_task: usize) -> RiAdmittedAuxiliaryShells<'_> {
        let base = pair_task * self.mask_words;
        RiAdmittedAuxiliaryShells {
            words: &self.selected_mask[base..base + self.mask_words],
            word: 0,
            next_word: 0,
        }
    }

    #[inline]
    pub(super) fn is_ready(&self, pair_task: usize, auxiliary_shell: usize) -> bool {
        if !self.contains(pair_task, auxiliary_shell) {
            return false;
        }
        let word = pair_task * self.mask_words + auxiliary_shell / RI_TOPOLOGY_MASK_BITS;
        self.ready_mask[word] & (1u64 << (auxiliary_shell % RI_TOPOLOGY_MASK_BITS)) != 0
    }

    #[inline]
    pub(super) fn pair_values(&self, pair_task: usize) -> &[f64] {
        let start = self.pair_value_offsets[pair_task];
        let end = self.pair_value_offsets[pair_task + 1];
        &self.values[start..end]
    }

    pub(super) fn has_direct_active_work(&self, active: &RiActiveStreamingWork) -> bool {
        debug_assert_eq!(self.mask_words, active.mask_words);
        for pair_task in 0..self.pair_value_offsets.len().saturating_sub(1) {
            let base = pair_task * self.mask_words;
            let ready = &self.ready_mask[base..base + self.mask_words];
            let active_words = &active.pair_auxiliary_mask[base..base + active.mask_words];
            if ready
                .iter()
                .zip(active_words)
                .any(|(&ready, &active)| active & !ready != 0)
            {
                return true;
            }
        }
        false
    }
}
