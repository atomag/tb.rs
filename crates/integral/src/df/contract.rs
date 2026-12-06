use super::{
    os_eri, quartet_into_scratch, quartet_into_scratch_pair_store, quartet_into_scratch_pairs,
    ri_shell_ref, shell_transform_entry, streaming_batch4_eligible, Eri3cBuilder, PairStore,
    QuartetScratch, RiPrimitivePairPlan, RijBatch4Scratch, ShellPairData,
};

impl<'b> Eri3cBuilder<'b> {
    #[inline]
    pub(super) fn evaluate_shell_triple(
        &self,
        scratch: &mut QuartetScratch,
        i: usize,
        j: usize,
        p: usize,
    ) -> usize {
        quartet_into_scratch(
            scratch,
            self.engine,
            [&self.main[i], &self.main[j], &self.aux[p], &self.dummies[p]],
            [&self.eff[i], &self.eff[j], &self.aux_eff[p], &[1.0]],
            [
                self.c2s[i].as_deref(),
                self.c2s[j].as_deref(),
                self.aux_c2s[p].as_deref(),
                None,
            ],
        )
    }

    #[inline]
    pub(super) fn shell_pair_data(&self, i: usize, j: usize) -> ShellPairData {
        os_eri::shell_pair_data(
            ri_shell_ref(&self.main[i], &self.eff[i]),
            ri_shell_ref(&self.main[j], &self.eff[j]),
        )
    }

    pub(super) fn aux_dummy_pair_data(&self) -> &[ShellPairData] {
        self.aux_dummy_pair_data.get_or_init(|| {
            self.aux
                .iter()
                .enumerate()
                .map(|(p, shell)| {
                    os_eri::shell_pair_data(
                        ri_shell_ref(shell, &self.aux_eff[p]),
                        ri_shell_ref(&self.dummies[p], &[1.0]),
                    )
                })
                .collect()
        })
    }

    #[inline]
    pub(super) fn evaluate_shell_triple_with_pairs(
        &self,
        scratch: &mut QuartetScratch,
        i: usize,
        j: usize,
        p: usize,
        bra_pair_data: &ShellPairData,
    ) -> usize {
        let aux_pair_data = self.aux_dummy_pair_data();
        quartet_into_scratch_pairs(
            scratch,
            self.engine,
            [&self.main[i], &self.main[j], &self.aux[p], &self.dummies[p]],
            [&self.eff[i], &self.eff[j], &self.aux_eff[p], &[1.0]],
            [
                self.c2s[i].as_deref(),
                self.c2s[j].as_deref(),
                self.aux_c2s[p].as_deref(),
                None,
            ],
            bra_pair_data,
            &aux_pair_data[p],
        )
    }

    #[inline]
    fn evaluate_shell_triple_cartesian_with_store(
        &self,
        scratch: &mut QuartetScratch,
        i: usize,
        j: usize,
        p: usize,
        pair_task: usize,
        primitive_pairs: &RiPrimitivePairPlan,
    ) -> usize {
        quartet_into_scratch_pair_store(
            scratch,
            self.engine,
            [&self.main[i], &self.main[j], &self.aux[p], &self.dummies[p]],
            [&self.eff[i], &self.eff[j], &self.aux_eff[p], &[1.0]],
            [None, None, None, None],
            &primitive_pairs.orbital,
            pair_task,
            &primitive_pairs.auxiliary,
            p,
        )
    }

    pub(super) fn collect_selected_cartesian_auxiliary_groups(
        &self,
        i: usize,
        j: usize,
        selected_auxiliary: impl IntoIterator<Item = usize>,
        aux_pair_data: &PairStore,
        groups: &mut Vec<([usize; 4], usize)>,
        scalar_aux: &mut Vec<usize>,
        buckets: &mut Vec<((usize, usize), Vec<usize>)>,
    ) -> usize {
        groups.clear();
        scalar_aux.clear();
        for (_, pending) in buckets.iter_mut() {
            pending.clear();
        }
        let ne = self.main[i].l() + self.main[j].l();
        let mut selected_count = 0usize;

        for p in selected_auxiliary {
            selected_count += 1;
            let nf = self.aux[p].l();
            if streaming_batch4_eligible(self.engine, ne, nf) {
                let key = (nf, aux_pair_data.len(p));
                let bucket_index = match buckets.binary_search_by_key(&key, |(key, _)| *key) {
                    Ok(index) => index,
                    Err(index) => {
                        buckets.insert(index, (key, Vec::new()));
                        index
                    }
                };
                let bucket = &mut buckets[bucket_index].1;
                bucket.push(p);
                if bucket.len() == 4 {
                    groups.push(([bucket[0], bucket[1], bucket[2], bucket[3]], 4));
                    bucket.clear();
                }
            } else {
                scalar_aux.push(p);
            }
        }

        for (_, pending) in buckets.iter() {
            let active_lanes = pending.len();
            if active_lanes == 0 {
                continue;
            }
            debug_assert!((1..4).contains(&active_lanes));
            let padding = pending[active_lanes - 1];
            let mut group = [padding; 4];
            group[..active_lanes].copy_from_slice(&pending);
            groups.push((group, active_lanes));
        }
        selected_count
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(super) fn contract_cartesian_density_auxiliary_batch4(
        &self,
        scratch: &mut RijBatch4Scratch,
        i: usize,
        j: usize,
        pair_task: usize,
        primitive_pairs: &RiPrimitivePairPlan,
        group: [usize; 4],
        active_lanes: usize,
        density_weights: &[f64],
        nset: usize,
    ) -> bool {
        let a = ri_shell_ref(&self.main[i], &self.eff[i]);
        let b = ri_shell_ref(&self.main[j], &self.eff[j]);
        let quartet = |p: usize| {
            [
                a,
                b,
                ri_shell_ref(&self.aux[p], &self.aux_eff[p]),
                ri_shell_ref(&self.dummies[p], &[1.0]),
            ]
        };
        let quartets = [
            quartet(group[0]),
            quartet(group[1]),
            quartet(group[2]),
            quartet(group[3]),
        ];
        let output_len = |p: usize| self.aux[p].n_cart().saturating_mul(nset);
        let output_lens = [
            output_len(group[0]),
            output_len(group[1]),
            output_len(group[2]),
            output_len(group[3]),
        ];
        for lane in 0..4 {
            if scratch.blocks[lane].len() < output_lens[lane] {
                scratch.blocks[lane].resize(output_lens[lane], 0.0);
            }
            scratch.blocks[lane][..output_lens[lane]].fill(0.0);
        }
        let RijBatch4Scratch { batch, blocks, .. } = scratch;
        let [block0, block1, block2, block3] = blocks;
        let mut outputs = [
            &mut block0[..output_lens[0]],
            &mut block1[..output_lens[1]],
            &mut block2[..output_lens[2]],
            &mut block3[..output_lens[3]],
        ];
        os_eri::int3c2e_value_batch4_contract_density_store(
            batch,
            &quartets,
            &primitive_pairs.orbital,
            pair_task,
            &primitive_pairs.auxiliary,
            group,
            density_weights,
            nset,
            active_lanes,
            &mut outputs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(super) fn project_cartesian_auxiliary_batch4(
        &self,
        scratch: &mut RijBatch4Scratch,
        i: usize,
        j: usize,
        pair_task: usize,
        primitive_pairs: &RiPrimitivePairPlan,
        group: [usize; 4],
        active_lanes: usize,
        cartesian_coefficients: &[f64],
        nset: usize,
        cart_j: &mut [f64],
    ) -> bool {
        let a = ri_shell_ref(&self.main[i], &self.eff[i]);
        let b = ri_shell_ref(&self.main[j], &self.eff[j]);
        let quartet = |p: usize| {
            [
                a,
                b,
                ri_shell_ref(&self.aux[p], &self.aux_eff[p]),
                ri_shell_ref(&self.dummies[p], &[1.0]),
            ]
        };
        let quartets = [
            quartet(group[0]),
            quartet(group[1]),
            quartet(group[2]),
            quartet(group[3]),
        ];
        let coefficients = group.map(|p| {
            let start = self.aux_cart_offs[p].saturating_mul(nset);
            let len = self.aux[p].n_cart().saturating_mul(nset);
            &cartesian_coefficients[start..start + len]
        });
        os_eri::int3c2e_value_batch4_contract_aux_store(
            &mut scratch.batch,
            &quartets,
            &primitive_pairs.orbital,
            pair_task,
            &primitive_pairs.auxiliary,
            group,
            coefficients,
            nset,
            active_lanes,
            cart_j,
        )
    }

    #[inline(always)]
    pub(super) fn accumulate_cartesian_auxiliary_rhs(
        &self,
        p: usize,
        aux_cart: &[f64],
        nset: usize,
        rhs: &mut [f64],
    ) {
        let (np, ncp) = (self.aux[p].n_func(), self.aux[p].n_cart());
        let op = self.aux_offs[p];
        debug_assert_eq!(aux_cart.len(), ncp * nset);
        match self.aux_c2s[p].as_deref() {
            Some(transform) => {
                if nset == 1 {
                    for output in 0..np {
                        let target = &mut rhs[op + output];
                        for cart in 0..ncp {
                            let factor = transform[output * ncp + cart];
                            if factor != 0.0 {
                                *target += factor * aux_cart[cart];
                            }
                        }
                    }
                    return;
                }
                for output in 0..np {
                    let target = &mut rhs[(op + output) * nset..(op + output + 1) * nset];
                    for cart in 0..ncp {
                        let factor = transform[output * ncp + cart];
                        if factor == 0.0 {
                            continue;
                        }
                        let source = &aux_cart[cart * nset..(cart + 1) * nset];
                        for set in 0..nset {
                            target[set] += factor * source[set];
                        }
                    }
                }
            }
            None => rhs[op * nset..(op + np) * nset]
                .iter_mut()
                .zip(aux_cart)
                .for_each(|(target, source)| *target += source),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn contract_materialized_cartesian_density_auxiliary(
        &self,
        scratch: &mut QuartetScratch,
        i: usize,
        j: usize,
        p: usize,
        pair_task: usize,
        primitive_pairs: &RiPrimitivePairPlan,
        cart_density: &[f64],
        nset: usize,
        aux_cart: &mut [f64],
        rhs: &mut [f64],
    ) {
        let len = self.evaluate_shell_triple_cartesian_with_store(
            scratch,
            i,
            j,
            p,
            pair_task,
            primitive_pairs,
        );
        let (nci, ncj, ncp) = (
            self.main[i].n_cart(),
            self.main[j].n_cart(),
            self.aux[p].n_cart(),
        );
        debug_assert_eq!(len, nci * ncj * ncp);
        let aux_cart_len = ncp.saturating_mul(nset);
        aux_cart[..aux_cart_len].fill(0.0);
        for ab in 0..nci * ncj {
            let density = &cart_density[ab * nset..(ab + 1) * nset];
            let values = &scratch.block[ab * ncp..(ab + 1) * ncp];
            for cart in 0..ncp {
                let integral = values[cart];
                let target = &mut aux_cart[cart * nset..(cart + 1) * nset];
                for set in 0..nset {
                    target[set] += integral * density[set];
                }
            }
        }
        self.accumulate_cartesian_auxiliary_rhs(p, &aux_cart[..aux_cart_len], nset, rhs);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_materialized_cartesian_auxiliary(
        &self,
        scratch: &mut QuartetScratch,
        i: usize,
        j: usize,
        p: usize,
        pair_task: usize,
        primitive_pairs: &RiPrimitivePairPlan,
        cartesian_coefficients: &[f64],
        nset: usize,
        cart_j: &mut [f64],
    ) {
        let len = self.evaluate_shell_triple_cartesian_with_store(
            scratch,
            i,
            j,
            p,
            pair_task,
            primitive_pairs,
        );
        let (nci, ncj, ncp) = (
            self.main[i].n_cart(),
            self.main[j].n_cart(),
            self.aux[p].n_cart(),
        );
        debug_assert_eq!(len, nci * ncj * ncp);
        let coefficient_start = self.aux_cart_offs[p].saturating_mul(nset);
        let coefficient_len = ncp.saturating_mul(nset);
        let aux_cart =
            &cartesian_coefficients[coefficient_start..coefficient_start + coefficient_len];
        for ab in 0..nci * ncj {
            let target = &mut cart_j[ab * nset..(ab + 1) * nset];
            let values = &scratch.block[ab * ncp..(ab + 1) * ncp];
            for cart in 0..ncp {
                let integral = values[cart];
                let source = &aux_cart[cart * nset..(cart + 1) * nset];
                for set in 0..nset {
                    target[set] += integral * source[set];
                }
            }
        }
    }

    #[inline(always)]
    fn transform_auxiliary_coefficients_to_cartesian(
        &self,
        p: usize,
        coefficients: &[f64],
        nset: usize,
        aux_cart: &mut [f64],
    ) {
        let (np, ncp) = (self.aux[p].n_func(), self.aux[p].n_cart());
        let op = self.aux_offs[p];
        debug_assert_eq!(aux_cart.len(), ncp * nset);
        match self.aux_c2s[p].as_deref() {
            Some(transform) => {
                aux_cart.fill(0.0);
                if nset == 1 {
                    for output in 0..np {
                        let source = coefficients[op + output];
                        for cart in 0..ncp {
                            let factor = transform[output * ncp + cart];
                            if factor != 0.0 {
                                aux_cart[cart] += factor * source;
                            }
                        }
                    }
                    return;
                }
                for output in 0..np {
                    let source = &coefficients[(op + output) * nset..(op + output + 1) * nset];
                    for cart in 0..ncp {
                        let factor = transform[output * ncp + cart];
                        if factor == 0.0 {
                            continue;
                        }
                        let target = &mut aux_cart[cart * nset..(cart + 1) * nset];
                        for set in 0..nset {
                            target[set] += factor * source[set];
                        }
                    }
                }
            }
            None => aux_cart.copy_from_slice(&coefficients[op * nset..(op + np) * nset]),
        }
    }

    pub(super) fn transform_all_auxiliary_coefficients_to_cartesian(
        &self,
        coefficients: &[f64],
        nset: usize,
    ) -> Vec<f64> {
        debug_assert_eq!(coefficients.len(), self.naux.saturating_mul(nset));
        let mut cartesian = vec![0.0; self.naux_cart.saturating_mul(nset)];
        for p in 0..self.aux.len() {
            let start = self.aux_cart_offs[p].saturating_mul(nset);
            let len = self.aux[p].n_cart().saturating_mul(nset);
            self.transform_auxiliary_coefficients_to_cartesian(
                p,
                coefficients,
                nset,
                &mut cartesian[start..start + len],
            );
        }
        cartesian
    }

    #[inline(always)]
    pub(super) fn transform_packed_density_shell_pair_to_cartesian(
        &self,
        packed_density: &[f64],
        nset: usize,
        i: usize,
        j: usize,
        reverse_cartesian_axes: bool,
        output: &mut [f64],
    ) {
        let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
        let (nci, ncj) = (self.main[i].n_cart(), self.main[j].n_cart());
        debug_assert_eq!(output.len(), nci * ncj * nset);
        output.fill(0.0);
        if nset == 1 {
            for a in 0..ni {
                let b_end = if i == j { a + 1 } else { nj };
                for b in 0..b_end {
                    let packed_pair = self.packed_pair_index(i, j, a, b);
                    let density = packed_density[packed_pair];
                    for cart_i in 0..nci {
                        let left = shell_transform_entry(self.c2s[i].as_deref(), nci, a, cart_i);
                        if left == 0.0 {
                            continue;
                        }
                        for cart_j in 0..ncj {
                            let factor = left
                                * shell_transform_entry(self.c2s[j].as_deref(), ncj, b, cart_j);
                            if factor == 0.0 {
                                continue;
                            }
                            let cart_pair = if reverse_cartesian_axes {
                                cart_j * nci + cart_i
                            } else {
                                cart_i * ncj + cart_j
                            };
                            output[cart_pair] += factor * density;
                        }
                    }
                }
            }
            return;
        }
        for a in 0..ni {
            let b_end = if i == j { a + 1 } else { nj };
            for b in 0..b_end {
                let packed_pair = self.packed_pair_index(i, j, a, b);
                let density = &packed_density[packed_pair * nset..(packed_pair + 1) * nset];
                for cart_i in 0..nci {
                    let left = shell_transform_entry(self.c2s[i].as_deref(), nci, a, cart_i);
                    if left == 0.0 {
                        continue;
                    }
                    for cart_j in 0..ncj {
                        let factor =
                            left * shell_transform_entry(self.c2s[j].as_deref(), ncj, b, cart_j);
                        if factor == 0.0 {
                            continue;
                        }
                        let cart_pair = if reverse_cartesian_axes {
                            cart_j * nci + cart_i
                        } else {
                            cart_i * ncj + cart_j
                        };
                        let target = &mut output[cart_pair * nset..(cart_pair + 1) * nset];
                        for set in 0..nset {
                            target[set] += factor * density[set];
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub(super) fn transform_cartesian_j_shell_pair_to_packed_range(
        &self,
        cart_j: &[f64],
        nset: usize,
        i: usize,
        j: usize,
        reverse_cartesian_axes: bool,
        packed_pair_base: usize,
        packed_j: &mut [f64],
    ) {
        let (ni, nj) = (self.nfunc[i], self.nfunc[j]);
        let (nci, ncj) = (self.main[i].n_cart(), self.main[j].n_cart());
        debug_assert_eq!(cart_j.len(), nci * ncj * nset);
        if nset == 1 {
            for a in 0..ni {
                let b_end = if i == j { a + 1 } else { nj };
                for b in 0..b_end {
                    let packed_pair = self.packed_pair_index(i, j, a, b);
                    let target = &mut packed_j[packed_pair - packed_pair_base];
                    for cart_i in 0..nci {
                        let left = shell_transform_entry(self.c2s[i].as_deref(), nci, a, cart_i);
                        if left == 0.0 {
                            continue;
                        }
                        for cart_j_axis in 0..ncj {
                            let factor = left
                                * shell_transform_entry(
                                    self.c2s[j].as_deref(),
                                    ncj,
                                    b,
                                    cart_j_axis,
                                );
                            if factor == 0.0 {
                                continue;
                            }
                            let cart_pair = if reverse_cartesian_axes {
                                cart_j_axis * nci + cart_i
                            } else {
                                cart_i * ncj + cart_j_axis
                            };
                            *target += factor * cart_j[cart_pair];
                        }
                    }
                }
            }
            return;
        }
        for a in 0..ni {
            let b_end = if i == j { a + 1 } else { nj };
            for b in 0..b_end {
                let packed_pair = self.packed_pair_index(i, j, a, b);
                let local_pair = packed_pair - packed_pair_base;
                let target = &mut packed_j[local_pair * nset..(local_pair + 1) * nset];
                for cart_i in 0..nci {
                    let left = shell_transform_entry(self.c2s[i].as_deref(), nci, a, cart_i);
                    if left == 0.0 {
                        continue;
                    }
                    for cart_j_axis in 0..ncj {
                        let factor = left
                            * shell_transform_entry(self.c2s[j].as_deref(), ncj, b, cart_j_axis);
                        if factor == 0.0 {
                            continue;
                        }
                        let cart_pair = if reverse_cartesian_axes {
                            cart_j_axis * nci + cart_i
                        } else {
                            cart_i * ncj + cart_j_axis
                        };
                        let source = &cart_j[cart_pair * nset..(cart_pair + 1) * nset];
                        for set in 0..nset {
                            target[set] += factor * source[set];
                        }
                    }
                }
            }
        }
    }
}
