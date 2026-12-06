use super::MetricFactor;
use super::{
    collect_streaming_tasks_with_worker_limit, pyscf_vj_prescreen, shell_multipole_moments,
    shell_pair_multipole_moments, squared_distance, CartesianMomentLayout,
    DensityFittingPassDiagnostics, DensityFittingStreamingDiagnostics,
    DensityFittingStreamingState, Eri3cBuilder, IntegralError, Range, RiReplayCache,
    RiStreamingTopology, Shell, RI_TOPOLOGY_MASK_BITS,
};
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

impl<'b> Eri3cBuilder<'b> {
    /// Conservative peak payload for optional near-far planning.
    /// Include vector growth and the temporary unflattened moment blocks.
    pub fn ri_near_far_plan_memory_bound(&self, moment_order: usize) -> usize {
        let main_centers = distinct_shell_centers(self.main).len();
        let aux_centers = distinct_shell_centers(self.aux).len();
        let moments = moment_order
            .saturating_add(1)
            .saturating_mul(moment_order.saturating_add(2))
            .saturating_mul(moment_order.saturating_add(3))
            / 6;
        let center_pairs = main_centers.saturating_mul(aux_centers);
        let relations = self.pairs.len().saturating_mul(aux_centers);
        let moment_values = self
            .nao
            .saturating_mul(self.nao)
            .saturating_add(self.naux)
            .saturating_mul(moments);
        let tensors = center_pairs.saturating_mul(moments).saturating_mul(moments);
        moment_values
            .saturating_mul(2 * std::mem::size_of::<f64>())
            .saturating_add(tensors.saturating_mul(3 * std::mem::size_of::<f64>()))
            .saturating_add(relations.saturating_mul(8 * std::mem::size_of::<u32>()))
            .saturating_add(center_pairs.saturating_mul(8 * std::mem::size_of::<usize>()))
            .saturating_add(
                self.pairs
                    .len()
                    .saturating_mul(12 * std::mem::size_of::<usize>()),
            )
            .saturating_add(
                self.main
                    .len()
                    .saturating_add(self.aux.len())
                    .saturating_mul(24 * std::mem::size_of::<usize>()),
            )
    }

    /// Decline optional far storage before allocation when its peak does not fit.
    pub fn ri_near_far_plan_with_topology_bounded(
        &self,
        moment_order: usize,
        tail_tolerance: f64,
        multipole_remainder_limit: f64,
        topology: &RiStreamingTopology,
        byte_budget: usize,
    ) -> Result<Option<RiNearFarPlan>, IntegralError> {
        let bound = self.ri_near_far_plan_memory_bound(moment_order);
        if bound == usize::MAX || bound > byte_budget {
            return Ok(None);
        }
        self.ri_near_far_plan_with_topology(
            moment_order,
            tail_tolerance,
            multipole_remainder_limit,
            topology,
        )
        .map(Some)
    }

    /// Build one deterministic geometric partition for both streamed RI-J passes.
    ///
    /// The partition assigns each canonical AO shell pair to its nearest main
    /// basis center. It marks an auxiliary center as far only when the
    /// tail-controlled pair and auxiliary radii do not overlap.
    #[must_use]
    pub fn ri_near_far_plan(
        &self,
        moment_order: usize,
        tail_tolerance: f64,
        multipole_remainder_limit: f64,
    ) -> RiNearFarPlan {
        self.ri_near_far_plan_impl(
            moment_order,
            tail_tolerance,
            multipole_remainder_limit,
            None,
        )
    }

    /// Build a geometric RI-J partition with fixed PySCF leaf admission.
    ///
    /// The fixed topology removes pair-leaf interactions when it rejects every
    /// auxiliary shell in that leaf. A partially admitted leaf stays in exact
    /// work. Both passes use the same lists, so the operator stays adjoint.
    pub fn ri_near_far_plan_with_topology(
        &self,
        moment_order: usize,
        tail_tolerance: f64,
        multipole_remainder_limit: f64,
        topology: &RiStreamingTopology,
    ) -> Result<RiNearFarPlan, IntegralError> {
        if topology.builder_identity != self.replay_identity {
            return Err(IntegralError::RijReplayIdentityMismatch {
                what: "RI near-far topology",
            });
        }
        Ok(self.ri_near_far_plan_impl(
            moment_order,
            tail_tolerance,
            multipole_remainder_limit,
            Some(topology),
        ))
    }

    fn ri_near_far_plan_impl(
        &self,
        moment_order: usize,
        tail_tolerance: f64,
        multipole_remainder_limit: f64,
        topology: Option<&RiStreamingTopology>,
    ) -> RiNearFarPlan {
        assert!(
            tail_tolerance.is_finite() && tail_tolerance > 0.0 && tail_tolerance < 1.0,
            "RI near-far tail tolerance must be finite and between zero and one"
        );
        assert!(
            multipole_remainder_limit.is_finite() && multipole_remainder_limit > 0.0,
            "RI far-field remainder limit must be finite and positive"
        );
        let main_leaf_centers = distinct_shell_centers(self.main);
        let auxiliary_leaf_centers = distinct_shell_centers(self.aux);
        let auxiliary_shell_leaf = self
            .aux
            .iter()
            .map(|shell| {
                auxiliary_leaf_centers
                    .iter()
                    .position(|&center| center == shell.center())
                    .expect("each auxiliary shell center defines one leaf") as u32
            })
            .collect::<Vec<_>>();
        let tail_logarithm = -tail_tolerance.ln();
        let mut auxiliary_leaf_radii = vec![0.0_f64; auxiliary_leaf_centers.len()];
        for (shell_index, shell) in self.aux.iter().enumerate() {
            let leaf = auxiliary_shell_leaf[shell_index] as usize;
            for &exponent in shell.exponents() {
                let radius = ((tail_logarithm + shell.l() as f64) / exponent).sqrt();
                auxiliary_leaf_radii[leaf] = auxiliary_leaf_radii[leaf].max(radius);
            }
        }

        let mask_words = auxiliary_leaf_centers.len().div_ceil(RI_TOPOLOGY_MASK_BITS);
        let mut auxiliary_leaf_shell_counts = vec![0usize; auxiliary_leaf_centers.len()];
        for &leaf in &auxiliary_shell_leaf {
            auxiliary_leaf_shell_counts[leaf as usize] += 1;
        }
        let fixed_pair_auxiliary_leaf_mask = topology.map(|topology| {
            let mut mask = vec![0_u64; self.pairs.len().saturating_mul(mask_words)];
            let mut admitted_shell_counts = vec![0usize; auxiliary_leaf_centers.len()];
            for pair_task in 0..self.pairs.len() {
                admitted_shell_counts.fill(0);
                for p in topology.pair_auxiliary_shells(pair_task) {
                    admitted_shell_counts[auxiliary_shell_leaf[p] as usize] += 1;
                }
                let words = &mut mask[pair_task * mask_words..(pair_task + 1) * mask_words];
                for (leaf, (&admitted, &total)) in admitted_shell_counts
                    .iter()
                    .zip(&auxiliary_leaf_shell_counts)
                    .enumerate()
                {
                    if admitted == total {
                        words[leaf / RI_TOPOLOGY_MASK_BITS] |=
                            1_u64 << (leaf % RI_TOPOLOGY_MASK_BITS);
                    }
                }
            }
            mask
        });
        let mut pair_leaf = Vec::with_capacity(self.pairs.len());
        let mut pair_far_auxiliary_leaf_mask =
            vec![0_u64; self.pairs.len().saturating_mul(mask_words)];
        for (pair_task, &(i, j)) in self.pairs.iter().enumerate() {
            let shell_i = &self.main[i];
            let shell_j = &self.main[j];
            let exponent_i = shell_i
                .exponents()
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let exponent_j = shell_j
                .exponents()
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let exponent_sum = exponent_i + exponent_j;
            let pair_center = std::array::from_fn(|axis| {
                (exponent_i * shell_i.center()[axis] + exponent_j * shell_j.center()[axis])
                    / exponent_sum
            });
            let leaf = main_leaf_centers
                .iter()
                .enumerate()
                .min_by(|(left_index, left), (right_index, right)| {
                    squared_distance(**left, pair_center)
                        .total_cmp(&squared_distance(**right, pair_center))
                        .then_with(|| left_index.cmp(right_index))
                })
                .map(|(index, _)| index)
                .expect("a three-center main basis has at least one center");
            pair_leaf.push(leaf as u32);

            let mut pair_radius = 0.0_f64;
            for &alpha in shell_i.exponents() {
                for &beta in shell_j.exponents() {
                    let exponent = alpha + beta;
                    let primitive_center = std::array::from_fn(|axis| {
                        (alpha * shell_i.center()[axis] + beta * shell_j.center()[axis]) / exponent
                    });
                    let tail_radius =
                        ((tail_logarithm + (shell_i.l() + shell_j.l()) as f64) / exponent).sqrt();
                    pair_radius = pair_radius.max(
                        squared_distance(main_leaf_centers[leaf], primitive_center).sqrt()
                            + tail_radius,
                    );
                }
            }

            let words = &mut pair_far_auxiliary_leaf_mask
                [pair_task * mask_words..(pair_task + 1) * mask_words];
            for (auxiliary_leaf, &auxiliary_center) in auxiliary_leaf_centers.iter().enumerate() {
                if fixed_pair_auxiliary_leaf_mask
                    .as_ref()
                    .is_some_and(|fixed| {
                        let word = pair_task * mask_words + auxiliary_leaf / RI_TOPOLOGY_MASK_BITS;
                        fixed[word] & (1_u64 << (auxiliary_leaf % RI_TOPOLOGY_MASK_BITS)) == 0
                    })
                {
                    continue;
                }
                let separation = squared_distance(main_leaf_centers[leaf], auxiliary_center).sqrt();
                let combined_radius = pair_radius + auxiliary_leaf_radii[auxiliary_leaf];
                if separation > combined_radius {
                    let ratio = combined_radius / separation;
                    let remainder = ratio.powi((moment_order + 1) as i32) / (1.0 - ratio);
                    if remainder > multipole_remainder_limit {
                        continue;
                    }
                    words[auxiliary_leaf / RI_TOPOLOGY_MASK_BITS] |=
                        1_u64 << (auxiliary_leaf % RI_TOPOLOGY_MASK_BITS);
                }
            }
        }

        let mut pair_far_auxiliary_leaf_offsets = Vec::with_capacity(self.pairs.len() + 1);
        let mut pair_far_auxiliary_leaves = Vec::new();
        pair_far_auxiliary_leaf_offsets.push(0);
        for pair_task in 0..self.pairs.len() {
            for auxiliary_leaf in 0..auxiliary_leaf_centers.len() {
                let word = pair_task * mask_words + auxiliary_leaf / RI_TOPOLOGY_MASK_BITS;
                if pair_far_auxiliary_leaf_mask[word]
                    & (1_u64 << (auxiliary_leaf % RI_TOPOLOGY_MASK_BITS))
                    == 0
                {
                    continue;
                }
                pair_far_auxiliary_leaves.push(auxiliary_leaf as u32);
            }
            pair_far_auxiliary_leaf_offsets.push(pair_far_auxiliary_leaves.len());
        }
        let far_pair_leaf_interactions = pair_far_auxiliary_leaves.len();
        let far_ao_pair_count = pair_far_auxiliary_leaf_offsets
            .windows(2)
            .filter(|range| range[0] != range[1])
            .count();
        let far_shell_triples = pair_far_auxiliary_leaves
            .iter()
            .map(|&leaf| auxiliary_leaf_shell_counts[leaf as usize])
            .sum();
        let fixed_shell_triples = topology.map_or_else(
            || self.pairs.len().saturating_mul(self.aux.len()),
            |topology| topology.pair_auxiliary_offsets.last().copied().unwrap_or(0),
        );
        let near_shell_triples = fixed_shell_triples.saturating_sub(far_shell_triples);

        let mut main_leaf_far_pair_lists = vec![Vec::new(); main_leaf_centers.len()];
        for pair_task in 0..self.pairs.len() {
            if pair_far_auxiliary_leaf_offsets[pair_task]
                == pair_far_auxiliary_leaf_offsets[pair_task + 1]
            {
                continue;
            }
            main_leaf_far_pair_lists[pair_leaf[pair_task] as usize].push(pair_task as u32);
        }
        let mut main_leaf_far_pair_offsets = Vec::with_capacity(main_leaf_centers.len() + 1);
        let mut main_leaf_far_pair_indices = Vec::with_capacity(far_ao_pair_count);
        main_leaf_far_pair_offsets.push(0);
        for pairs in main_leaf_far_pair_lists {
            main_leaf_far_pair_indices.extend(pairs);
            main_leaf_far_pair_offsets.push(main_leaf_far_pair_indices.len());
        }

        let moment_layout = CartesianMomentLayout::new(moment_order);
        let moment_count = moment_layout.len();
        let mut auxiliary_moments = Vec::with_capacity(self.naux.saturating_mul(moment_count));
        for (shell_index, shell) in self.aux.iter().enumerate() {
            let leaf = auxiliary_shell_leaf[shell_index] as usize;
            auxiliary_moments.extend(shell_multipole_moments(
                shell,
                &moment_layout,
                auxiliary_leaf_centers[leaf],
            ));
        }
        let leaf_pair_count = main_leaf_centers
            .len()
            .saturating_mul(auxiliary_leaf_centers.len());
        let mut used_leaf_pairs = vec![false; leaf_pair_count];
        for pair_task in 0..self.pairs.len() {
            let main_leaf = pair_leaf[pair_task] as usize;
            let start = pair_far_auxiliary_leaf_offsets[pair_task];
            let end = pair_far_auxiliary_leaf_offsets[pair_task + 1];
            for &auxiliary_leaf in &pair_far_auxiliary_leaves[start..end] {
                let auxiliary_leaf = auxiliary_leaf as usize;
                used_leaf_pairs[main_leaf * auxiliary_leaf_centers.len() + auxiliary_leaf] = true;
            }
        }
        let mut far_leaf_tensor_index = vec![u32::MAX; leaf_pair_count];
        let tensor_length = moment_count.saturating_mul(moment_count);
        let mut far_tensor_values = Vec::new();
        let mut main_leaf_far_leaf_offsets = Vec::with_capacity(main_leaf_centers.len() + 1);
        let mut far_leaf_auxiliary_leaves = Vec::new();
        main_leaf_far_leaf_offsets.push(0);
        for (main_leaf, &main_center) in main_leaf_centers.iter().enumerate() {
            for (auxiliary_leaf, &auxiliary_center) in auxiliary_leaf_centers.iter().enumerate() {
                let leaf_pair = main_leaf * auxiliary_leaf_centers.len() + auxiliary_leaf;
                if !used_leaf_pairs[leaf_pair] {
                    continue;
                }
                let tensor_index = far_tensor_values.len() / tensor_length.max(1);
                far_leaf_tensor_index[leaf_pair] = tensor_index as u32;
                far_leaf_auxiliary_leaves.push(auxiliary_leaf as u32);
                let displacement =
                    std::array::from_fn(|axis| auxiliary_center[axis] - main_center[axis]);
                far_tensor_values.extend(moment_layout.coulomb_tensor(displacement).values());
            }
            main_leaf_far_leaf_offsets.push(far_leaf_auxiliary_leaves.len());
        }
        for pair_task in 0..self.pairs.len() {
            let main_leaf = pair_leaf[pair_task] as usize;
            let start = pair_far_auxiliary_leaf_offsets[pair_task];
            let end = pair_far_auxiliary_leaf_offsets[pair_task + 1];
            for auxiliary_leaf in &mut pair_far_auxiliary_leaves[start..end] {
                let leaf_pair = main_leaf * auxiliary_leaf_centers.len() + *auxiliary_leaf as usize;
                *auxiliary_leaf = far_leaf_tensor_index[leaf_pair];
                debug_assert_ne!(*auxiliary_leaf, u32::MAX);
            }
        }

        let mut auxiliary_leaf_far_leaf_lists = vec![Vec::new(); auxiliary_leaf_centers.len()];
        for (far_leaf, &auxiliary_leaf) in far_leaf_auxiliary_leaves.iter().enumerate() {
            auxiliary_leaf_far_leaf_lists[auxiliary_leaf as usize].push(far_leaf as u32);
        }
        let mut auxiliary_leaf_far_leaf_offsets =
            Vec::with_capacity(auxiliary_leaf_centers.len() + 1);
        let mut auxiliary_leaf_far_leaf_indices =
            Vec::with_capacity(far_leaf_auxiliary_leaves.len());
        let mut active_auxiliary_leaves = Vec::new();
        let mut auxiliary_leaf_field_index = vec![u32::MAX; auxiliary_leaf_centers.len()];
        auxiliary_leaf_far_leaf_offsets.push(0);
        for (auxiliary_leaf, far_leaves) in auxiliary_leaf_far_leaf_lists.into_iter().enumerate() {
            if !far_leaves.is_empty() {
                auxiliary_leaf_field_index[auxiliary_leaf] = active_auxiliary_leaves.len() as u32;
                active_auxiliary_leaves.push(auxiliary_leaf as u32);
            }
            auxiliary_leaf_far_leaf_indices.extend(far_leaves);
            auxiliary_leaf_far_leaf_offsets.push(auxiliary_leaf_far_leaf_indices.len());
        }

        let mut auxiliary_leaf_shell_lists = vec![Vec::new(); auxiliary_leaf_centers.len()];
        for (auxiliary_shell, &auxiliary_leaf) in auxiliary_shell_leaf.iter().enumerate() {
            auxiliary_leaf_shell_lists[auxiliary_leaf as usize].push(auxiliary_shell as u32);
        }
        let mut auxiliary_leaf_shell_offsets = Vec::with_capacity(auxiliary_leaf_centers.len() + 1);
        let mut auxiliary_leaf_shell_indices = Vec::with_capacity(self.aux.len());
        auxiliary_leaf_shell_offsets.push(0);
        for auxiliary_shells in auxiliary_leaf_shell_lists {
            auxiliary_leaf_shell_indices.extend(auxiliary_shells);
            auxiliary_leaf_shell_offsets.push(auxiliary_leaf_shell_indices.len());
        }
        let mut auxiliary_shell_run_offsets = vec![0usize];
        let mut auxiliary_shell_run_leaves = Vec::new();
        let mut shell_start = 0usize;
        while shell_start < self.aux.len() {
            let auxiliary_leaf = auxiliary_shell_leaf[shell_start];
            let mut shell_end = shell_start + 1;
            while shell_end < self.aux.len() && auxiliary_shell_leaf[shell_end] == auxiliary_leaf {
                shell_end += 1;
            }
            auxiliary_shell_run_leaves.push(auxiliary_leaf);
            auxiliary_shell_run_offsets.push(shell_end);
            shell_start = shell_end;
        }
        let mut plan = RiNearFarPlan {
            moment_order,
            tail_tolerance,
            multipole_remainder_limit,
            fixed_screening_tau_bits: topology.map(|topology| topology.tau.to_bits()),
            fixed_topology_identity: topology.map(|topology| topology.topology_identity),
            near_shell_triples,
            main_leaf_centers: main_leaf_centers.into_boxed_slice(),
            auxiliary_leaf_centers: auxiliary_leaf_centers.into_boxed_slice(),
            pair_leaf: pair_leaf.into_boxed_slice(),
            auxiliary_shell_leaf: auxiliary_shell_leaf.into_boxed_slice(),
            pair_far_auxiliary_leaf_mask: pair_far_auxiliary_leaf_mask.into_boxed_slice(),
            mask_words,
            far_shell_triples,
            far_pair_leaf_interactions,
            far_ao_pair_count,
            pair_far_leaf_offsets: pair_far_auxiliary_leaf_offsets.into_boxed_slice(),
            pair_far_leaf_indices: pair_far_auxiliary_leaves.into_boxed_slice(),
            main_leaf_far_pair_offsets: main_leaf_far_pair_offsets.into_boxed_slice(),
            main_leaf_far_pair_indices: main_leaf_far_pair_indices.into_boxed_slice(),
            main_leaf_far_leaf_offsets: main_leaf_far_leaf_offsets.into_boxed_slice(),
            far_leaf_auxiliary_leaves: far_leaf_auxiliary_leaves.into_boxed_slice(),
            auxiliary_leaf_far_leaf_offsets: auxiliary_leaf_far_leaf_offsets.into_boxed_slice(),
            auxiliary_leaf_far_leaf_indices: auxiliary_leaf_far_leaf_indices.into_boxed_slice(),
            active_auxiliary_leaves: active_auxiliary_leaves.into_boxed_slice(),
            auxiliary_leaf_field_index: auxiliary_leaf_field_index.into_boxed_slice(),
            auxiliary_leaf_shell_offsets: auxiliary_leaf_shell_offsets.into_boxed_slice(),
            auxiliary_leaf_shell_indices: auxiliary_leaf_shell_indices.into_boxed_slice(),
            auxiliary_shell_run_offsets: auxiliary_shell_run_offsets.into_boxed_slice(),
            auxiliary_shell_run_leaves: auxiliary_shell_run_leaves.into_boxed_slice(),
            moment_count,
            auxiliary_moments: auxiliary_moments.into_boxed_slice(),
            pair_function_moment_offsets: Box::new([]),
            pair_function_moments: Box::new([]),
            far_tensor_values: far_tensor_values.into_boxed_slice(),
            builder_identity: self.replay_identity,
        };
        let pair_function_moment_blocks = self
            .pairs
            .par_iter()
            .enumerate()
            .map(|(pair_task, &(i, j))| {
                if plan.far_leaf_pairs(pair_task).is_empty() {
                    return Vec::new();
                }
                let leaf = plan.pair_leaf(pair_task);
                shell_pair_multipole_moments(
                    &self.main[i],
                    &self.main[j],
                    &moment_layout,
                    plan.main_leaf_centers[leaf],
                )
            })
            .collect::<Vec<_>>();
        let mut pair_function_moment_offsets = Vec::with_capacity(self.pairs.len() + 1);
        let pair_function_moment_count = pair_function_moment_blocks
            .iter()
            .map(Vec::len)
            .sum::<usize>();
        let mut pair_function_moments = Vec::with_capacity(pair_function_moment_count);
        pair_function_moment_offsets.push(0);
        for block in pair_function_moment_blocks {
            pair_function_moments.extend(block);
            pair_function_moment_offsets.push(pair_function_moments.len());
        }
        plan.pair_function_moment_offsets = pair_function_moment_offsets.into_boxed_slice();
        plan.pair_function_moments = pair_function_moments.into_boxed_slice();
        plan
    }

    /// Apply RI-J pass one with exact near work and Cartesian far work.
    ///
    /// This method keeps the current PySCF predicates inside the exact near
    /// region. The far region applies the fixed operator stored in `plan`.
    #[allow(clippy::too_many_arguments)]
    pub fn contract_packed_density_near_far(
        &self,
        plan: &RiNearFarPlan,
        packed_density: &[f64],
        nset: usize,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<(Vec<f64>, RiNearFarPassDiagnostics), IntegralError> {
        let topology = self.streaming_topology(schwarz_bounds, aux_schwarz_bounds, tau)?;
        self.contract_packed_density_near_far_with_topology(
            plan,
            &topology,
            packed_density,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
        )
    }

    /// Apply RI-J pass one with one caller-owned immutable topology.
    #[allow(clippy::too_many_arguments)]
    pub fn contract_packed_density_near_far_with_topology(
        &self,
        plan: &RiNearFarPlan,
        topology: &RiStreamingTopology,
        packed_density: &[f64],
        nset: usize,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<(Vec<f64>, RiNearFarPassDiagnostics), IntegralError> {
        self.contract_packed_density_near_far_with_replay(
            plan,
            topology,
            packed_density,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            0,
            rayon::current_num_threads(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn contract_packed_density_near_far_with_replay(
        &self,
        plan: &RiNearFarPlan,
        topology: &RiStreamingTopology,
        packed_density: &[f64],
        nset: usize,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
        workers: usize,
        replay_cache: Option<&mut RiReplayCache>,
    ) -> Result<(Vec<f64>, RiNearFarPassDiagnostics), IntegralError> {
        if plan.builder_identity != self.replay_identity {
            return Err(IntegralError::RijReplayIdentityMismatch {
                what: "RI near-far plan",
            });
        }
        if plan
            .fixed_screening_tau_bits
            .is_some_and(|bits| topology.tau > f64::from_bits(bits))
        {
            return Err(IntegralError::RijReplayIdentityMismatch {
                what: "RI near-far fixed screening topology",
            });
        }
        if plan.fixed_topology_identity.is_some_and(|identity| {
            topology.tau.to_bits()
                == plan
                    .fixed_screening_tau_bits
                    .expect("fixed topology identity has one threshold")
                && topology.topology_identity != identity
        }) {
            return Err(IntegralError::RijReplayIdentityMismatch {
                what: "RI near-far fixed screening topology",
            });
        }
        let expected = self.packed_pair_count().saturating_mul(nset);
        if packed_density.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: packed_density.len(),
            });
        }
        self.validate_streaming_topology(topology, schwarz_bounds, aux_schwarz_bounds, tau)?;
        if plan.far_shell_triples == 0 {
            let (rhs, exact) = self.contract_packed_density_streaming_with_workers(
                topology,
                packed_density,
                nset,
                schwarz_bounds,
                aux_schwarz_bounds,
                tau,
                0,
                rayon::current_num_threads(),
            )?;
            return Ok((
                rhs,
                RiNearFarPassDiagnostics {
                    exact_shell_triples: exact.blocks_evaluated,
                    exact_shell_triples_skipped: exact.blocks_skipped,
                    far_shell_triples: 0,
                    far_pair_leaf_interactions: 0,
                    moment_order: plan.moment_order,
                    cache_fills: exact.cache_fills,
                    cache_hits: exact.cache_hits,
                    cache_resident_bytes: exact.cache_resident_bytes,
                    cache_ready_blocks: exact.cache_ready_blocks,
                },
            ));
        }
        if nset == 0 {
            return Ok((
                Vec::new(),
                RiNearFarPassDiagnostics {
                    exact_shell_triples: 0,
                    exact_shell_triples_skipped: 0,
                    far_shell_triples: plan.far_shell_triples,
                    far_pair_leaf_interactions: 0,
                    moment_order: plan.moment_order,
                    cache_fills: 0,
                    cache_hits: 0,
                    cache_resident_bytes: 0,
                    cache_ready_blocks: 0,
                },
            ));
        }

        let worker_count = workers.max(1).min(rayon::current_num_threads());
        let density_max = self.packed_density_shell_pair_maxima(packed_density, nset);
        let active = self.compact_active_near_work(
            plan,
            topology,
            worker_count,
            |pair_task, _p, q_product| pyscf_vj_prescreen(q_product, density_max[pair_task], tau),
        );
        let (mut rhs, exact) = self.contract_packed_density_zero_cache_workers(
            &active,
            packed_density,
            nset,
            tau,
            byte_budget,
            worker_count,
            replay_cache,
        );

        let moment_count = plan.moment_count;
        let contracted_pair_length = nset.saturating_mul(moment_count);
        let mut contracted_pair_moments = vec![
            0.0;
            plan.far_ao_pair_count()
                .saturating_mul(contracted_pair_length)
        ];
        let contracted_tasks = plan
            .far_ao_pairs()
            .iter()
            .copied()
            .zip(contracted_pair_moments.chunks_mut(contracted_pair_length))
            .collect::<Vec<_>>();
        collect_streaming_tasks_with_worker_limit(
            contracted_tasks,
            worker_count,
            || (),
            |(), (pair_task, contracted)| {
                let pair_task = pair_task as usize;
                let (i, j) = self.pairs[pair_task];
                let pair_values = plan
                    .pair_function_moments(pair_task)
                    .expect("each far AO pair has immutable multipole moments");
                let rows = if i == j {
                    self.nfunc[i].saturating_mul(self.nfunc[i].saturating_add(1)) / 2
                } else {
                    self.nfunc[i].saturating_mul(self.nfunc[j])
                };
                for row in 0..rows {
                    let (a, b) = self.shell_pair_local_coordinates(i, j, row);
                    let packed_pair = self.packed_pair_index(i, j, a, b);
                    let moment_start = (a * self.nfunc[j] + b) * moment_count;
                    let moments = &pair_values[moment_start..moment_start + moment_count];
                    for set in 0..nset {
                        let density = packed_density[packed_pair * nset + set];
                        for moment in 0..moment_count {
                            contracted[set * moment_count + moment] += density * moments[moment];
                        }
                    }
                }
            },
        );
        let mut source_moments = vec![
            0.0;
            plan.far_leaf_pair_count()
                .saturating_mul(contracted_pair_length)
        ];
        let mut remaining_source = source_moments.as_mut_slice();
        let mut source_tasks = Vec::with_capacity(plan.main_leaf_centers.len());
        for main_leaf in 0..plan.main_leaf_centers.len() {
            let far_leaf_range = plan.far_leaf_range_for_main_leaf(main_leaf);
            let far_pair_range = plan.far_pair_range_for_main_leaf(main_leaf);
            let values = far_leaf_range.len().saturating_mul(contracted_pair_length);
            let current = std::mem::replace(&mut remaining_source, &mut []);
            let (output, tail) = current.split_at_mut(values);
            remaining_source = tail;
            source_tasks.push((
                main_leaf,
                far_leaf_range.start,
                far_pair_range.start,
                output,
            ));
        }
        debug_assert!(remaining_source.is_empty());
        collect_streaming_tasks_with_worker_limit(
            source_tasks,
            worker_count,
            || (),
            |(), (main_leaf, far_leaf_base, far_pair_base, output)| {
                for (local_pair, &pair_task) in
                    plan.far_pairs_for_main_leaf(main_leaf).iter().enumerate()
                {
                    let pair_task = pair_task as usize;
                    let source = (far_pair_base + local_pair) * contracted_pair_length;
                    let contracted =
                        &contracted_pair_moments[source..source + contracted_pair_length];
                    for &far_leaf in plan.far_leaf_pairs(pair_task) {
                        let local_far_leaf = far_leaf as usize - far_leaf_base;
                        let start = local_far_leaf * contracted_pair_length;
                        for (target, &value) in output[start..start + contracted_pair_length]
                            .iter_mut()
                            .zip(contracted.iter())
                        {
                            *target += value;
                        }
                    }
                }
            },
        );
        let far_pair_leaf_interactions = plan.far_pair_leaf_interactions;

        let auxiliary_leaf_field_length = plan
            .active_auxiliary_leaves()
            .len()
            .saturating_mul(nset)
            .saturating_mul(moment_count);
        let mut auxiliary_leaf_fields = vec![0.0; auxiliary_leaf_field_length];
        auxiliary_leaf_fields
            .par_chunks_mut(moment_count)
            .enumerate()
            .for_each(|(block, field)| {
                let set = block % nset;
                let auxiliary_leaf = plan.active_auxiliary_leaves()[block / nset] as usize;
                for &far_leaf in plan.far_leaves_for_auxiliary_leaf(auxiliary_leaf) {
                    let far_leaf = far_leaf as usize;
                    let source = (far_leaf * nset + set) * moment_count;
                    plan.add_far_transpose_to_left(
                        far_leaf,
                        &source_moments[source..source + moment_count],
                        field,
                    );
                }
            });

        let mut remaining = rhs.as_mut_slice();
        let mut function_cursor = 0usize;
        let mut tasks = Vec::with_capacity(plan.auxiliary_shell_run_count());
        for run in 0..plan.auxiliary_shell_run_count() {
            let (shells, auxiliary_leaf) = plan.auxiliary_shell_run(run);
            let function_start = self.aux_offs[shells.start];
            let function_end = shells.end.checked_sub(1).map_or(function_start, |last| {
                self.aux_offs[last] + self.aux[last].n_func()
            });
            debug_assert_eq!(function_start, function_cursor);
            let values = (function_end - function_start).saturating_mul(nset);
            let current = std::mem::replace(&mut remaining, &mut []);
            let (output, tail) = current.split_at_mut(values);
            remaining = tail;
            function_cursor = function_end;
            tasks.push((shells, auxiliary_leaf, function_start, output));
        }
        debug_assert!(remaining.is_empty());

        collect_streaming_tasks_with_worker_limit(
            tasks,
            worker_count,
            || (),
            |(), (shells, auxiliary_leaf, function_start, output)| {
                if plan
                    .far_leaves_for_auxiliary_leaf(auxiliary_leaf)
                    .is_empty()
                {
                    return;
                }
                let field_index = plan.auxiliary_leaf_field_index(auxiliary_leaf);
                for p in shells {
                    let shell = &self.aux[p];
                    for function in 0..shell.n_func() {
                        let auxiliary_function = self.aux_offs[p] + function;
                        let right = plan.auxiliary_function_moments(auxiliary_function);
                        for set in 0..nset {
                            let field = (field_index * nset + set) * moment_count;
                            let value = right
                                .iter()
                                .zip(&auxiliary_leaf_fields[field..field + moment_count])
                                .map(|(&moment, &coefficient)| moment * coefficient)
                                .sum::<f64>();
                            output[(auxiliary_function - function_start) * nset + set] += value;
                        }
                    }
                }
            },
        );
        let exact_shell_triples = active.active_total;
        let exact_shell_triples_skipped = plan
            .near_shell_triples()
            .saturating_sub(exact_shell_triples);
        Ok((
            rhs,
            RiNearFarPassDiagnostics {
                exact_shell_triples,
                exact_shell_triples_skipped,
                far_shell_triples: plan.far_shell_triples,
                far_pair_leaf_interactions,
                moment_order: plan.moment_order,
                cache_fills: exact.cache_fills,
                cache_hits: exact.cache_hits,
                cache_resident_bytes: exact.cache_resident_bytes,
                cache_ready_blocks: exact.cache_ready_blocks,
            },
        ))
    }

    /// Apply RI-J pass two with exact near work and Cartesian far work.
    ///
    /// This method uses the same fixed operator as
    /// [`Eri3cBuilder::contract_packed_density_near_far`]. Each packed AO pair
    /// owns its output and receives no contribution from another pair task.
    #[allow(clippy::too_many_arguments)]
    pub fn project_coefficients_near_far(
        &self,
        plan: &RiNearFarPlan,
        coefficients: &[f64],
        nset: usize,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<(Vec<f64>, RiNearFarPassDiagnostics), IntegralError> {
        let topology = self.streaming_topology(schwarz_bounds, aux_schwarz_bounds, tau)?;
        self.project_coefficients_near_far_with_topology(
            plan,
            &topology,
            coefficients,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
        )
    }

    /// Apply RI-J pass two with one caller-owned immutable topology.
    #[allow(clippy::too_many_arguments)]
    pub fn project_coefficients_near_far_with_topology(
        &self,
        plan: &RiNearFarPlan,
        topology: &RiStreamingTopology,
        coefficients: &[f64],
        nset: usize,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<(Vec<f64>, RiNearFarPassDiagnostics), IntegralError> {
        self.project_coefficients_near_far_with_replay(
            plan,
            topology,
            coefficients,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            0,
            rayon::current_num_threads(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn project_coefficients_near_far_with_replay(
        &self,
        plan: &RiNearFarPlan,
        topology: &RiStreamingTopology,
        coefficients: &[f64],
        nset: usize,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
        workers: usize,
        mut replay_cache: Option<&mut RiReplayCache>,
    ) -> Result<(Vec<f64>, RiNearFarPassDiagnostics), IntegralError> {
        if plan.builder_identity != self.replay_identity {
            return Err(IntegralError::RijReplayIdentityMismatch {
                what: "RI near-far plan",
            });
        }
        if plan
            .fixed_screening_tau_bits
            .is_some_and(|bits| topology.tau > f64::from_bits(bits))
        {
            return Err(IntegralError::RijReplayIdentityMismatch {
                what: "RI near-far fixed screening topology",
            });
        }
        if plan.fixed_topology_identity.is_some_and(|identity| {
            topology.tau.to_bits()
                == plan
                    .fixed_screening_tau_bits
                    .expect("fixed topology identity has one threshold")
                && topology.topology_identity != identity
        }) {
            return Err(IntegralError::RijReplayIdentityMismatch {
                what: "RI near-far fixed screening topology",
            });
        }
        let expected = self.naux.saturating_mul(nset);
        if coefficients.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: coefficients.len(),
            });
        }
        self.validate_streaming_topology(topology, schwarz_bounds, aux_schwarz_bounds, tau)?;
        if plan.far_shell_triples == 0 {
            let (packed_j, exact) = self.project_coefficients_packed_streaming_with_workers(
                topology,
                coefficients,
                nset,
                schwarz_bounds,
                aux_schwarz_bounds,
                tau,
                0,
                rayon::current_num_threads(),
            )?;
            return Ok((
                packed_j,
                RiNearFarPassDiagnostics {
                    exact_shell_triples: exact.blocks_evaluated,
                    exact_shell_triples_skipped: exact.blocks_skipped,
                    far_shell_triples: 0,
                    far_pair_leaf_interactions: 0,
                    moment_order: plan.moment_order,
                    cache_fills: exact.cache_fills,
                    cache_hits: exact.cache_hits,
                    cache_resident_bytes: exact.cache_resident_bytes,
                    cache_ready_blocks: exact.cache_ready_blocks,
                },
            ));
        }
        if nset == 0 {
            return Ok((
                Vec::new(),
                RiNearFarPassDiagnostics {
                    exact_shell_triples: 0,
                    exact_shell_triples_skipped: 0,
                    far_shell_triples: plan.far_shell_triples,
                    far_pair_leaf_interactions: 0,
                    moment_order: plan.moment_order,
                    cache_fills: 0,
                    cache_hits: 0,
                    cache_resident_bytes: 0,
                    cache_ready_blocks: 0,
                },
            ));
        }

        let worker_count = workers.max(1).min(rayon::current_num_threads());
        let coefficient_max = self.aux_shell_maxima(coefficients, nset);
        let active = self.compact_active_near_work(
            plan,
            topology,
            worker_count,
            |_pair_task, p, q_product| pyscf_vj_prescreen(q_product, coefficient_max[p], tau),
        );
        let fills = replay_cache.as_deref_mut().map_or(0, |cache| {
            self.fill_active_replay_cache(&active, cache, worker_count)
        });
        let (mut packed_j, mut exact) = self.project_coefficients_zero_cache_workers(
            &active,
            coefficients,
            nset,
            tau,
            byte_budget,
            worker_count,
            replay_cache.as_deref(),
        );
        if let Some(cache) = replay_cache.as_deref() {
            Self::record_replay_cache_fills(&mut exact, cache, fills);
        }

        let moment_count = plan.moment_count;
        let mut auxiliary_leaf_moments = vec![
            0.0;
            plan.active_auxiliary_leaves()
                .len()
                .saturating_mul(nset)
                .saturating_mul(moment_count)
        ];
        auxiliary_leaf_moments
            .par_chunks_mut(nset * moment_count)
            .enumerate()
            .for_each(|(field_index, output)| {
                let auxiliary_leaf = plan.active_auxiliary_leaves()[field_index] as usize;
                for &auxiliary_shell in plan.auxiliary_shells_for_leaf(auxiliary_leaf) {
                    let auxiliary_shell = auxiliary_shell as usize;
                    let shell = &self.aux[auxiliary_shell];
                    for function in 0..shell.n_func() {
                        let auxiliary_function = self.aux_offs[auxiliary_shell] + function;
                        let moments = plan.auxiliary_function_moments(auxiliary_function);
                        for set in 0..nset {
                            let coefficient = coefficients[auxiliary_function * nset + set];
                            for moment in 0..moment_count {
                                output[set * moment_count + moment] +=
                                    coefficient * moments[moment];
                            }
                        }
                    }
                }
            });

        let field_length = plan
            .far_leaf_pair_count()
            .saturating_mul(nset)
            .saturating_mul(moment_count);
        let mut main_fields = vec![0.0; field_length];
        main_fields
            .par_chunks_mut(moment_count)
            .enumerate()
            .for_each(|(block, field)| {
                let set = block % nset;
                let far_leaf = block / nset;
                let auxiliary_leaf = plan.far_leaf_auxiliary_leaf(far_leaf);
                let right =
                    (plan.auxiliary_leaf_field_index(auxiliary_leaf) * nset + set) * moment_count;
                plan.apply_far_to_right(
                    far_leaf,
                    &auxiliary_leaf_moments[right..right + moment_count],
                    field,
                );
            });

        let ranges = self.streaming_output_ranges_with_workers(worker_count);
        let mut remaining = packed_j.as_mut_slice();
        let mut packed_cursor = 0usize;
        let mut tasks = Vec::with_capacity(ranges.len());
        for range in ranges {
            debug_assert_eq!(range.packed_pairs.start, packed_cursor);
            let values = range.packed_pairs.len().saturating_mul(nset);
            let current = std::mem::replace(&mut remaining, &mut []);
            let (output, tail) = current.split_at_mut(values);
            remaining = tail;
            packed_cursor = range.packed_pairs.end;
            tasks.push((range.pair_tasks, range.packed_pairs.start, output));
        }
        debug_assert!(remaining.is_empty());

        let task_diagnostics = collect_streaming_tasks_with_worker_limit(
            tasks,
            worker_count,
            || vec![0.0; nset.saturating_mul(moment_count)],
            |summed_fields, (pair_tasks, packed_pair_base, output)| {
                let mut far_interactions = 0usize;
                for pair_task in pair_tasks {
                    let (i, j) = self.pairs[pair_task];
                    let far_leaf_pairs = plan.far_leaf_pairs(pair_task);
                    if far_leaf_pairs.is_empty() {
                        continue;
                    }
                    let pair_values = plan
                        .pair_function_moments(pair_task)
                        .expect("each far AO pair has immutable multipole moments");
                    let rows = if i == j {
                        self.nfunc[i].saturating_mul(self.nfunc[i].saturating_add(1)) / 2
                    } else {
                        self.nfunc[i].saturating_mul(self.nfunc[j])
                    };
                    summed_fields.fill(0.0);
                    for &far_leaf in far_leaf_pairs {
                        let far_leaf = far_leaf as usize;
                        far_interactions += 1;
                        for set in 0..nset {
                            let field = (far_leaf * nset + set) * moment_count;
                            for moment in 0..moment_count {
                                summed_fields[set * moment_count + moment] +=
                                    main_fields[field + moment];
                            }
                        }
                    }
                    for row in 0..rows {
                        let (a, b) = self.shell_pair_local_coordinates(i, j, row);
                        let packed_pair = self.packed_pair_index(i, j, a, b);
                        let moment_start = (a * self.nfunc[j] + b) * moment_count;
                        let moments = &pair_values[moment_start..moment_start + moment_count];
                        for set in 0..nset {
                            let value = moments
                                .iter()
                                .zip(&summed_fields[set * moment_count..(set + 1) * moment_count])
                                .map(|(&moment, &coefficient)| moment * coefficient)
                                .sum::<f64>();
                            output[(packed_pair - packed_pair_base) * nset + set] += value;
                        }
                    }
                }
                far_interactions
            },
        );
        let exact_shell_triples = active.active_total;
        let exact_shell_triples_skipped = plan
            .near_shell_triples()
            .saturating_sub(exact_shell_triples);
        let far_pair_leaf_interactions = task_diagnostics.iter().sum();
        Ok((
            packed_j,
            RiNearFarPassDiagnostics {
                exact_shell_triples,
                exact_shell_triples_skipped,
                far_shell_triples: plan.far_shell_triples,
                far_pair_leaf_interactions,
                moment_order: plan.moment_order,
                cache_fills: exact.cache_fills,
                cache_hits: exact.cache_hits,
                cache_resident_bytes: exact.cache_resident_bytes,
                cache_ready_blocks: exact.cache_ready_blocks,
            },
        ))
    }

    /// Build one coherent RI-J state with the shared near-field and far-field operator.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_near_far_state(
        &self,
        plan: &RiNearFarPlan,
        packed_density: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        let topology = self.streaming_topology(schwarz_bounds, aux_schwarz_bounds, tau)?;
        self.density_fitted_coulomb_packed_near_far_state_with_topology(
            plan,
            &topology,
            packed_density,
            nset,
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
        )
    }

    /// Build one RI-J state with caller-owned geometric and primitive plans.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_near_far_state_with_topology(
        &self,
        plan: &RiNearFarPlan,
        topology: &RiStreamingTopology,
        packed_density: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        let (rhs, pass1_work) = self.contract_packed_density_near_far_with_topology(
            plan,
            topology,
            packed_density,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
        )?;
        let coefficients = metric_factor.solve_batch(&rhs, nset)?;
        let (packed_j, pass2_work) = self.project_coefficients_near_far_with_topology(
            plan,
            topology,
            &coefficients,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
        )?;
        Ok(DensityFittingStreamingState {
            rhs,
            coefficients,
            packed_j,
            diagnostics: DensityFittingStreamingDiagnostics {
                pass1: Self::near_far_streaming_diagnostics(pass1_work, tau, false),
                pass2: Self::near_far_streaming_diagnostics(pass2_work, tau, false),
            },
        })
    }

    /// Build one RI-J state with far multipoles and exact near replay panels.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_near_far_cached_state_with_topology(
        &self,
        plan: &RiNearFarPlan,
        topology: &RiStreamingTopology,
        replay_cache: &mut RiReplayCache,
        packed_density: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
        workers: usize,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        self.validate_replay_cache(topology, replay_cache)?;
        let (rhs, pass1_work) = self.contract_packed_density_near_far_with_replay(
            plan,
            topology,
            packed_density,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            workers,
            Some(replay_cache),
        )?;
        let coefficients = metric_factor.solve_batch(&rhs, nset)?;
        let (packed_j, pass2_work) = self.project_coefficients_near_far_with_replay(
            plan,
            topology,
            &coefficients,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            workers,
            Some(replay_cache),
        )?;
        Ok(DensityFittingStreamingState {
            rhs,
            coefficients,
            packed_j,
            diagnostics: DensityFittingStreamingDiagnostics {
                pass1: Self::near_far_streaming_diagnostics(pass1_work, tau, false),
                pass2: Self::near_far_streaming_diagnostics(pass2_work, tau, false),
            },
        })
    }

    /// Update one coherent RI-J state with a density difference.
    ///
    /// The previous and delta states use the same immutable near-field and
    /// far-field operator. This preserves the complete fixed operator across
    /// recursive direct-SCF updates.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_near_far_incremental_state(
        &self,
        plan: &RiNearFarPlan,
        previous_rhs: &[f64],
        previous_coefficients: &[f64],
        previous_packed_j: &[f64],
        packed_density_delta: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        let topology = self.streaming_topology(schwarz_bounds, aux_schwarz_bounds, tau)?;
        self.density_fitted_coulomb_packed_near_far_incremental_state_with_topology(
            plan,
            &topology,
            previous_rhs,
            previous_coefficients,
            previous_packed_j,
            packed_density_delta,
            nset,
            metric_factor,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
        )
    }

    /// Update one RI-J state with caller-owned geometric and primitive plans.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_near_far_incremental_state_with_topology(
        &self,
        plan: &RiNearFarPlan,
        topology: &RiStreamingTopology,
        previous_rhs: &[f64],
        previous_coefficients: &[f64],
        previous_packed_j: &[f64],
        packed_density_delta: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        let auxiliary_length = self.naux.saturating_mul(nset);
        for values in [previous_rhs, previous_coefficients] {
            if values.len() != auxiliary_length {
                return Err(IntegralError::GammaLengthMismatch {
                    expected: auxiliary_length,
                    got: values.len(),
                });
            }
        }
        let packed_length = self.packed_pair_count().saturating_mul(nset);
        if previous_packed_j.len() != packed_length {
            return Err(IntegralError::GammaLengthMismatch {
                expected: packed_length,
                got: previous_packed_j.len(),
            });
        }
        let (delta_rhs, pass1_work) = self.contract_packed_density_near_far_with_topology(
            plan,
            topology,
            packed_density_delta,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
        )?;
        let rhs = previous_rhs
            .iter()
            .zip(&delta_rhs)
            .map(|(&previous, &delta)| previous + delta)
            .collect::<Vec<_>>();
        let coefficients = metric_factor.solve_batch(&rhs, nset)?;
        let delta_coefficients = coefficients
            .iter()
            .zip(previous_coefficients)
            .map(|(&current, &previous)| current - previous)
            .collect::<Vec<_>>();
        let (delta_packed_j, pass2_work) = self.project_coefficients_near_far_with_topology(
            plan,
            topology,
            &delta_coefficients,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
        )?;
        let packed_j = previous_packed_j
            .iter()
            .zip(&delta_packed_j)
            .map(|(&previous, &delta)| previous + delta)
            .collect();
        Ok(DensityFittingStreamingState {
            rhs,
            coefficients,
            packed_j,
            diagnostics: DensityFittingStreamingDiagnostics {
                pass1: Self::near_far_streaming_diagnostics(pass1_work, tau, true),
                pass2: Self::near_far_streaming_diagnostics(pass2_work, tau, false),
            },
        })
    }

    /// Update one RI-J state with far multipoles and exact near replay panels.
    #[allow(clippy::too_many_arguments)]
    pub fn density_fitted_coulomb_packed_near_far_cached_incremental_state_with_topology(
        &self,
        plan: &RiNearFarPlan,
        topology: &RiStreamingTopology,
        replay_cache: &mut RiReplayCache,
        previous_rhs: &[f64],
        previous_coefficients: &[f64],
        previous_packed_j: &[f64],
        packed_density_delta: &[f64],
        nset: usize,
        metric_factor: &MetricFactor,
        schwarz_bounds: &[f64],
        aux_schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
        workers: usize,
    ) -> Result<DensityFittingStreamingState, IntegralError> {
        let auxiliary_length = self.naux.saturating_mul(nset);
        for values in [previous_rhs, previous_coefficients] {
            if values.len() != auxiliary_length {
                return Err(IntegralError::GammaLengthMismatch {
                    expected: auxiliary_length,
                    got: values.len(),
                });
            }
        }
        let packed_length = self.packed_pair_count().saturating_mul(nset);
        for values in [previous_packed_j, packed_density_delta] {
            if values.len() != packed_length {
                return Err(IntegralError::GammaLengthMismatch {
                    expected: packed_length,
                    got: values.len(),
                });
            }
        }
        self.validate_replay_cache(topology, replay_cache)?;
        let (delta_rhs, pass1_work) = self.contract_packed_density_near_far_with_replay(
            plan,
            topology,
            packed_density_delta,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            workers,
            Some(replay_cache),
        )?;
        let rhs = previous_rhs
            .iter()
            .zip(&delta_rhs)
            .map(|(&previous, &delta)| previous + delta)
            .collect::<Vec<_>>();
        let coefficients = metric_factor.solve_batch(&rhs, nset)?;
        let delta_coefficients = coefficients
            .iter()
            .zip(previous_coefficients)
            .map(|(&current, &previous)| current - previous)
            .collect::<Vec<_>>();
        let (delta_packed_j, pass2_work) = self.project_coefficients_near_far_with_replay(
            plan,
            topology,
            &delta_coefficients,
            nset,
            schwarz_bounds,
            aux_schwarz_bounds,
            tau,
            byte_budget,
            workers,
            Some(replay_cache),
        )?;
        let packed_j = previous_packed_j
            .iter()
            .zip(&delta_packed_j)
            .map(|(&previous, &delta)| previous + delta)
            .collect();
        Ok(DensityFittingStreamingState {
            rhs,
            coefficients,
            packed_j,
            diagnostics: DensityFittingStreamingDiagnostics {
                pass1: Self::near_far_streaming_diagnostics(pass1_work, tau, true),
                pass2: Self::near_far_streaming_diagnostics(pass2_work, tau, false),
            },
        })
    }

    fn near_far_streaming_diagnostics(
        work: RiNearFarPassDiagnostics,
        tau: f64,
        delta_density: bool,
    ) -> DensityFittingPassDiagnostics {
        let mut diagnostics = DensityFittingPassDiagnostics::new(tau, 0, 0);
        diagnostics.blocks_evaluated = work.exact_shell_triples;
        diagnostics.blocks_skipped = work
            .exact_shell_triples_skipped
            .saturating_add(work.far_shell_triples);
        diagnostics.delta_density = delta_density;
        diagnostics.worker_count = rayon::current_num_threads();
        diagnostics.cache_fills = work.cache_fills;
        diagnostics.cache_hits = work.cache_hits;
        diagnostics.cache_resident_bytes = work.cache_resident_bytes;
        diagnostics.cache_ready_blocks = work.cache_ready_blocks;
        diagnostics
    }
}

/// Immutable geometric near-field and far-field partition for streamed RI-J.
#[derive(Debug, Clone, PartialEq)]
pub struct RiNearFarPlan {
    pub(super) moment_order: usize,
    pub(super) tail_tolerance: f64,
    pub(super) multipole_remainder_limit: f64,
    pub(super) fixed_screening_tau_bits: Option<u64>,
    pub(super) fixed_topology_identity: Option<u64>,
    pub(super) near_shell_triples: usize,
    pub(super) main_leaf_centers: Box<[[f64; 3]]>,
    pub(super) auxiliary_leaf_centers: Box<[[f64; 3]]>,
    pub(super) pair_leaf: Box<[u32]>,
    pub(super) auxiliary_shell_leaf: Box<[u32]>,
    pub(super) pair_far_auxiliary_leaf_mask: Box<[u64]>,
    pub(super) mask_words: usize,
    pub(super) far_shell_triples: usize,
    pub(super) far_pair_leaf_interactions: usize,
    pub(super) far_ao_pair_count: usize,
    pub(super) pair_far_leaf_offsets: Box<[usize]>,
    pub(super) pair_far_leaf_indices: Box<[u32]>,
    pub(super) main_leaf_far_pair_offsets: Box<[usize]>,
    pub(super) main_leaf_far_pair_indices: Box<[u32]>,
    pub(super) main_leaf_far_leaf_offsets: Box<[usize]>,
    pub(super) far_leaf_auxiliary_leaves: Box<[u32]>,
    pub(super) auxiliary_leaf_far_leaf_offsets: Box<[usize]>,
    pub(super) auxiliary_leaf_far_leaf_indices: Box<[u32]>,
    pub(super) active_auxiliary_leaves: Box<[u32]>,
    pub(super) auxiliary_leaf_field_index: Box<[u32]>,
    pub(super) auxiliary_leaf_shell_offsets: Box<[usize]>,
    pub(super) auxiliary_leaf_shell_indices: Box<[u32]>,
    pub(super) auxiliary_shell_run_offsets: Box<[usize]>,
    pub(super) auxiliary_shell_run_leaves: Box<[u32]>,
    pub(super) moment_count: usize,
    pub(super) auxiliary_moments: Box<[f64]>,
    pub(super) pair_function_moment_offsets: Box<[usize]>,
    pub(super) pair_function_moments: Box<[f64]>,
    pub(super) far_tensor_values: Box<[f64]>,
    pub(super) builder_identity: u64,
}

impl RiNearFarPlan {
    /// Cartesian multipole order selected for far work.
    #[must_use]
    pub fn moment_order(&self) -> usize {
        self.moment_order
    }

    /// Gaussian tail tolerance used by the geometric partition.
    #[must_use]
    pub fn tail_tolerance(&self) -> f64 {
        self.tail_tolerance
    }

    /// Maximum geometric remainder estimate accepted by the far operator.
    #[must_use]
    pub fn multipole_remainder_limit(&self) -> f64 {
        self.multipole_remainder_limit
    }

    /// Main-basis leaf centers in deterministic basis order.
    #[must_use]
    pub fn main_leaf_centers(&self) -> &[[f64; 3]] {
        &self.main_leaf_centers
    }

    /// Auxiliary-basis leaf centers in deterministic basis order.
    #[must_use]
    pub fn auxiliary_leaf_centers(&self) -> &[[f64; 3]] {
        &self.auxiliary_leaf_centers
    }

    /// Main leaf that owns one canonical AO shell pair.
    #[must_use]
    pub fn pair_leaf(&self, pair_task: usize) -> usize {
        self.pair_leaf[pair_task] as usize
    }

    /// Auxiliary leaf that owns one auxiliary shell.
    #[must_use]
    pub fn auxiliary_shell_leaf(&self, auxiliary_shell: usize) -> usize {
        self.auxiliary_shell_leaf[auxiliary_shell] as usize
    }

    /// Whether one AO shell pair and auxiliary shell use the far operator.
    #[must_use]
    pub fn is_far(&self, pair_task: usize, auxiliary_shell: usize) -> bool {
        let leaf = self.auxiliary_shell_leaf(auxiliary_shell);
        self.is_far_auxiliary_leaf(pair_task, leaf)
    }

    pub(super) fn is_far_auxiliary_leaf(&self, pair_task: usize, leaf: usize) -> bool {
        let word = pair_task * self.mask_words + leaf / RI_TOPOLOGY_MASK_BITS;
        self.pair_far_auxiliary_leaf_mask[word] & (1_u64 << (leaf % RI_TOPOLOGY_MASK_BITS)) != 0
    }

    /// Number of shell triples assigned to the far operator.
    #[must_use]
    pub fn far_shell_triples(&self) -> usize {
        self.far_shell_triples
    }

    /// Number of far pair-leaf interactions after fixed screening.
    #[must_use]
    pub fn far_pair_leaf_interactions(&self) -> usize {
        self.far_pair_leaf_interactions
    }

    /// Number of compact main-leaf and auxiliary-leaf far records.
    #[must_use]
    pub fn far_leaf_pair_count(&self) -> usize {
        self.far_leaf_auxiliary_leaves.len()
    }

    /// Number of AO shell pairs that have far work.
    #[must_use]
    pub fn far_ao_pair_count(&self) -> usize {
        self.far_ao_pair_count
    }

    /// Number of shell triples retained by exact recurrence.
    #[must_use]
    pub fn near_shell_triples(&self) -> usize {
        self.near_shell_triples
    }

    /// Number of density-independent AO-pair moment values cached by the plan.
    #[must_use]
    pub fn cached_pair_moment_value_count(&self) -> usize {
        self.pair_function_moments.len()
    }

    /// Resident bytes used by the immutable plan.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.main_leaf_centers
            .len()
            .saturating_mul(std::mem::size_of::<[f64; 3]>())
            .saturating_add(
                self.auxiliary_leaf_centers
                    .len()
                    .saturating_mul(std::mem::size_of::<[f64; 3]>()),
            )
            .saturating_add(
                self.pair_leaf
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.auxiliary_shell_leaf
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.pair_far_auxiliary_leaf_mask
                    .len()
                    .saturating_mul(std::mem::size_of::<u64>()),
            )
            .saturating_add(
                self.pair_far_leaf_offsets
                    .len()
                    .saturating_mul(std::mem::size_of::<usize>()),
            )
            .saturating_add(
                self.pair_far_leaf_indices
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.main_leaf_far_pair_offsets
                    .len()
                    .saturating_mul(std::mem::size_of::<usize>()),
            )
            .saturating_add(
                self.main_leaf_far_pair_indices
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.main_leaf_far_leaf_offsets
                    .len()
                    .saturating_mul(std::mem::size_of::<usize>()),
            )
            .saturating_add(
                self.far_leaf_auxiliary_leaves
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.auxiliary_leaf_far_leaf_offsets
                    .len()
                    .saturating_mul(std::mem::size_of::<usize>()),
            )
            .saturating_add(
                self.auxiliary_leaf_far_leaf_indices
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.active_auxiliary_leaves
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.auxiliary_leaf_field_index
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.auxiliary_leaf_shell_offsets
                    .len()
                    .saturating_mul(std::mem::size_of::<usize>()),
            )
            .saturating_add(
                self.auxiliary_leaf_shell_indices
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.auxiliary_shell_run_offsets
                    .len()
                    .saturating_mul(std::mem::size_of::<usize>()),
            )
            .saturating_add(
                self.auxiliary_shell_run_leaves
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.auxiliary_moments
                    .len()
                    .saturating_mul(std::mem::size_of::<f64>()),
            )
            .saturating_add(
                self.pair_function_moment_offsets
                    .len()
                    .saturating_mul(std::mem::size_of::<usize>()),
            )
            .saturating_add(
                self.pair_function_moments
                    .len()
                    .saturating_mul(std::mem::size_of::<f64>()),
            )
            .saturating_add(
                self.far_tensor_values
                    .len()
                    .saturating_mul(std::mem::size_of::<f64>()),
            )
    }

    pub(super) fn far_leaf_pairs(&self, pair_task: usize) -> &[u32] {
        &self.pair_far_leaf_indices
            [self.pair_far_leaf_offsets[pair_task]..self.pair_far_leaf_offsets[pair_task + 1]]
    }

    pub(super) fn far_pairs_for_main_leaf(&self, main_leaf: usize) -> &[u32] {
        &self.main_leaf_far_pair_indices[self.main_leaf_far_pair_offsets[main_leaf]
            ..self.main_leaf_far_pair_offsets[main_leaf + 1]]
    }

    pub(super) fn far_ao_pairs(&self) -> &[u32] {
        &self.main_leaf_far_pair_indices
    }

    pub(super) fn far_pair_range_for_main_leaf(&self, main_leaf: usize) -> Range<usize> {
        self.main_leaf_far_pair_offsets[main_leaf]..self.main_leaf_far_pair_offsets[main_leaf + 1]
    }

    pub(super) fn far_leaf_range_for_main_leaf(&self, main_leaf: usize) -> Range<usize> {
        self.main_leaf_far_leaf_offsets[main_leaf]..self.main_leaf_far_leaf_offsets[main_leaf + 1]
    }

    pub(super) fn far_leaves_for_auxiliary_leaf(&self, auxiliary_leaf: usize) -> &[u32] {
        &self.auxiliary_leaf_far_leaf_indices[self.auxiliary_leaf_far_leaf_offsets[auxiliary_leaf]
            ..self.auxiliary_leaf_far_leaf_offsets[auxiliary_leaf + 1]]
    }

    pub(super) fn active_auxiliary_leaves(&self) -> &[u32] {
        &self.active_auxiliary_leaves
    }

    pub(super) fn auxiliary_leaf_field_index(&self, auxiliary_leaf: usize) -> usize {
        let index = self.auxiliary_leaf_field_index[auxiliary_leaf];
        assert_ne!(index, u32::MAX, "inactive auxiliary leaf has no far field");
        index as usize
    }

    pub(super) fn auxiliary_shells_for_leaf(&self, auxiliary_leaf: usize) -> &[u32] {
        &self.auxiliary_leaf_shell_indices[self.auxiliary_leaf_shell_offsets[auxiliary_leaf]
            ..self.auxiliary_leaf_shell_offsets[auxiliary_leaf + 1]]
    }

    pub(super) fn auxiliary_shell_run_count(&self) -> usize {
        self.auxiliary_shell_run_leaves.len()
    }

    pub(super) fn auxiliary_shell_run(&self, run: usize) -> (Range<usize>, usize) {
        (
            self.auxiliary_shell_run_offsets[run]..self.auxiliary_shell_run_offsets[run + 1],
            self.auxiliary_shell_run_leaves[run] as usize,
        )
    }

    pub(super) fn far_leaf_auxiliary_leaf(&self, far_leaf: usize) -> usize {
        self.far_leaf_auxiliary_leaves[far_leaf] as usize
    }

    pub(super) fn auxiliary_function_moments(&self, auxiliary_function: usize) -> &[f64] {
        let start = auxiliary_function * self.moment_count;
        &self.auxiliary_moments[start..start + self.moment_count]
    }

    pub(super) fn pair_function_moments(&self, pair_task: usize) -> Option<&[f64]> {
        let start = self.pair_function_moment_offsets[pair_task];
        let end = self.pair_function_moment_offsets[pair_task + 1];
        (start < end).then_some(&self.pair_function_moments[start..end])
    }

    pub(super) fn far_tensor(&self, far_leaf: usize) -> &[f64] {
        let tensor_length = self.moment_count.saturating_mul(self.moment_count);
        let start = far_leaf * tensor_length;
        &self.far_tensor_values[start..start + tensor_length]
    }

    pub(super) fn apply_far_to_right(
        &self,
        far_leaf: usize,
        right: &[f64],
        left_field: &mut [f64],
    ) {
        debug_assert_eq!(right.len(), self.moment_count);
        debug_assert_eq!(left_field.len(), self.moment_count);
        let tensor = self.far_tensor(far_leaf);
        for (left_index, target) in left_field.iter_mut().enumerate() {
            let row = &tensor[left_index * self.moment_count..(left_index + 1) * self.moment_count];
            *target = row
                .iter()
                .zip(right)
                .map(|(&coefficient, &right_moment)| coefficient * right_moment)
                .sum();
        }
    }

    pub(super) fn add_far_transpose_to_left(
        &self,
        far_leaf: usize,
        left: &[f64],
        right_field: &mut [f64],
    ) {
        debug_assert_eq!(left.len(), self.moment_count);
        debug_assert_eq!(right_field.len(), self.moment_count);
        let tensor = self.far_tensor(far_leaf);
        for (left_index, &left_moment) in left.iter().enumerate() {
            let row = &tensor[left_index * self.moment_count..(left_index + 1) * self.moment_count];
            for (target, &coefficient) in right_field.iter_mut().zip(row) {
                *target += left_moment * coefficient;
            }
        }
    }
}

/// Work counts for one near-field and far-field RI-J pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RiNearFarPassDiagnostics {
    /// Shell triples evaluated with exact recurrence.
    pub exact_shell_triples: usize,
    /// Near shell triples rejected by the PySCF screening predicate.
    pub exact_shell_triples_skipped: usize,
    /// Shell triples replaced by Cartesian multipole work.
    pub far_shell_triples: usize,
    /// AO-pair and auxiliary-leaf interactions used by the far operator.
    pub far_pair_leaf_interactions: usize,
    /// Cartesian multipole order used by the far operator.
    pub moment_order: usize,
    /// Exact near shell triples filled into replay storage.
    pub cache_fills: usize,
    /// Exact near shell triples read from replay storage.
    pub cache_hits: usize,
    /// Resident bytes used by exact near replay storage.
    pub cache_resident_bytes: usize,
    /// Exact near shell triples ready for replay.
    pub cache_ready_blocks: usize,
}

pub(super) fn distinct_shell_centers(shells: &[Shell]) -> Vec<[f64; 3]> {
    let mut centers = Vec::new();
    for shell in shells {
        if !centers.contains(&shell.center()) {
            centers.push(shell.center());
        }
    }
    centers
}
