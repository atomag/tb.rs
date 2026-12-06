use super::{
    checked_triangular_count, quartet_into_scratch, quartet_into_scratch_erf, s8_layout_bytes,
    s8_q_index_kind, shell_pair_bound, triangular_word_contains, triangular_word_insert,
    CoulombS8AdmissionCandidate, CoulombS8Cache, CoulombS8CachePlan, CoulombS8ExceptionPolicy,
    CoulombS8Fingerprint, CoulombS8LayoutKey, CoulombS8PairDesc, CoulombS8QIndex,
    CoulombS8QIndexKind, CoulombS8RangeCounts, CoulombScreeningStats, Engine, EriBuilder,
    EriKernel, IntegralError, QuartetScratch, Range, F32_SUBNORMAL_ETA, F32_UNIT_ROUNDOFF,
    S8_U16_MAX_PAIR_COUNT,
};

use crate::engine::os_eri::{PairStore, ShellRef};
use crate::integrals::quartet_into_scratch_pair_store;

impl EriBuilder<'_> {
    /// Canonical shell-pair descriptors, with every product, sum and narrowing
    /// conversion checked.
    ///
    /// These dimensions are not reachable for a chemically realizable basis on a
    /// 64-bit target; the point is that a public API which publishes exact byte
    /// accounts must report the impossible case rather than wrap into a smaller
    /// one.
    pub(super) fn coulomb_s8_pair_desc(&self) -> Result<Vec<CoulombS8PairDesc>, IntegralError> {
        let mut ao_pair_offset = 0usize;
        let mut descriptors = Vec::with_capacity(self.plan.pairs.len());
        for &(i, j) in &self.plan.pairs {
            let ni = self.plan.nfunc[i];
            let pair_len = if i == j {
                ni.checked_mul(
                    ni.checked_add(1)
                        .ok_or(IntegralError::CoulombS8SizeOverflow {
                            what: "shell-pair component count",
                            value: ni,
                        })?,
                )
                .map(|value| value / 2)
            } else {
                ni.checked_mul(self.plan.nfunc[j])
            }
            .ok_or(IntegralError::CoulombS8SizeOverflow {
                what: "shell-pair component count",
                value: ni,
            })?;
            let desc = CoulombS8PairDesc {
                ao_pair_offset,
                shell_i: u32::try_from(i).map_err(|_| IntegralError::CoulombS8SizeOverflow {
                    what: "bra shell index",
                    value: i,
                })?,
                shell_j: u32::try_from(j).map_err(|_| IntegralError::CoulombS8SizeOverflow {
                    what: "ket shell index",
                    value: j,
                })?,
                pair_len: u32::try_from(pair_len).map_err(|_| {
                    IntegralError::CoulombS8SizeOverflow {
                        what: "shell-pair component count",
                        value: pair_len,
                    }
                })?,
            };
            ao_pair_offset = ao_pair_offset.checked_add(pair_len).ok_or(
                IntegralError::CoulombS8SizeOverflow {
                    what: "packed AO-pair offset",
                    value: ao_pair_offset,
                },
            )?;
            descriptors.push(desc);
        }
        Ok(descriptors)
    }

    pub(super) fn coulomb_s8_packed_len(pair_desc: &[CoulombS8PairDesc]) -> usize {
        pair_desc
            .last()
            .map_or(0, |desc| desc.ao_pair_offset + desc.pair_len as usize)
    }

    /// Structural identity of this builder's `s8` layout.
    ///
    /// # Errors
    /// [`IntegralError::CoulombS8SizeOverflow`] if the descriptors do not fit.
    pub fn coulomb_s8_layout_key(&self) -> Result<CoulombS8LayoutKey, IntegralError> {
        let pair_desc = self.coulomb_s8_pair_desc()?;
        Ok(Self::layout_key_from_desc(
            &pair_desc,
            self.kernel,
            self.engine,
        ))
    }

    pub(super) fn layout_key_from_desc(
        pair_desc: &[CoulombS8PairDesc],
        kernel: EriKernel,
        engine: Engine,
    ) -> CoulombS8LayoutKey {
        let kernel_bits = match kernel {
            EriKernel::Coulomb => (0, 0),
            EriKernel::Erf { omega } => (1, omega.to_bits()),
            EriKernel::Erfc { omega } => (2, omega.to_bits()),
        };
        let engine_bits = match engine {
            Engine::Auto => 0,
            Engine::OsHgp => 1,
            Engine::Rys => 2,
        };
        CoulombS8LayoutKey {
            pair_count: pair_desc.len(),
            packed_len: Self::coulomb_s8_packed_len(pair_desc),
            kernel: kernel_bits,
            engine: engine_bits,
            pair_desc: pair_desc.into(),
        }
    }

    /// Full identity key of an `s8` membership decision: the layout, the
    /// screening threshold, and the exact canonical Schwarz bounds.
    ///
    /// # Errors
    /// [`IntegralError::GammaLengthMismatch`] for a wrong-length bound array,
    /// [`IntegralError::CoulombS8SizeOverflow`] if the descriptors do not fit.
    pub fn coulomb_s8_fingerprint(
        &self,
        schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<CoulombS8Fingerprint, IntegralError> {
        self.validate_coulomb_cache_bounds(schwarz_bounds)?;
        let pair_count = self.plan.pairs.len();
        pair_count
            .checked_mul(std::mem::size_of::<CoulombS8PairDesc>() + std::mem::size_of::<u64>())
            .ok_or(IntegralError::CoulombS8SizeOverflow {
                what: "s8 contract bytes",
                value: pair_count,
            })?;
        let layout = self.coulomb_s8_layout_key()?;
        let schwarz_bits = self
            .plan
            .pairs
            .iter()
            .map(|&(i, j)| shell_pair_bound(schwarz_bounds, self.shells.len(), i, j).to_bits())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Ok(CoulombS8Fingerprint {
            layout,
            tau_bits: tau.to_bits(),
            schwarz_bits,
        })
    }

    pub(super) fn coulomb_s8_value_count(
        pair_desc: &[CoulombS8PairDesc],
        p: usize,
        q: usize,
    ) -> usize {
        debug_assert!(Self::coulomb_s8_checked_value_count(pair_desc, p, q).is_some());
        let mp = pair_desc[p].pair_len as usize;
        let mq = pair_desc[q].pair_len as usize;
        if p == q {
            mp * (mp + 1) / 2
        } else {
            mp * mq
        }
    }

    /// Checked form of [`Self::coulomb_s8_value_count`], used everywhere a total
    /// is accumulated. The unchecked form is the hot-path reader and only runs
    /// after the whole space has passed through this one.
    fn coulomb_s8_checked_value_count(
        pair_desc: &[CoulombS8PairDesc],
        p: usize,
        q: usize,
    ) -> Option<usize> {
        let mp = pair_desc[p].pair_len as usize;
        let mq = pair_desc[q].pair_len as usize;
        if p == q {
            mp.checked_mul(mp.checked_add(1)?)?.checked_div(2)
        } else {
            mp.checked_mul(mq)
        }
    }

    fn coulomb_s8_pair_components(&self) -> Vec<Vec<(usize, usize)>> {
        self.plan
            .pairs
            .iter()
            .map(|&(i, j)| {
                let mut components = Vec::new();
                if i == j {
                    for a in 0..self.plan.nfunc[i] {
                        for b in 0..=a {
                            components.push((a, b));
                        }
                    }
                } else {
                    for a in 0..self.plan.nfunc[i] {
                        for b in 0..self.plan.nfunc[j] {
                            components.push((a, b));
                        }
                    }
                }
                components
            })
            .collect()
    }

    /// Plan a sparse AO-pair `s8` cache under a container-payload byte limit.
    ///
    /// The ordinary store is cost-admitted when the full screened `f32` cache
    /// exceeds `byte_budget`. `policy` decides how much of the hot band is
    /// promoted to `f64`: candidates are ranked by
    /// `m_pq · Q_p Q_q d_p d_q` per four extra payload bytes, where `d_p` is
    /// formed from `packed_density` and `m_pq` is `2` for an off-diagonal
    /// supermatrix block (whose symmetric partner cancels the outer `1/2`, so it
    /// carries twice the coarse energy sensitivity of a diagonal block) and `1`
    /// for `p == q`. Promotion stops at
    /// [`CoulombS8ExceptionPolicy::energy_bound_target`] when one is given, and
    /// at [`CoulombS8ExceptionPolicy::extra_byte_cap`] in any case.
    ///
    /// The q representation is chosen by comparing the three exact byte counts,
    /// not by a density threshold.
    ///
    /// # Errors
    /// [`IntegralError::GammaLengthMismatch`] for a wrong-length Schwarz or
    /// density array, [`IntegralError::CoulombS8SizeOverflow`] if the canonical
    /// index space does not fit in a machine word.
    #[allow(clippy::too_many_lines)]
    pub fn coulomb_s8_cache_plan(
        &self,
        schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
        policy: CoulombS8ExceptionPolicy,
        packed_density: Option<&[f64]>,
    ) -> Result<CoulombS8CachePlan, IntegralError> {
        let fingerprint = self.coulomb_s8_fingerprint(schwarz_bounds, tau)?;
        let exception_extra_budget = policy.extra_byte_cap;
        let pair_desc = self.coulomb_s8_pair_desc()?;
        let pair_count = pair_desc.len();
        let canonical_count =
            checked_triangular_count(pair_count).ok_or(IntegralError::CoulombS8SizeOverflow {
                what: "canonical shell-quartet triangle",
                value: pair_count,
            })?;
        let word_count = canonical_count.div_ceil(64);
        let mut full_words = vec![0_u64; word_count];
        let nsh = self.shells.len();
        let mut total_entries = 0usize;
        let mut total_values = 0usize;
        for (p, &(i, j)) in self.plan.pairs.iter().enumerate() {
            let qij = shell_pair_bound(schwarz_bounds, nsh, i, j);
            for (q, &(k, l)) in self.plan.pairs[..=p].iter().enumerate() {
                if qij * shell_pair_bound(schwarz_bounds, nsh, k, l) < tau {
                    continue;
                }
                triangular_word_insert(&mut full_words, p, q);
                total_entries =
                    total_entries
                        .checked_add(1)
                        .ok_or(IntegralError::CoulombS8SizeOverflow {
                            what: "retained canonical block count",
                            value: total_entries,
                        })?;
                let count = Self::coulomb_s8_checked_value_count(&pair_desc, p, q).ok_or(
                    IntegralError::CoulombS8SizeOverflow {
                        what: "canonical block value count",
                        value: p,
                    },
                )?;
                total_values = total_values.checked_add(count).ok_or(
                    IntegralError::CoulombS8SizeOverflow {
                        what: "retained value count",
                        value: total_values,
                    },
                )?;
            }
        }
        let full_kind = s8_q_index_kind(pair_count, total_entries);
        let total_bytes = s8_layout_bytes(
            pair_count,
            total_entries,
            total_values,
            full_kind,
            0,
            0,
            CoulombS8QIndexKind::U16,
        );

        let mut admitted_words = if total_bytes <= byte_budget {
            full_words.clone()
        } else {
            vec![0_u64; word_count]
        };
        let mut hot_entries = if total_bytes <= byte_budget {
            total_entries
        } else {
            0
        };
        let mut hot_values = if total_bytes <= byte_budget {
            total_values
        } else {
            0
        };
        let mut promoted_words = vec![0_u64; word_count];
        // When the entire resident budget fits inside the caller's exception
        // allowance, a homogeneous f64 hot band is both exact and smaller than
        // maintaining two BCSR coordinate bands. This matters for very small
        // cost-admitted stores; larger stores retain the mixed f32/f64 policy.
        let exception_only_hot = total_bytes > byte_budget
            && byte_budget <= exception_extra_budget
            && packed_density.is_some();

        if total_bytes > byte_budget {
            let mut candidates = Vec::with_capacity(total_entries);
            for p in 0..pair_count {
                for q in 0..=p {
                    if !triangular_word_contains(&full_words, p, q) {
                        continue;
                    }
                    let ordered_multiplicity = if p == q { 1_u128 } else { 2_u128 };
                    let recompute_cost = (self.coulomb_quartet_kernel_cost(p, q) as u128)
                        .saturating_mul(ordered_multiplicity)
                        .min(u64::MAX as u128) as u64;
                    candidates.push(CoulombS8AdmissionCandidate {
                        p: p as u32,
                        q: q as u32,
                        value_count: Self::coulomb_s8_value_count(&pair_desc, p, q),
                        recompute_cost,
                    });
                }
            }
            let list_index_bytes = if pair_count <= S8_U16_MAX_PAIR_COUNT {
                std::mem::size_of::<u16>()
            } else {
                std::mem::size_of::<u32>()
            };
            candidates.sort_unstable_by(|a, b| {
                let a_bytes = a
                    .value_count
                    .saturating_mul(std::mem::size_of::<f32>())
                    .saturating_add(list_index_bytes) as u128;
                let b_bytes = b
                    .value_count
                    .saturating_mul(std::mem::size_of::<f32>())
                    .saturating_add(list_index_bytes) as u128;
                let a_cross = (a.recompute_cost as u128).saturating_mul(b_bytes);
                let b_cross = (b.recompute_cost as u128).saturating_mul(a_bytes);
                b_cross
                    .cmp(&a_cross)
                    .then_with(|| b.recompute_cost.cmp(&a.recompute_cost))
                    .then_with(|| a.p.cmp(&b.p))
                    .then_with(|| a.q.cmp(&b.q))
            });
            for candidate in candidates {
                let next_entries = hot_entries + 1;
                let next_values = hot_values.saturating_add(candidate.value_count);
                let next_bytes = if exception_only_hot {
                    let next_kind = s8_q_index_kind(pair_count, next_entries);
                    s8_layout_bytes(
                        pair_count,
                        0,
                        0,
                        CoulombS8QIndexKind::U16,
                        next_entries,
                        next_values,
                        next_kind,
                    )
                } else {
                    let next_kind = s8_q_index_kind(pair_count, next_entries);
                    s8_layout_bytes(
                        pair_count,
                        next_entries,
                        next_values,
                        next_kind,
                        0,
                        0,
                        CoulombS8QIndexKind::U16,
                    )
                };
                if next_bytes > byte_budget {
                    continue;
                }
                triangular_word_insert(
                    &mut admitted_words,
                    candidate.p as usize,
                    candidate.q as usize,
                );
                if exception_only_hot {
                    triangular_word_insert(
                        &mut promoted_words,
                        candidate.p as usize,
                        candidate.q as usize,
                    );
                }
                hot_entries = next_entries;
                hot_values = next_values;
            }
        }

        let mut ordinary_entries = if exception_only_hot { 0 } else { hot_entries };
        let ordinary_values = if exception_only_hot { 0 } else { hot_values };
        let mut exception_entries = if exception_only_hot { hot_entries } else { 0 };
        let mut exception_values = if exception_only_hot { hot_values } else { 0 };
        let mut ordinary_kind = s8_q_index_kind(pair_count, ordinary_entries);
        let mut exception_kind = s8_q_index_kind(pair_count, exception_entries);
        let base_hot_bytes = s8_layout_bytes(
            pair_count,
            ordinary_entries,
            ordinary_values,
            ordinary_kind,
            exception_entries,
            exception_values,
            exception_kind,
        );
        let mut hot_bytes = base_hot_bytes;
        let mut residual_f32_energy_bound = 0.0_f64;

        if !exception_only_hot && hot_entries > 0 && exception_extra_budget > 0 {
            if let Some(packed_density) = packed_density {
                let packed_expected = Self::coulomb_s8_packed_len(&pair_desc);
                if packed_density.len() != packed_expected {
                    return Err(IntegralError::GammaLengthMismatch {
                        expected: packed_expected,
                        got: packed_density.len(),
                    });
                }
                let pair_density_l1 = pair_desc
                    .iter()
                    .map(|desc| {
                        packed_density
                            [desc.ao_pair_offset..desc.ao_pair_offset + desc.pair_len as usize]
                            .iter()
                            .map(|value| value.abs())
                            .sum::<f64>()
                    })
                    .collect::<Vec<_>>();
                let pair_risk_factor = self
                    .plan
                    .pairs
                    .iter()
                    .enumerate()
                    .map(|(p, &(i, j))| {
                        shell_pair_bound(schwarz_bounds, nsh, i, j) * pair_density_l1[p]
                    })
                    .collect::<Vec<_>>();
                // Energy sensitivity of one canonical block, i.e. its own term
                // in the all-f32 storage bound. The supermatrix is summed over
                // *ordered* (I, J), so an off-diagonal canonical block appears
                // twice and its symmetric pair cancels the outer 1/2: it carries
                // twice the sensitivity of a diagonal block at equal Q·d. The
                // previous ranking used the same expression for both and
                // therefore under-ranked every off-diagonal block by 2x.
                let block_energy_bound = |p: usize, q: usize| {
                    let multiplicity = if p == q { 0.5 } else { 1.0 };
                    multiplicity
                        * (F32_UNIT_ROUNDOFF * pair_risk_factor[p] * pair_risk_factor[q]
                            + F32_SUBNORMAL_ETA * pair_density_l1[p] * pair_density_l1[q])
                };
                let risk_key = |p: usize, q: usize, value_count: usize| {
                    let risk =
                        block_energy_bound(p, q) / (value_count.saturating_mul(4).max(1) as f64);
                    if risk.is_nan() {
                        u64::MAX
                    } else if risk <= 0.0 {
                        0
                    } else {
                        risk.to_bits()
                    }
                };
                // Total all-f32 storage energy bound over the admitted band, and
                // the running amount promotion has already removed from it.
                let mut admitted_energy_bound = 0.0_f64;
                for p in 0..pair_count {
                    for q in 0..=p {
                        if triangular_word_contains(&admitted_words, p, q) {
                            admitted_energy_bound += block_energy_bound(p, q);
                        }
                    }
                }
                let target_met = |removed: f64| {
                    policy
                        .energy_bound_target
                        .is_some_and(|target| admitted_energy_bound - removed <= target)
                };
                let promoted_layout_bytes = |promoted_entries: usize, promoted_values: usize| {
                    let ordinary_entries = hot_entries - promoted_entries;
                    let ordinary_values = hot_values - promoted_values;
                    let ordinary_kind = s8_q_index_kind(pair_count, ordinary_entries);
                    let exception_kind = s8_q_index_kind(pair_count, promoted_entries);
                    s8_layout_bytes(
                        pair_count,
                        ordinary_entries,
                        ordinary_values,
                        ordinary_kind,
                        promoted_entries,
                        promoted_values,
                        exception_kind,
                    )
                };
                let promotion_fits = |promoted_entries: usize, promoted_values: usize| {
                    let bytes = promoted_layout_bytes(promoted_entries, promoted_values);
                    bytes <= byte_budget
                        && bytes.saturating_sub(base_hot_bytes) <= exception_extra_budget
                };

                // Select the risk cutoff with four fixed 16-bit radix
                // histograms. This is the audit's bounded two-pass planning
                // scheme: resident planning storage is O(2^16 + P), never
                // another O(E) candidate vector. Positive f64 bit patterns
                // preserve numerical order, so the four refinements identify
                // the same descending risk boundary as a full sort.
                let mut selected_entries = 0usize;
                let mut selected_values = 0usize;
                let mut selected_bound = 0.0_f64;
                let mut prefix = 0_u64;
                let mut prefix_bits = 0_u32;
                let mut cutoff_key = None;
                for _ in 0..4 {
                    let mut histogram_entries = vec![0usize; 1 << 16];
                    let mut histogram_values = vec![0usize; 1 << 16];
                    let mut histogram_bound = vec![0.0_f64; 1 << 16];
                    for p in 0..pair_count {
                        for q in 0..=p {
                            if !triangular_word_contains(&admitted_words, p, q) {
                                continue;
                            }
                            let value_count = Self::coulomb_s8_value_count(&pair_desc, p, q);
                            let key = risk_key(p, q, value_count);
                            if prefix_bits > 0 && key >> (64 - prefix_bits) != prefix {
                                continue;
                            }
                            let shift = 48 - prefix_bits;
                            let bucket = ((key >> shift) & 0xffff) as usize;
                            histogram_entries[bucket] += 1;
                            histogram_values[bucket] += value_count;
                            histogram_bound[bucket] += block_energy_bound(p, q);
                        }
                    }

                    let mut cutoff_bucket = None;
                    for bucket in (0..(1 << 16)).rev() {
                        if histogram_entries[bucket] == 0 {
                            continue;
                        }
                        // Stop as soon as the accuracy objective is met: bytes
                        // are the cap, not the goal.
                        if target_met(selected_bound) {
                            cutoff_bucket = Some(bucket as u64);
                            break;
                        }
                        let next_entries = selected_entries + histogram_entries[bucket];
                        let next_values = selected_values + histogram_values[bucket];
                        if promotion_fits(next_entries, next_values) {
                            selected_entries = next_entries;
                            selected_values = next_values;
                            selected_bound += histogram_bound[bucket];
                        } else {
                            cutoff_bucket = Some(bucket as u64);
                            break;
                        }
                    }
                    let Some(cutoff_bucket) = cutoff_bucket else {
                        cutoff_key = None;
                        break;
                    };
                    prefix = (prefix << 16) | cutoff_bucket;
                    prefix_bits += 16;
                    if prefix_bits == 64 {
                        cutoff_key = Some(prefix);
                    }
                }

                let mut actual_promoted_entries = 0usize;
                let mut actual_promoted_values = 0usize;
                let mut actual_promoted_bound = 0.0_f64;
                if let Some(cutoff_key) = cutoff_key {
                    // All strictly higher risks fit by construction.
                    for p in 0..pair_count {
                        for q in 0..=p {
                            if !triangular_word_contains(&admitted_words, p, q) {
                                continue;
                            }
                            let value_count = Self::coulomb_s8_value_count(&pair_desc, p, q);
                            if risk_key(p, q, value_count) > cutoff_key {
                                triangular_word_insert(&mut promoted_words, p, q);
                                actual_promoted_entries += 1;
                                actual_promoted_values += value_count;
                                actual_promoted_bound += block_energy_bound(p, q);
                            }
                        }
                    }
                    debug_assert_eq!(actual_promoted_entries, selected_entries);
                    debug_assert_eq!(actual_promoted_values, selected_values);

                    // Equal-risk ties use the original stable p/q order.
                    for p in 0..pair_count {
                        for q in 0..=p {
                            if target_met(actual_promoted_bound) {
                                break;
                            }
                            if !triangular_word_contains(&admitted_words, p, q) {
                                continue;
                            }
                            let value_count = Self::coulomb_s8_value_count(&pair_desc, p, q);
                            if risk_key(p, q, value_count) != cutoff_key {
                                continue;
                            }
                            let next_entries = actual_promoted_entries + 1;
                            let next_values = actual_promoted_values + value_count;
                            if promotion_fits(next_entries, next_values) {
                                triangular_word_insert(&mut promoted_words, p, q);
                                actual_promoted_entries = next_entries;
                                actual_promoted_values = next_values;
                                actual_promoted_bound += block_energy_bound(p, q);
                            }
                        }
                    }

                    // A large high-risk block can leave a small unusable hole.
                    // Fill it with any lower-risk block that still fits, as the
                    // former sorted greedy loop did after skipping a candidate.
                    // With an accuracy target this is skipped once the target is
                    // met: spending the remaining bytes would buy nothing the
                    // caller asked for.
                    for p in 0..pair_count {
                        for q in 0..=p {
                            if target_met(actual_promoted_bound) {
                                break;
                            }
                            if !triangular_word_contains(&admitted_words, p, q) {
                                continue;
                            }
                            let value_count = Self::coulomb_s8_value_count(&pair_desc, p, q);
                            if risk_key(p, q, value_count) >= cutoff_key {
                                continue;
                            }
                            let next_entries = actual_promoted_entries + 1;
                            let next_values = actual_promoted_values + value_count;
                            if promotion_fits(next_entries, next_values) {
                                triangular_word_insert(&mut promoted_words, p, q);
                                actual_promoted_entries = next_entries;
                                actual_promoted_values = next_values;
                                actual_promoted_bound += block_energy_bound(p, q);
                            }
                        }
                    }
                } else {
                    promoted_words.clone_from(&admitted_words);
                    actual_promoted_entries = hot_entries;
                    actual_promoted_values = hot_values;
                    actual_promoted_bound = admitted_energy_bound;
                }

                exception_entries = actual_promoted_entries;
                exception_values = actual_promoted_values;
                ordinary_entries = hot_entries - exception_entries;
                ordinary_kind = s8_q_index_kind(pair_count, ordinary_entries);
                exception_kind = s8_q_index_kind(pair_count, exception_entries);
                hot_bytes = promoted_layout_bytes(exception_entries, exception_values);
                residual_f32_energy_bound =
                    (admitted_energy_bound - actual_promoted_bound).max(0.0);
            }
        }

        Ok(CoulombS8CachePlan {
            tau,
            byte_budget,
            pair_count,
            fingerprint,
            residual_f32_energy_bound,
            admitted_words,
            promoted_words,
            q_index_kind: ordinary_kind,
            exception_q_index_kind: exception_kind,
            hot_bytes,
            hot_entries,
            promoted_entries: exception_entries,
            cold_quartets: total_entries - hot_entries,
            total_bytes,
            total_entries,
        })
    }

    /// BCSR row prefixes, with every accumulation checked. The prefixes are the
    /// slicing arithmetic the whole replay trusts, so an overflow here has to be
    /// a structured error rather than a wrapped offset.
    fn coulomb_s8_row_prefixes(
        pair_desc: &[CoulombS8PairDesc],
        membership: &[u64],
    ) -> Result<(Box<[usize]>, Box<[usize]>), IntegralError> {
        let mut row_entry_ptr = Vec::with_capacity(pair_desc.len() + 1);
        let mut row_value_ptr = Vec::with_capacity(pair_desc.len() + 1);
        row_entry_ptr.push(0usize);
        row_value_ptr.push(0usize);
        for p in 0..pair_desc.len() {
            let mut entries = row_entry_ptr[p];
            let mut values = row_value_ptr[p];
            for q in 0..=p {
                if triangular_word_contains(membership, p, q) {
                    entries =
                        entries
                            .checked_add(1)
                            .ok_or(IntegralError::CoulombS8SizeOverflow {
                                what: "BCSR entry prefix",
                                value: entries,
                            })?;
                    let count = Self::coulomb_s8_checked_value_count(pair_desc, p, q).ok_or(
                        IntegralError::CoulombS8SizeOverflow {
                            what: "canonical block value count",
                            value: p,
                        },
                    )?;
                    values =
                        values
                            .checked_add(count)
                            .ok_or(IntegralError::CoulombS8SizeOverflow {
                                what: "BCSR value prefix",
                                value: values,
                            })?;
                }
            }
            row_entry_ptr.push(entries);
            row_value_ptr.push(values);
        }
        Ok((
            row_entry_ptr.into_boxed_slice(),
            row_value_ptr.into_boxed_slice(),
        ))
    }

    fn fill_coulomb_s8_values_range(
        &self,
        tau: f64,
        admitted_words: &[u64],
        promoted_words: &[u64],
        components: &[Vec<(usize, usize)>],
        primitive_pairs: Option<&PairStore>,
        task_range: Range<usize>,
        values32: &mut [f32],
        values64: &mut [f64],
    ) -> Result<(CoulombS8RangeCounts, CoulombScreeningStats), IntegralError> {
        let mut write32 = 0usize;
        let mut write64 = 0usize;
        let mut entries32 = 0usize;
        let mut entries64 = 0usize;
        let mut total = 0usize;
        let mut skipped = 0usize;
        let mut scratch = QuartetScratch::default();
        for p in task_range {
            let (i, j) = self.plan.pairs[p];
            let (sa, sb) = (&self.shells[i], &self.shells[j]);
            for (q, &(k, l)) in self.plan.pairs[..=p].iter().enumerate() {
                total += 1;
                if !triangular_word_contains(admitted_words, p, q) {
                    skipped += 1;
                    continue;
                }
                let (sc, sd) = (&self.shells[k], &self.shells[l]);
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
                let rectangular_len = match self.kernel {
                    EriKernel::Coulomb => match primitive_pairs {
                        Some(pairs) => quartet_into_scratch_pair_store(
                            &mut scratch,
                            self.engine,
                            quartet,
                            eff,
                            mats,
                            pairs,
                            p,
                            pairs,
                            q,
                        ),
                        None => quartet_into_scratch(&mut scratch, self.engine, quartet, eff, mats),
                    },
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
                debug_assert_eq!(
                    rectangular_len,
                    self.plan.nfunc[i]
                        * self.plan.nfunc[j]
                        * self.plan.nfunc[k]
                        * self.plan.nfunc[l]
                );
                let promoted = triangular_word_contains(promoted_words, p, q);
                let start32 = write32;
                let start64 = write64;
                for (pair_row, &(a, b)) in components[p].iter().enumerate() {
                    let q_limit = if p == q {
                        pair_row + 1
                    } else {
                        components[q].len()
                    };
                    for &(c, d) in &components[q][..q_limit] {
                        let source = ((a * self.plan.nfunc[j] + b) * self.plan.nfunc[k] + c)
                            * self.plan.nfunc[l]
                            + d;
                        let value = scratch.block[source];
                        if promoted {
                            values64[write64] = value;
                            write64 += 1;
                        } else {
                            // Rust's `f64 as f32` yields infinity on overflow
                            // and never traps. An infinite stored value makes
                            // the relative storage certificate vacuous rather
                            // than loose, so the cast is checked here, once,
                            // at the only place a value enters the f32 band.
                            let narrowed = value as f32;
                            if !narrowed.is_finite() {
                                return Err(IntegralError::CoulombS8NonFiniteStorage {
                                    p,
                                    q,
                                    value,
                                });
                            }
                            values32[write32] = narrowed;
                            write32 += 1;
                        }
                    }
                }
                if promoted {
                    entries64 += 1;
                    let expected = if p == q {
                        components[p].len() * (components[p].len() + 1) / 2
                    } else {
                        components[p].len() * components[q].len()
                    };
                    debug_assert_eq!(write64 - start64, expected);
                } else {
                    entries32 += 1;
                    let expected = if p == q {
                        components[p].len() * (components[p].len() + 1) / 2
                    } else {
                        components[p].len() * components[q].len()
                    };
                    debug_assert_eq!(write32 - start32, expected);
                }
            }
        }
        assert_eq!(write32, values32.len(), "s8 f32 count/fill mismatch");
        assert_eq!(write64, values64.len(), "s8 f64 count/fill mismatch");
        Ok((
            CoulombS8RangeCounts {
                entries32,
                values32: write32,
                entries64,
                values64: write64,
            },
            CoulombScreeningStats {
                shell_pair_products_total: total,
                shell_pair_products_skipped: skipped,
                tau,
            },
        ))
    }

    /// Build the planned cache with count/prefix allocation followed by
    /// parallel disjoint writes directly into final `f32`/optional `f64`
    /// payload slices.
    ///
    /// # Errors
    /// [`IntegralError::CoulombS8IdentityMismatch`] if the plan was not derived
    /// from this builder, this threshold, and these Schwarz bounds;
    /// [`IntegralError::CoulombS8NonFiniteStorage`] if a value does not survive
    /// the `f64 → f32` cast; [`IntegralError::CoulombS8SizeOverflow`] on an
    /// index-space overflow.
    pub fn build_coulomb_s8_cache(
        &self,
        schwarz_bounds: &[f64],
        plan: CoulombS8CachePlan,
        boundaries: &[usize],
    ) -> Result<CoulombS8Cache, IntegralError> {
        self.build_coulomb_s8_cache_impl(schwarz_bounds, plan, boundaries, None)
    }

    /// Build the same cache while reporting completed retained quartets.
    ///
    /// The callback runs on the calling thread, between bounded parallel batches.
    /// Worker-local browser imports and thread-local callbacks are never required.
    /// Counts describe completed cache writes, with zero before the first batch
    /// and `total` after every retained quartet has been written successfully.
    pub fn build_coulomb_s8_cache_with_progress(
        &self,
        schwarz_bounds: &[f64],
        plan: CoulombS8CachePlan,
        boundaries: &[usize],
        mut progress: impl FnMut(usize, usize),
    ) -> Result<CoulombS8Cache, IntegralError> {
        self.build_coulomb_s8_cache_impl(schwarz_bounds, plan, boundaries, Some(&mut progress))
    }

    fn build_coulomb_s8_cache_impl(
        &self,
        schwarz_bounds: &[f64],
        plan: CoulombS8CachePlan,
        boundaries: &[usize],
        mut progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<CoulombS8Cache, IntegralError> {
        // Pair count and packed length are shape, not identity. The full
        // fingerprint pins the basis layout, kernel, engine, threshold and the
        // Schwarz generation the membership decision was actually taken from,
        // so a plan from another geometry with the same pair topology is
        // rejected here rather than consumed silently.
        let fingerprint = self.coulomb_s8_fingerprint(schwarz_bounds, plan.tau)?;
        plan.fingerprint.check(&fingerprint)?;
        assert_eq!(
            plan.pair_count,
            self.plan.pairs.len(),
            "s8 cache plan was derived for another basis"
        );
        assert!(
            boundaries.len() >= 2
                && boundaries[0] == 0
                && boundaries[boundaries.len() - 1] == self.plan.pairs.len()
                && boundaries.windows(2).all(|range| range[0] <= range[1]),
            "s8 cache boundaries must cover canonical pair rows in order"
        );
        assert!(plan.hot_entries > 0, "cannot build an empty s8 cache");

        let pair_desc = self.coulomb_s8_pair_desc()?;
        let mut ordinary_words = plan.admitted_words.clone();
        for (ordinary, promoted) in ordinary_words.iter_mut().zip(&plan.promoted_words) {
            *ordinary &= !*promoted;
        }
        let exception_words = plan.promoted_words.clone();
        let (row_entry_ptr, row_value_ptr) =
            Self::coulomb_s8_row_prefixes(&pair_desc, &ordinary_words)?;
        let (exception_row_entry_ptr, exception_row_value_ptr) = if plan.promoted_entries == 0 {
            (Vec::new().into_boxed_slice(), Vec::new().into_boxed_slice())
        } else {
            Self::coulomb_s8_row_prefixes(&pair_desc, &exception_words)?
        };
        let q_index =
            CoulombS8QIndex::from_membership(plan.q_index_kind, &ordinary_words, pair_desc.len());
        let exception_q_index = if plan.promoted_entries == 0 {
            None
        } else {
            Some(CoulombS8QIndex::from_membership(
                plan.exception_q_index_kind,
                &exception_words,
                pair_desc.len(),
            ))
        };
        let mut values32 = vec![0.0_f32; row_value_ptr[pair_desc.len()]];
        let mut values64 = vec![0.0_f64; exception_row_value_ptr.last().copied().unwrap_or(0)];
        let components = self.coulomb_s8_pair_components();
        // Each canonical shell pair is reused by thousands of quartets. Build
        // its Gaussian products and screened primitive list once, with the
        // identical order and cutoff used by the scalar integral entry.
        let primitive_pairs = if matches!(self.kernel, EriKernel::Coulomb) {
            let mut store = PairStore::default();
            for &(i, j) in &self.plan.pairs {
                let shell = |index: usize| ShellRef {
                    center: self.shells[index].center(),
                    l: self.shells[index].l(),
                    exps: self.shells[index].exponents(),
                    coeffs: &self.plan.eff[index],
                };
                store.push(shell(i), shell(j));
            }
            Some(store)
        } else {
            None
        };

        // Small disjoint row tiles let Rayon balance angular/primitive work,
        // which a fixed triangular partition cannot predict. The caller's
        // boundaries still delimit ownership and cap simultaneous workers.
        let workers = boundaries.len() - 1;
        let tile_rows = self
            .plan
            .pairs
            .len()
            .div_ceil(workers.saturating_mul(128).max(1))
            .clamp(1, 16);
        let mut range_buffers = Vec::new();
        let mut remaining32 = values32.as_mut_slice();
        let mut remaining64 = values64.as_mut_slice();
        let tile_ranges = boundaries.windows(2).flat_map(|rows| {
            (rows[0]..rows[1])
                .step_by(tile_rows)
                .map(move |start| [start, (start + tile_rows).min(rows[1])])
        });
        for rows in tile_ranges {
            let count32 = row_value_ptr[rows[1]] - row_value_ptr[rows[0]];
            let count64 = if exception_row_value_ptr.is_empty() {
                0
            } else {
                exception_row_value_ptr[rows[1]] - exception_row_value_ptr[rows[0]]
            };
            let (range32, tail32) = remaining32.split_at_mut(count32);
            let (range64, tail64) = remaining64.split_at_mut(count64);
            remaining32 = tail32;
            remaining64 = tail64;
            range_buffers.push((rows[0]..rows[1], range32, range64));
        }
        assert!(remaining32.is_empty() && remaining64.is_empty());

        let fill_range = |(task_range, range32, range64)| {
            self.fill_coulomb_s8_values_range(
                plan.tau,
                &plan.admitted_words,
                &plan.promoted_words,
                &components,
                primitive_pairs.as_ref(),
                task_range,
                range32,
                range64,
            )
        };
        let evaluate_batch = |batch: Vec<_>| {
            #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
            {
                use rayon::prelude::*;
                batch.into_par_iter().map(&fill_range).collect::<Vec<_>>()
            }
            #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
            {
                batch.into_iter().map(&fill_range).collect::<Vec<_>>()
            }
        };
        let mut stats = CoulombScreeningStats {
            shell_pair_products_total: 0,
            shell_pair_products_skipped: 0,
            tau: plan.tau,
        };
        let mut written_entries = 0usize;
        if let Some(callback) = progress.as_mut() {
            callback(0, plan.hot_entries);
        }
        let mut pending = range_buffers.into_iter();
        loop {
            let batch = pending.by_ref().take(workers).collect::<Vec<_>>();
            if batch.is_empty() {
                break;
            }
            for range_write in evaluate_batch(batch) {
                let (counts, range_stats) = range_write?;
                written_entries += counts.entries32 + counts.entries64;
                stats.shell_pair_products_total += range_stats.shell_pair_products_total;
                stats.shell_pair_products_skipped += range_stats.shell_pair_products_skipped;
            }
            if let Some(callback) = progress.as_mut() {
                callback(written_entries, plan.hot_entries);
            }
        }
        assert_eq!(
            written_entries, plan.hot_entries,
            "s8 entry count/fill mismatch"
        );

        let cache = CoulombS8Cache {
            pair_desc: std::sync::Arc::clone(&fingerprint.layout.pair_desc),
            fingerprint,
            row_entry_ptr,
            row_value_ptr,
            q_index,
            values32: values32.into_boxed_slice(),
            exception_row_entry_ptr,
            exception_row_value_ptr,
            exception_q_index,
            values64: values64.into_boxed_slice(),
            stats,
        };
        assert_eq!(cache.entry_count(), plan.hot_entries);
        // Every array here is a boxed slice, so logical payload and container
        // capacity coincide and the plan's account is exact for this
        // representation. The budget check is on the *logical* bytes, which is
        // the honest quantity: capacity may only ever be larger.
        assert_eq!(
            cache.logical_bytes(),
            cache.capacity_payload_bytes(),
            "boxed s8 payload must have no capacity slack"
        );
        assert_eq!(
            cache.capacity_payload_bytes(),
            plan.hot_bytes,
            "s8 cache plan/build byte mismatch"
        );
        assert!(
            cache.logical_bytes() <= plan.byte_budget,
            "s8 cache logical payload {} exceeds the {} byte budget",
            cache.logical_bytes(),
            plan.byte_budget
        );
        Ok(cache)
    }
}

#[cfg(test)]
mod s8_prepared_pair_tests {
    use super::*;
    use crate::{Basis, Shell};

    #[test]
    fn s8_prepared_pairs_match_scalar_payload() {
        let basis = Basis::new(vec![
            Shell::new(0, [0.0, 0.0, 0.0], vec![1.4, 0.3], vec![0.6, 0.2]).unwrap(),
            Shell::new(1, [0.2, -0.4, 0.6], vec![1.1, 0.4], vec![0.7, -0.1]).unwrap(),
            Shell::new(2, [-0.8, 0.1, 0.4], vec![1.6, 0.5], vec![0.4, 0.3]).unwrap(),
            Shell::new(3, [0.9, 0.3, -0.4], vec![0.7], vec![0.8]).unwrap(),
        ]);
        let bounds = basis.schwarz_bounds();
        for engine in [Engine::Auto, Engine::OsHgp, Engine::Rys] {
            let builder = EriBuilder::with_engine(&basis, engine);
            let tasks = builder.bra_pairs().len();
            let packed = builder
                .pack_coulomb_density_s8(&vec![0.1; builder.nao * builder.nao])
                .unwrap();
            for extra_bytes in [0, 2048, usize::MAX] {
                let plan = builder
                    .coulomb_s8_cache_plan(
                        &bounds,
                        0.0,
                        usize::MAX,
                        CoulombS8ExceptionPolicy::byte_capped(extra_bytes),
                        Some(&packed),
                    )
                    .unwrap();
                let cache = builder
                    .build_coulomb_s8_cache(&bounds, plan.clone(), &[0, 2, tasks])
                    .unwrap();
                let mut scalar32 = vec![0.0; cache.values32.len()];
                let mut scalar64 = vec![0.0; cache.values64.len()];
                builder
                    .fill_coulomb_s8_values_range(
                        plan.tau,
                        &plan.admitted_words,
                        &plan.promoted_words,
                        &builder.coulomb_s8_pair_components(),
                        None,
                        0..tasks,
                        &mut scalar32,
                        &mut scalar64,
                    )
                    .unwrap();
                assert_eq!(
                    cache
                        .values32
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    scalar32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "f32 {engine:?}"
                );
                assert_eq!(
                    cache
                        .values64
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    scalar64.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "f64 {engine:?}"
                );
            }
        }
    }
}
