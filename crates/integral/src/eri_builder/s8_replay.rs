use super::{
    quartet_into_scratch, quartet_into_scratch_erf, scatter_4fold, shell_pair_bound,
    triangular_word_contains, CoulombContractSink, CoulombDirectScfStats, CoulombS8Cache,
    CoulombS8PairDesc, CoulombS8QIndex, CoulombScreeningStats, EriBuilder, EriKernel, EriSink,
    IntegralError, QuartetScratch, Range, F32_SUBNORMAL_ETA, F32_UNIT_ROUNDOFF,
};

impl EriBuilder<'_> {
    /// Pack one AO density into the cache's canonical shell-pair ordering.
    pub fn pack_coulomb_density_s8(&self, density: &[f64]) -> Result<Vec<f64>, IntegralError> {
        let expected = self.nao * self.nao;
        if density.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: density.len(),
            });
        }
        let pair_desc = self.coulomb_s8_pair_desc()?;
        let packed_len = Self::coulomb_s8_packed_len(&pair_desc);
        let mut packed = vec![0.0; packed_len];
        for (p, desc) in pair_desc.iter().enumerate() {
            let (i, j) = self.plan.pairs[p];
            let mut cursor = desc.ao_pair_offset;
            if i == j {
                for a in 0..self.plan.nfunc[i] {
                    let mu = self.plan.offs[i] + a;
                    for b in 0..=a {
                        let nu = self.plan.offs[j] + b;
                        packed[cursor] = if mu == nu {
                            density[mu * self.nao + nu]
                        } else {
                            density[mu * self.nao + nu] + density[nu * self.nao + mu]
                        };
                        cursor += 1;
                    }
                }
            } else {
                for a in 0..self.plan.nfunc[i] {
                    let mu = self.plan.offs[i] + a;
                    for b in 0..self.plan.nfunc[j] {
                        let nu = self.plan.offs[j] + b;
                        packed[cursor] = density[mu * self.nao + nu] + density[nu * self.nao + mu];
                        cursor += 1;
                    }
                }
            }
            debug_assert_eq!(cursor, desc.ao_pair_offset + desc.pair_len as usize);
        }
        Ok(packed)
    }

    /// PySCF-compatible density condition per canonical shell pair.
    ///
    /// This translates `ref/pyscf/pyscf/lib/vhf/optimizer.c::CVHFnr_dm_cond`:
    /// for a shell block `(i,j)`, the condition is
    /// `0.5 * max(|D[mu,nu]| + |D[nu,mu]|)`. The symmetrized absolute maximum,
    /// rather than a maximum of the packed sum, remains conservative for a
    /// nonsymmetric input and exactly reduces to `max |D|` for an SCF density.
    pub fn direct_scf_coulomb_density_bounds(
        &self,
        density: &[f64],
    ) -> Result<Vec<f64>, IntegralError> {
        let expected = self.nao * self.nao;
        if density.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: density.len(),
            });
        }
        Ok(self
            .plan
            .pairs
            .iter()
            .map(|&(i, j)| {
                let mut maximum = 0.0_f64;
                for a in 0..self.plan.nfunc[i] {
                    let mu = self.plan.offs[i] + a;
                    for b in 0..self.plan.nfunc[j] {
                        let nu = self.plan.offs[j] + b;
                        maximum = maximum.max(
                            0.5 * (density[mu * self.nao + nu].abs()
                                + density[nu * self.nao + mu].abs()),
                        );
                    }
                }
                maximum
            })
            .collect())
    }

    /// Expand a canonical shell-pair Coulomb vector to a full symmetric AO
    /// matrix. This is the only AO expansion in the s8 replay path.
    pub fn expand_coulomb_s8(&self, packed: &[f64]) -> Result<Vec<f64>, IntegralError> {
        let pair_desc = self.coulomb_s8_pair_desc()?;
        let expected = Self::coulomb_s8_packed_len(&pair_desc);
        if packed.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: packed.len(),
            });
        }
        let mut full = vec![0.0; self.nao * self.nao];
        for (p, desc) in pair_desc.iter().enumerate() {
            let (i, j) = self.plan.pairs[p];
            let mut cursor = desc.ao_pair_offset;
            if i == j {
                for a in 0..self.plan.nfunc[i] {
                    let mu = self.plan.offs[i] + a;
                    for b in 0..=a {
                        let nu = self.plan.offs[j] + b;
                        let value = packed[cursor];
                        full[mu * self.nao + nu] = value;
                        full[nu * self.nao + mu] = value;
                        cursor += 1;
                    }
                }
            } else {
                for a in 0..self.plan.nfunc[i] {
                    let mu = self.plan.offs[i] + a;
                    for b in 0..self.plan.nfunc[j] {
                        let nu = self.plan.offs[j] + b;
                        let value = packed[cursor];
                        full[mu * self.nao + nu] = value;
                        full[nu * self.nao + mu] = value;
                        cursor += 1;
                    }
                }
            }
        }
        Ok(full)
    }

    /// Per-shell-pair `(Q_p, ‖x_p‖₁)` for the storage certificates.
    fn coulomb_s8_bound_factors(
        &self,
        packed_density: &[f64],
        schwarz_bounds: &[f64],
        pair_desc: &[CoulombS8PairDesc],
    ) -> Result<(Vec<f64>, Vec<f64>), IntegralError> {
        let expected = Self::coulomb_s8_packed_len(pair_desc);
        if packed_density.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: packed_density.len(),
            });
        }
        let nsh = self.shells.len();
        let mut bounds = Vec::with_capacity(pair_desc.len());
        let mut density_l1 = Vec::with_capacity(pair_desc.len());
        for (p, desc) in pair_desc.iter().enumerate() {
            let (i, j) = self.plan.pairs[p];
            bounds.push(shell_pair_bound(schwarz_bounds, nsh, i, j));
            density_l1.push(
                packed_density[desc.ao_pair_offset..desc.ao_pair_offset + desc.pair_len as usize]
                    .iter()
                    .map(|value| value.abs())
                    .sum::<f64>(),
            );
        }
        Ok((bounds, density_l1))
    }

    /// Coulomb-energy certificate for a store in which **every** block is held
    /// as `f32`:
    ///
    /// ```text
    ///   |dE_J| <= (u32/2) (sum_I Q_I |x_I|)^2 + (eta32/2) (sum_I |x_I|)^2.
    /// ```
    ///
    /// The name says what it bounds. This function has no cache argument, so it
    /// charges the `f32` model to every block, including promoted `f64` blocks
    /// and the exact direct complement: it stays conservative but does not
    /// tighten as blocks move to `f64`, and an all-`f64` exception store still
    /// reports a positive number. Use
    /// [`Self::coulomb_s8_cached_energy_error_bound`] when a store exists.
    ///
    /// The second term is the subnormal allowance: the relative model
    /// `|ΔV| ≤ u₃₂|V|` only holds for values that round to normal binary32
    /// numbers. Overflow of the `f64 → f32` cast is excluded by construction —
    /// the builder refuses a non-finite narrowing rather than storing infinity.
    ///
    /// Three terms remain outside this bound and are *not* claimed: `f64`
    /// multiply/accumulate error during replay, the cross-worker reduction, and
    /// the ~1 ULP bra–ket asymmetry between the canonical cache path and the
    /// direct ordered quartet path.
    ///
    /// # Errors
    /// [`IntegralError::GammaLengthMismatch`] for a wrong-length array.
    pub fn coulomb_s8_all_f32_storage_energy_bound(
        &self,
        packed_density: &[f64],
        schwarz_bounds: &[f64],
    ) -> Result<f64, IntegralError> {
        self.validate_coulomb_cache_bounds(schwarz_bounds)?;
        let pair_desc = self.coulomb_s8_pair_desc()?;
        let (bounds, density_l1) =
            self.coulomb_s8_bound_factors(packed_density, schwarz_bounds, &pair_desc)?;
        let weighted_l1: f64 = bounds.iter().zip(&density_l1).map(|(&q, &l1)| q * l1).sum();
        let plain_l1: f64 = density_l1.iter().sum();
        Ok(0.5 * F32_UNIT_ROUNDOFF * weighted_l1 * weighted_l1
            + 0.5 * F32_SUBNORMAL_ETA * plain_l1 * plain_l1)
    }

    /// Cache-aware Coulomb-energy certificate: the same model summed **only**
    /// over the blocks a given store actually holds as `f32`.
    ///
    /// ```text
    ///   |dE_J| <= sum_{(p,q) in F32} m_pq/2 (u32 Q_p Q_q + eta32) ‖x_p‖₁ ‖x_q‖₁,
    ///   m_pq = 1 for p == q, 2 otherwise.
    /// ```
    ///
    /// Promoted `f64` blocks and the direct complement contribute nothing, so an
    /// all-`f64` store reports exactly zero. This is both tighter than
    /// [`Self::coulomb_s8_all_f32_storage_energy_bound`] and the number an SCF
    /// acceptance test should use.
    ///
    /// # Errors
    /// [`IntegralError::CoulombS8IdentityMismatch`] if the store is not this
    /// builder's; [`IntegralError::GammaLengthMismatch`] for a wrong-length
    /// array.
    pub fn coulomb_s8_cached_energy_error_bound(
        &self,
        cache: &CoulombS8Cache,
        packed_density: &[f64],
        schwarz_bounds: &[f64],
    ) -> Result<f64, IntegralError> {
        self.validate_coulomb_cache_bounds(schwarz_bounds)?;
        let pair_desc = self.coulomb_s8_pair_desc()?;
        cache.fingerprint.check_layout(&Self::layout_key_from_desc(
            &pair_desc,
            self.kernel,
            self.engine,
        ))?;
        let (bounds, density_l1) =
            self.coulomb_s8_bound_factors(packed_density, schwarz_bounds, &pair_desc)?;
        let mut total = 0.0_f64;
        cache.q_index.for_each_block(&cache.row_entry_ptr, |p, q| {
            let multiplicity = if p == q { 0.5 } else { 1.0 };
            total += multiplicity
                * (F32_UNIT_ROUNDOFF * bounds[p] * bounds[q] + F32_SUBNORMAL_ETA)
                * density_l1[p]
                * density_l1[q];
        });
        Ok(total)
    }

    /// Cache-aware componentwise Coulomb bound, per canonical shell-pair row:
    ///
    /// ```text
    ///   |dJ_I| <= sum_{J : (I,J) in F32} (u32 Q_I Q_J + eta32) ‖x_J‖₁.
    /// ```
    ///
    /// This is the operator-action certificate a convergence test needs, which
    /// the scalar quadratic-form energy bound does not provide: `|dE|` says
    /// nothing about `J(x)`, and hence nothing about the DIIS error vector or
    /// the commutator residual built from it. Entry `p` bounds every AO pair in
    /// canonical shell-pair row `p`.
    ///
    /// # Errors
    /// As [`Self::coulomb_s8_cached_energy_error_bound`].
    pub fn coulomb_s8_cached_packed_j_error_bound(
        &self,
        cache: &CoulombS8Cache,
        packed_density: &[f64],
        schwarz_bounds: &[f64],
    ) -> Result<Vec<f64>, IntegralError> {
        self.validate_coulomb_cache_bounds(schwarz_bounds)?;
        let pair_desc = self.coulomb_s8_pair_desc()?;
        cache.fingerprint.check_layout(&Self::layout_key_from_desc(
            &pair_desc,
            self.kernel,
            self.engine,
        ))?;
        let (bounds, density_l1) =
            self.coulomb_s8_bound_factors(packed_density, schwarz_bounds, &pair_desc)?;
        let mut row_bound = vec![0.0_f64; pair_desc.len()];
        cache.q_index.for_each_block(&cache.row_entry_ptr, |p, q| {
            let term = F32_UNIT_ROUNDOFF * bounds[p] * bounds[q] + F32_SUBNORMAL_ETA;
            // The stored canonical block feeds both `y_p += V x_q` and
            // `y_q += V x_p`, so it perturbs both rows.
            row_bound[p] += term * density_l1[q];
            if p != q {
                row_bound[q] += term * density_l1[p];
            }
        });
        Ok(row_bound)
    }

    fn apply_coulomb_s8_block_f32(
        pair_desc: &[CoulombS8PairDesc],
        p: usize,
        q: usize,
        block: &[f32],
        x: &[f64],
        y: &mut [f64],
    ) {
        let p_desc = pair_desc[p];
        let q_desc = pair_desc[q];
        let mp = p_desc.pair_len as usize;
        let mq = q_desc.pair_len as usize;
        let xp = &x[p_desc.ao_pair_offset..p_desc.ao_pair_offset + mp];
        if p == q {
            let yp = &mut y[p_desc.ao_pair_offset..p_desc.ao_pair_offset + mp];
            let mut cursor = 0usize;
            for row in 0..mp {
                for col in 0..=row {
                    let value = block[cursor] as f64;
                    yp[row] += value * xp[col];
                    if row != col {
                        yp[col] += value * xp[row];
                    }
                    cursor += 1;
                }
            }
        } else {
            let xq = &x[q_desc.ao_pair_offset..q_desc.ao_pair_offset + mq];
            debug_assert!(q_desc.ao_pair_offset + mq <= p_desc.ao_pair_offset);
            let (before_p, at_p) = y.split_at_mut(p_desc.ao_pair_offset);
            let yp = &mut at_p[..mp];
            let yq = &mut before_p[q_desc.ao_pair_offset..q_desc.ao_pair_offset + mq];
            for row in 0..mp {
                for col in 0..mq {
                    let value = block[row * mq + col] as f64;
                    yp[row] += value * xq[col];
                    yq[col] += value * xp[row];
                }
            }
        }
    }

    fn apply_coulomb_s8_block_f64(
        pair_desc: &[CoulombS8PairDesc],
        p: usize,
        q: usize,
        block: &[f64],
        x: &[f64],
        y: &mut [f64],
    ) {
        let p_desc = pair_desc[p];
        let q_desc = pair_desc[q];
        let mp = p_desc.pair_len as usize;
        let mq = q_desc.pair_len as usize;
        let xp = &x[p_desc.ao_pair_offset..p_desc.ao_pair_offset + mp];
        if p == q {
            let yp = &mut y[p_desc.ao_pair_offset..p_desc.ao_pair_offset + mp];
            let mut cursor = 0usize;
            for row in 0..mp {
                for col in 0..=row {
                    let value = block[cursor];
                    yp[row] += value * xp[col];
                    if row != col {
                        yp[col] += value * xp[row];
                    }
                    cursor += 1;
                }
            }
        } else {
            let xq = &x[q_desc.ao_pair_offset..q_desc.ao_pair_offset + mq];
            debug_assert!(q_desc.ao_pair_offset + mq <= p_desc.ao_pair_offset);
            let (before_p, at_p) = y.split_at_mut(p_desc.ao_pair_offset);
            let yp = &mut at_p[..mp];
            let yq = &mut before_p[q_desc.ao_pair_offset..q_desc.ao_pair_offset + mq];
            for row in 0..mp {
                for col in 0..mq {
                    let value = block[row * mq + col];
                    yp[row] += value * xq[col];
                    yq[col] += value * xp[row];
                }
            }
        }
    }

    fn direct_scf_s8_cache_block_retained(
        density_screening: Option<(&[f64], &[f64], f64)>,
        p: usize,
        q: usize,
        stats: &mut CoulombDirectScfStats,
    ) -> bool {
        let Some((pair_bounds, density_bounds, direct_scf_tol)) = density_screening else {
            return true;
        };
        stats.shell_pair_products_total += 1;
        // PySCF ref/pyscf/pyscf/lib/vhf/optimizer.c::
        // CVHFnrs8_vj_prescreen retains the quartet on the strict
        // `4 * Q_ij * Q_kl * dm_cond > direct_scf_tol` test. A canonical cache
        // block applies both (p,q) and (q,p), so retain it when either density
        // source can survive, expressed by the maximum of the two conditions.
        let retained =
            4.0 * pair_bounds[p] * pair_bounds[q] * density_bounds[p].max(density_bounds[q])
                > direct_scf_tol;
        if !retained {
            stats.shell_pair_products_skipped += 1;
        }
        retained
    }

    /// Symmetric blocked SpMV over a BCSR row range. Products, tile sums, and
    /// the returned packed partial are all `f64`.
    pub fn contract_coulomb_s8_cached_rows(
        &self,
        cache: &CoulombS8Cache,
        packed_density: &[f64],
        row_range: Range<usize>,
    ) -> Result<Vec<f64>, IntegralError> {
        self.contract_coulomb_s8_cached_rows_impl(cache, packed_density, None, row_range)
            .map(|(values, _)| values)
    }

    /// Density-screened s8 replay for a direct-SCF density increment.
    ///
    /// The fixed cache membership and its Schwarz `tau` remain unchanged. Only
    /// replay work whose PySCF `CVHFnrs8_vj_prescreen` density-weighted bound is
    /// at or below `direct_scf_tol` is omitted.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] for mismatched density,
    /// Schwarz-bound, or density-condition arrays, and an identity error for a
    /// cache built from different bounds.
    ///
    /// # Panics
    /// Panics if `direct_scf_tol` is negative or non-finite, or `row_range` is
    /// outside the cache.
    pub fn contract_coulomb_s8_cached_rows_direct_scf(
        &self,
        cache: &CoulombS8Cache,
        packed_density: &[f64],
        schwarz_bounds: &[f64],
        density_bounds: &[f64],
        direct_scf_tol: f64,
        row_range: Range<usize>,
    ) -> Result<(Vec<f64>, CoulombDirectScfStats), IntegralError> {
        assert!(
            direct_scf_tol.is_finite() && direct_scf_tol >= 0.0,
            "direct_scf_tol must be finite and non-negative"
        );
        self.validate_coulomb_cache_bounds(schwarz_bounds)?;
        if density_bounds.len() != self.plan.pairs.len() {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.plan.pairs.len(),
                got: density_bounds.len(),
            });
        }
        let cache_tau = f64::from_bits(cache.fingerprint.tau_bits);
        cache
            .fingerprint
            .check(&self.coulomb_s8_fingerprint(schwarz_bounds, cache_tau)?)?;
        let nsh = self.shells.len();
        let pair_bounds = self
            .plan
            .pairs
            .iter()
            .map(|&(i, j)| shell_pair_bound(schwarz_bounds, nsh, i, j))
            .collect::<Vec<_>>();
        self.contract_coulomb_s8_cached_rows_impl(
            cache,
            packed_density,
            Some((&pair_bounds, density_bounds, direct_scf_tol)),
            row_range,
        )
    }

    fn contract_coulomb_s8_cached_rows_impl(
        &self,
        cache: &CoulombS8Cache,
        packed_density: &[f64],
        density_screening: Option<(&[f64], &[f64], f64)>,
        row_range: Range<usize>,
    ) -> Result<(Vec<f64>, CoulombDirectScfStats), IntegralError> {
        // Pair count and packed length alone would accept a same-shaped store
        // from another geometry or kernel; check the layout key instead.
        cache
            .fingerprint
            .check_layout(&self.coulomb_s8_layout_key()?)?;
        assert!(
            row_range.start <= row_range.end && row_range.end <= cache.pair_desc.len(),
            "s8 replay row range outside cache"
        );
        let packed_len = Self::coulomb_s8_packed_len(&cache.pair_desc);
        if packed_density.len() != packed_len {
            return Err(IntegralError::GammaLengthMismatch {
                expected: packed_len,
                got: packed_density.len(),
            });
        }
        let mut out = vec![0.0_f64; packed_len];
        let mut density_stats = CoulombDirectScfStats {
            shell_pair_products_total: 0,
            shell_pair_products_skipped: 0,
            direct_scf_tol: density_screening.map_or(0.0, |screening| screening.2),
        };

        let mut value_cursor = cache.row_value_ptr[row_range.start];
        for p in row_range.clone() {
            match &cache.q_index {
                CoulombS8QIndex::U16(q_index) => {
                    for &q in &q_index[cache.row_entry_ptr[p]..cache.row_entry_ptr[p + 1]] {
                        let q = q as usize;
                        let len = Self::coulomb_s8_value_count(&cache.pair_desc, p, q);
                        if Self::direct_scf_s8_cache_block_retained(
                            density_screening,
                            p,
                            q,
                            &mut density_stats,
                        ) {
                            Self::apply_coulomb_s8_block_f32(
                                &cache.pair_desc,
                                p,
                                q,
                                &cache.values32[value_cursor..value_cursor + len],
                                packed_density,
                                &mut out,
                            );
                        }
                        value_cursor += len;
                    }
                }
                CoulombS8QIndex::U32(q_index) => {
                    for &q in &q_index[cache.row_entry_ptr[p]..cache.row_entry_ptr[p + 1]] {
                        let q = q as usize;
                        let len = Self::coulomb_s8_value_count(&cache.pair_desc, p, q);
                        if Self::direct_scf_s8_cache_block_retained(
                            density_screening,
                            p,
                            q,
                            &mut density_stats,
                        ) {
                            Self::apply_coulomb_s8_block_f32(
                                &cache.pair_desc,
                                p,
                                q,
                                &cache.values32[value_cursor..value_cursor + len],
                                packed_density,
                                &mut out,
                            );
                        }
                        value_cursor += len;
                    }
                }
                CoulombS8QIndex::TriangularBitset(words) => {
                    for q in 0..=p {
                        if !triangular_word_contains(words, p, q) {
                            continue;
                        }
                        let len = Self::coulomb_s8_value_count(&cache.pair_desc, p, q);
                        if Self::direct_scf_s8_cache_block_retained(
                            density_screening,
                            p,
                            q,
                            &mut density_stats,
                        ) {
                            Self::apply_coulomb_s8_block_f32(
                                &cache.pair_desc,
                                p,
                                q,
                                &cache.values32[value_cursor..value_cursor + len],
                                packed_density,
                                &mut out,
                            );
                        }
                        value_cursor += len;
                    }
                }
            }
        }
        debug_assert_eq!(value_cursor, cache.row_value_ptr[row_range.end]);

        if let Some(exception_q_index) = &cache.exception_q_index {
            let mut value_cursor = cache.exception_row_value_ptr[row_range.start];
            for p in row_range.clone() {
                match exception_q_index {
                    CoulombS8QIndex::U16(q_index) => {
                        for &q in &q_index
                            [cache.exception_row_entry_ptr[p]..cache.exception_row_entry_ptr[p + 1]]
                        {
                            let q = q as usize;
                            let len = Self::coulomb_s8_value_count(&cache.pair_desc, p, q);
                            if Self::direct_scf_s8_cache_block_retained(
                                density_screening,
                                p,
                                q,
                                &mut density_stats,
                            ) {
                                Self::apply_coulomb_s8_block_f64(
                                    &cache.pair_desc,
                                    p,
                                    q,
                                    &cache.values64[value_cursor..value_cursor + len],
                                    packed_density,
                                    &mut out,
                                );
                            }
                            value_cursor += len;
                        }
                    }
                    CoulombS8QIndex::U32(q_index) => {
                        for &q in &q_index
                            [cache.exception_row_entry_ptr[p]..cache.exception_row_entry_ptr[p + 1]]
                        {
                            let q = q as usize;
                            let len = Self::coulomb_s8_value_count(&cache.pair_desc, p, q);
                            if Self::direct_scf_s8_cache_block_retained(
                                density_screening,
                                p,
                                q,
                                &mut density_stats,
                            ) {
                                Self::apply_coulomb_s8_block_f64(
                                    &cache.pair_desc,
                                    p,
                                    q,
                                    &cache.values64[value_cursor..value_cursor + len],
                                    packed_density,
                                    &mut out,
                                );
                            }
                            value_cursor += len;
                        }
                    }
                    CoulombS8QIndex::TriangularBitset(words) => {
                        for q in 0..=p {
                            if !triangular_word_contains(words, p, q) {
                                continue;
                            }
                            let len = Self::coulomb_s8_value_count(&cache.pair_desc, p, q);
                            if Self::direct_scf_s8_cache_block_retained(
                                density_screening,
                                p,
                                q,
                                &mut density_stats,
                            ) {
                                Self::apply_coulomb_s8_block_f64(
                                    &cache.pair_desc,
                                    p,
                                    q,
                                    &cache.values64[value_cursor..value_cursor + len],
                                    packed_density,
                                    &mut out,
                                );
                            }
                            value_cursor += len;
                        }
                    }
                }
            }
            debug_assert_eq!(value_cursor, cache.exception_row_value_ptr[row_range.end]);
        }
        Ok((out, density_stats))
    }

    fn run_bra_pair_screened_excluding_s8_cache<S: EriSink>(
        &self,
        p: usize,
        i: usize,
        j: usize,
        schwarz_bounds: &[f64],
        tau: f64,
        cache: &CoulombS8Cache,
        density_screening: Option<(&[f64], f64)>,
        sink: &mut S,
    ) -> (usize, usize, usize, usize) {
        let nsh = self.shells.len();
        let (sa, sb) = (&self.shells[i], &self.shells[j]);
        let qij = shell_pair_bound(schwarz_bounds, nsh, i, j);
        let mut total = 0usize;
        let mut skipped = 0usize;
        let mut density_total = 0usize;
        let mut density_skipped = 0usize;
        let mut scratch = QuartetScratch::default();
        for (q, &(k, l)) in self.plan.pairs.iter().enumerate() {
            total += 1;
            let quartet_bound = qij * shell_pair_bound(schwarz_bounds, nsh, k, l);
            if quartet_bound < tau || cache.explicitly_admits(p, q) {
                skipped += 1;
                continue;
            }
            if let Some((density_bounds, direct_scf_tol)) = density_screening {
                density_total += 1;
                // The cold complement is ordered by output bra pair, so this
                // quartet only contracts the q density block into p. This is
                // the directional form of PySCF
                // ref/pyscf/pyscf/lib/vhf/optimizer.c::
                // CVHFnrs8_vj_prescreen's strict density-weighted test.
                if 4.0 * quartet_bound * density_bounds[q] <= direct_scf_tol {
                    density_skipped += 1;
                    continue;
                }
            }
            let quartet = [sa, sb, &self.shells[k], &self.shells[l]];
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
            scatter_4fold(
                sink,
                [i, j, k, l],
                &self.plan.offs,
                [
                    self.plan.nfunc[i],
                    self.plan.nfunc[j],
                    self.plan.nfunc[k],
                    self.plan.nfunc[l],
                ],
                &scratch.block[..len],
            );
        }
        (total, skipped, density_total, density_skipped)
    }

    /// Deterministically cost-balance the direct complement of an s8 hot
    /// cache. The cache's own q membership is the exact exclusion oracle.
    pub fn coulomb_screened_excluding_s8_cache_task_bins(
        &self,
        schwarz_bounds: &[f64],
        tau: f64,
        cache: &CoulombS8Cache,
        workers: usize,
    ) -> Result<Vec<Vec<usize>>, IntegralError> {
        cache
            .fingerprint
            .check(&self.coulomb_s8_fingerprint(schwarz_bounds, tau)?)?;
        let worker_count = workers.max(1).min(self.plan.pairs.len().max(1));
        let nsh = self.shells.len();
        let mut tasks = Vec::with_capacity(self.plan.pairs.len());
        for (p, &(i, j)) in self.plan.pairs.iter().enumerate() {
            let qij = shell_pair_bound(schwarz_bounds, nsh, i, j);
            let mut cost = 0_u128;
            for (q, &(k, l)) in self.plan.pairs.iter().enumerate() {
                if qij * shell_pair_bound(schwarz_bounds, nsh, k, l) < tau
                    || cache.explicitly_admits(p, q)
                {
                    continue;
                }
                cost = cost.saturating_add(self.coulomb_quartet_kernel_cost(p, q) as u128);
            }
            tasks.push((p, cost));
        }
        tasks.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut bins = vec![Vec::new(); worker_count];
        let mut loads = vec![0_u128; worker_count];
        for (task, cost) in tasks {
            let worker = (0..worker_count)
                .min_by_key(|&worker| (loads[worker], worker))
                .expect("at least one s8 cold worker");
            bins[worker].push(task);
            loads[worker] = loads[worker].saturating_add(cost);
        }
        for bin in &mut bins {
            bin.sort_unstable();
        }
        Ok(bins)
    }

    /// Contract the direct complement of an s8 hot cache for explicit
    /// canonical bra-pair tasks.
    pub fn contract_coulomb_screened_excluding_s8_cache_tasks(
        &self,
        density: &[f64],
        schwarz_bounds: &[f64],
        tau: f64,
        cache: &CoulombS8Cache,
        tasks: &[usize],
    ) -> Result<(Vec<f64>, CoulombScreeningStats), IntegralError> {
        self.contract_coulomb_screened_excluding_s8_cache_tasks_impl(
            density,
            schwarz_bounds,
            tau,
            cache,
            None,
            tasks,
        )
        .map(|(values, static_stats, _)| (values, static_stats))
    }

    /// Density-screened direct complement of an s8 hot cache.
    ///
    /// Task bins and fixed Schwarz/cache membership are unchanged; the extra
    /// bound only skips an ordered cold quartet when its source delta-density
    /// shell block cannot exceed `direct_scf_tol`.
    ///
    /// # Errors
    /// As [`Self::contract_coulomb_screened_excluding_s8_cache_tasks`], plus a
    /// density-condition length mismatch.
    ///
    /// # Panics
    /// Panics if `direct_scf_tol` is negative or non-finite.
    pub fn contract_coulomb_screened_excluding_s8_cache_direct_scf_tasks(
        &self,
        density: &[f64],
        schwarz_bounds: &[f64],
        tau: f64,
        cache: &CoulombS8Cache,
        density_bounds: &[f64],
        direct_scf_tol: f64,
        tasks: &[usize],
    ) -> Result<(Vec<f64>, CoulombScreeningStats, CoulombDirectScfStats), IntegralError> {
        assert!(
            direct_scf_tol.is_finite() && direct_scf_tol >= 0.0,
            "direct_scf_tol must be finite and non-negative"
        );
        if density_bounds.len() != self.plan.pairs.len() {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.plan.pairs.len(),
                got: density_bounds.len(),
            });
        }
        self.contract_coulomb_screened_excluding_s8_cache_tasks_impl(
            density,
            schwarz_bounds,
            tau,
            cache,
            Some((density_bounds, direct_scf_tol)),
            tasks,
        )
    }

    fn contract_coulomb_screened_excluding_s8_cache_tasks_impl(
        &self,
        density: &[f64],
        schwarz_bounds: &[f64],
        tau: f64,
        cache: &CoulombS8Cache,
        density_screening: Option<(&[f64], f64)>,
        tasks: &[usize],
    ) -> Result<(Vec<f64>, CoulombScreeningStats, CoulombDirectScfStats), IntegralError> {
        let expected_density = self.nao * self.nao;
        if density.len() != expected_density {
            return Err(IntegralError::GammaLengthMismatch {
                expected: expected_density,
                got: density.len(),
            });
        }
        cache
            .fingerprint
            .check(&self.coulomb_s8_fingerprint(schwarz_bounds, tau)?)?;
        assert!(
            tasks.iter().all(|&task| task < self.plan.pairs.len()),
            "screened Coulomb task list contains an out-of-range pair"
        );
        let mut out = vec![0.0; expected_density];
        let mut sink = CoulombContractSink {
            nao: self.nao,
            density,
            out: &mut out,
        };
        let mut total = 0usize;
        let mut skipped = 0usize;
        let mut density_total = 0usize;
        let mut density_skipped = 0usize;
        for &p in tasks {
            let (i, j) = self.plan.pairs[p];
            let stats = self.run_bra_pair_screened_excluding_s8_cache(
                p,
                i,
                j,
                schwarz_bounds,
                tau,
                cache,
                density_screening,
                &mut sink,
            );
            total += stats.0;
            skipped += stats.1;
            density_total += stats.2;
            density_skipped += stats.3;
        }
        Ok((
            out,
            CoulombScreeningStats {
                shell_pair_products_total: total,
                shell_pair_products_skipped: skipped,
                tau,
            },
            CoulombDirectScfStats {
                shell_pair_products_total: density_total,
                shell_pair_products_skipped: density_skipped,
                direct_scf_tol: density_screening.map_or(0.0, |screening| screening.1),
            },
        ))
    }
}
