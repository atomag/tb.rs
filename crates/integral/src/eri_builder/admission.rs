#[cfg(test)]
use super::{coulomb_cache_bytes, shell_pair_bound, CoulombThresholdSplitPlan};
use super::{select_engine, shell_pair_bounds_len_ok, Engine, EriBuilder, IntegralError};

impl EriBuilder<'_> {
    pub(super) fn validate_coulomb_cache_bounds(
        &self,
        schwarz_bounds: &[f64],
    ) -> Result<(), IntegralError> {
        if !shell_pair_bounds_len_ok(schwarz_bounds, self.shells.len()) {
            return Err(IntegralError::GammaLengthMismatch {
                expected: self.shells.len() * self.shells.len(),
                got: schwarz_bounds.len(),
            });
        }
        Ok(())
    }

    pub(super) fn coulomb_quartet_kernel_cost(&self, p: usize, q: usize) -> u64 {
        let (i, j) = self.plan.pairs[p];
        let (k, l) = self.plan.pairs[q];
        let primitive_work = self.shells[i]
            .n_prim()
            .saturating_mul(self.shells[j].n_prim())
            .saturating_mul(self.shells[k].n_prim())
            .saturating_mul(self.shells[l].n_prim());
        let ne = self.shells[i].l() + self.shells[j].l();
        let nf = self.shells[k].l() + self.shells[l].l();
        let resolved_engine = match self.engine {
            Engine::Auto => select_engine(ne, nf, primitive_work),
            forced => forced,
        };
        let block_ops = match resolved_engine {
            Engine::OsHgp => {
                let bra_addresses = (ne + 1) * (ne + 2) * (ne + 3) / 6;
                let ket_addresses = (nf + 1) * (nf + 2) * (nf + 3) / 6;
                bra_addresses.saturating_mul(ket_addresses)
            }
            Engine::Rys => {
                let cartesian_values = self.shells[i]
                    .n_cart()
                    .saturating_mul(self.shells[j].n_cart())
                    .saturating_mul(self.shells[k].n_cart())
                    .saturating_mul(self.shells[l].n_cart());
                cartesian_values.saturating_mul((ne + nf) / 2 + 1)
            }
            Engine::Auto => unreachable!("automatic ERI engine was resolved"),
        };
        (primitive_work as u128)
            .saturating_mul(block_ops as u128)
            .min(u64::MAX as u128) as u64
    }

    /// Bytes the incore Coulomb cache would occupy for these Schwarz bounds.
    ///
    /// Counting sweep only — no integrals are evaluated. Mirrors PySCF's
    /// incore-vs-direct decision, which sizes `_eri` against `max_memory`
    /// before building it.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if
    /// `schwarz_bounds` is neither `n_shell²` nor `n_shell(n_shell+1)/2` long.
    #[cfg(test)]
    pub fn coulomb_cache_estimate_bytes(
        &self,
        schwarz_bounds: &[f64],
        tau: f64,
    ) -> Result<usize, IntegralError> {
        self.validate_coulomb_cache_bounds(schwarz_bounds)?;
        let counts = self.count_coulomb_cache_range(schwarz_bounds, tau, 0..self.plan.pairs.len());
        Ok(coulomb_cache_bytes(counts))
    }

    /// Derive the adaptive **threshold split** that fits an incore Coulomb store
    /// into `byte_budget`.
    ///
    /// When the full `tau`-screened store exceeds the budget, the surviving
    /// quartets are split by their own Cauchy-Schwarz bound `b = Q_ij·Q_kl` into
    ///
    /// - a **hot** band `b ≥ q_star`, stored once by
    ///   [`EriBuilder::build_coulomb_cache_banded`] and replayed every cycle by
    ///   [`EriBuilder::contract_coulomb_cached_range`], and
    /// - a **cold** band `tau ≤ b < q_star`, re-evaluated every cycle by
    ///   [`EriBuilder::contract_coulomb_screened_banded_range`] with
    ///   `bound_below = q_star`.
    ///
    /// `J = J_hot + J_cold` is the *same* quantity the unsplit path computes:
    /// the split introduces **no approximation beyond the existing `tau`**.
    /// Every quartet that survives `tau` satisfies exactly one of `b ≥ q_star`
    /// and `b < q_star`, and `b` is symmetric under bra↔ket exchange, so a
    /// canonical quartet and both of its ordered appearances always agree on
    /// band membership.
    ///
    /// ## How `q_star` is derived
    ///
    /// The counting sweep visits every canonical surviving quartet
    /// (`ket pair ≤ bra pair`, `b ≥ tau`) and records its bound together with
    /// its **exact byte cost**
    ///
    /// ```text
    ///   n_i·n_j·n_k·n_l · size_of::<f64>() + size_of::<(u32, u32, usize)>()
    /// ```
    ///
    /// — the value block plus that entry's index record, matching
    /// [`CoulombEriCache::len_bytes`] term for term. Shell blocks have wildly
    /// different sizes (`1` for `ssss`, `1296` for `dddd` Cartesian), so a
    /// quartet *count* is not a memory estimate and is never used as one.
    ///
    /// Quartets are then ordered by descending bound and consumed in **tied
    /// groups** (all quartets sharing one exact bound value). Groups are
    /// admitted while the running total stays within `byte_budget`; `q_star` is
    /// the bound of the last admitted group.
    ///
    /// ## Tie rule (deterministic boundary)
    ///
    /// If a tied group would straddle the budget, the **whole group is
    /// excluded** and the scan stops. This is what makes the split a pure
    /// threshold test: hot is `b ≥ q_star` and cold is `b < q_star`, with no
    /// per-quartet membership set to carry alongside it, so the cold sweep can
    /// re-derive membership from the bound alone. Admitting part of a tied group
    /// would need a tiebreaker on quartet identity and a bitmap in the cold
    /// sweep. The cost is at most one group of unused budget.
    ///
    /// The derivation is a deterministic function of `(schwarz_bounds, tau,
    /// byte_budget)` and the basis alone — no constants, no heuristics, no
    /// dependence on iteration or thread order.
    ///
    /// ## Degenerate ends
    ///
    /// - Budget below the smallest single entry ⇒ hot band empty,
    ///   `q_star = f64::INFINITY`; the cold sweep with `bound_below = INFINITY`
    ///   is exactly the ordinary fully-direct screened contraction.
    /// - Budget at or above the full store ⇒ every group admitted and
    ///   `q_star = tau`; the hot band is the full store and the cold band
    ///   `[tau, tau)` is empty.
    ///
    /// # Errors
    /// Returns [`IntegralError::GammaLengthMismatch`] if
    /// `schwarz_bounds` is neither `n_shell²` nor `n_shell(n_shell+1)/2` long.
    #[cfg(test)]
    pub fn coulomb_threshold_split_plan(
        &self,
        schwarz_bounds: &[f64],
        tau: f64,
        byte_budget: usize,
    ) -> Result<CoulombThresholdSplitPlan, IntegralError> {
        self.validate_coulomb_cache_bounds(schwarz_bounds)?;
        let nsh = self.shells.len();
        let entry_bytes = std::mem::size_of::<(u32, u32, usize)>();

        // (bound, exact bytes) for every canonical quartet that survives `tau`.
        let mut quartets: Vec<(f64, usize)> = Vec::new();
        let mut total_bytes = 0usize;
        for (p, &(i, j)) in self.plan.pairs.iter().enumerate() {
            let qij = shell_pair_bound(schwarz_bounds, nsh, i, j);
            for &(k, l) in &self.plan.pairs[..=p] {
                let bound = qij * shell_pair_bound(schwarz_bounds, nsh, k, l);
                if bound < tau {
                    continue;
                }
                let bytes = self.plan.nfunc[i]
                    * self.plan.nfunc[j]
                    * self.plan.nfunc[k]
                    * self.plan.nfunc[l]
                    * std::mem::size_of::<f64>()
                    + entry_bytes;
                total_bytes += bytes;
                quartets.push((bound, bytes));
            }
        }
        let total_entries = quartets.len();

        // Fast path: the whole store fits, so the split degenerates to the full
        // store with `tau` semantics (empty cold band).
        if total_bytes <= byte_budget {
            return Ok(CoulombThresholdSplitPlan {
                tau,
                byte_budget,
                q_star: tau,
                hot_bytes: total_bytes,
                hot_entries: total_entries,
                cold_quartets: 0,
                total_bytes,
                total_entries,
            });
        }

        // Descending by bound. `total_cmp` is a total order on f64, so the sort
        // is deterministic even with equal bounds (ties are then consumed as
        // whole groups, so their internal order never matters).
        quartets.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        let mut q_star = f64::INFINITY;
        let mut hot_bytes = 0usize;
        let mut hot_entries = 0usize;
        let mut cursor = 0usize;
        while cursor < quartets.len() {
            let bound = quartets[cursor].0;
            let mut end = cursor;
            let mut group_bytes = 0usize;
            while end < quartets.len() && quartets[end].0 == bound {
                group_bytes += quartets[end].1;
                end += 1;
            }
            // Tie rule: a straddling group is excluded whole, and the scan stops
            // (every later group has a strictly smaller bound, so admitting one
            // would break the `hot = b ≥ q_star` threshold form).
            if hot_bytes + group_bytes > byte_budget {
                break;
            }
            hot_bytes += group_bytes;
            hot_entries += end - cursor;
            q_star = bound;
            cursor = end;
        }

        Ok(CoulombThresholdSplitPlan {
            tau,
            byte_budget,
            q_star,
            hot_bytes,
            hot_entries,
            cold_quartets: total_entries - hot_entries,
            total_bytes,
            total_entries,
        })
    }
}
