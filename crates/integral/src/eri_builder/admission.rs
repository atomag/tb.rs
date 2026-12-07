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
}
