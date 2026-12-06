//! Fixed-density exact-exchange energy Hessian, contracted shell by shell.
use super::*;
use crate::integrals::{canonical_shell_pairs, PERMS8};

impl Basis {
    /// Fixed-density second derivative of factor*sum_s D_s[i,k]D_s[j,l](ij|kl).
    /// Weights select full Coulomb and erf(omega*r)/r. Coefficient arrays
    /// are shell-local and are discarded after each differentiated quartet.
    pub fn rsh_exchange_hess_contract(
        &self,
        densities: &[&[f64]],
        weights: [f64; 2],
        omega: f64,
        factor: f64,
        requested_workers: usize,
        budget: usize,
    ) -> Result<HessianContract, IntegralError> {
        let pairs: Vec<_> = densities.iter().map(|&d| (d, d)).collect();
        self.rsh_bilinear_hessian(&pairs, weights, omega, factor, requested_workers, budget)
    }

    /// Contract symmetric density products with the exchange integral Hessian.
    /// For different factors, supply both orders with half weight.
    pub fn rsh_bilinear_hessian(
        &self,
        densities: &[(&[f64], &[f64])],
        weights: [f64; 2],
        omega: f64,
        factor: f64,
        requested_workers: usize,
        budget: usize,
    ) -> Result<HessianContract, IntegralError> {
        self.check_hess_l()?;
        let bad = |what| IntegralError::CoulombS8IdentityMismatch { what };
        if densities.is_empty()
            || requested_workers == 0
            || !factor.is_finite()
            || !omega.is_finite()
            || omega <= 0.0
            || weights.iter().any(|x| !x.is_finite())
        {
            return Err(bad("invalid exchange Hessian parameters"));
        }
        let n = self.nao();
        for d in densities.iter().flat_map(|&(a, b)| [a, b]) {
            self.validate_hess_density(d)?;
            if d.iter().any(|x| !x.is_finite()) {
                return Err(bad("nonfinite exchange Hessian density"));
            }
            for i in 0..n {
                for j in 0..i {
                    if (d[i * n + j] - d[j * n + i]).abs() > 1e-12 * (1.0 + d[i * n + j].abs()) {
                        return Err(bad("exchange Hessian requires symmetric densities"));
                    }
                }
            }
        }
        let shells = self.shells();
        let atoms = self.shell_atom();
        let offsets = self.offsets();
        let pairs = canonical_shell_pairs(shells.len());
        let na = self.atoms().len();
        let maximum = shells.iter().map(|s| n_cart(s.l() + 2)).max().unwrap_or(1);
        let scratch = maximum
            .checked_pow(4)
            .and_then(|n| n.checked_mul(56 * 8))
            .and_then(|v| v.checked_add(na.checked_mul(na)?.checked_mul(9 * 8)?))
            .ok_or_else(|| bad("exchange Hessian work overflow"))?;
        if scratch > budget {
            return Err(bad("exchange Hessian exceeds worker memory budget"));
        }
        let workers = requested_workers
            .min(rayon::current_num_threads())
            .min(pairs.len().max(1))
            .min(budget / scratch.max(1))
            .max(1);
        let run = |worker: usize| {
            let mut out = HessianContract::zeros(na);
            for p in (worker..pairs.len()).step_by(workers) {
                let (i, j) = pairs[p];
                for &(k, l) in &pairs[..=p] {
                    let ids = [i, j, k, l];
                    let owners = ids.map(|s| atoms[s]);
                    if owners.iter().all(|&a| a == owners[0]) {
                        continue;
                    }
                    let s = ids.map(|i| &shells[i]);
                    let dims = s.map(|x| x.n_cart());
                    let mut seen = Vec::with_capacity(8);
                    let mut multiplicities = [0.0; 2];
                    for perm in PERMS8 {
                        let tuple = perm.map(|v| ids[v]);
                        if seen.contains(&tuple) {
                            continue;
                        }
                        seen.push(tuple);
                        let crossed = usize::from(perm[0] % 2 != perm[2] % 2);
                        multiplicities[crossed] += 1.0;
                    }
                    let mut gamma = vec![0.0; dims.iter().product()];
                    for &(left, right) in densities {
                        let ac = cart_density(left, n, [offsets[i], offsets[k]], s[0], s[2]);
                        let bd = cart_density(right, n, [offsets[j], offsets[l]], s[1], s[3]);
                        let ad = cart_density(left, n, [offsets[i], offsets[l]], s[0], s[3]);
                        let bc = cart_density(right, n, [offsets[j], offsets[k]], s[1], s[2]);
                        for a in 0..dims[0] {
                            for b in 0..dims[1] {
                                for c in 0..dims[2] {
                                    for d in 0..dims[3] {
                                        gamma[((a * dims[1] + b) * dims[2] + c) * dims[3] + d] +=
                                            factor
                                                * (multiplicities[0]
                                                    * ac[a * dims[2] + c]
                                                    * bd[b * dims[3] + d]
                                                    + multiplicities[1]
                                                        * ad[a * dims[3] + d]
                                                        * bc[b * dims[2] + c]);
                                    }
                                }
                            }
                        }
                    }
                    if gamma.iter().all(|&v| v == 0.0) {
                        continue;
                    }
                    for (weight, kernel) in [
                        (weights[0], EriKernel::Coulomb),
                        (weights[1], EriKernel::Erf { omega }),
                    ] {
                        if weight == 0.0 {
                            continue;
                        }
                        let block = quartet_hess_contract_kernel(s, &[0, 1, 2, 3], &gamma, kernel);
                        for a in 0..4 {
                            for b in 0..4 {
                                for x in 0..3 {
                                    for y in 0..3 {
                                        out.add(
                                            [owners[a], owners[b]],
                                            [x, y],
                                            weight * block[hess_block_index(4, a, b, x, y)],
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            out
        };
        let parts: Vec<_> = (0..workers).into_par_iter().map(run).collect();
        let mut out = HessianContract::zeros(na);
        for part in parts {
            out.add_assign(&part);
        }
        if out.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(bad("nonfinite exchange Hessian"));
        }
        Ok(out)
    }
}
