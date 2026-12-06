//! Tensor-free exact exchange over the builder's selected two-electron kernel.

use super::{
    quartet_into_scratch, quartet_into_scratch_erf, scatter_4fold, shell_pair_bound,
    shell_pair_bounds_len_ok, EriKernel, QuartetScratch,
};
use super::{EriBuilder, EriSink};
use crate::IntegralError;
use std::ops::Range;

/// Omitted-integral bound excludes floating-point accumulation error.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExchangeScreeningStats {
    pub shell_quartets: usize,
    pub evaluated_quartets: usize,
    pub omitted_quartets: usize,
    pub matrix_error_bound: f64,
}

impl EriBuilder<'_> {
    /// Screen a disjoint range of canonical bra pairs. The caller reduces the
    /// returned matrices in a fixed order. Full and long-range kernels share
    /// the full-Coulomb Schwarz bound, valid for both positive operators.
    ///
    /// Each omitted AO contraction term is at most tolerance/nao^2. Thus a
    /// complete matrix entry loses at most tolerance. The returned (usually
    /// tighter) bound sums shell contributions for every affected output block.
    pub fn contract_exchange_screened_range(
        &self,
        densities: &[f64],
        nset: usize,
        bounds: &[f64],
        tolerance: f64,
        range: Range<usize>,
    ) -> Result<(Vec<f64>, ExchangeScreeningStats), IntegralError> {
        let expected = self
            .nao
            .checked_mul(self.nao)
            .and_then(|n| n.checked_mul(nset))
            .ok_or(IntegralError::CoulombS8SizeOverflow {
                what: "screened exchange batch",
                value: self.nao,
            })?;
        if densities.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: densities.len(),
            });
        }
        let nsh = self.shells.len();
        if !shell_pair_bounds_len_ok(bounds, nsh) {
            return Err(IntegralError::GammaLengthMismatch {
                expected: nsh * nsh,
                got: bounds.len(),
            });
        }
        assert!(tolerance.is_finite() && tolerance >= 0.0);
        assert!(range.start <= range.end && range.end <= self.plan.pairs.len());
        let mut output = vec![0.0; expected];
        let mut stats = ExchangeScreeningStats::default();
        if nset == 0 {
            return Ok((output, stats));
        }
        // Maximum absolute density over each ordered shell pair and all spins.
        // Absolute values make the same screen valid for indefinite delta D.
        let mut dmax = vec![0.0_f64; nsh * nsh];
        for a in 0..nsh {
            for b in 0..nsh {
                let mut maximum = 0.0_f64;
                for mu in self.plan.offs[a]..self.plan.offs[a] + self.plan.nfunc[a] {
                    for nu in self.plan.offs[b]..self.plan.offs[b] + self.plan.nfunc[b] {
                        for &d in
                            &densities[(mu * self.nao + nu) * nset..(mu * self.nao + nu + 1) * nset]
                        {
                            maximum = maximum.max(d.abs());
                        }
                    }
                }
                dmax[a * nsh + b] = maximum;
            }
        }
        let per_term = tolerance / (self.nao * self.nao).max(1) as f64;
        let mut omitted = vec![0.0; nsh * nsh];
        let mut sink = ExchangeSink {
            nao: self.nao,
            nset,
            densities,
            out: &mut output,
        };
        let mut scratch = QuartetScratch::default();
        for &(i, j) in &self.plan.pairs[range] {
            let qij = shell_pair_bound(bounds, nsh, i, j);
            for &(k, l) in &self.plan.pairs {
                stats.shell_quartets += 1;
                let q = qij * shell_pair_bound(bounds, nsh, k, l);
                let d = dmax[j * nsh + l]
                    .max(dmax[i * nsh + l])
                    .max(dmax[j * nsh + k])
                    .max(dmax[i * nsh + k]);
                if d == 0.0 || (tolerance > 0.0 && q * d < per_term) {
                    stats.omitted_quartets += 1;
                    // Includes the same four permutation classes as scatter_4fold.
                    let mut add = |a: usize, b: usize, c: usize, e: usize| {
                        omitted[a * nsh + b] += q
                            * dmax[c * nsh + e]
                            * (self.plan.nfunc[c] * self.plan.nfunc[e]) as f64;
                    };
                    add(i, k, j, l);
                    if i != j {
                        add(j, k, i, l);
                    }
                    if k != l {
                        add(i, l, j, k);
                    }
                    if i != j && k != l {
                        add(j, l, i, k);
                    }
                    continue;
                }
                stats.evaluated_quartets += 1;
                let quartet = [
                    &self.shells[i],
                    &self.shells[j],
                    &self.shells[k],
                    &self.shells[l],
                ];
                let eff = [
                    self.plan.eff[i].as_slice(),
                    self.plan.eff[j].as_slice(),
                    self.plan.eff[k].as_slice(),
                    self.plan.eff[l].as_slice(),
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
                    &mut sink,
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
        }
        stats.matrix_error_bound = omitted.into_iter().fold(0.0_f64, f64::max) * (1.0 + 1.0e-12);
        Ok((output, stats))
    }

    /// Contract `K[mu,lambda,s] = sum(nu,sigma) (mu nu|lambda sigma) D[nu,sigma,s]`.
    ///
    /// Input and output use AO-major, interleaved-set storage:
    /// `(mu * nao + nu) * nset + set`. Densities carry their supplied
    /// occupations; this routine applies no spin factors or exchange sign.
    /// Coulomb and erf kernels use the same complete fourfold scatter. The
    /// working set is the output matrices plus one reusable shell-quartet
    /// scratch buffer. No dense four-index tensor or integral screening is used.
    pub fn contract_exchange_batch(
        &self,
        densities: &[f64],
        nset: usize,
    ) -> Result<Vec<f64>, IntegralError> {
        let expected = self
            .nao
            .checked_mul(self.nao)
            .and_then(|plane| plane.checked_mul(nset))
            .ok_or(IntegralError::CoulombS8SizeOverflow {
                what: "exchange matrix batch",
                value: self.nao,
            })?;
        if densities.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: densities.len(),
            });
        }
        let mut out = vec![0.0; expected];
        if nset == 0 {
            return Ok(out);
        }
        let mut sink = ExchangeSink {
            nao: self.nao,
            nset,
            densities,
            out: &mut out,
        };
        for &(i, j) in &self.plan.pairs {
            self.run_bra_pair(i, j, &mut sink);
        }
        Ok(out)
    }
}

struct ExchangeSink<'a> {
    nao: usize,
    nset: usize,
    densities: &'a [f64],
    out: &'a mut [f64],
}

impl EriSink for ExchangeSink<'_> {
    #[inline]
    fn put(&mut self, mu: usize, nu: usize, la: usize, sg: usize, value: f64) {
        let input = (nu * self.nao + sg) * self.nset;
        let output = (mu * self.nao + la) * self.nset;
        let density = &self.densities[input..input + self.nset];
        let target = &mut self.out[output..output + self.nset];
        for (k, &d) in target.iter_mut().zip(density) {
            *k += value * d;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Basis, EriKernel, Shell};

    #[test]
    fn exchange_matches_dense_contraction_for_both_kernels_and_two_sets() {
        let basis = Basis::new(vec![
            Shell::new(0, [0.0; 3], vec![0.8], vec![1.0]).unwrap(),
            Shell::new_spherical(1, [0.2, 0.0, 1.4], vec![0.6], vec![1.0]).unwrap(),
        ]);
        let n = basis.nao();
        let density: Vec<_> = (0..n * n * 2).map(|i| (i as f64 * 0.17).sin()).collect();
        for kernel in [EriKernel::Coulomb, EriKernel::Erf { omega: 0.3 }] {
            let eri = basis.eri_kernel(kernel);
            let actual = EriBuilder::new(&basis)
                .kernel(kernel)
                .contract_exchange_batch(&density, 2)
                .unwrap();
            for mu in 0..n {
                for la in 0..n {
                    for set in 0..2 {
                        let mut expected = 0.0;
                        for nu in 0..n {
                            for sg in 0..n {
                                expected += eri[((mu * n + nu) * n + la) * n + sg]
                                    * density[(nu * n + sg) * 2 + set];
                            }
                        }
                        assert!((actual[(mu * n + la) * 2 + set] - expected).abs() < 2.0e-12);
                    }
                }
            }
        }
    }
}
