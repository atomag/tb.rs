//! Eightfold exchange integrals and density-independent storage.
use super::{EriBuilder, QuartetScratch, PERMS8};
use crate::engine::rys::{pair_into, PreparedPair};
use crate::integrals::{
    contract_quartet_cached_into, quartet_into_scratch_erf, quartet_into_scratch_erfc,
    shell_pair_bound,
};
use crate::time::Instant;
use crate::{Basis, EriKernel, IntegralError};
use std::ops::Range;

#[derive(Debug, Clone, Copy, Default)]
pub struct ExchangeWork {
    pub unique_quartets: usize,
    pub evaluated_quartets: usize,
    pub omitted_quartets: usize,
    pub primitive_quartets: usize,
    pub primitive_seconds: f64,
    pub transform_seconds: f64,
    pub screening_seconds: f64,
    pub contraction_seconds: f64,
    pub matrix_error_bound: f64,
}
impl ExchangeWork {
    pub fn add(&mut self, b: Self) {
        self.unique_quartets += b.unique_quartets;
        self.evaluated_quartets += b.evaluated_quartets;
        self.omitted_quartets += b.omitted_quartets;
        self.primitive_quartets += b.primitive_quartets;
        self.primitive_seconds += b.primitive_seconds;
        self.transform_seconds += b.transform_seconds;
        self.screening_seconds += b.screening_seconds;
        self.contraction_seconds += b.contraction_seconds;
        self.matrix_error_bound += b.matrix_error_bound;
    }
}
fn invalid(what: &'static str) -> IntegralError {
    IntegralError::CoulombS8IdentityMismatch { what }
}
fn triangle(n: usize) -> Result<usize, IntegralError> {
    n.checked_add(1)
        .and_then(|m| n.checked_mul(m))
        .map(|m| m / 2)
        .ok_or(IntegralError::CoulombS8SizeOverflow {
            what: "exchange triangle",
            value: n,
        })
}
#[inline]
fn pair(a: usize, b: usize) -> usize {
    let (i, j) = if a >= b { (a, b) } else { (b, a) };
    i * (i + 1) / 2 + j
}

/// Owns its immutable basis, so prepared products cannot outlive or drift from geometry.
#[derive(Debug)]
pub struct ExchangeIntegralPlan {
    basis: Basis,
    products: Vec<Vec<PreparedPair>>,
    bounds: Vec<f64>,
}
impl ExchangeIntegralPlan {
    pub fn new(basis: Basis) -> Self {
        let builder = EriBuilder::new(&basis);
        let products = builder
            .plan
            .pairs
            .iter()
            .map(|&(i, j)| {
                let mut out = Vec::new();
                for (a, &ca) in builder.plan.eff[i].iter().enumerate() {
                    for (b, &cb) in builder.plan.eff[j].iter().enumerate() {
                        let p = PreparedPair::new(
                            builder.shells[i].prim(a),
                            builder.shells[j].prim(b),
                            ca * cb,
                        );
                        if !p.is_zero() {
                            out.push(p);
                        }
                    }
                }
                out
            })
            .collect();
        let bounds = basis.schwarz_bounds();
        Self {
            basis,
            products,
            bounds,
        }
    }
    pub fn basis(&self) -> &Basis {
        &self.basis
    }
    pub fn pair_count(&self) -> usize {
        self.products.len()
    }
    pub fn pair_work_bytes(&self) -> usize {
        self.products
            .iter()
            .map(|v| v.capacity() * std::mem::size_of::<PreparedPair>())
            .sum::<usize>()
            + self.bounds.capacity() * 8
    }
    pub fn packed_bytes(nao: usize) -> Result<usize, IntegralError> {
        triangle(triangle(nao)?)?
            .checked_mul(16)
            .ok_or(IntegralError::CoulombS8SizeOverflow {
                what: "two exchange kernels",
                value: nao,
            })
    }
    /// Evaluate a canonical shell pair product, optionally recording stage times.
    fn block(
        &self,
        p: usize,
        q: usize,
        kernel: EriKernel,
        prepared: bool,
        scratch: &mut QuartetScratch,
        work: &mut ExchangeWork,
        profile: bool,
    ) -> usize {
        let builder = EriBuilder::new(&self.basis);
        let (i, j) = builder.plan.pairs[p];
        let (k, l) = builder.plan.pairs[q];
        let s = [
            &builder.shells[i],
            &builder.shells[j],
            &builder.shells[k],
            &builder.shells[l],
        ];
        let eff = [
            builder.plan.eff[i].as_slice(),
            builder.plan.eff[j].as_slice(),
            builder.plan.eff[k].as_slice(),
            builder.plan.eff[l].as_slice(),
        ];
        let mats = [
            builder.plan.c2s[i].as_deref(),
            builder.plan.c2s[j].as_deref(),
            builder.plan.c2s[k].as_deref(),
            builder.plan.c2s[l].as_deref(),
        ];
        work.primitive_quartets += self.products[p].len() * self.products[q].len();
        let mark = profile.then(Instant::now);
        if prepared && !matches!(kernel, EriKernel::Erfc { .. }) {
            let dims = [s[0].n_cart(), s[1].n_cart(), s[2].n_cart(), s[3].n_cart()];
            let len = dims.iter().product();
            scratch.block.resize(len, 0.0);
            scratch.block.fill(0.0);
            let omega = match kernel {
                EriKernel::Coulomb => None,
                EriKernel::Erf { omega } => Some(omega),
                EriKernel::Erfc { .. } => unreachable!(),
            };
            for a in &self.products[p] {
                for b in &self.products[q] {
                    pair_into(a, b, omega, &mut scratch.block);
                }
            }
            if let Some(t) = mark {
                work.primitive_seconds += t.elapsed().as_secs_f64();
            }
            let mark = profile.then(Instant::now);
            let len = scratch.transform(dims, &mats);
            if let Some(t) = mark {
                work.transform_seconds += t.elapsed().as_secs_f64();
            }
            len
        } else {
            let len = match kernel {
                EriKernel::Coulomb => {
                    let dims = [s[0].n_cart(), s[1].n_cart(), s[2].n_cart(), s[3].n_cart()];
                    let len = dims.iter().product();
                    scratch.block.resize(len, 0.0);
                    scratch.block.fill(0.0);
                    contract_quartet_cached_into(
                        builder.engine,
                        s[0],
                        eff[0],
                        s[1],
                        eff[1],
                        s[2],
                        eff[2],
                        s[3],
                        eff[3],
                        &mut scratch.block,
                    );
                    if let Some(t) = mark {
                        work.primitive_seconds += t.elapsed().as_secs_f64();
                    }
                    let transform = profile.then(Instant::now);
                    let len = scratch.transform(dims, &mats);
                    if let Some(t) = transform {
                        work.transform_seconds += t.elapsed().as_secs_f64();
                    }
                    return len;
                }
                EriKernel::Erf { omega } => quartet_into_scratch_erf(scratch, s, eff, mats, omega),
                EriKernel::Erfc { omega } => {
                    quartet_into_scratch_erfc(scratch, s, eff, mats, omega)
                }
            };
            if let Some(t) = mark {
                work.primitive_seconds += t.elapsed().as_secs_f64();
            }
            len
        }
    }
    /// Store exactly one number per AO eightfold class for each kernel.
    pub fn build_packed(
        &self,
        omega: f64,
        prepared_lr: bool,
        profile: bool,
    ) -> Result<(PackedRshEri, ExchangeWork), IntegralError> {
        if !omega.is_finite() || omega <= 0.0 {
            return Err(invalid("exchange omega"));
        }
        let n = self.basis.nao();
        let np = triangle(n)?;
        let len = triangle(np)?;
        let mut full = vec![0.0; len];
        let mut lr = vec![0.0; len];
        let mut stats = ExchangeWork::default();
        let mut scratch = QuartetScratch::default();
        let builder = EriBuilder::new(&self.basis);
        for p in 0..self.pair_count() {
            for q in 0..=p {
                stats.unique_quartets += 1;
                stats.evaluated_quartets += 1;
                let (i, j) = builder.plan.pairs[p];
                let (k, l) = builder.plan.pairs[q];
                let dims = [
                    builder.plan.nfunc[i],
                    builder.plan.nfunc[j],
                    builder.plan.nfunc[k],
                    builder.plan.nfunc[l],
                ];
                for (kernel, values, prepared) in [
                    (EriKernel::Coulomb, &mut full, false),
                    (EriKernel::Erf { omega }, &mut lr, prepared_lr),
                ] {
                    let len = self.block(p, q, kernel, prepared, &mut scratch, &mut stats, profile);
                    for a in 0..dims[0] {
                        for b in 0..dims[1] {
                            let mu = builder.plan.offs[i] + a;
                            let nu = builder.plan.offs[j] + b;
                            if mu < nu {
                                continue;
                            }
                            let ab = pair(mu, nu);
                            for c in 0..dims[2] {
                                for d in 0..dims[3] {
                                    let la = builder.plan.offs[k] + c;
                                    let sg = builder.plan.offs[l] + d;
                                    if la < sg {
                                        continue;
                                    }
                                    let cd = pair(la, sg);
                                    if p == q && ab < cd {
                                        continue;
                                    }
                                    let index = ((a * dims[1] + b) * dims[2] + c) * dims[3] + d;
                                    debug_assert!(index < len);
                                    values[pair(ab, cd)] = scratch.block[index];
                                }
                            }
                        }
                    }
                }
            }
        }
        let pairs = (0..n).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
        Ok((
            PackedRshEri {
                nao: n,
                omega,
                full,
                lr,
                pairs,
            },
            stats,
        ))
    }
    /// Canonical p>=q direct contraction. Each worker owns its complete output.
    /// Accumulated omitted shell-block bounds consume the worker's error budget;
    /// this avoids dividing the tolerance uniformly by nao^2.
    pub fn direct_range(
        &self,
        density: &[f64],
        nset: usize,
        omega: f64,
        weights: [f64; 2],
        tolerance: f64,
        range: Range<usize>,
        prepared_lr: bool,
        profile: bool,
    ) -> Result<(Vec<f64>, ExchangeWork), IntegralError> {
        let n = self.basis.nao();
        let len = n.checked_mul(n).and_then(|m| m.checked_mul(nset)).ok_or(
            IntegralError::CoulombS8SizeOverflow {
                what: "direct K",
                value: n,
            },
        )?;
        if density.len() != len {
            return Err(IntegralError::GammaLengthMismatch {
                expected: len,
                got: density.len(),
            });
        }
        if !omega.is_finite()
            || omega <= 0.0
            || !tolerance.is_finite()
            || tolerance < 0.0
            || weights.iter().any(|w| !w.is_finite())
            || range.start > range.end
            || range.end > self.pair_count()
            || density.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("direct exchange arguments"));
        }
        let mut out = vec![0.0; len];
        let mut work = ExchangeWork::default();
        if nset == 0 {
            return Ok((out, work));
        }
        let builder = EriBuilder::new(&self.basis);
        let nsh = builder.shells.len();
        let mut dmax = vec![0.0_f64; nsh * nsh];
        for a in 0..nsh {
            for b in 0..nsh {
                for i in builder.plan.offs[a]..builder.plan.offs[a] + builder.plan.nfunc[a] {
                    for j in builder.plan.offs[b]..builder.plan.offs[b] + builder.plan.nfunc[b] {
                        for &v in &density[(i * n + j) * nset..(i * n + j + 1) * nset] {
                            dmax[a * nsh + b] = dmax[a * nsh + b].max(v.abs());
                        }
                    }
                }
            }
        }
        let mut omitted = vec![0.0_f64; nsh * nsh];
        let mut scratch = QuartetScratch::default();
        let mut combined = Vec::new();
        for p in range {
            for q in 0..=p {
                work.unique_quartets += 1;
                let (i, j) = builder.plan.pairs[p];
                let (k, l) = builder.plan.pairs[q];
                let shell = [i, j, k, l];
                let mut permutations = [[0; 4]; 8];
                let mut count = 0;
                let mut tuples = [[usize::MAX; 4]; 8];
                for perm in PERMS8 {
                    let t = perm.map(|axis| shell[axis]);
                    if !tuples[..count].contains(&t) {
                        tuples[count] = t;
                        permutations[count] = perm;
                        count += 1;
                    }
                }
                let mark = profile.then(Instant::now);
                let bound = shell_pair_bound(&self.bounds, nsh, i, j)
                    * shell_pair_bound(&self.bounds, nsh, k, l)
                    * (weights[0].abs() + weights[1].abs())
                    * (1.0 + 1e-12);
                let mut additions = [(usize::MAX, 0.0); 8];
                let mut added = 0;
                for t in &tuples[..count] {
                    let index = t[0] * nsh + t[2];
                    let v = bound
                        * dmax[t[1] * nsh + t[3]]
                        * (builder.plan.nfunc[t[1]] * builder.plan.nfunc[t[3]]) as f64;
                    if let Some(pos) = additions[..added].iter().position(|&(idx, _)| idx == index)
                    {
                        additions[pos].1 += v;
                    } else {
                        additions[added] = (index, v);
                        added += 1;
                    }
                }
                let skip = additions[..added].iter().all(|&(idx, v)| {
                    v == 0.0 || (tolerance > 0.0 && omitted[idx] + v <= tolerance)
                });
                if skip {
                    for &(idx, v) in &additions[..added] {
                        omitted[idx] += v;
                    }
                    work.omitted_quartets += 1;
                }
                if let Some(t) = mark {
                    work.screening_seconds += t.elapsed().as_secs_f64();
                }
                if skip {
                    continue;
                }
                work.evaluated_quartets += 1;
                let dims = shell.map(|s| builder.plan.nfunc[s]);
                let length = dims.iter().product();
                combined.resize(length, 0.0);
                combined.fill(0.0);
                for (weight, kernel, prepared) in [
                    (weights[0], EriKernel::Coulomb, false),
                    (weights[1], EriKernel::Erf { omega }, prepared_lr),
                ] {
                    if weight == 0.0 {
                        continue;
                    }
                    self.block(p, q, kernel, prepared, &mut scratch, &mut work, profile);
                    for (v, &b) in combined.iter_mut().zip(&scratch.block) {
                        *v += weight * b;
                    }
                }
                let mark = profile.then(Instant::now);
                for a in 0..dims[0] {
                    for b in 0..dims[1] {
                        for c in 0..dims[2] {
                            for d in 0..dims[3] {
                                let ao = [
                                    builder.plan.offs[i] + a,
                                    builder.plan.offs[j] + b,
                                    builder.plan.offs[k] + c,
                                    builder.plan.offs[l] + d,
                                ];
                                let v = combined[((a * dims[1] + b) * dims[2] + c) * dims[3] + d];
                                for perm in &permutations[..count] {
                                    add(
                                        &mut out,
                                        density,
                                        n,
                                        nset,
                                        ao[perm[0]],
                                        ao[perm[2]],
                                        ao[perm[1]],
                                        ao[perm[3]],
                                        v,
                                    );
                                }
                            }
                        }
                    }
                }
                if let Some(t) = mark {
                    work.contraction_seconds += t.elapsed().as_secs_f64();
                }
            }
        }
        work.matrix_error_bound = omitted.into_iter().fold(0.0_f64, f64::max);
        Ok((out, work))
    }
    /// Exact diagonal in AO product space, used to bound RI projection residuals.
    pub fn product_diagonal(&self, kernel: EriKernel) -> Vec<f64> {
        let n = self.basis.nao();
        let mut out = vec![0.0; n * (n + 1) / 2];
        let builder = EriBuilder::new(&self.basis);
        let mut scratch = QuartetScratch::default();
        for p in 0..self.pair_count() {
            self.block(
                p,
                p,
                kernel,
                true,
                &mut scratch,
                &mut ExchangeWork::default(),
                false,
            );
            let (i, j) = builder.plan.pairs[p];
            let ni = builder.plan.nfunc[i];
            let nj = builder.plan.nfunc[j];
            for a in 0..ni {
                for b in 0..nj {
                    let mu = builder.plan.offs[i] + a;
                    let nu = builder.plan.offs[j] + b;
                    out[pair(mu, nu)] = scratch.block[((a * nj + b) * ni + a) * nj + b];
                }
            }
        }
        out
    }
}

#[derive(Debug)]
pub struct PackedRshEri {
    nao: usize,
    omega: f64,
    full: Vec<f64>,
    lr: Vec<f64>,
    pairs: Vec<(usize, usize)>,
}
impl PackedRshEri {
    pub fn nao(&self) -> usize {
        self.nao
    }
    pub fn omega(&self) -> f64 {
        self.omega
    }
    pub fn payload_bytes(&self) -> usize {
        (self.full.len() + self.lr.len()) * 8
    }
    pub fn contract(
        &self,
        density: &[f64],
        nset: usize,
        weights: [f64; 2],
    ) -> Result<Vec<f64>, IntegralError> {
        let expected = self
            .nao
            .checked_mul(self.nao)
            .and_then(|n| n.checked_mul(nset))
            .ok_or(IntegralError::CoulombS8SizeOverflow {
                what: "packed exchange batch",
                value: nset,
            })?;
        if density.len() != expected {
            return Err(IntegralError::GammaLengthMismatch {
                expected,
                got: density.len(),
            });
        }
        if density.iter().any(|x| !x.is_finite()) || weights.iter().any(|x| !x.is_finite()) {
            return Err(invalid("packed exchange density"));
        }
        let mut out = vec![0.0; expected];
        let n = self.nao;
        for (p, &(i, j)) in self.pairs.iter().enumerate() {
            let start = p * (p + 1) / 2;
            for (q, (&(k, l), (&f, &r))) in self.pairs[..=p]
                .iter()
                .zip(
                    self.full[start..start + p + 1]
                        .iter()
                        .zip(&self.lr[start..start + p + 1]),
                )
                .enumerate()
            {
                let v = weights[0] * f + weights[1] * r;
                add(&mut out, density, n, nset, i, k, j, l, v);
                if i != j {
                    add(&mut out, density, n, nset, j, k, i, l, v);
                }
                if k != l {
                    add(&mut out, density, n, nset, i, l, j, k, v);
                }
                if i != j && k != l {
                    add(&mut out, density, n, nset, j, l, i, k, v);
                }
                if p != q {
                    add(&mut out, density, n, nset, k, i, l, j, v);
                    if i != j {
                        add(&mut out, density, n, nset, k, j, l, i, v);
                    }
                    if k != l {
                        add(&mut out, density, n, nset, l, i, k, j, v);
                    }
                    if i != j && k != l {
                        add(&mut out, density, n, nset, l, j, k, i, v);
                    }
                }
            }
        }
        Ok(out)
    }
}
#[inline(always)]
fn add(
    out: &mut [f64],
    d: &[f64],
    n: usize,
    ns: usize,
    i: usize,
    j: usize,
    k: usize,
    l: usize,
    v: f64,
) {
    let a = (i * n + j) * ns;
    let b = (k * n + l) * ns;
    if ns == 1 {
        out[a] += v * d[b];
    } else if ns == 2 {
        out[a] += v * d[b];
        out[a + 1] += v * d[b + 1];
    } else {
        for (o, &x) in out[a..a + ns].iter_mut().zip(&d[b..b + ns]) {
            *o += v * x;
        }
    }
}
