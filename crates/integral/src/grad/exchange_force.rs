//! Factorized exact-exchange nuclear derivative. No AO four-index density or
//! derivative tensor is retained. Value integrals remain owned by the SCF cache.
use super::*;
use crate::engine::rys::{pair_into, PreparedPair};
use crate::integrals::{
    quartet_into_scratch, quartet_into_scratch_erf, to_func_eri_cached, QuartetScratch, PERMS8,
};
#[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
use rayon::prelude::*;
use std::sync::Mutex;

#[derive(Debug)]
pub struct ExchangeGradientOutput {
    pub gradient: Vec<[f64; 3]>,
    pub workers: usize,
    pub unique_quartets: usize,
    pub differentiated_centers: usize,
    pub estimated_work_bytes: usize,
}
struct Pair {
    value: Vec<PreparedPair>,
    raised: [Vec<PreparedPair>; 2],
    lowered: [Vec<PreparedPair>; 2],
}
impl Pair {
    fn shifted(&self, slot: usize, shift: isize) -> &[PreparedPair] {
        if shift > 0 {
            &self.raised[slot]
        } else {
            &self.lowered[slot]
        }
    }
    fn new(a: &Shell, b: &Shell) -> Self {
        let make = |position: Option<usize>, shift: isize| {
            let mut values = Vec::with_capacity(a.n_prim() * b.n_prim());
            for ia in 0..a.n_prim() {
                for ib in 0..b.n_prim() {
                    let mut pa = a.prim(ia);
                    let mut pb = b.prim(ib);
                    let mut c = a.primitive_coeff(ia) * b.primitive_coeff(ib);
                    if let Some(pos) = position {
                        let p = if pos == 0 { &mut pa } else { &mut pb };
                        if shift < 0 && p.l == 0 {
                            continue;
                        }
                        p.l = (p.l as isize + shift) as usize;
                        if shift > 0 {
                            c *= 2.0 * p.exp;
                        }
                    }
                    let p = PreparedPair::new(pa, pb, c);
                    if !p.is_zero() {
                        values.push(p);
                    }
                }
            }
            values
        };
        Self {
            value: make(None, 0),
            raised: [make(Some(0), 1), make(Some(1), 1)],
            lowered: [make(Some(0), -1), make(Some(1), -1)],
        }
    }
}
fn bad(what: &'static str) -> IntegralError {
    IntegralError::CoulombS8IdentityMismatch { what }
}

impl Basis {
    /// Derivative of factor * sum_s,ijkl D_s[i,k] D_s[j,l]
    /// [weights[0]*(ij|kl) + weights[1]*(ij|kl)_erf].
    /// RKS spin-summed D uses factor=-1/4; UKS spin blocks use factor=-1/2.
    /// Only exactly zero coefficients and same-atom quartets are omitted.
    pub fn rsh_exchange_gradient(
        &self,
        densities: &[&[f64]],
        weights: [f64; 2],
        omega: f64,
        factor: f64,
        requested_workers: usize,
        budget: usize,
    ) -> Result<ExchangeGradientOutput, IntegralError> {
        self.check_grad_l()?;
        let n = self.nao();
        let n2 = n
            .checked_mul(n)
            .ok_or_else(|| bad("exchange force size overflow"))?;
        if densities.is_empty()
            || !factor.is_finite()
            || weights.iter().any(|x| !x.is_finite())
            || !omega.is_finite()
            || omega <= 0.0
        {
            return Err(bad("exchange force parameters"));
        }
        for d in densities {
            if d.len() != n2 {
                return Err(IntegralError::GammaLengthMismatch {
                    expected: n2,
                    got: d.len(),
                });
            }
            if d.iter().any(|x| !x.is_finite()) {
                return Err(bad("exchange force nonfinite density"));
            }
            for i in 0..n {
                for j in 0..i {
                    if (d[i * n + j] - d[j * n + i]).abs() > 1e-12 * (1.0 + d[i * n + j].abs()) {
                        return Err(bad("exchange force requires symmetric spin densities"));
                    }
                }
            }
        }
        let shells = self.shells();
        let pairs = canonical_shell_pairs(shells.len());
        let pcount = pairs.len();
        let natom = self.atoms().len();
        let atoms = self.shell_atom();
        let offsets = self.offsets();
        let primitive_pairs = pairs
            .iter()
            .try_fold(0usize, |a, &(i, j)| {
                a.checked_add(shells[i].n_prim().checked_mul(shells[j].n_prim())?)
            })
            .ok_or_else(|| bad("exchange force primitive size overflow"))?;
        let shared = primitive_pairs
            .checked_mul(5 * std::mem::size_of::<PreparedPair>())
            .ok_or_else(|| bad("exchange force pair bytes overflow"))?;
        let max_cart = shells.iter().map(|s| n_cart(s.l() + 1)).max().unwrap_or(1);
        let scratch = max_cart
            .checked_pow(4)
            .and_then(|v| v.checked_mul(8 * 16))
            .and_then(|v| v.checked_add(natom * 3 * 8))
            .ok_or_else(|| bad("exchange force scratch overflow"))?;
        if shared.saturating_add(scratch) > budget {
            return Err(bad("exchange force work budget is too small"));
        }
        #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
        let threads = rayon::current_num_threads();
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        let threads = 1usize;
        let workers = requested_workers
            .max(1)
            .min(threads)
            .min(pcount.max(1))
            .min((budget - shared) / scratch.max(1));
        let products: Vec<_> = pairs
            .iter()
            .map(|&(i, j)| Pair::new(&shells[i], &shells[j]))
            .collect();
        let transforms: Vec<_> = shells.iter().map(shell_transform_ref).collect();
        let boundary = |w: usize| {
            if w == workers {
                pcount
            } else {
                (((1.0 + 4.0 * (pcount * (pcount + 1)) as f64 * w as f64 / workers as f64).sqrt()
                    - 1.0)
                    / 2.0) as usize
            }
        };
        let run = |worker: usize| {
            let mut gradient = vec![[0.0; 3]; natom];
            let mut count = 0;
            let mut centers = 0;
            for p in boundary(worker)..boundary(worker + 1) {
                for q in 0..=p {
                    count += 1;
                    let (i, j) = pairs[p];
                    let (k, l) = pairs[q];
                    let indices = [i, j, k, l];
                    let owners = indices.map(|s| atoms[s]);
                    if owners.iter().all(|&a| a == owners[0]) {
                        continue;
                    }
                    // Obtain the most frequent center by translation invariance.
                    let anchor = *owners
                        .iter()
                        .max_by_key(|&&a| owners.iter().filter(|&&b| b == a).count())
                        .unwrap();
                    let shell = indices.map(|s| &shells[s]);
                    let dims = shell.map(|s| s.n_func());
                    let mats = indices.map(|s| transforms[s]);
                    let off = indices.map(|s| offsets[s]);
                    let mut perms = [[0; 4]; 8];
                    let mut tuples = [[usize::MAX; 4]; 8];
                    let mut np = 0;
                    for perm in PERMS8 {
                        let tuple = perm.map(|v| indices[v]);
                        if !tuples[..np].contains(&tuple) {
                            tuples[np] = tuple;
                            perms[np] = perm;
                            np += 1;
                        }
                    }
                    let mut gamma = vec![0.0; dims.iter().product()];
                    for a in 0..dims[0] {
                        for b in 0..dims[1] {
                            for c in 0..dims[2] {
                                for d in 0..dims[3] {
                                    let ao = [off[0] + a, off[1] + b, off[2] + c, off[3] + d];
                                    let mut v = 0.0;
                                    for perm in &perms[..np] {
                                        for density in densities {
                                            v += density[ao[perm[0]] * n + ao[perm[2]]]
                                                * density[ao[perm[1]] * n + ao[perm[3]]];
                                        }
                                    }
                                    gamma[((a * dims[1] + b) * dims[2] + c) * dims[3] + d] =
                                        factor * v;
                                }
                            }
                        }
                    }
                    if gamma.iter().all(|&g| g == 0.0) {
                        continue;
                    }
                    for pos in 0..4 {
                        if owners[pos] == anchor {
                            continue;
                        }
                        centers += 1;
                        for (kernel_weight, erf) in [(weights[0], false), (weights[1], true)] {
                            if kernel_weight == 0.0 {
                                continue;
                            }
                            let (raised, lowered) = if erf {
                                let len = |shift: isize| {
                                    shell
                                        .iter()
                                        .enumerate()
                                        .map(|(a, s)| {
                                            n_cart(
                                                (s.l() as isize + if a == pos { shift } else { 0 })
                                                    as usize,
                                            )
                                        })
                                        .product()
                                };
                                let contract = |shift: isize| {
                                    let mut out = vec![0.0; len(shift)];
                                    let bra = if pos < 2 {
                                        products[p].shifted(pos, shift)
                                    } else {
                                        &products[p].value
                                    };
                                    let ket = if pos >= 2 {
                                        products[q].shifted(pos - 2, shift)
                                    } else {
                                        &products[q].value
                                    };
                                    for a in bra {
                                        for b in ket {
                                            pair_into(a, b, Some(omega), &mut out);
                                        }
                                    }
                                    out
                                };
                                (contract(1), (shell[pos].l() > 0).then(|| contract(-1)))
                            } else {
                                eri_pos_blocks(Engine::Auto, shell, pos)
                            };
                            let derivatives =
                                combine_center_derivative(shell, pos, &raised, lowered.as_deref());
                            for (axis, block) in derivatives.into_iter().enumerate() {
                                let block = to_func_eri_cached(block, shell, mats);
                                let value = kernel_weight
                                    * gamma.iter().zip(block).map(|(g, v)| g * v).sum::<f64>();
                                gradient[owners[pos]][axis] += value;
                                gradient[anchor][axis] -= value;
                            }
                        }
                    }
                }
            }
            (gradient, count, centers)
        };
        #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
        let parts: Vec<_> = (0..workers).into_par_iter().map(run).collect();
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        let parts: Vec<_> = (0..workers).map(run).collect();
        let mut gradient = vec![[0.0; 3]; natom];
        let mut unique_quartets = 0;
        let mut differentiated_centers = 0;
        for (g, count, centers) in parts {
            unique_quartets += count;
            differentiated_centers += centers;
            for (a, b) in gradient.iter_mut().zip(g) {
                for axis in 0..3 {
                    a[axis] += b[axis];
                }
            }
        }
        if gradient.iter().flatten().any(|x| !x.is_finite()) {
            return Err(bad("exchange force nonfinite result"));
        }
        Ok(ExchangeGradientOutput {
            gradient,
            workers,
            unique_quartets,
            differentiated_centers,
            estimated_work_bytes: shared + workers * scratch,
        })
    }

    /// Evaluate symmetric SAD reference exchange potential
    /// `V_sad = -0.5 * sum(nu, sigma) [w0*(mu nu|lambda sigma) + w1*(mu nu|lambda sigma)_erf] D_sad[nu, sigma]`
    /// exploiting block-diagonal atomic sparsity (`D_sad[nu, sigma] == 0` when `atom(nu) != atom(sigma)`)
    /// and Schwarz shell-pair bounds in `Theta(N_atom)` work and `1 * nao^2` shared slab memory.
    pub fn rsh_sad_exchange(
        &self,
        sad_density: &[f64],
        weights: [f64; 2],
        omega: f64,
        tolerance: f64,
    ) -> Result<Vec<f64>, IntegralError> {
        let n = self.nao();
        let n2 = n
            .checked_mul(n)
            .ok_or_else(|| bad("SAD exchange size overflow"))?;
        if sad_density.len() != n2 {
            return Err(IntegralError::GammaLengthMismatch {
                expected: n2,
                got: sad_density.len(),
            });
        }
        if sad_density.iter().any(|x| !x.is_finite())
            || weights.iter().any(|x| !x.is_finite())
            || (weights[1] != 0.0 && (!omega.is_finite() || omega <= 0.0))
            || !tolerance.is_finite()
            || tolerance < 0.0
        {
            return Err(bad("SAD exchange parameters"));
        }
        let w_tot = weights[0].abs() + weights[1].abs();
        if n == 0 || w_tot == 0.0 {
            return Ok(vec![0.0; n2]);
        }
        let shells = self.shells();
        let nsh = shells.len();
        let natom = self.atoms().len();
        let atoms = self.shell_atom();
        let offs = self.offsets();
        let dims: Vec<usize> = shells.iter().map(Shell::n_func).collect();
        let eff: Vec<Vec<f64>> = shells.iter().map(effective_coeffs).collect();
        let c2s: Vec<Option<&[f64]>> = shells.iter().map(shell_transform_ref).collect();
        let pairs = canonical_shell_pairs(nsh);
        let bounds = self.schwarz_bounds();

        let mut dmax = vec![0.0_f64; nsh * nsh];
        let mut global_dmax = 0.0_f64;
        for a in 0..nsh {
            for b in 0..nsh {
                if atoms[a] != atoms[b] {
                    continue;
                }
                let mut m = 0.0_f64;
                for mu in offs[a]..offs[a] + dims[a] {
                    let row = &sad_density[mu * n + offs[b]..mu * n + offs[b] + dims[b]];
                    for &v in row {
                        m = m.max(v.abs());
                    }
                }
                dmax[a * nsh + b] = m;
                global_dmax = global_dmax.max(m);
            }
        }
        if global_dmax == 0.0 {
            return Ok(vec![0.0; n2]);
        }

        let pair_q: Vec<f64> = pairs
            .iter()
            .map(|&(i, j)| shell_pair_bound(&bounds, nsh, i, j))
            .collect();
        let max_q = pair_q.iter().copied().fold(0.0_f64, f64::max);
        let per_term = if tolerance > 0.0 {
            tolerance / 32.0
        } else {
            0.0
        };
        let pair_floor = if max_q > 0.0 && global_dmax > 0.0 && w_tot > 0.0 {
            per_term / (w_tot * max_q * global_dmax)
        } else {
            0.0
        };

        let mut active_bra = Vec::new();
        let mut ket_by_atom: Vec<Vec<usize>> = vec![Vec::new(); natom];
        for (idx, &(i, j)) in pairs.iter().enumerate() {
            let q = pair_q[idx];
            if q == 0.0 || (tolerance > 0.0 && q < pair_floor) {
                continue;
            }
            active_bra.push(idx);
            let ai = atoms[i];
            let aj = atoms[j];
            ket_by_atom[ai].push(idx);
            if aj != ai {
                ket_by_atom[aj].push(idx);
            }
        }

        let row_slabs: Vec<Mutex<Vec<f64>>> = dims
            .iter()
            .map(|&nf| Mutex::new(vec![0.0_f64; nf * n]))
            .collect();

        let eval_bra = |&p: &usize| {
            let (i, j) = pairs[p];
            let qij = pair_q[p];
            let ai = atoms[i];
            let aj = atoms[j];
            let ni = dims[i];
            let nj = dims[j];
            let oi = offs[i];
            let oj = offs[j];
            let mut local_i = vec![0.0_f64; ni * n];
            let mut local_j = if i != j {
                vec![0.0_f64; nj * n]
            } else {
                Vec::new()
            };
            let mut touched = false;
            let mut scratch = QuartetScratch::default();
            let mut combined = Vec::<f64>::new();

            let mut visit_ket = |q: usize| {
                let (k, l) = pairs[q];
                let d = dmax[j * nsh + l]
                    .max(dmax[i * nsh + l])
                    .max(dmax[j * nsh + k])
                    .max(dmax[i * nsh + k]);
                if d == 0.0 {
                    return;
                }
                let q_prod = qij * pair_q[q];
                if tolerance > 0.0 && w_tot * q_prod * d < per_term {
                    return;
                }
                let quartet = [&shells[i], &shells[j], &shells[k], &shells[l]];
                let q_eff = [
                    eff[i].as_slice(),
                    eff[j].as_slice(),
                    eff[k].as_slice(),
                    eff[l].as_slice(),
                ];
                let mats = [c2s[i], c2s[j], c2s[k], c2s[l]];
                let nk = dims[k];
                let nl = dims[l];
                let nblock = ni * nj * nk * nl;
                if combined.len() < nblock {
                    combined.resize(nblock, 0.0);
                }
                combined[..nblock].fill(0.0);
                if weights[0] != 0.0 {
                    let len =
                        quartet_into_scratch(&mut scratch, Engine::Auto, quartet, q_eff, mats);
                    let scale = -0.5 * weights[0];
                    for (dst, &v) in combined[..len].iter_mut().zip(&scratch.block[..len]) {
                        *dst += scale * v;
                    }
                }
                if weights[1] != 0.0 {
                    let len = quartet_into_scratch_erf(&mut scratch, quartet, q_eff, mats, omega);
                    let scale = -0.5 * weights[1];
                    for (dst, &v) in combined[..len].iter_mut().zip(&scratch.block[..len]) {
                        *dst += scale * v;
                    }
                }
                let ok = offs[k];
                let ol = offs[l];
                let ak = atoms[k];
                let al = atoms[l];
                let do_jl = aj == al && dmax[j * nsh + l] > 0.0;
                let do_il = i != j && ai == al && dmax[i * nsh + l] > 0.0;
                let do_jk = k != l && aj == ak && dmax[j * nsh + k] > 0.0;
                let do_ik = i != j && k != l && ai == ak && dmax[i * nsh + k] > 0.0;
                if !(do_jl || do_il || do_jk || do_ik) {
                    return;
                }
                touched = true;
                for a in 0..ni {
                    let mu = oi + a;
                    for b in 0..nj {
                        let nu = oj + b;
                        let ab_base = (a * nj + b) * nk * nl;
                        for c in 0..nk {
                            let la = ok + c;
                            let abc_base = ab_base + c * nl;
                            for d_idx in 0..nl {
                                let val = combined[abc_base + d_idx];
                                if val == 0.0 {
                                    continue;
                                }
                                let sg = ol + d_idx;
                                if do_jl {
                                    local_i[a * n + la] += val * sad_density[nu * n + sg];
                                }
                                if do_il {
                                    local_j[b * n + la] += val * sad_density[mu * n + sg];
                                }
                                if do_jk {
                                    local_i[a * n + sg] += val * sad_density[nu * n + la];
                                }
                                if do_ik {
                                    local_j[b * n + sg] += val * sad_density[mu * n + la];
                                }
                            }
                        }
                    }
                }
            };

            for &q in &ket_by_atom[ai] {
                visit_ket(q);
            }
            if aj != ai {
                for &q in &ket_by_atom[aj] {
                    let (k, l) = pairs[q];
                    if atoms[k] == ai || atoms[l] == ai {
                        continue;
                    }
                    visit_ket(q);
                }
            }

            if touched {
                let mut slab_i = row_slabs[i].lock().expect("SAD exchange row lock");
                for (dst, &src) in slab_i.iter_mut().zip(&local_i) {
                    *dst += src;
                }
                drop(slab_i);
                if i != j {
                    let mut slab_j = row_slabs[j].lock().expect("SAD exchange row lock");
                    for (dst, &src) in slab_j.iter_mut().zip(&local_j) {
                        *dst += src;
                    }
                }
            }
        };

        #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
        active_bra.par_iter().for_each(eval_bra);
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        active_bra.iter().for_each(eval_bra);

        let mut out = vec![0.0_f64; n2];
        for (s, slab) in row_slabs.into_iter().enumerate() {
            let data = slab.into_inner().expect("SAD exchange row mutex");
            let start = offs[s] * n;
            out[start..start + data.len()].copy_from_slice(&data);
        }
        for r in 0..n {
            for c in 0..r {
                let sym = 0.5 * (out[r * n + c] + out[c * n + r]);
                out[r * n + c] = sym;
                out[c * n + r] = sym;
            }
        }
        Ok(out)
    }

    /// Nuclear gradient of `-0.25 * <partner, K_exact[sad_density]>` for symmetric
    /// `sad_density` (block-diagonal by atom) and symmetric `partner` (`2 * D_tot - D_sad`).
    pub fn rsh_bilinear_gradient(
        &self,
        sad_density: &[f64],
        partner: &[f64],
        weights: [f64; 2],
        omega: f64,
        tolerance: f64,
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        self.check_grad_l()?;
        let n = self.nao();
        let n2 = n
            .checked_mul(n)
            .ok_or_else(|| bad("bilinear exchange force size overflow"))?;
        for d in [sad_density, partner] {
            if d.len() != n2 {
                return Err(IntegralError::GammaLengthMismatch {
                    expected: n2,
                    got: d.len(),
                });
            }
            if d.iter().any(|x| !x.is_finite()) {
                return Err(bad("bilinear exchange force nonfinite density"));
            }
        }
        if weights.iter().any(|x| !x.is_finite())
            || (weights[1] != 0.0 && (!omega.is_finite() || omega <= 0.0))
            || !tolerance.is_finite()
            || tolerance < 0.0
        {
            return Err(bad("bilinear exchange force parameters"));
        }
        let natom = self.atoms().len();
        let w_tot = weights[0].abs() + weights[1].abs();
        if n == 0 || natom == 0 || w_tot == 0.0 {
            return Ok(vec![[0.0; 3]; natom]);
        }
        let shells = self.shells();
        let nsh = shells.len();
        let atoms = self.shell_atom();
        let offsets = self.offsets();
        let dims: Vec<usize> = shells.iter().map(Shell::n_func).collect();
        let transforms: Vec<_> = shells.iter().map(shell_transform_ref).collect();
        let pairs = canonical_shell_pairs(nsh);
        let pcount = pairs.len();
        let bounds = self.schwarz_bounds();

        let mut sad_max = vec![0.0_f64; nsh * nsh];
        let mut partner_max = vec![0.0_f64; nsh * nsh];
        let mut max_sad = 0.0_f64;
        let mut max_partner = 0.0_f64;
        for a in 0..nsh {
            for b in 0..nsh {
                let mut pm = 0.0_f64;
                let mut sm = 0.0_f64;
                let same_atom = atoms[a] == atoms[b];
                for mu in offsets[a]..offsets[a] + dims[a] {
                    let p_row = &partner[mu * n + offsets[b]..mu * n + offsets[b] + dims[b]];
                    for &v in p_row {
                        pm = pm.max(v.abs());
                    }
                    if same_atom {
                        let s_row =
                            &sad_density[mu * n + offsets[b]..mu * n + offsets[b] + dims[b]];
                        for &v in s_row {
                            sm = sm.max(v.abs());
                        }
                    }
                }
                partner_max[a * nsh + b] = pm;
                sad_max[a * nsh + b] = sm;
                max_partner = max_partner.max(pm);
                max_sad = max_sad.max(sm);
            }
        }
        if max_sad == 0.0 || max_partner == 0.0 {
            return Ok(vec![[0.0; 3]; natom]);
        }

        let build_pair = |p: usize| {
            let (i, j) = pairs[p];
            let pair = Pair::new(&shells[i], &shells[j]);
            if pair.value.is_empty() && pair.raised[0].is_empty() && pair.raised[1].is_empty() {
                return (pair, 0.0_f64, 0.0_f64);
            }
            let qv = shell_pair_bound(&bounds, nsh, i, j);
            let sa = &shells[i];
            let sb = &shells[j];
            let max_exp = sa
                .exponents()
                .iter()
                .chain(sb.exponents())
                .copied()
                .fold(0.0_f64, f64::max);
            let max_l = sa.l().max(sb.l()) as f64;
            let qg = qv * (2.0 * ((2.0 * max_l + 3.0) * max_exp).sqrt() + max_l);
            (pair, qv, qg)
        };

        #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
        let prepped: Vec<(Pair, f64, f64)> = (0..pcount).into_par_iter().map(build_pair).collect();
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        let prepped: Vec<(Pair, f64, f64)> = (0..pcount).map(build_pair).collect();

        let max_qv = prepped.iter().map(|x| x.1).fold(0.0_f64, f64::max);
        let max_qg = prepped.iter().map(|x| x.2).fold(0.0_f64, f64::max);
        let max_nf = dims.iter().copied().max().unwrap_or(1);
        let max_nf4 = (max_nf * max_nf * max_nf * max_nf) as f64;
        let max_d_prod = 2.0 * max_sad * max_partner;

        let mut active_bra = Vec::new();
        let mut ket_by_atom: Vec<Vec<usize>> = vec![Vec::new(); natom];
        for (idx, &(i, j)) in pairs.iter().enumerate() {
            let (_, qv, qg) = prepped[idx];
            if qv == 0.0 && qg == 0.0 {
                continue;
            }
            let upper = w_tot * (qg * max_qv).max(qv * max_qg) * max_d_prod * max_nf4;
            if tolerance > 0.0 && upper < tolerance {
                continue;
            }
            active_bra.push(idx);
            let ai = atoms[i];
            let aj = atoms[j];
            ket_by_atom[ai].push(idx);
            if aj != ai {
                ket_by_atom[aj].push(idx);
            }
        }

        let eval_quartet = |p: usize, q: usize, gradient: &mut [[f64; 3]]| {
            let (i, j) = pairs[p];
            let (k, l) = pairs[q];
            let indices = [i, j, k, l];
            let owners = indices.map(|s| atoms[s]);
            if owners.iter().all(|&a| a == owners[0]) {
                return;
            }
            let d_pair = (sad_max[i * nsh + k] * partner_max[j * nsh + l]
                + partner_max[i * nsh + k] * sad_max[j * nsh + l])
                .max(
                    sad_max[j * nsh + k] * partner_max[i * nsh + l]
                        + partner_max[j * nsh + k] * sad_max[i * nsh + l],
                )
                .max(
                    sad_max[i * nsh + l] * partner_max[j * nsh + k]
                        + partner_max[i * nsh + l] * sad_max[j * nsh + k],
                )
                .max(
                    sad_max[j * nsh + l] * partner_max[i * nsh + k]
                        + partner_max[j * nsh + l] * sad_max[i * nsh + k],
                );
            if d_pair == 0.0 {
                return;
            }
            let shell = indices.map(|s| &shells[s]);
            let d_dims = shell.map(|s| s.n_func());
            let nfunc4 = d_dims.iter().product::<usize>();
            let q_bound = w_tot * (prepped[p].2 * prepped[q].1).max(prepped[p].1 * prepped[q].2);
            if tolerance > 0.0 && q_bound * d_pair * (nfunc4 as f64) < tolerance {
                return;
            }
            let anchor = *owners
                .iter()
                .max_by_key(|&&a| owners.iter().filter(|&&b| b == a).count())
                .unwrap();
            let mats = indices.map(|s| transforms[s]);
            let off = indices.map(|s| offsets[s]);
            let mut perms = [[0; 4]; 8];
            let mut tuples = [[usize::MAX; 4]; 8];
            let mut np = 0;
            for perm in PERMS8 {
                let tuple = perm.map(|v| indices[v]);
                if !tuples[..np].contains(&tuple) {
                    tuples[np] = tuple;
                    perms[np] = perm;
                    np += 1;
                }
            }
            let mut gamma = vec![0.0_f64; nfunc4];
            let mut g_max = 0.0_f64;
            for a in 0..d_dims[0] {
                for b in 0..d_dims[1] {
                    for c in 0..d_dims[2] {
                        for d_idx in 0..d_dims[3] {
                            let ao = [off[0] + a, off[1] + b, off[2] + c, off[3] + d_idx];
                            let mut v = 0.0;
                            for perm in &perms[..np] {
                                let r0 = ao[perm[0]] * n + ao[perm[2]];
                                let r1 = ao[perm[1]] * n + ao[perm[3]];
                                v += 0.5
                                    * (sad_density[r0] * partner[r1]
                                        + partner[r0] * sad_density[r1]);
                            }
                            let g_val = -0.25 * v;
                            g_max = g_max.max(g_val.abs());
                            gamma[((a * d_dims[1] + b) * d_dims[2] + c) * d_dims[3] + d_idx] =
                                g_val;
                        }
                    }
                }
            }
            if g_max == 0.0 || (tolerance > 0.0 && q_bound * g_max * (nfunc4 as f64) < tolerance) {
                return;
            }
            for pos in 0..4 {
                if owners[pos] == anchor {
                    continue;
                }
                for (kernel_weight, erf) in [(weights[0], false), (weights[1], true)] {
                    if kernel_weight == 0.0 {
                        continue;
                    }
                    let (raised, lowered) = if erf {
                        let len = |shift: isize| {
                            shell
                                .iter()
                                .enumerate()
                                .map(|(a, s)| {
                                    n_cart(
                                        (s.l() as isize + if a == pos { shift } else { 0 })
                                            as usize,
                                    )
                                })
                                .product()
                        };
                        let contract = |shift: isize| {
                            let mut out = vec![0.0; len(shift)];
                            let bra = if pos < 2 {
                                prepped[p].0.shifted(pos, shift)
                            } else {
                                &prepped[p].0.value
                            };
                            let ket = if pos >= 2 {
                                prepped[q].0.shifted(pos - 2, shift)
                            } else {
                                &prepped[q].0.value
                            };
                            for a in bra {
                                for b in ket {
                                    pair_into(a, b, Some(omega), &mut out);
                                }
                            }
                            out
                        };
                        (contract(1), (shell[pos].l() > 0).then(|| contract(-1)))
                    } else {
                        eri_pos_blocks(Engine::Auto, shell, pos)
                    };
                    let derivatives =
                        combine_center_derivative(shell, pos, &raised, lowered.as_deref());
                    for (axis, block) in derivatives.into_iter().enumerate() {
                        let block = to_func_eri_cached(block, shell, mats);
                        let value = kernel_weight
                            * gamma.iter().zip(block).map(|(g, v)| g * v).sum::<f64>();
                        gradient[owners[pos]][axis] += value;
                        gradient[anchor][axis] -= value;
                    }
                }
            }
        };

        let fold_bra = |mut grad: Vec<[f64; 3]>, &p: &usize| {
            let (i, j) = pairs[p];
            let ai = atoms[i];
            let aj = atoms[j];
            for &q in &ket_by_atom[ai] {
                if q > p {
                    break;
                }
                eval_quartet(p, q, &mut grad);
            }
            if aj != ai {
                for &q in &ket_by_atom[aj] {
                    if q > p {
                        break;
                    }
                    let (k, l) = pairs[q];
                    if atoms[k] == ai || atoms[l] == ai {
                        continue;
                    }
                    eval_quartet(p, q, &mut grad);
                }
            }
            grad
        };

        #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
        let gradient = active_bra
            .par_iter()
            .fold(|| vec![[0.0_f64; 3]; natom], fold_bra)
            .reduce(
                || vec![[0.0_f64; 3]; natom],
                |mut a, b| {
                    for (ra, rb) in a.iter_mut().zip(b) {
                        for axis in 0..3 {
                            ra[axis] += rb[axis];
                        }
                    }
                    a
                },
            );
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        let gradient = active_bra.iter().fold(vec![[0.0_f64; 3]; natom], fold_bra);

        if gradient.iter().flatten().any(|x| !x.is_finite()) {
            return Err(bad("bilinear exchange force nonfinite result"));
        }
        Ok(gradient)
    }
}

#[cfg(test)]
mod sad_tests {
    use super::*;
    use crate::{EriBuilder, EriKernel};

    #[test]
    fn sad_exchange_and_grad() {
        let make_basis = |disp: f64| {
            Basis::new(vec![
                Shell::new_spherical(0, [0.0, 0.0, 0.0], vec![1.2, 0.4], vec![0.7, 0.4]).unwrap(),
                Shell::new_spherical(1, [0.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
                Shell::new_spherical(0, [0.3, -0.2, 1.5 + disp], vec![0.9], vec![1.0]).unwrap(),
                Shell::new_spherical(1, [0.3, -0.2, 1.5 + disp], vec![0.5], vec![1.0]).unwrap(),
            ])
        };
        let basis = make_basis(0.0);
        let n = basis.nao();
        let atoms = basis.shell_atom();
        let offs = basis.offsets();
        let mut sad = vec![0.0_f64; n * n];
        for (si, sh_i) in basis.shells().iter().enumerate() {
            for (sj, sh_j) in basis.shells().iter().enumerate() {
                if atoms[si] != atoms[sj] {
                    continue;
                }
                for a in 0..sh_i.n_func() {
                    for b in 0..sh_j.n_func() {
                        let r = offs[si] + a;
                        let c = offs[sj] + b;
                        let val = 0.23 * ((r + c + 1) as f64 * 0.37).cos();
                        sad[r * n + c] = val;
                        sad[c * n + r] = val;
                    }
                }
            }
        }
        let weights = [0.16, 0.84];
        let omega = 0.3;
        let v_sad = basis.rsh_sad_exchange(&sad, weights, omega, 1e-13).unwrap();
        let k_coul = EriBuilder::new(&basis)
            .kernel(EriKernel::Coulomb)
            .contract_exchange_batch(&sad, 1)
            .unwrap();
        let k_erf = EriBuilder::new(&basis)
            .kernel(EriKernel::Erf { omega })
            .contract_exchange_batch(&sad, 1)
            .unwrap();
        for idx in 0..n * n {
            let expected = -0.5 * (weights[0] * k_coul[idx] + weights[1] * k_erf[idx]);
            assert!(
                (v_sad[idx] - expected).abs() < 1e-12,
                "idx={idx} r={} c={} got={} expected={}",
                idx / n,
                idx % n,
                v_sad[idx],
                expected
            );
        }

        let g_diag = basis
            .rsh_bilinear_gradient(&sad, &sad, weights, omega, 1e-13)
            .unwrap();
        let g_ref = basis
            .rsh_exchange_gradient(&[&sad], weights, omega, -0.25, 2, 64 << 20)
            .unwrap()
            .gradient;
        for a in 0..2 {
            for ax in 0..3 {
                assert!((g_diag[a][ax] - g_ref[a][ax]).abs() < 1e-12);
            }
        }
    }
}
