use crate::math::am::{cart_components_ref, cart_index};
use crate::math::norm::cart_norm;
use crate::{shell_transform_ref, Basis, IntegralError, Shell};
use ndarray::Array2;

struct Shift {
    raised: bool,
    shell: usize,
    /// Each row maps one original AO to Cartesian functions of a shifted shell.
    axes: [Vec<Vec<(usize, f64)>>; 3],
}

fn gradient(shell: &Shell, shells: &mut Vec<Shell>) -> Result<Vec<Shift>, IntegralError> {
    let mut shifts = Vec::new();
    for raise in [false, true] {
        if !raise && shell.l() == 0 {
            continue;
        }
        let l = if raise { shell.l() + 1 } else { shell.l() - 1 };
        let coeff = shell
            .exponents()
            .iter()
            .enumerate()
            .map(|(p, &exp)| {
                let factor = if raise { -2. * exp } else { 1. };
                factor * shell.primitive_coeff(p) / cart_norm(exp, l, 0, 0)
            })
            .collect();
        let id = shells.len();
        shells.push(Shell::new(
            l,
            shell.center(),
            shell.exponents().to_vec(),
            coeff,
        )?);
        let axes = std::array::from_fn(|axis| {
            (0..shell.n_func())
                .map(|u| {
                    let mut row = Vec::new();
                    for (c, &power) in cart_components_ref(shell.l()).iter().enumerate() {
                        let mut w = shell_transform_ref(shell)
                            .map_or(f64::from(u == c), |t| t[u * shell.n_cart() + c]);
                        let mut p = power;
                        if raise {
                            p[axis] += 1;
                        } else if p[axis] > 0 {
                            w *= p[axis] as f64;
                            p[axis] -= 1;
                        } else {
                            continue;
                        }
                        if w != 0. {
                            row.push((cart_index(p), w));
                        }
                    }
                    row
                })
                .collect()
        });
        shifts.push(Shift {
            raised: raise,
            shell: id,
            axes,
        });
    }
    Ok(shifts)
}

impl Basis {
    /// Exact one-center SOMF(1X) contribution before the factor 1/(2c²).
    /// All four shell centers coincide. The input is the spin-summed AO density.
    pub fn atomic_somf(&self, density: &Array2<f64>) -> Result<[Array2<f64>; 3], IntegralError> {
        let n = self.nao();
        if density.dim() != (n, n) {
            return Err(IntegralError::GammaLengthMismatch {
                expected: n * n,
                got: density.len(),
            });
        }
        // Antisymmetrizing the mean field selects the symmetric part of the density.
        let density = (density + &density.t()) * 0.5;
        let mut shells = self.shells().to_vec();
        let shifts = self
            .shells()
            .iter()
            .map(|s| gradient(s, &mut shells))
            .collect::<Result<Vec<_>, _>>()?;
        let expanded = Basis::new(shells);
        let offsets = self.offsets();
        let mut out = std::array::from_fn(|_| Array2::<f64>::zeros((n, n)));
        for center in self.atoms() {
            let atom: Vec<_> = self
                .shells()
                .iter()
                .enumerate()
                .filter(|(_, s)| s.center() == center)
                .map(|(i, _)| i)
                .collect();
            for (ii, &i) in atom.iter().enumerate() {
                for &j in &atom[..=ii] {
                    let a = &self.shells()[i];
                    let b = &self.shells()[j];
                    // Two radial gradients at a common center have zero cross product.
                    if a.l() == 0 && b.l() == 0 {
                        continue;
                    }
                    for (kk, &k) in atom.iter().enumerate() {
                        for &l in &atom[..=kk] {
                            let c = &self.shells()[k];
                            let d = &self.shells()[l];
                            if (a.l() + b.l() + c.l() + d.l()) % 2 != 0 {
                                continue;
                            }
                            let cd = c.n_func() * d.n_func();
                            let mut block: [Vec<f64>; 3] =
                                std::array::from_fn(|_| vec![0.; a.n_func() * b.n_func() * cd]);
                            for sa in &shifts[i] {
                                for sb in &shifts[j] {
                                    if sa.raised && sb.raised {
                                        continue;
                                    }
                                    let eri = expanded.eri_block(sa.shell, sb.shell, k, l);
                                    let nb = expanded.shells()[sb.shell].n_func();
                                    for u in 0..a.n_func() {
                                        let end = if i == j { u } else { b.n_func() };
                                        for v in 0..end {
                                            let pq = (u * b.n_func() + v) * cd;
                                            for (axis, component) in block.iter_mut().enumerate() {
                                                let (x, y) = ((axis + 1) % 3, (axis + 2) % 3);
                                                let values = &mut component[pq..pq + cd];
                                                for (f, g, sign) in [(x, y, 1.), (y, x, -1.)] {
                                                    for &(aa, wa) in &sa.axes[f][u] {
                                                        for &(bb, wb) in &sb.axes[g][v] {
                                                            let scale = sign * wa * wb;
                                                            let start = (aa * nb + bb) * cd;
                                                            for (dst, &val) in values
                                                                .iter_mut()
                                                                .zip(&eri[start..start + cd])
                                                            {
                                                                *dst += scale * val;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            // G(pq,rs) is odd in pq and even in rs. Its second
                            // exchange contraction is the negative transpose of the first.
                            for (h, component) in out.iter_mut().zip(&block) {
                                for u in 0..a.n_func() {
                                    let p = offsets[i] + u;
                                    let end = if i == j { u } else { b.n_func() };
                                    for v in 0..end {
                                        let q = offsets[j] + v;
                                        let pq = (u * b.n_func() + v) * cd;
                                        for w in 0..c.n_func() {
                                            let r = offsets[k] + w;
                                            let end = if k == l { w + 1 } else { d.n_func() };
                                            for t in 0..end {
                                                let s = offsets[l] + t;
                                                let g = component[pq + w * d.n_func() + t];
                                                let weight = if r == s { 1. } else { 2. };
                                                h[[p, q]] += weight * g * density[[r, s]];
                                                let ex = 1.5 * g;
                                                h[[p, s]] -= ex * density[[q, r]];
                                                h[[q, s]] += ex * density[[p, r]];
                                                if r != s {
                                                    h[[p, r]] -= ex * density[[q, s]];
                                                    h[[q, r]] += ex * density[[p, s]];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for h in &mut out {
            *h = &*h - &h.t();
        }
        Ok(out)
    }
}
