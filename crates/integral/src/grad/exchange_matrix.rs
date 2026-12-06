//! Derivative of the density-contracted exact exchange matrix.
use super::*;
use crate::integrals::PERMS8;

impl Basis {
    /// Return positive dK_s/dR for the full/erf weighted operator at fixed D_s.
    /// Only shell-quartet derivative blocks and AO-square outputs are retained.
    pub fn rsh_exchange_matrix_gradient(
        &self,
        densities: &[&[f64]],
        weights: [f64; 2],
        omega: f64,
        budget: usize,
    ) -> Result<Vec<Gradient1e>, IntegralError> {
        self.check_grad_l()?;
        let bad = |what| IntegralError::CoulombS8IdentityMismatch { what };
        let n = self.nao();
        let natom = self.atoms().len();
        if densities.is_empty()
            || !omega.is_finite()
            || omega <= 0.0
            || weights.iter().any(|x| !x.is_finite())
        {
            return Err(bad("invalid exchange matrix derivative parameters"));
        }
        for d in densities {
            if d.len() != n * n || d.iter().any(|x| !x.is_finite()) {
                return Err(bad("invalid exchange derivative density"));
            }
            for i in 0..n {
                for j in 0..i {
                    if (d[i * n + j] - d[j * n + i]).abs() > 1e-12 * (1.0 + d[i * n + j].abs()) {
                        return Err(bad("exchange derivative requires symmetric densities"));
                    }
                }
            }
        }
        let maximum = self
            .shells()
            .iter()
            .map(|s| n_cart(s.l() + 1))
            .max()
            .unwrap_or(1);
        let required = n
            .checked_mul(n)
            .and_then(|v| v.checked_mul(natom * 3))
            .and_then(|v| v.checked_mul(densities.len()))
            .and_then(|v| v.checked_add(maximum.checked_pow(4)?.checked_mul(24)?))
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| bad("exchange matrix derivative work overflow"))?;
        if required > budget {
            return Err(bad("exchange matrix derivative exceeds memory budget"));
        }
        let mut out: Vec<_> = densities
            .iter()
            .map(|_| Gradient1e::zeros(natom, n))
            .collect();
        let shells = self.shells();
        let atoms = self.shell_atom();
        let offsets = self.offsets();
        let pairs = canonical_shell_pairs(shells.len());
        for (p, &(i, j)) in pairs.iter().enumerate() {
            for &(k, l) in &pairs[..=p] {
                let ids = [i, j, k, l];
                let owners = ids.map(|s| atoms[s]);
                if owners.iter().all(|&a| a == owners[0]) {
                    continue;
                }
                let s = ids.map(|i| &shells[i]);
                let dims = s.map(|x| x.n_func());
                let off = ids.map(|i| offsets[i]);
                let mut tuples = Vec::with_capacity(8);
                let mut perms = Vec::with_capacity(8);
                for perm in PERMS8 {
                    let tuple = perm.map(|v| ids[v]);
                    if !tuples.contains(&tuple) {
                        tuples.push(tuple);
                        perms.push(perm);
                    }
                }
                for (weight, erf) in [(weights[0], false), (weights[1], true)] {
                    if weight == 0.0 {
                        continue;
                    }
                    // The fourth shell center follows from translation invariance.
                    for pos in 0..3 {
                        let (raised, lowered) = if erf {
                            eri_pos_blocks_erf(s, pos, omega)
                        } else {
                            eri_pos_blocks(Engine::Auto, s, pos)
                        };
                        let derivatives =
                            combine_center_derivative(s, pos, &raised, lowered.as_deref());
                        for (axis, cart) in derivatives.into_iter().enumerate() {
                            let values = to_func_eri(cart, s[0], s[1], s[2], s[3]);
                            for a in 0..dims[0] {
                                for b in 0..dims[1] {
                                    for c in 0..dims[2] {
                                        for d in 0..dims[3] {
                                            let value = weight
                                                * values[((a * dims[1] + b) * dims[2] + c)
                                                    * dims[3]
                                                    + d];
                                            let ao =
                                                [off[0] + a, off[1] + b, off[2] + c, off[3] + d];
                                            for perm in &perms {
                                                let row = ao[perm[0]];
                                                let col = ao[perm[2]];
                                                for (density, target) in
                                                    densities.iter().zip(&mut out)
                                                {
                                                    let v = value
                                                        * density[ao[perm[1]] * n + ao[perm[3]]];
                                                    target.block_mut(owners[pos], axis)
                                                        [row * n + col] += v;
                                                    target.block_mut(owners[3], axis)
                                                        [row * n + col] -= v;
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
        for target in &out {
            if target.data.iter().any(|v| !v.is_finite()) {
                return Err(bad("nonfinite exchange matrix derivative"));
            }
        }
        Ok(out)
    }
}
