//! Spin-resolved RI-MP2 completion in a common semicanonical orbital basis.
//!
//! Provenance: Callahan, Lange and Berkelbach, JCP 154, 211105 (2021),
//! DOI 10.1063/5.0049890; https://arxiv.org/pdf/2103.06180, p. 2, Eqs. (2)-(3).
//! The spin-orbital 1/4 sum gives one term for i<j,a<b in each equal-spin
//! channel and one term for every alpha/beta pair. With positive excitation
//! gaps both have coefficient -1. This kernel implements those established
//! equations; the retained/external partition is the project's assembly.
//!
//! RI factors must share one whitened auxiliary basis. Orbital energies are
//! Hartree; columns 0..nvir_p span P and the remaining columns span Q.
//! The caller owns orbital normalization, Hamiltonian alignment and subspaces.

#[derive(Clone, Copy, Debug)]
pub(crate) struct SpinSpace<'a> {
    pub nocc: usize,
    pub nvir: usize,
    pub nvir_p: usize,
    pub occupied_energies: &'a [f64],
    pub virtual_energies: &'a [f64],
    /// Contiguous (i,a,aux), with aux fastest.
    pub ri_ov: &'a [f64],
}

/// Pair counts include zero numerators and count unique spin excitations.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Mp2Completion {
    pub full: f64,
    pub retained: f64,
    pub external: f64,
    pub full_pairs: usize,
    pub retained_pairs: usize,
    pub external_pairs: usize,
}

impl SpinSpace<'_> {
    fn validate(&self, naux: usize) -> Result<usize, String> {
        let stride = self.nvir.checked_mul(naux).ok_or("RI stride overflow")?;
        let len = self.nocc.checked_mul(stride).ok_or("RI shape overflow")?;
        if self.nvir_p > self.nvir
            || self.occupied_energies.len() != self.nocc
            || self.virtual_energies.len() != self.nvir
            || self.ri_ov.len() != len
        {
            return Err("invalid MP2 orbital or RI factor shape".into());
        }
        if self
            .occupied_energies
            .iter()
            .chain(self.virtual_energies)
            .chain(self.ri_ov)
            .any(|x| !x.is_finite())
        {
            return Err("nonfinite MP2 orbital energy or RI factor".into());
        }
        Ok(stride)
    }
}

#[inline]
fn dot(x: &[f64], y: &[f64]) -> f64 {
    let mut lanes = [0.0; 4];
    let mut xs = x.chunks_exact(4);
    let mut ys = y.chunks_exact(4);
    for (x, y) in xs.by_ref().zip(ys.by_ref()) {
        for k in 0..4 {
            lanes[k] += x[k] * y[k];
        }
    }
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (&x, &y) in xs.remainder().iter().zip(ys.remainder()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn add_pair(out: &mut Mp2Completion, coupling: f64, gap: f64, in_p: bool) -> Result<(), String> {
    if !gap.is_finite() || gap <= 0.0 {
        return Err(format!(
            "MP2 pair gap must be finite and positive, got {gap}"
        ));
    }
    let energy = -(coupling * coupling) / gap;
    if !energy.is_finite() {
        return Err("nonfinite MP2 pair energy".into());
    }
    if in_p {
        out.retained += energy;
        out.retained_pairs += 1;
    } else {
        out.external += energy;
        out.external_pairs += 1;
    }
    Ok(())
}

fn same_spin(
    s: &SpinSpace<'_>,
    naux: usize,
    stride: usize,
    out: &mut Mp2Completion,
) -> Result<(), String> {
    for (i, &ei) in s.occupied_energies.iter().enumerate() {
        let oi = &s.ri_ov[i * stride..(i + 1) * stride];
        for j in i + 1..s.nocc {
            let oj = &s.ri_ov[j * stride..(j + 1) * stride];
            for (a, lia) in oi.chunks_exact(naux).enumerate() {
                let lja = &oj[a * naux..(a + 1) * naux];
                for (b, ljb) in oj.chunks_exact(naux).enumerate().skip(a + 1) {
                    let lib = &oi[b * naux..(b + 1) * naux];
                    let gap = (s.virtual_energies[a] - ei)
                        + (s.virtual_energies[b] - s.occupied_energies[j]);
                    add_pair(out, dot(lia, ljb) - dot(lib, lja), gap, b < s.nvir_p)?;
                }
            }
        }
    }
    Ok(())
}

/// Full = retained + external; external is accumulated directly, without
/// subtracting two large energies. Every permitted pair gap is checked,
/// including pairs with zero coupling. No level shift or denominator floor.
pub(crate) fn external_mp2(
    alpha: &SpinSpace<'_>,
    beta: &SpinSpace<'_>,
    naux: usize,
) -> Result<Mp2Completion, String> {
    if naux == 0 {
        return Err("MP2 requires a nonempty auxiliary basis".into());
    }
    let sa = alpha.validate(naux).map_err(|e| format!("alpha: {e}"))?;
    let sb = beta.validate(naux).map_err(|e| format!("beta: {e}"))?;
    let mut out = Mp2Completion::default();
    same_spin(alpha, naux, sa, &mut out)?;
    same_spin(beta, naux, sb, &mut out)?;
    for (i, &ei) in alpha.occupied_energies.iter().enumerate() {
        let oi = &alpha.ri_ov[i * sa..(i + 1) * sa];
        for (j, &ej) in beta.occupied_energies.iter().enumerate() {
            let oj = &beta.ri_ov[j * sb..(j + 1) * sb];
            for (a, lia) in oi.chunks_exact(naux).enumerate() {
                for (b, ljb) in oj.chunks_exact(naux).enumerate() {
                    let gap = (alpha.virtual_energies[a] - ei) + (beta.virtual_energies[b] - ej);
                    add_pair(
                        &mut out,
                        dot(lia, ljb),
                        gap,
                        a < alpha.nvir_p && b < beta.nvir_p,
                    )?;
                }
            }
        }
    }
    out.full = out.retained + out.external;
    out.full_pairs = out.retained_pairs + out.external_pairs;
    if !out.full.is_finite() {
        return Err("nonfinite accumulated MP2 energy".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn space<'a>(o: &'a [f64], v: &'a [f64], p: usize, l: &'a [f64]) -> SpinSpace<'a> {
        SpinSpace {
            nocc: o.len(),
            nvir: v.len(),
            nvir_p: p,
            occupied_energies: o,
            virtual_energies: v,
            ri_ov: l,
        }
    }

    fn close(a: f64, b: f64) {
        assert!(
            (a - b).abs() < 2e-13 * (1.0 + a.abs().max(b.abs())),
            "{a} != {b}"
        );
    }

    #[test]
    fn identical_spins_match_explicit_restricted_formula() {
        let l: Vec<f64> = (0..30)
            .map(|i| ((i * 7 + 3) % 19) as f64 * 0.03 - 0.2)
            .collect();
        let s = space(&[-0.8, -0.5], &[0.2, 0.5, 0.9], 2, &l);
        let eri = |i: usize, a: usize, j: usize, b: usize| {
            (0..5)
                .map(|p| l[(i * 3 + a) * 5 + p] * l[(j * 3 + b) * 5 + p])
                .sum::<f64>()
        };
        let restricted = |nv: usize| {
            let mut e = 0.0;
            for i in 0..2 {
                for j in 0..2 {
                    for a in 0..nv {
                        for b in 0..nv {
                            let coulomb = eri(i, a, j, b);
                            let exchange = eri(i, b, j, a);
                            let gap = s.virtual_energies[a] + s.virtual_energies[b]
                                - s.occupied_energies[i]
                                - s.occupied_energies[j];
                            e -= coulomb * (2.0 * coulomb - exchange) / gap;
                        }
                    }
                }
            }
            e
        };
        let r = external_mp2(&s, &s, 5).unwrap();
        close(r.full, restricted(3));
        close(r.retained, restricted(2));
        close(r.external, restricted(3) - restricted(2));
        assert_eq!(
            (r.full_pairs, r.retained_pairs, r.external_pairs),
            (42, 18, 24)
        );
        let one = space(&[-0.5], &[0.3], 0, &[0.3, 0.4]);
        close(external_mp2(&one, &one, 2).unwrap().external, -0.0390625);
    }

    #[test]
    fn one_electron_has_zero_pair_correlation() {
        let a = space(&[-0.8], &[0.2, 0.4], 1, &[0.3, 0.2, -0.1, 0.5]);
        let b = space(&[], &[0.2, 0.4], 1, &[]);
        let r = external_mp2(&a, &b, 2).unwrap();
        assert_eq!(
            (r.full, r.retained, r.external, r.full_pairs),
            (0.0, 0.0, 0.0, 0)
        );
    }

    #[test]
    fn empty_q_cancels_exactly() {
        let s = space(&[-0.7], &[0.2, 0.6], 2, &[0.2, 0.4]);
        let r = external_mp2(&s, &s, 1).unwrap();
        assert!(r.full < 0.0);
        assert_eq!(r.full, r.retained);
        assert_eq!((r.external, r.external_pairs), (0.0, 0));
    }

    #[test]
    fn independent_spin_rotations_within_degenerate_p_and_q_preserve_energy() {
        let l: Vec<f64> = (0..16).map(|i| (i as f64 - 6.0) * 0.07).collect();
        let rotate = |p: (f64, f64), q: (f64, f64)| {
            let mut r = l.clone();
            for i in 0..2 {
                for (block, (c, s)) in [p, q].into_iter().enumerate() {
                    for k in 0..2 {
                        let x = (i * 4 + block * 2) * 2 + k;
                        r[x] = c * l[x] + s * l[x + 2];
                        r[x + 2] = -s * l[x] + c * l[x + 2];
                    }
                }
            }
            r
        };
        let la = rotate((0.6, 0.8), (0.8, -0.6));
        let lb = rotate((0.8, 0.6), (-0.6, 0.8));
        let s = space(&[-0.8, -0.4], &[0.2, 0.2, 0.7, 0.7], 2, &l);
        let a = SpinSpace { ri_ov: &la, ..s };
        let b = SpinSpace { ri_ov: &lb, ..s };
        let before = external_mp2(&s, &s, 2).unwrap();
        let after = external_mp2(&a, &b, 2).unwrap();
        close(before.full, after.full);
        close(before.retained, after.retained);
        close(before.external, after.external);
        assert!(before.external.abs() > 1e-5);
    }

    #[test]
    fn disconnected_fragments_add_with_offsets_and_degenerate_occupied_rotation() {
        // Fragment A has two RI auxiliaries and B has three. Native virtuals
        // from both fragments precede all external virtuals in the union.
        fn join(
            a: &SpinSpace<'_>,
            b: &SpinSpace<'_>,
            shifts: [f64; 2],
        ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
            let spaces = [a, b];
            let naux = [2, 3];
            let mut occupied = Vec::new();
            for (owner, s) in spaces.iter().enumerate() {
                occupied.extend(s.occupied_energies.iter().map(|e| e + shifts[owner]));
            }
            let mut map = Vec::new();
            for retained in [true, false] {
                for (owner, s) in spaces.iter().enumerate() {
                    let range = if retained {
                        0..s.nvir_p
                    } else {
                        s.nvir_p..s.nvir
                    };
                    map.extend(range.map(|v| (owner, v)));
                }
            }
            let virtuals = map
                .iter()
                .map(|&(owner, v)| spaces[owner].virtual_energies[v] + shifts[owner])
                .collect::<Vec<_>>();
            let nv = virtuals.len();
            let mut factors = vec![0.0; occupied.len() * nv * 5];
            let (mut occupied_offset, mut auxiliary_offset) = (0, 0);
            for (owner, s) in spaces.iter().enumerate() {
                let na = naux[owner];
                for i in 0..s.nocc {
                    for (v, &(fragment, local_v)) in map.iter().enumerate() {
                        if owner == fragment {
                            let source = (i * s.nvir + local_v) * na;
                            let target = ((occupied_offset + i) * nv + v) * 5 + auxiliary_offset;
                            factors[target..target + na]
                                .copy_from_slice(&s.ri_ov[source..source + na]);
                        }
                    }
                }
                occupied_offset += s.nocc;
                auxiliary_offset += na;
            }
            (occupied, virtuals, factors)
        }

        let a = space(&[-0.7], &[0.4, 0.8], 1, &[0.25, 0.15, -0.2, 0.35]);
        let ba = [
            0.1, 0.3, -0.2, -0.2, 0.25, 0.15, 0.4, -0.1, 0.2, 0.15, 0.3, 0.2, 0.2, 0.1, -0.3, -0.1,
            0.2, 0.3,
        ];
        let bb = [
            0.2, 0.4, -0.1, 0.1, 0.3, -0.2, -0.2, 0.25, 0.15, 0.4, -0.1, 0.2,
        ];
        let b_alpha = space(&[-0.9, -0.9], &[0.3, 0.7, 0.7], 1, &ba);
        let b_beta = space(&[-0.8], &[0.25, 0.25, 0.7, 0.7], 2, &bb);
        let ea = external_mp2(&a, &a, 2).unwrap();
        let eb = external_mp2(&b_alpha, &b_beta, 3).unwrap();
        assert!(ea.external < -1e-6 && eb.external < -1e-6);

        // Both offsets preserve positive gaps, including uncoupled charge-transfer pairs.
        for shifts in [[0.0, 0.0], [0.17, -0.13]] {
            let (oa, va, mut la) = join(&a, &b_alpha, shifts);
            let (ob, vb, lb) = join(&a, &b_beta, shifts);
            // Rotate B's two degenerate alpha occupied orbitals after joining.
            let stride = va.len() * 5;
            for k in 0..stride {
                let x = stride + k;
                let y = 2 * stride + k;
                let (left, right) = (la[x], la[y]);
                la[x] = 0.6 * left + 0.8 * right;
                la[y] = -0.8 * left + 0.6 * right;
            }
            let alpha = space(&oa, &va, a.nvir_p + b_alpha.nvir_p, &la);
            let beta = space(&ob, &vb, a.nvir_p + b_beta.nvir_p, &lb);
            let combined = external_mp2(&alpha, &beta, 5).unwrap();
            close(combined.full, ea.full + eb.full);
            close(combined.retained, ea.retained + eb.retained);
            close(combined.external, ea.external + eb.external);
        }
    }

    #[test]
    fn invalid_pair_gaps_shapes_and_nonfinite_inputs_are_errors() {
        for ev in [0.0, -0.1, f64::MAX] {
            let v = [ev];
            let s = space(&[0.0], &v, 0, &[0.0]);
            assert!(external_mp2(&s, &s, 1).unwrap_err().contains("gap"));
        }
        let s = space(&[-0.5], &[0.3], 0, &[0.2]);
        for bad in [
            SpinSpace { nvir_p: 2, ..s },
            SpinSpace { ri_ov: &[], ..s },
            SpinSpace {
                ri_ov: &[f64::NAN],
                ..s
            },
            SpinSpace {
                occupied_energies: &[f64::INFINITY],
                ..s
            },
        ] {
            assert!(external_mp2(&bad, &s, 1).is_err());
        }
    }
}
