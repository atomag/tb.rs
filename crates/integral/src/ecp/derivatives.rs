//! Analytical ECP matrix gradients and density-contracted nuclear Hessians.
use super::*;
use crate::grad::Gradient1e;
use crate::hess::HessianContract;
use std::collections::BTreeMap;

// Each term stores a Cartesian monomial, a power of 2*alpha, and its coefficient.
fn shifted(component: [usize; 3], axes: &[usize]) -> Vec<([usize; 3], usize, f64)> {
    let mut terms = vec![(component, 0, 1.0)];
    for &axis in axes {
        let mut next = BTreeMap::new();
        for (p, power, coefficient) in terms {
            let mut raised = p;
            raised[axis] += 1;
            *next.entry((raised, power + 1)).or_insert(0.0) += coefficient;
            if p[axis] != 0 {
                let mut lowered = p;
                lowered[axis] -= 1;
                *next.entry((lowered, power)).or_insert(0.0) -= coefficient * p[axis] as f64;
            }
        }
        terms = next.into_iter().map(|((p, n), c)| (p, n, c)).collect();
    }
    terms
}

struct Pair<'a> {
    a: &'a Shell,
    b: &'a Shell,
    center: [f64; 3],
    ecp: &'a Ecp,
    rsh: &'a Rsh,
    blocks: BTreeMap<(usize, usize, usize, usize), Vec<f64>>,
}

impl Pair<'_> {
    fn derivative(&mut self, axes_a: &[usize], axes_b: &[usize]) -> Vec<f64> {
        let ca = cart_components(self.a.l());
        let cb = cart_components(self.b.l());
        let mut out = vec![0.0; ca.len() * cb.len()];
        let shifts_a: Vec<_> = ca.iter().map(|&p| shifted(p, axes_a)).collect();
        let shifts_b: Vec<_> = cb.iter().map(|&p| shifted(p, axes_b)).collect();
        for (ia, terms_a) in shifts_a.iter().enumerate() {
            for (ib, terms_b) in shifts_b.iter().enumerate() {
                for &(pa, wa, sa) in terms_a {
                    for &(pb, wb, sb) in terms_b {
                        let la = pa.iter().sum();
                        let lb = pb.iter().sum();
                        let key = (la, lb, wa, wb);
                        let values = self.blocks.entry(key).or_insert_with(|| {
                            let weights = |s: &Shell, power: usize| -> Vec<f64> {
                                s.exponents()
                                    .iter()
                                    .enumerate()
                                    .map(|(p, &alpha)| {
                                        s.primitive_coeff(p) * (2.0 * alpha).powi(power as i32)
                                    })
                                    .collect()
                            };
                            let aw = weights(self.a, wa);
                            let bw = weights(self.b, wb);
                            let a = EcpSide {
                                l: la,
                                cv: std::array::from_fn(|i| self.a.center()[i] - self.center[i]),
                                exps: self.a.exponents(),
                                wts: &aw,
                            };
                            let b = EcpSide {
                                l: lb,
                                cv: std::array::from_fn(|i| self.b.center()[i] - self.center[i]),
                                exps: self.b.exponents(),
                                wts: &bw,
                            };
                            let mut block =
                                vec![0.0; cart_components(la).len() * cart_components(lb).len()];
                            ecp_sides_into(&a, &b, self.ecp, self.rsh, &mut block);
                            block
                        });
                        let ac = cart_components(la);
                        let bc = cart_components(lb);
                        let i = ac.iter().position(|p| *p == pa).unwrap();
                        let j = bc.iter().position(|p| *p == pb).unwrap();
                        out[ia * cb.len() + ib] += sa * sb * values[i * bc.len() + j];
                    }
                }
            }
        }
        // Raised integrals use original AO normalization and the original spherical transforms.
        to_func_1e(out, self.a, self.b)
    }
}

impl Basis {
    fn ecp_derivative_tables(&self, ecps: &[Ecp], order: usize) -> Result<Rsh, IntegralError> {
        for shell in self.shells() {
            if shell.l() > MAX_ECP_GRAD_L {
                return Err(IntegralError::AngularMomentumTooHighForGradient {
                    l: shell.l(),
                    max: MAX_ECP_GRAD_L,
                });
            }
        }
        for e in ecps {
            assert!(
                e.atom < self.atoms().len(),
                "ECP atom is outside the basis atom list"
            );
            assert!(
                e.semilocal.len() <= MAX_ECP_GRAD_PROJ,
                "ECP projectors exceed l=4"
            );
        }
        let la = self.shells().iter().map(Shell::l).max().unwrap_or(0) + order;
        let lp = ecps
            .iter()
            .map(|e| e.semilocal.len())
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        Ok(Rsh::new((2 * la).max(lp + la)))
    }

    /// Nuclear ECP matrix derivatives in `[atom, axis, AO, AO]` order.
    pub fn ecp_grad(&self, ecps: &[Ecp]) -> Result<Gradient1e, IntegralError> {
        let mut out = Gradient1e::zeros(self.atoms().len(), self.nao());
        if ecps.is_empty() {
            return Ok(out);
        }
        let rsh = self.ecp_derivative_tables(ecps, 1)?;
        let offsets = self.offsets();
        let atoms = self.shell_atom();
        for (si, a) in self.shells().iter().enumerate() {
            for (sj, b) in self.shells().iter().enumerate() {
                for ecp in ecps {
                    let mut pair = Pair {
                        a,
                        b,
                        center: self.atoms()[ecp.atom],
                        ecp,
                        rsh: &rsh,
                        blocks: BTreeMap::new(),
                    };
                    for side in 0..2 {
                        let atom = [atoms[si], atoms[sj]][side];
                        if atom == ecp.atom {
                            continue;
                        }
                        for axis in 0..3 {
                            let axes = [axis];
                            let block = if side == 0 {
                                pair.derivative(&axes, &[])
                            } else {
                                pair.derivative(&[], &axes)
                            };
                            for (target, sign) in [(atom, 1.0), (ecp.atom, -1.0)] {
                                let dest = out.block_mut(target, axis);
                                for i in 0..a.n_func() {
                                    for j in 0..b.n_func() {
                                        dest[(offsets[si] + i) * self.nao() + offsets[sj] + j] +=
                                            sign * block[i * b.n_func() + j];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Fixed-density second ECP derivative, with no displaced integral evaluations.
    pub fn ecp_hess_contract(
        &self,
        ecps: &[Ecp],
        density: &[f64],
    ) -> Result<HessianContract, IntegralError> {
        let n = self.nao();
        if density.len() != n * n {
            return Err(IntegralError::GammaLengthMismatch {
                expected: n * n,
                got: density.len(),
            });
        }
        let mut out = HessianContract::zeros(self.atoms().len());
        if ecps.is_empty() {
            return Ok(out);
        }
        let rsh = self.ecp_derivative_tables(ecps, 2)?;
        let offsets = self.offsets();
        let atoms = self.shell_atom();
        for (si, a) in self.shells().iter().enumerate() {
            for (sj, b) in self.shells().iter().enumerate() {
                let (oa, ob) = (offsets[si], offsets[sj]);
                let density: Vec<_> = (0..a.n_func())
                    .flat_map(|i| (0..b.n_func()).map(move |j| density[(oa + i) * n + ob + j]))
                    .collect();
                if density.iter().all(|&v| v == 0.0) {
                    continue;
                }
                for ecp in ecps {
                    let mut pair = Pair {
                        a,
                        b,
                        center: self.atoms()[ecp.atom],
                        ecp,
                        rsh: &rsh,
                        blocks: BTreeMap::new(),
                    };
                    for first in 0..2 {
                        let atom_a = [atoms[si], atoms[sj]][first];
                        if atom_a == ecp.atom {
                            continue;
                        }
                        for second in 0..2 {
                            let atom_b = [atoms[si], atoms[sj]][second];
                            if atom_b == ecp.atom {
                                continue;
                            }
                            for x in 0..3 {
                                for y in 0..3 {
                                    let mut aa = Vec::new();
                                    let mut bb = Vec::new();
                                    if first == 0 {
                                        aa.push(x);
                                    } else {
                                        bb.push(x);
                                    }
                                    if second == 0 {
                                        aa.push(y);
                                    } else {
                                        bb.push(y);
                                    }
                                    let block = pair.derivative(&aa, &bb);
                                    let value =
                                        block.iter().zip(&density).map(|(v, d)| v * d).sum::<f64>();
                                    // d_C = -(d_A+d_B) applies independently to both derivative indices.
                                    for (ta, sa) in [(atom_a, 1.0), (ecp.atom, -1.0)] {
                                        for (tb, sb) in [(atom_b, 1.0), (ecp.atom, -1.0)] {
                                            out.add([ta, tb], [x, y], sa * sb * value);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}
