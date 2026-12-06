//! Kernel-specific RI adjoint contractions. Coefficients are independent packed
//! AO-pair derivatives; shell blocks are streamed and no AO four-index array is built.
use super::*;
#[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
use rayon::prelude::*;

fn invalid(what: &'static str) -> IntegralError {
    IntegralError::CoulombS8IdentityMismatch { what }
}
fn validate(kernel: EriKernel, values: &[f64], expected: usize) -> Result<(), IntegralError> {
    if let EriKernel::Erf { omega } | EriKernel::Erfc { omega } = kernel {
        if !omega.is_finite() || omega <= 0.0 {
            return Err(invalid("RI gradient requires finite positive omega"));
        }
    }
    if values.len() != expected {
        return Err(IntegralError::GammaLengthMismatch {
            expected,
            got: values.len(),
        });
    }
    if values.iter().any(|x| !x.is_finite()) {
        return Err(invalid("nonfinite RI gradient adjoint"));
    }
    Ok(())
}
pub(crate) fn axes(shells: [&Shell; 4], pos: usize, kernel: EriKernel) -> [Vec<f64>; 3] {
    match kernel {
        EriKernel::Coulomb => quartet_grad_eri_pos(Engine::Auto, shells, pos),
        EriKernel::Erf { omega } => {
            let (raised, lowered) = eri_pos_blocks_erf(shells, pos, omega);
            combine_center_derivative(shells, pos, &raised, lowered.as_deref())
        }
        EriKernel::Erfc { omega } => {
            let (raised, lowered) = eri_pos_blocks_erfc(shells, pos, omega);
            combine_center_derivative(shells, pos, &raised, lowered.as_deref())
        }
    }
}
fn workers(requested: usize, jobs: usize) -> usize {
    #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
    let available = rayon::current_num_threads();
    #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
    let available = 1;
    requested.max(1).min(available).min(jobs.max(1))
}
fn reduce(parts: Vec<Vec<[f64; 3]>>, natom: usize) -> Result<Vec<[f64; 3]>, IntegralError> {
    let mut gradient = vec![[0.0; 3]; natom];
    for part in parts {
        for (g, p) in gradient.iter_mut().zip(part) {
            for axis in 0..3 {
                g[axis] += p[axis];
            }
        }
    }
    if gradient.iter().flatten().any(|x| !x.is_finite()) {
        return Err(invalid("RI gradient overflow"));
    }
    Ok(gradient)
}
impl Basis {
    /// Contract one ordered three-center shell block with an AO adjoint.
    /// The result is dE/dR for the bra, ket and auxiliary centers, in that order.
    /// The adjoint uses row-major (bra, ket, auxiliary) function order.
    pub fn eri_3c_shell_pullback(
        &self,
        aux: &Basis,
        shells: [usize; 3],
        adjoint: &[f64],
        kernel: EriKernel,
    ) -> Result<[[f64; 3]; 3], IntegralError> {
        let a = self
            .shells()
            .get(shells[0])
            .ok_or_else(|| invalid("RI bra shell index"))?;
        let b = self
            .shells()
            .get(shells[1])
            .ok_or_else(|| invalid("RI ket shell index"))?;
        let p = aux
            .shells()
            .get(shells[2])
            .ok_or_else(|| invalid("RI auxiliary shell index"))?;
        if [a, b, p].iter().any(|s| s.l() > MAX_GRAD_L) {
            return Err(invalid(
                "RI shell gradient angular momentum exceeds MAX_GRAD_L",
            ));
        }
        validate(kernel, adjoint, a.n_func() * b.n_func() * p.n_func())?;
        let dummy = unit_s(p.center());
        let mut gradient = [[0.0; 3]; 3];
        for position in 0..2 {
            for (axis, block) in axes([a, b, p, &dummy], position, kernel)
                .into_iter()
                .enumerate()
            {
                let block = to_func_eri(block, a, b, p, &dummy);
                let value = block.iter().zip(adjoint).map(|(v, w)| v * w).sum::<f64>();
                gradient[position][axis] = value;
                gradient[2][axis] -= value;
            }
        }
        Ok(gradient)
    }

    /// Contract one ordered two-center metric shell block.
    /// The result contains derivatives for the two centers; the adjoint is row-major.
    pub fn eri_2c_shell_pullback(
        &self,
        other: &Basis,
        shells: [usize; 2],
        adjoint: &[f64],
        kernel: EriKernel,
    ) -> Result<[[f64; 3]; 2], IntegralError> {
        let a = self
            .shells()
            .get(shells[0])
            .ok_or_else(|| invalid("RI metric bra shell index"))?;
        let b = other
            .shells()
            .get(shells[1])
            .ok_or_else(|| invalid("RI metric ket shell index"))?;
        if a.l() > MAX_GRAD_L || b.l() > MAX_GRAD_L {
            return Err(invalid(
                "RI metric gradient angular momentum exceeds MAX_GRAD_L",
            ));
        }
        validate(kernel, adjoint, a.n_func() * b.n_func())?;
        let (da, db) = (unit_s(a.center()), unit_s(b.center()));
        let mut gradient = [[0.0; 3]; 2];
        for (axis, block) in axes([a, &da, b, &db], 0, kernel).into_iter().enumerate() {
            let block = to_func_eri(block, a, &da, b, &db);
            let value = block.iter().zip(adjoint).map(|(v, w)| v * w).sum::<f64>();
            gradient[0][axis] = value;
            gradient[1][axis] = -value;
        }
        Ok(gradient)
    }

    /// Contract d(mu nu|P) for Coulomb or erf with a packed-pair adjoint.
    /// `gamma[pair(mu,nu)*naux+P]` is the derivative with respect to the
    /// independent symmetric pair, so off-diagonal multiplicities belong to gamma.
    /// Auxiliary centers must have the same order as the primary centers.
    pub fn eri_3c_grad_contract_packed_kernel(
        &self,
        aux: &Basis,
        gamma: &[f64],
        kernel: EriKernel,
        requested_workers: usize,
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        self.check_grad_l()?;
        aux.check_grad_l()?;
        let atoms = self.atoms();
        if aux.atoms() != atoms {
            return Err(IntegralError::ChargeNotOnAtom {
                center: first_mismatched_atom(&atoms, &aux.atoms()),
            });
        }
        let n = self.nao();
        let m = aux.nao();
        let expected = n
            .checked_add(1)
            .and_then(|k| n.checked_mul(k))
            .map(|k| k / 2)
            .and_then(|k| k.checked_mul(m))
            .ok_or_else(|| invalid("RI three-center gradient size overflow"))?;
        validate(kernel, gamma, expected)?;
        let pairs = canonical_shell_pairs(self.shells().len());
        let workers = workers(requested_workers, pairs.len());
        let ao_atom = self.shell_atom();
        let aux_atom = aux.shell_atom();
        let off = self.offsets();
        let aoff = aux.offsets();
        let run = |worker| {
            let mut gradient = vec![[0.0; 3]; atoms.len()];
            for ij in (worker..pairs.len()).step_by(workers) {
                let (i, j) = pairs[ij];
                let sa = &self.shells()[i];
                let sb = &self.shells()[j];
                for (p, sp) in aux.shells().iter().enumerate() {
                    let owners = [ao_atom[i], ao_atom[j], aux_atom[p]];
                    if owners.iter().all(|a| *a == owners[0]) {
                        continue;
                    }
                    let anchor = *owners
                        .iter()
                        .max_by_key(|&&a| owners.iter().filter(|&&b| b == a).count())
                        .unwrap();
                    let dummy = unit_s(sp.center());
                    let quartet = [sa, sb, sp, &dummy];
                    for pos in 0..3 {
                        if owners[pos] == anchor {
                            continue;
                        }
                        for (axis, block) in axes(quartet, pos, kernel).into_iter().enumerate() {
                            let block = to_func_eri(block, sa, sb, sp, &dummy);
                            let mut value = 0.0;
                            for a in 0..sa.n_func() {
                                let mu = off[i] + a;
                                for b in 0..sb.n_func() {
                                    let nu = off[j] + b;
                                    if mu < nu {
                                        continue;
                                    }
                                    let pair = mu * (mu + 1) / 2 + nu;
                                    let start = (a * sb.n_func() + b) * sp.n_func();
                                    for c in 0..sp.n_func() {
                                        value += gamma[pair * m + aoff[p] + c] * block[start + c];
                                    }
                                }
                            }
                            gradient[owners[pos]][axis] += value;
                            gradient[anchor][axis] -= value;
                        }
                    }
                }
            }
            gradient
        };
        #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
        let parts = (0..workers).into_par_iter().map(run).collect();
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        let parts = (0..workers).map(run).collect();
        reduce(parts, atoms.len())
    }

    /// Contract sum_PQ gamma[P,Q] d(P|Q) with a kernel-specific metric.
    /// gamma is a full row-major matrix; both triangular coefficients are included.
    pub fn eri_2c_grad_contract_kernel(
        &self,
        gamma: &[f64],
        kernel: EriKernel,
        requested_workers: usize,
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        self.check_grad_l()?;
        let n = self.nao();
        validate(
            kernel,
            gamma,
            n.checked_mul(n)
                .ok_or_else(|| invalid("RI metric size overflow"))?,
        )?;
        let atoms = self.atoms();
        let owners = self.shell_atom();
        let off = self.offsets();
        let shells = self.shells();
        let pairs = canonical_shell_pairs(shells.len());
        let workers = workers(requested_workers, pairs.len());
        let run = |worker| {
            let mut gradient = vec![[0.0; 3]; atoms.len()];
            for ij in (worker..pairs.len()).step_by(workers) {
                let (i, j) = pairs[ij];
                if owners[i] == owners[j] {
                    continue;
                }
                let (a, b) = (&shells[i], &shells[j]);
                let (da, db) = (unit_s(a.center()), unit_s(b.center()));
                for (axis, block) in axes([a, &da, b, &db], 0, kernel).into_iter().enumerate() {
                    let block = to_func_eri(block, a, &da, b, &db);
                    let mut value = 0.0;
                    for mu in 0..a.n_func() {
                        for nu in 0..b.n_func() {
                            let (p, q) = (off[i] + mu, off[j] + nu);
                            value +=
                                (gamma[p * n + q] + gamma[q * n + p]) * block[mu * b.n_func() + nu];
                        }
                    }
                    gradient[owners[i]][axis] += value;
                    gradient[owners[j]][axis] -= value;
                }
            }
            gradient
        };
        #[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
        let parts = (0..workers).into_par_iter().map(run).collect();
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        let parts = (0..workers).map(run).collect();
        reduce(parts, atoms.len())
    }
}
