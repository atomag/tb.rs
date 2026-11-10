// SPDX-License-Identifier: MPL-2.0
//! Fixed-chart analytic derivative of the wgxtb coupled-cluster correction `E_CC`.
//!
//! # Scope
//!
//! `E_CC` (`de_cc` of `evaluate_subspace_ccsd_t_with_frame`) is a function of
//!
//! * the active-space MO integrals `g = (pq|rs)` (RI, from the active MO coefficients),
//! * the diagonal pseudo-Fock entries `F_p` (occupied `f_nat_diag[i] - 1/2 (ii|ii)`, native
//!   virtual `f_nat_diag[a] + 1/2 (aa|aa)`, external virtual
//!   `eps_homo_nat + max(eps_ext_phys - eps_homo_phys, 0.5) + 1/2 (aa|aa)`),
//! * the discrete choices (active window, which external virtuals, the stretch branch).
//!
//! This module differentiates `E_CC` with respect to the continuous tensors `g` and `F` at
//! converged amplitudes and returns the adjoints `dE/dg`, `dE/dF` as plain tensors, plus the
//! contraction with the RI factor at fixed MO coefficients (`dE/dC`, the RI-factor adjoint).
//! Production code uses no finite differences (they appear only in the tests).
//!
//! # The functional
//!
//! With `E_corr`, `E_mp2`, `E_T` from the RCCSD(T) solver on the pseudo-Hamiltonian,
//! `e_pp = sum_{ij,ab in pp} tau_ijab theta(g)_ijab` (`tau = t2 + t1 t1`,
//! `theta(g)_ijab = 2 (ia|jb) - (ib|ja)`), `e_mp2_pp` the same sum with `tau -> (ia|jb)/D_ijab`
//! (`D = e_i + e_j - e_a - e_b`), `e_str = sum_{i, a in pp: |t_iiaa| > 0.095} (|t_iiaa| - 0.095) tau_iiaa (ia|ia)`:
//!
//! ```text
//! F = w_ext (E_corr - E_mp2) + (w_pp - w_ext) (e_pp - e_mp2_pp) + w_t E_T + w_s e_str
//! ```
//!
//! (`w_pp = 0.40, w_ext = 2.2, w_t = 1.4, w_s = 4.5`; identical to the energy code since
//! `de_ho_ext = (E_corr - E_mp2) - de_ho_pp`.) The stretch term is a piecewise switch: the
//! derivative follows the branch active at the evaluation point.
//!
//! # Lagrangian
//!
//! Let `R(t; F, g) = 0` be the (true, unpreconditioned) CCSD amplitude equations. With
//! `mu` solving `dF/dt + mu^T dR/dt = 0` the Lagrangian `L = F + mu R` is stationary in `t`, and
//! `dE_CC/dx = dL/dx|_{t, mu}` for every explicit input `x in {g, F}`.
//!
//! `pyscf`'s `l`-space (`l = t` as guess, pyscf `update_lambda`) is a fixed linear transform of
//! `mu`, so the equations read `A(l) + s = 0` with `A` homogeneous and the source `s` an
//! affine transform of `y = dF/dt`: `s1 = y1/2`, `s2 = theta^{-1}(y2)` (see
//! [`lambda::LambdaSource`]); the transform is fixed by the unit CCSD energy
//! (`y1 = 2 f_ov + 2 ovov1 t1`, `y2 = theta(g)` <-> `s1 = f_ov + ovov1 t1`, `s2 = (ia|jb)`).
//! `(T)` enters through `s1 = e_ia l1_t`, `s2 = (e_ia + e_jb) l2_t` (pyscf adds `l1_t, l2_t`
//! after the denominator division). By linearity in the source,
//!
//! ```text
//! s = w_ext s_E + (w_pp - w_ext) s_pp + w_s s_str + w_t s_T
//! ```
//!
//! with `s_pp, s_str` from the explicit `y` of `e_pp`, `e_str` (functional.rs below).
//!
//! # Densities
//!
//! pyscf's raw intermediates `G[l]` (rdm.rs) are affine in `l`, `G[l] = G[0] + G_lin(l)`,
//! with `G[0]` the explicit energy part. For `F = w_ext E + X`: `L = [E + mu R] + (w_ext - 1) E + X`, so
//!
//! ```text
//! Gamma = G[l] + (w_ext - 1) G[0] + w_t G_T,explicit(t)   (oo/vv diag only for (T))
//! dE/dF_pq = dm1[p,q] (+ explicit eps terms),   dE/dg_pqrs = 1/2 dm2_chem[pqrs] (+ explicit g terms)
//! ```
//!
//! where `dm1`, `dm2_chem` are pyscf's RDMs WITHOUT the HF-reference/`dm1` dressing: the dressing
//! only re-expresses `f = h + J[D_HF]` in terms of `h, g`, whereas here `F` is an independent input.
//! The explicit terms are the derivative at fixed `t` of `-w_ext E_mp2`, `-(w_pp-w_ext) e_mp2_pp`,
//! `(w_pp - w_ext) e_pp`, `w_s e_str` (the MP2 parts also depend on the orbital energies
//! `eps_p = F_p`). `dE/dg` is symmetrized under the 8-fold permutation group of `(pq|rs)`.
//!
//! The pseudo-Fock diagonal depends on `g` itself (`F_i = f_i - 1/2 (ii|ii)` etc.);
//! [`CcAdjoints::d_g_folded`] adds that chain so the result is the adjoint at fixed `f_nat`.
//!
//! # RI factor and orbital Lagrangian
//!
//! `g_pqrs = sum_Q L_{pq,Q} L_{rs,Q}`, `L_{pq,Q} = sum_{mu nu} C_mu,p C_nu,q B_{mu nu,Q}`.
//! [`ao::ri_orbital_adjoint`] returns `dE/dC` (the orbital Lagrangian RHS contribution at fixed
//! RI factor) and the RI-factor adjoint `Gamma_B[s, Q] = dE/dB_{s,Q}` for the significant
//! pair list `s = (mu >= nu)`.
//!
//! # What remains for the response owners
//!
//! * `dB/dR`: nuclear derivative of the whitened RI factor (3-centre/2-centre Coulomb derivative
//!   integrals and the derivative of the truncated, atom-block whitening) contracted with `Gamma_B`;
//!   not implemented here (see the report in the commit message / hand-off).
//! * `dC_native/dR` and the chart/frame response (chart Hessian solve): `dE/dC` from
//!   [`ao::ri_orbital_adjoint`] and `dE/dF_p` (mapped to `f_nat_diag`, `eps_occ_phys`,
//!   `eps_ext_phys`) are the right-hand sides.
//! * the unrelaxed `gamma1` density correction (`delta_dm_ao`) of the production path is not part of
//!   `de_cc` and is not differentiated here.
//! * Converged vs production amplitudes: the production energy runs 4 cycles (`conv_tol 2e-4`);
//!   the gradient path converges (`CcGradientSettings::converged`), which shifts `de_cc` by up to
//!   about 4e-5 Eh (H2 -1.7e-7 ... CH4 -3.9e-5, measured in step 0). The analytic gradient is the exact
//!   derivative of the converged energy.

pub mod ao;
pub mod lambda;
pub mod rdm;
pub mod ucc;
pub use ucc::*;
#[cfg(test)]
mod tests;

use crate::ccsd::{
    ccsd_t, d1_diagnostic, d2_diagnostic, symmetric_eigenvalues_eigenvectors, t1_diagnostic,
    Rccsd, RccsdAmplitudes, RccsdEriAdjoints, RccsdEris, RccsdOptions, RccsdPrecomputed,
    RccsdResult, DIIS_LINDEP,
};
use lambda::{solve_lambda_with_source, LambdaSettings, LambdaSource, RccsdLambdaAmplitudes};
use ndarray::{Array1, Array2, Array4};
use rdm::{
    gamma1_to_dm1, gamma2_to_dm2_chem, rccsd_gamma1_intermediates, rccsd_gamma2_intermediates,
    triples_explicit_densities, RccsdGamma1,
};
use tb_core::error::{Error, Result};

pub(crate) type Real = f64;

pub(crate) fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidInput(msg.into())
}

/// Active-window partition of the virtual orbitals.
#[derive(Debug, Clone, Copy)]
pub struct CcPartition {
    /// Active occupied orbitals.
    pub nocc: usize,
    /// Native ("pp") virtuals, which come first among the virtuals.
    pub nvir_p: usize,
    /// External virtuals.
    pub nvir_q: usize,
}

/// Weights and threshold of the wgxtb CC model.
#[derive(Debug, Clone, Copy)]
pub struct CcModelWeights {
    /// Weight of the MP2-subtracted pair-pair block.
    pub w_pp: Real,
    /// Weight of the rest of the CC correlation (beyond MP2).
    pub w_ext: Real,
    /// Weight of `E_T`.
    pub w_t: Real,
    /// Weight of the stretch term.
    pub w_stretch: Real,
    /// `|t_iiaa|` threshold of the stretch term.
    pub stretch_threshold: Real,
}

impl Default for CcModelWeights {
    fn default() -> Self {
        Self { w_pp: 0.25, w_ext: 0.50, w_t: 0.50, w_stretch: 0.0, stretch_threshold: 10.0 }
    }
}

/// Solver settings of the gradient path.
#[derive(Debug, Clone, Copy)]
pub struct CcGradientSettings {
    /// RCCSD options (converged amplitudes).
    pub ccsd: RccsdOptions,
    /// Lambda solver settings.
    pub lambda: LambdaSettings,
}

impl CcGradientSettings {
    /// Converged amplitudes (200 cycles, `|dE| < 1e-12`, `||dt|| < 1e-10`, no damping/shift).
    /// The production energy uses 4 cycles; the converged `de_cc` differs by at most about 4e-5 Eh.
    pub fn converged() -> Self {
        Self {
            ccsd: RccsdOptions {
                max_cycles: 200,
                conv_tol: 1e-12,
                conv_tol_normt: 1e-10,
                diis: true,
                diis_space: 8,
                iterative_damping: 1.0,
                level_shift: 0.0,
                compute_diagnostics: false,
                ..Default::default()
            },
            lambda: LambdaSettings::default(),
        }
    }
}

/// Terms of the model energy.
#[derive(Debug, Clone, Copy)]
pub struct CcEnergyTerms {
    /// CCSD correlation energy.
    pub e_corr: Real,
    /// MP2 correlation energy.
    pub e_mp2: Real,
    /// `(T)` energy.
    pub e_t: Real,
    /// Pair-pair `sum tau theta(g)`.
    pub e_pp: Real,
    /// Pair-pair MP2 part.
    pub e_mp2_pp: Real,
    /// Stretch term.
    pub e_stretch: Real,
    /// `e_pp - e_mp2_pp`.
    pub de_ho_pp: Real,
    /// `(E_corr - E_mp2) - de_ho_pp`.
    pub de_ho_ext: Real,
    /// Weighted total `de_cc`.
    pub de_cc: Real,
}

/// Evaluate the model energy from a solved RCCSD(T) result (same formulas as the energy path).
pub fn model_energy_terms(
    eris: &RccsdEris,
    part: CcPartition,
    w: CcModelWeights,
    res: &RccsdResult,
) -> CcEnergyTerms {
    let (nocc, nvp) = (part.nocc, part.nvir_p);
    let t1 = &res.amplitudes.t1;
    let t2 = &res.amplitudes.t2;
    let (mut e_pp, mut e_mp2_pp, mut e_str) = (0.0, 0.0, 0.0);
    for i in 0..nocc {
        for j in 0..nocc {
            let e_ij = eris.mo_energy[i] + eris.mo_energy[j];
            for a in 0..nvp {
                for b in 0..nvp {
                    let tau = t2[[i, j, a, b]] + t1[[i, a]] * t1[[j, b]];
                    let g = 2.0 * eris.ovov[[i, a, j, b]] - eris.ovov[[i, b, j, a]];
                    let pair_e = tau * g;
                    e_pp += pair_e;
                    let denom = e_ij - eris.mo_energy[nocc + a] - eris.mo_energy[nocc + b];
                    e_mp2_pp += (eris.ovov[[i, a, j, b]] / denom) * g;
                    if i == j && a == b {
                        let t_diag = t2[[i, i, a, a]].abs();
                        if t_diag > w.stretch_threshold {
                            e_str += (t_diag - w.stretch_threshold) * pair_e;
                        }
                    }
                }
            }
        }
    }
    let de_ho_pp = e_pp - e_mp2_pp;
    let de_ho_ext = (res.e_corr - res.e_mp2) - de_ho_pp;
    let e_t = res.e_t.unwrap_or(0.0);
    let de_cc = w.w_pp * de_ho_pp + w.w_ext * de_ho_ext + w.w_t * e_t + w.w_stretch * e_str;
    CcEnergyTerms {
        e_corr: res.e_corr,
        e_mp2: res.e_mp2,
        e_t,
        e_pp,
        e_mp2_pp,
        e_stretch: e_str,
        de_ho_pp,
        de_ho_ext,
        de_cc,
    }
}

/// Converged RCCSD(T) solve of the pseudo-Hamiltonian plus the model energy.
pub fn solve_converged(
    eris: RccsdEris,
    part: CcPartition,
    w: CcModelWeights,
    settings: &CcGradientSettings,
) -> Result<(Rccsd, RccsdResult, CcEnergyTerms)> {
    if part.nocc + part.nvir_p + part.nvir_q != eris.nocc + eris.nvir || part.nocc != eris.nocc {
        return Err(invalid("CcPartition does not match the integrals"));
    }
    let solver = Rccsd::new(eris, settings.ccsd);
    let res = solver.kernel_with_t()?;
    if !res.converged {
        return Err(invalid(format!(
            "converged-amplitude CCSD did not converge (|dt| = {:.2e})",
            res.norm_t
        )));
    }
    let terms = model_energy_terms(&solver.eris, part, w, &res);
    Ok((solver, res, terms))
}

/// Adjoints of `E_CC` with respect to the active-space tensors at converged amplitudes.
#[derive(Debug, Clone)]
pub struct CcAdjoints {
    /// Model energy terms at the evaluation point.
    pub terms: CcEnergyTerms,
    /// Converged amplitudes.
    pub t: RccsdAmplitudes,
    /// Solved Lagrange multipliers (pyscf l-space).
    pub lambda: RccsdLambdaAmplitudes,
    /// Relaxed (Lagrangian) 1-RDM-like adjoint `dE/dF_pq` `(nmo, nmo)`, `[occ, vir]` order,
    /// Lagrangian (density) part only.
    pub dm1: Array2<Real>,
    /// Relaxed 2-RDM-like adjoint `dm2_chem`, `dE/dg = 1/2 dm2_chem` for the Lagrangian part
    /// (no HF-reference dressing), `(nmo, nmo, nmo, nmo)`.
    pub dm2: Array4<Real>,
    /// `dE/dF_p` for the diagonal pseudo-Fock entries (Lagrangian + explicit eps terms).
    pub d_fock_diag: Array1<Real>,
    /// `dE/d(pq|rs)` at fixed pseudo-Fock diagonal, 8-fold symmetrized (Lagrangian + explicit).
    pub d_g: Array4<Real>,
    /// Partition used.
    pub part: CcPartition,
}

impl CcAdjoints {
    /// `dE/d(pq|rs)` including the chain through `F_i = f_i - 1/2 (ii|ii)` (occupied) and
    /// `F_a = f_a + 1/2 (aa|aa)` (virtual): the adjoint at fixed `f_nat` / orbital-energy scalars.
    pub fn d_g_folded(&self) -> Array4<Real> {
        let mut out = self.d_g.clone();
        let nocc = self.part.nocc;
        let n = self.d_fock_diag.len();
        for p in 0..n {
            let c = if p < nocc { -0.5 } else { 0.5 };
            out[[p, p, p, p]] += c * self.d_fock_diag[p];
        }
        out
    }

    /// Adjoints of the scalar inputs of the pseudo-Fock diagonal:
    /// `(d/d f_nat[occ_i], d/d f_nat[pvir_a], d/d eps_homo_nat, d/d eps_ext_phys[q], d/d eps_homo_phys)`,
    /// with `phys_gap_active[q] = (eps_ext_phys[q] - eps_homo_phys > 0.5)`.
    pub fn fock_scalar_adjoints(&self, phys_gap_active: &[bool]) -> FockScalarAdjoints {
        let (nocc, nvp, nvq) = (self.part.nocc, self.part.nvir_p, self.part.nvir_q);
        let f = &self.d_fock_diag;
        let mut d_eps_ext = vec![0.0; nvq];
        let (mut d_homo_nat, mut d_homo_phys) = (0.0, 0.0);
        for q in 0..nvq {
            let fq = f[nocc + nvp + q];
            d_homo_nat += fq;
            if phys_gap_active.get(q).copied().unwrap_or(false) {
                d_eps_ext[q] += fq;
                d_homo_phys -= fq;
            }
        }
        FockScalarAdjoints {
            d_f_nat_occ: (0..nocc).map(|i| f[i]).collect(),
            d_f_nat_pvir: (0..nvp).map(|a| f[nocc + a]).collect(),
            d_eps_homo_nat: d_homo_nat,
            d_eps_ext_phys: d_eps_ext,
            d_eps_homo_phys: d_homo_phys,
        }
    }
}

/// Adjoints of the scalar inputs behind the pseudo-Fock diagonal.
#[derive(Debug, Clone)]
pub struct FockScalarAdjoints {
    /// Per active occupied orbital: `dE/d f_nat_diag[src_i]`.
    pub d_f_nat_occ: Vec<Real>,
    /// Per native virtual: `dE/d f_nat_diag[nocc + vp]`.
    pub d_f_nat_pvir: Vec<Real>,
    /// `dE/d eps_homo_nat` (`f_nat_diag[homo]`; add to that entry's total).
    pub d_eps_homo_nat: Real,
    /// Per external virtual `dE/d eps_ext_phys[a_rel]`.
    pub d_eps_ext_phys: Vec<Real>,
    /// `dE/d eps_homo_phys`.
    pub d_eps_homo_phys: Real,
}

/// MP2-like sum `Phi = sum_{ij, a,b < nv} (ia|jb) theta(g)_ijab / D_ijab` with adjoints.
fn mp2_like(eris: &RccsdEris, nv: usize) -> (Real, Array4<Real>, Array1<Real>) {
    let nocc = eris.nocc;
    let n = eris.nocc + eris.nvir;
    let mut val = 0.0;
    let mut dx = Array4::<Real>::zeros((nocc, eris.nvir, nocc, eris.nvir));
    let mut de = Array1::<Real>::zeros(n);
    for i in 0..nocc {
        for j in 0..nocc {
            for a in 0..nv {
                for b in 0..nv {
                    let x = eris.ovov[[i, a, j, b]];
                    let th = 2.0 * x - eris.ovov[[i, b, j, a]];
                    let d = eris.mo_energy[i] + eris.mo_energy[j]
                        - eris.mo_energy[nocc + a]
                        - eris.mo_energy[nocc + b];
                    let nn = x * th;
                    val += nn / d;
                    dx[[i, a, j, b]] += 2.0 * th / d;
                    let q = nn / (d * d);
                    de[i] -= q;
                    de[j] -= q;
                    de[nocc + a] += q;
                    de[nocc + b] += q;
                }
            }
        }
    }
    (val, dx, de)
}

/// Explicit amplitude derivatives `(y1, y2)` of `e_pp` and of `e_str`, and their explicit
/// `d/d(ia|jb)` adjoints (at fixed amplitudes).
struct PairTerms {
    y1_pp: Array2<Real>,
    y2_pp: Array4<Real>,
    dx_pp: Array4<Real>,
    y1_str: Array2<Real>,
    y2_str: Array4<Real>,
    dx_str: Array4<Real>,
}

fn pair_terms(
    eris: &RccsdEris,
    part: CcPartition,
    w: CcModelWeights,
    t: &RccsdAmplitudes,
) -> PairTerms {
    let (nocc, nvir, nvp) = (part.nocc, eris.nvir, part.nvir_p);
    let theta = |i: usize, j: usize, a: usize, b: usize| {
        2.0 * eris.ovov[[i, a, j, b]] - eris.ovov[[i, b, j, a]]
    };
    let mut y1_pp = Array2::<Real>::zeros((nocc, nvir));
    let mut y2_pp = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
    let mut dx_pp = Array4::<Real>::zeros((nocc, nvir, nocc, nvir));
    let mut y1_str = Array2::<Real>::zeros((nocc, nvir));
    let mut y2_str = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
    let mut dx_str = Array4::<Real>::zeros((nocc, nvir, nocc, nvir));
    for i in 0..nocc {
        for j in 0..nocc {
            for a in 0..nvp {
                for b in 0..nvp {
                    let th = theta(i, j, a, b);
                    y2_pp[[i, j, a, b]] = th;
                    y1_pp[[i, a]] += 2.0 * th * t.t1[[j, b]];
                    let tau = |i: usize, j: usize, a: usize, b: usize| {
                        t.t2[[i, j, a, b]] + t.t1[[i, a]] * t.t1[[j, b]]
                    };
                    dx_pp[[i, a, j, b]] += 2.0 * tau(i, j, a, b) - tau(i, j, b, a);
                }
            }
        }
    }
    for i in 0..nocc {
        for a in 0..nvp {
            let t2d = t.t2[[i, i, a, a]];
            if t2d.abs() > w.stretch_threshold {
                let k = eris.ovov[[i, a, i, a]];
                let tau = t2d + t.t1[[i, a]] * t.t1[[i, a]];
                let amp = t2d.abs() - w.stretch_threshold;
                y2_str[[i, i, a, a]] = t2d.signum() * tau * k + amp * k;
                y1_str[[i, a]] = amp * 2.0 * t.t1[[i, a]] * k;
                dx_str[[i, a, i, a]] = amp * tau;
            }
        }
    }
    PairTerms { y1_pp, y2_pp, dx_pp, y1_str, y2_str, dx_str }
}

/// Build the total Lambda source of the weighted functional.
pub fn weighted_source(
    solver: &Rccsd,
    t: &RccsdAmplitudes,
    part: CcPartition,
    w: CcModelWeights,
) -> Result<LambdaSource> {
    let pt = pair_terms(&solver.eris, part, w, t);
    let mut s = LambdaSource::zeros(part.nocc, solver.eris.nvir);
    s.add_scaled(w.w_ext, &LambdaSource::unit_ccsd(&solver.eris, t));
    s.add_scaled(
        w.w_pp - w.w_ext,
        &LambdaSource::from_amplitude_derivative(&pt.y1_pp, &pt.y2_pp),
    );
    s.add_scaled(
        w.w_stretch,
        &LambdaSource::from_amplitude_derivative(&pt.y1_str, &pt.y2_str),
    );
    if w.w_t != 0.0 {
        s.add_scaled(w.w_t, &LambdaSource::triples(&solver.eris, t)?);
    }
    Ok(s)
}

fn sym8(g: &Array4<Real>) -> Array4<Real> {
    let n = g.dim().0;
    Array4::from_shape_fn((n, n, n, n), |(p, q, r, s)| {
        0.125
            * (g[[p, q, r, s]]
                + g[[q, p, r, s]]
                + g[[p, q, s, r]]
                + g[[q, p, s, r]]
                + g[[r, s, p, q]]
                + g[[s, r, p, q]]
                + g[[r, s, q, p]]
                + g[[s, r, q, p]])
    })
}

/// Solve Lambda for the weighted functional and assemble all adjoints.
pub fn cc_adjoints(
    solver: &Rccsd,
    res: &RccsdResult,
    part: CcPartition,
    w: CcModelWeights,
    settings: &CcGradientSettings,
) -> Result<CcAdjoints> {
    let eris = &solver.eris;
    let (nocc, nvir) = (eris.nocc, eris.nvir);
    let n = nocc + nvir;
    let t = &res.amplitudes;
    let terms = model_energy_terms(eris, part, w, res);

    let source = weighted_source(solver, t, part, w)?;
    let lres = solve_lambda_with_source(solver, t, &source, settings.lambda)?;
    if !lres.converged {
        return Err(invalid(format!(
            "Lambda equations did not converge (|dl| = {:.2e})",
            lres.norm_l
        )));
    }
    let lambda = lres.lambda;
    let zero = RccsdLambdaAmplitudes {
        l1: Array2::zeros((nocc, nvir)),
        l2: Array4::zeros((nocc, nocc, nvir, nvir)),
    };

    let mut g1 = rccsd_gamma1_intermediates(t, &lambda);
    let mut g2 = rccsd_gamma2_intermediates(t, &lambda);
    g1.add_scaled(w.w_ext - 1.0, &rccsd_gamma1_intermediates(t, &zero));
    g2.add_scaled(w.w_ext - 1.0, &rccsd_gamma2_intermediates(t, &zero));
    if w.w_t != 0.0 {
        let (t1d, t2d) = triples_explicit_densities(eris, t)?;
        g1.add_scaled(w.w_t, &t1d);
        g2.add_scaled(w.w_t, &t2d);
    }
    let dm1 = gamma1_to_dm1(&g1);
    let dm2 = gamma2_to_dm2_chem(&g2);

    // explicit (lambda-independent, non-Lagrangian) derivatives at fixed t
    let c_pp = w.w_pp - w.w_ext;
    let (_, dx_all, de_all) = mp2_like(eris, nvir);
    let (_, dx_mp2pp, de_mp2pp) = mp2_like(eris, part.nvir_p);
    let pt = pair_terms(eris, part, w, t);
    let mut d_g = dm2.mapv(|v| 0.5 * v);
    for i in 0..nocc {
        for a in 0..nvir {
            for j in 0..nocc {
                for b in 0..nvir {
                    let v = -w.w_ext * dx_all[[i, a, j, b]]
                        - c_pp * dx_mp2pp[[i, a, j, b]]
                        + c_pp * pt.dx_pp[[i, a, j, b]]
                        + w.w_stretch * pt.dx_str[[i, a, j, b]];
                    d_g[[i, nocc + a, j, nocc + b]] += v;
                }
            }
        }
    }
    let d_g = sym8(&d_g);
    let d_fock_diag = Array1::from_iter(
        (0..n).map(|p| dm1[[p, p]] - w.w_ext * de_all[p] - c_pp * de_mp2pp[p]),
    );
    Ok(CcAdjoints { terms, t: t.clone(), lambda, dm1, dm2, d_fock_diag, d_g, part })
}

/// Build the pseudo-Hamiltonian integrals of the wgxtb CC model from the full active-space
/// MO integral tensor `g[p,q,r,s] = (pq|rs)` and the scalar diagonal parts
/// `f_diag_base = [f_nat occ..., f_nat pvir..., eps_homo_nat + gap_q ...]`
/// (the `+/- 1/2 (pp|pp)` terms are added here).
pub fn build_pseudo_eris(
    g: &Array4<Real>,
    f_diag_base: &[Real],
    part: CcPartition,
    e_hf: Real,
) -> Result<RccsdEris> {
    let n = part.nocc + part.nvir_p + part.nvir_q;
    if f_diag_base.len() != n || g.dim() != (n, n, n, n) {
        return Err(invalid("build_pseudo_eris: dimension mismatch"));
    }
    let mut fock = Array2::<Real>::zeros((n, n));
    for p in 0..n {
        let c = if p < part.nocc { -0.5 } else { 0.5 };
        fock[[p, p]] = f_diag_base[p] + c * g[[p, p, p, p]];
    }
    RccsdEris::from_mo_integrals(fock, g, part.nocc, e_hf)
}

#[derive(Clone, Debug)]
pub(crate) struct DiisStepRecord {
    pub(crate) has_error: bool,
    pub(crate) extrapolated: bool,
    pub(crate) vec_steps: Vec<usize>,
    pub(crate) evals: Array1<Real>,
    pub(crate) evecs: Array2<Real>,
    pub(crate) coeffs: Vec<Real>,
}

fn vector_to_amplitudes_vjp(nocc: usize, nvir: usize, d_amps: &RccsdAmplitudes) -> Vec<Real> {
    let nov = nocc * nvir;
    let mut d_vec = Vec::with_capacity(nov + nov * (nov + 1) / 2);
    d_vec.extend(d_amps.t1.iter().copied());
    for i in 0..nocc {
        for a in 0..nvir {
            let ia = i * nvir + a;
            for j in 0..nocc {
                for b in 0..nvir {
                    let jb = j * nvir + b;
                    if ia == jb {
                        d_vec.push(d_amps.t2[[i, j, a, b]]);
                    } else if ia > jb {
                        d_vec.push(d_amps.t2[[i, j, a, b]] + d_amps.t2[[j, i, b, a]]);
                    }
                }
            }
        }
    }
    d_vec
}

fn amplitudes_to_vector_vjp(
    nocc: usize,
    nvir: usize,
    d_vec: &[Real],
    d_amps: &mut RccsdAmplitudes,
) {
    let nov = nocc * nvir;
    for i in 0..nocc {
        for a in 0..nvir {
            d_amps.t1[[i, a]] += d_vec[i * nvir + a];
        }
    }
    let mut idx = nov;
    for i in 0..nocc {
        for a in 0..nvir {
            let ia = i * nvir + a;
            for j in 0..nocc {
                for b in 0..nvir {
                    let jb = j * nvir + b;
                    if ia >= jb {
                        let val = d_vec[idx];
                        idx += 1;
                        if ia == jb {
                            d_amps.t2[[i, j, a, b]] += val;
                        } else {
                            d_amps.t2[[i, j, a, b]] += 0.5 * val;
                            d_amps.t2[[j, i, b, a]] += 0.5 * val;
                        }
                    }
                }
            }
        }
    }
}

/// Run the exact `Rccsd::kernel_with_t` forward pass (`max_cycles`, `iterative_damping`,
/// `level_shift`, `diis`) and differentiate the weighted `de_cc` functional in reverse mode
/// through the unrolled amplitude updates and DIIS extrapolations.
pub fn cc_adjoints_unrolled(
    solver: &Rccsd,
    part: CcPartition,
    w: CcModelWeights,
) -> Result<(RccsdResult, CcAdjoints)> {
    let eris = &solver.eris;
    let (nocc, nvir) = (eris.nocc, eris.nvir);
    let n = nocc + nvir;
    if part.nocc + part.nvir_p + part.nvir_q != n || part.nocc != nocc {
        return Err(invalid("cc_adjoints_unrolled: CcPartition does not match eris"));
    }

    let (e_mp2, mut amps) = solver.init_amps();
    let mut eold = solver.energy(&amps);
    let space = solver.options.diis_space.max(1);
    let mut diis_head = 0usize;
    let mut diis_vectors: Vec<Vec<Real>> = Vec::with_capacity(space);
    let mut diis_errors: Vec<Vec<Real>> = Vec::with_capacity(space);
    let mut diis_vec_steps: Vec<usize> = Vec::with_capacity(space);
    let mut diis_x_prev: Option<Vec<Real>> = None;
    let mut diis_h_mat = Array2::<Real>::zeros((space + 1, space + 1));
    for i in 1..=space {
        diis_h_mat[[0, i]] = 1.0;
        diis_h_mat[[i, 0]] = 1.0;
    }

    let alpha = solver.options.iterative_damping;
    let mut converged = false;
    let mut cycles = 0usize;
    let mut norm_t = Real::INFINITY;
    let mut energy_delta = Real::INFINITY;

    let pre = RccsdPrecomputed::new(eris);
    let max_cycles = if solver.options.mbpt2 {
        0
    } else {
        solver.options.max_cycles
    };

    let mut t_in_hist: Vec<RccsdAmplitudes> = Vec::with_capacity(max_cycles);
    let mut u_out_hist: Vec<RccsdAmplitudes> = Vec::with_capacity(max_cycles);
    let mut vec_damped_hist: Vec<Vec<Real>> = Vec::with_capacity(max_cycles);
    let mut vec_err_hist: Vec<Vec<Real>> = Vec::with_capacity(max_cycles);
    let mut diis_records: Vec<DiisStepRecord> = Vec::with_capacity(max_cycles);

    for istep in 0..max_cycles {
        t_in_hist.push(amps.clone());
        let next_u = solver.update_amps_with_cache(&amps, &pre)?;
        u_out_hist.push(next_u.clone());
        let vec_old = Rccsd::amplitudes_to_vector(&amps);
        let mut vec_new = Rccsd::amplitudes_to_vector(&next_u);
        norm_t = vec_new
            .iter()
            .zip(vec_old.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum::<Real>()
            .sqrt();

        if alpha < 1.0 {
            for (dst, &old) in vec_new.iter_mut().zip(vec_old.iter()) {
                *dst = (1.0 - alpha) * old + alpha * *dst;
            }
        }
        vec_damped_hist.push(vec_new.clone());

        let mut rec = DiisStepRecord {
            has_error: false,
            extrapolated: false,
            vec_steps: Vec::new(),
            evals: Array1::zeros(0),
            evecs: Array2::zeros((0, 0)),
            coeffs: Vec::new(),
        };

        if solver.options.diis && istep >= solver.options.diis_start_cycle {
            if let Some(prev) = diis_x_prev.take() {
                let xerr: Vec<Real> = vec_new
                    .iter()
                    .zip(prev.iter())
                    .map(|(&xi, &xp)| xi - xp)
                    .collect();
                vec_err_hist.push(xerr.clone());
                rec.has_error = true;

                let idx = diis_head;
                if diis_vectors.len() <= idx {
                    diis_vectors.push(vec_new.clone());
                    diis_errors.push(xerr);
                    diis_vec_steps.push(istep);
                } else {
                    diis_vectors[idx].copy_from_slice(&vec_new);
                    diis_errors[idx] = xerr;
                    diis_vec_steps[idx] = istep;
                }
                let nd = diis_vectors.len();
                diis_head = (diis_head + 1) % space;

                for i in 0..nd {
                    let dot: Real = diis_errors[i]
                        .iter()
                        .zip(diis_errors[idx].iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                    diis_h_mat[[idx + 1, i + 1]] = dot;
                    diis_h_mat[[i + 1, idx + 1]] = dot;
                }

                let err_diag_max = (1..=nd)
                    .map(|i| diis_h_mat[[i, i]].abs())
                    .fold(0.0, Real::max);
                if nd >= 1 && err_diag_max > 0.0 {
                    let dim = nd + 1;
                    let mut h = Array2::<Real>::zeros((dim, dim));
                    for r in 0..dim {
                        for c in 0..dim {
                            h[[r, c]] = diis_h_mat[[r, c]];
                        }
                    }
                    let (evals, evecs) = symmetric_eigenvalues_eigenvectors(&h)?;
                    let mut coeffs = vec![0.0_f64; dim];
                    let mut kept = 0usize;
                    for m in 0..dim {
                        let wm = evals[m];
                        if wm.abs() >= DIIS_LINDEP {
                            kept += 1;
                            let scale = evecs[[0, m]] / wm;
                            for k in 0..dim {
                                coeffs[k] += evecs[[k, m]] * scale;
                            }
                        }
                    }
                    if kept > 0 && coeffs[1..=nd].iter().all(|&c| c.is_finite()) {
                        vec_new.fill(0.0);
                        for (vec_i, &ci) in diis_vectors.iter().take(nd).zip(coeffs[1..=nd].iter())
                        {
                            for (dst, &src) in vec_new.iter_mut().zip(vec_i.iter()) {
                                *dst += ci * src;
                            }
                        }
                        rec.extrapolated = true;
                        rec.vec_steps = diis_vec_steps.clone();
                        rec.evals = evals;
                        rec.evecs = evecs;
                        rec.coeffs = coeffs;
                    }
                }
                diis_x_prev = Some(vec_new.clone());
            } else {
                vec_err_hist.push(Vec::new());
                diis_x_prev = Some(vec_new.clone());
            }
        } else {
            vec_err_hist.push(Vec::new());
        }
        diis_records.push(rec);

        amps = solver.vector_to_amplitudes(&vec_new)?;
        let eccsd = solver.energy(&amps);
        if !eccsd.is_finite() || !norm_t.is_finite() {
            return Err(invalid(
                "RCCSD iteration produced non-finite energy or amplitude norm",
            ));
        }
        energy_delta = (eccsd - eold).abs();
        eold = eccsd;
        cycles = istep + 1;

        if energy_delta < solver.options.conv_tol && norm_t < solver.options.conv_tol_normt {
            converged = true;
            break;
        }
    }

    let e_corr = if solver.options.mbpt2 {
        e_mp2
    } else {
        solver.energy(&amps)
    };
    let (t1_diag, d1_diag, d2_diag) = if solver.options.compute_diagnostics {
        (
            t1_diagnostic(&amps.t1, nocc),
            d1_diagnostic(&amps.t1),
            d2_diagnostic(&amps.t2, nocc, nvir),
        )
    } else {
        (0.0, 0.0, 0.0)
    };
    let e_t = if solver.options.mbpt2 {
        0.0
    } else {
        ccsd_t(eris, &amps)?
    };
    let res = RccsdResult {
        converged: if solver.options.mbpt2 { true } else { converged },
        cycles,
        e_hf: eris.e_hf,
        e_mp2,
        e_corr,
        e_tot: eris.e_hf + e_corr,
        e_t: Some(e_t),
        t1_diagnostic: t1_diag,
        d1_diagnostic: d1_diag,
        d2_diagnostic: d2_diag,
        amplitudes: amps,
        norm_t: if solver.options.mbpt2 { 0.0 } else { norm_t },
        energy_delta: if solver.options.mbpt2 { 0.0 } else { energy_delta },
    };

    let t = &res.amplitudes;
    let terms = model_energy_terms(eris, part, w, &res);
    let source = weighted_source(solver, t, part, w)?;

    // Terminal amplitude derivatives dF/dt1 and dF/dt2 at t = t^(cycles)
    let mut bar_amps = RccsdAmplitudes {
        t1: source.s1.mapv(|v| 2.0 * v),
        t2: Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
            let s_ijab = 0.5 * (source.s2[[i, j, a, b]] + source.s2[[j, i, b, a]]);
            let s_ijba = 0.5 * (source.s2[[i, j, b, a]] + source.s2[[j, i, a, b]]);
            2.0 * s_ijab - s_ijba
        }),
    };

    // Terminal explicit derivatives wrt eris and mo_energy at fixed t = t^(cycles)
    let zero_lambda = RccsdLambdaAmplitudes {
        l1: Array2::zeros((nocc, nvir)),
        l2: Array4::zeros((nocc, nocc, nvir, nvir)),
    };
    let mut g1_exp = RccsdGamma1::zeros(nocc, nvir);
    let mut g2_exp = rccsd_gamma2_intermediates(t, &zero_lambda);
    g2_exp.dovov.mapv_inplace(|v| w.w_ext * v);
    if w.w_t != 0.0 {
        let (t1d, t2d) = triples_explicit_densities(eris, t)?;
        g1_exp.add_scaled(w.w_t, &t1d);
        g2_exp.add_scaled(w.w_t, &t2d);
    }
    let dm1_exp = gamma1_to_dm1(&g1_exp);
    let dm2_exp = gamma2_to_dm2_chem(&g2_exp);

    let c_pp = w.w_pp - w.w_ext;
    let (_, dx_all, de_all) = mp2_like(eris, nvir);
    let (_, dx_mp2pp, de_mp2pp) = mp2_like(eris, part.nvir_p);
    let pt = pair_terms(eris, part, w, t);

    let mut d_g = dm2_exp.mapv(|v| 0.5 * v);
    for i in 0..nocc {
        for a in 0..nvir {
            for j in 0..nocc {
                for b in 0..nvir {
                    let v = -w.w_ext * dx_all[[i, a, j, b]]
                        - c_pp * dx_mp2pp[[i, a, j, b]]
                        + c_pp * pt.dx_pp[[i, a, j, b]]
                        + w.w_stretch * pt.dx_str[[i, a, j, b]];
                    d_g[[i, nocc + a, j, nocc + b]] += v;
                }
            }
        }
    }

    let mut d_eris = RccsdEriAdjoints::zeros(nocc, nvir);
    for i in 0..nocc {
        for a in 0..nvir {
            d_eris.d_fock[[i, nocc + a]] += 2.0 * w.w_ext * t.t1[[i, a]];
        }
    }

    // Reverse pass through `cycles` unrolled steps
    let vec_len = nocc * nvir + (nocc * nvir) * (nocc * nvir + 1) / 2;
    let mut bar_z: Vec<Vec<Real>> = (0..cycles).map(|_| vec![0.0; vec_len]).collect();
    let mut bar_err: Vec<Vec<Real>> = (0..cycles).map(|_| vec![0.0; vec_len]).collect();

    for k in (0..cycles).rev() {
        let mut bar_v = vector_to_amplitudes_vjp(nocc, nvir, &bar_amps);
        if k + 1 < cycles && diis_records[k + 1].has_error {
            for (dst, &be) in bar_v.iter_mut().zip(bar_err[k + 1].iter()) {
                *dst -= be;
            }
        }

        let rec = &diis_records[k];
        if rec.extrapolated {
            let nd = rec.vec_steps.len();
            let dim = nd + 1;
            let mut bar_c = vec![0.0_f64; dim];
            for p in 0..nd {
                let step_p = rec.vec_steps[p];
                let cp = rec.coeffs[p + 1];
                let mut dot = 0.0;
                for (bz, (&bv, &zp)) in bar_z[step_p]
                    .iter_mut()
                    .zip(bar_v.iter().zip(vec_damped_hist[step_p].iter()))
                {
                    *bz += cp * bv;
                    dot += zp * bv;
                }
                bar_c[p + 1] = dot;
            }
            let mut lam = vec![0.0_f64; dim];
            for m in 0..dim {
                let wm = rec.evals[m];
                if wm.abs() >= DIIS_LINDEP {
                    let mut u_dot_bc = 0.0;
                    for a in 0..dim {
                        u_dot_bc += rec.evecs[[a, m]] * bar_c[a];
                    }
                    let scale = u_dot_bc / wm;
                    for a in 0..dim {
                        lam[a] += rec.evecs[[a, m]] * scale;
                    }
                }
            }
            for p in 0..nd {
                let step_p = rec.vec_steps[p];
                for q in 0..nd {
                    let step_q = rec.vec_steps[q];
                    let weight = -(lam[p + 1] * rec.coeffs[q + 1] + lam[q + 1] * rec.coeffs[p + 1]);
                    if weight != 0.0 {
                        for (be, &eq) in bar_err[step_p]
                            .iter_mut()
                            .zip(vec_err_hist[step_q].iter())
                        {
                            *be += weight * eq;
                        }
                    }
                }
            }
        } else {
            for (bz, &bv) in bar_z[k].iter_mut().zip(bar_v.iter()) {
                *bz += bv;
            }
        }

        if rec.has_error {
            for (bz, &be) in bar_z[k].iter_mut().zip(bar_err[k].iter()) {
                *bz += be;
            }
        }

        let bar_vec_u: Vec<Real> = if alpha < 1.0 {
            bar_z[k].iter().map(|&bz| alpha * bz).collect()
        } else {
            bar_z[k].clone()
        };
        let mut d_u = RccsdAmplitudes {
            t1: Array2::zeros((nocc, nvir)),
            t2: Array4::zeros((nocc, nocc, nvir, nvir)),
        };
        amplitudes_to_vector_vjp(nocc, nvir, &bar_vec_u, &mut d_u);
        let mut d_tin = solver.update_amps_vjp(
            &t_in_hist[k],
            &u_out_hist[k],
            &d_u.t1,
            &d_u.t2,
            &mut d_eris,
        )?;
        if alpha < 1.0 {
            let bar_vec_old: Vec<Real> = bar_z[k].iter().map(|&bz| (1.0 - alpha) * bz).collect();
            amplitudes_to_vector_vjp(nocc, nvir, &bar_vec_old, &mut d_tin);
        }
        bar_amps = d_tin;
    }

    // Backpropagate `bar_amps` at k = 0 through `init_amps()`
    let (_, init_t) = solver.init_amps();
    for i in 0..nocc {
        for a in 0..nvir {
            let denom = eris.mo_energy[i] - eris.mo_energy[nocc + a];
            let bt1 = bar_amps.t1[[i, a]] / denom;
            d_eris.d_fock[[i, nocc + a]] += bt1;
            let q1 = bt1 * init_t.t1[[i, a]];
            d_eris.d_mo_energy[i] -= q1;
            d_eris.d_mo_energy[nocc + a] += q1;
        }
    }
    for i in 0..nocc {
        for j in 0..nocc {
            let e_ij = eris.mo_energy[i] + eris.mo_energy[j];
            for a in 0..nvir {
                let e_ija = e_ij - eris.mo_energy[nocc + a];
                for b in 0..nvir {
                    let denom = e_ija - eris.mo_energy[nocc + b];
                    let bt2 = bar_amps.t2[[i, j, a, b]] / denom;
                    d_eris.d_ovov[[i, a, j, b]] += bt2;
                    let q2 = bt2 * init_t.t2[[i, j, a, b]];
                    d_eris.d_mo_energy[i] -= q2;
                    d_eris.d_mo_energy[j] -= q2;
                    d_eris.d_mo_energy[nocc + a] += q2;
                    d_eris.d_mo_energy[nocc + b] += q2;
                }
            }
        }
    }

    d_eris.add_into_mo_eri(&mut d_g);
    let d_g = sym8(&d_g);
    let mut dm1 = dm1_exp;
    for p in 0..n {
        dm1[[p, p]] += d_eris.d_mo_energy[p] + d_eris.d_fock[[p, p]];
    }
    let d_fock_diag = Array1::from_iter(
        (0..n).map(|p| dm1[[p, p]] - w.w_ext * de_all[p] - c_pp * de_mp2pp[p]),
    );
    let dm2 = d_g.mapv(|v| 2.0 * v);

    Ok((
        res.clone(),
        CcAdjoints {
            terms,
            t: res.amplitudes,
            lambda: zero_lambda,
            dm1,
            dm2,
            d_fock_diag,
            d_g,
            part,
        },
    ))
}
