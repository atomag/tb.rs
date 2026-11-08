// SPDX-License-Identifier: MPL-2.0
//! Spatial-orbital Restricted Coupled Cluster Singles and Doubles (`RCCSD`) and
//! perturbative triples (`RCCSD(T)`), plus DIIS amplitude extrapolation, AO-to-MO
//! quarter transformations, and unrelaxed 1-RDM intermediates.
//!
//! The CCSD equations follow PySCF (pyscf/cc/rccsd.py, rintermediates.py, and ccsd.py).
//! The triples and density matrices follow ccsd_t_slow.py, ccsd_t.py, and ccsd_rdm.py.
//! Amplitude extrapolation follows pyscf.lib.diis.DIIS.

use tb_core::error::{Error, Result};
use ndarray::{Array1, Array2, Array4, ArrayView2, ArrayViewMut2};

type Real = f64;
mod transform;
mod uccsd;
pub use uccsd::*;

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidInput(msg.into())
}

#[inline]
fn gemm_view(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    beta: Real,
    mut c: ArrayViewMut2<'_, Real>,
) -> std::result::Result<(), algebra::Error> {
    ndarray::linalg::general_mat_mul(alpha, &a, &b, beta, &mut c);
    Ok(())
}

pub(crate) fn symmetric_eigenvalues_eigenvectors(
    mat: &Array2<Real>,
) -> Result<(Array1<Real>, Array2<Real>)> {
    let n = mat.nrows();
    if mat.ncols() != n {
        return Err(invalid("symmetric_eigenvalues_eigenvectors expects square matrix"));
    }
    let dm = nalgebra::DMatrix::from_fn(n, n, |i, j| mat[[i, j]]);
    let eig = dm.symmetric_eigen();
    let evals = Array1::from_iter((0..n).map(|i| eig.eigenvalues[i]));
    let evecs = Array2::from_shape_fn((n, n), |(i, j)| eig.eigenvectors[(i, j)]);
    Ok((evals, evecs))
}

// ============================================================================
// DIIS Extrapolation
// ============================================================================

pub(crate) const DIIS_LINDEP: Real = 1.0e-14;

/// Amplitude DIIS extrapolator matching `pyscf.lib.diis.DIIS`

#[derive(Debug, Clone)]
pub struct CcDiis {
    space: usize,
    min_space: usize,
    head: usize,
    vectors: Vec<Vec<Real>>,
    errors: Vec<Vec<Real>>,
    x_prev: Option<Vec<Real>>,
    h_mat: Array2<Real>,
}

impl Default for CcDiis {
    fn default() -> Self {
        Self::new(6)
    }
}

impl CcDiis {
    /// Create an amplitude DIIS extrapolator with the given subspace size.
    pub fn new(space: usize) -> Self {
        let space = space.max(1);
        let mut h_mat = Array2::<Real>::zeros((space + 1, space + 1));
        for i in 1..=space {
            h_mat[[0, i]] = 1.0;
            h_mat[[i, 0]] = 1.0;
        }
        Self {
            space,
            min_space: 1,
            head: 0,
            vectors: Vec::with_capacity(space),
            errors: Vec::with_capacity(space),
            x_prev: None,
            h_mat,
        }
    }

    /// Return the configured DIIS subspace dimension.
    #[inline]
    pub fn space(&self) -> usize {
        self.space
    }

    /// Push a new amplitude vector `x` and overwrite it in-place with the extrapolated vector.
    ///
    /// Follows `pyscf.lib.diis.DIIS.update(x, xerr=None)`.
    pub fn update(&mut self, x: &mut [Real]) -> Result<()> {
        let Some(prev) = self.x_prev.take() else {
            self.x_prev = Some(x.to_vec());
            return Ok(());
        };
        if prev.len() != x.len() {
            return Err(invalid(format!(
                "CcDiis vector length mismatch: expected {}, got {}",
                prev.len(),
                x.len()
            )));
        }

        let xerr: Vec<Real> = x
            .iter()
            .zip(prev.iter())
            .map(|(&xi, &xp)| xi - xp)
            .collect();

        let idx = self.head;
        if self.vectors.len() <= idx {
            self.vectors.push(x.to_vec());
            self.errors.push(xerr);
        } else {
            self.vectors[idx].copy_from_slice(x);
            self.errors[idx] = xerr;
        }
        let nd = self.vectors.len();
        self.head = (self.head + 1) % self.space;

        for i in 0..nd {
            let dot: Real = self.errors[i]
                .iter()
                .zip(self.errors[idx].iter())
                .map(|(&a, &b)| a * b)
                .sum();
            self.h_mat[[idx + 1, i + 1]] = dot;
            self.h_mat[[i + 1, idx + 1]] = dot;
        }

        if nd < self.min_space {
            self.x_prev = Some(x.to_vec());
            return Ok(());
        }

        let err_diag_max = (1..=nd)
            .map(|i| self.h_mat[[i, i]].abs())
            .fold(0.0, Real::max);
        if err_diag_max == 0.0 {
            self.x_prev = Some(x.to_vec());
            return Ok(());
        }

        let dim = nd + 1;
        let mut h = Array2::<Real>::zeros((dim, dim));
        for r in 0..dim {
            for c in 0..dim {
                h[[r, c]] = self.h_mat[[r, c]];
            }
        }

        let (evals, evecs) = symmetric_eigenvalues_eigenvectors(&h)?;
        let mut coeffs = vec![0.0_f64; dim];
        let mut kept = 0usize;
        for m in 0..dim {
            let w = evals[m];
            if w.abs() >= DIIS_LINDEP {
                kept += 1;
                let scale = evecs[[0, m]] / w;
                for k in 0..dim {
                    coeffs[k] += evecs[[k, m]] * scale;
                }
            }
        }

        if kept == 0 || coeffs[1..=nd].iter().any(|&c| !c.is_finite()) {
            self.x_prev = Some(x.to_vec());
            return Ok(());
        }

        x.fill(0.0);
        for (vec_i, &ci) in self.vectors.iter().take(nd).zip(coeffs[1..=nd].iter()) {
            for (dst, &src) in x.iter_mut().zip(vec_i.iter()) {
                *dst += ci * src;
            }
        }
        self.x_prev = Some(x.to_vec());
        Ok(())
    }
}

// ============================================================================
// AO-to-MO Quarter Transformations
// ============================================================================

#[inline(always)]
fn sym_pair_idx(p: usize, q: usize) -> usize {
    let (hi, lo) = if p >= q { (p, q) } else { (q, p) };
    hi * (hi + 1) / 2 + lo
}

/// Transform a packed lower-triangular AO ERI tensor `packed_eri`
/// (`[npair * (npair + 1) / 2]`, `npair = nao * (nao + 1) / 2`) directly into the 7 active-space
/// MO ERI blocks `(oooo, ovoo, ovov, oovv, ovvo, ovvv, vvvv)` using tiled packed-pair BLAS GEMMs.
///
/// Exploits 8-fold real-orbital permutation symmetry $(\mu\nu|\lambda\sigma)$ by contracting
/// packed AO pairs $P = \mu(\mu+1)/2 + \nu$ ($\mu \ge \nu$) with packed MO pairs
/// $R = r(r+1)/2 + s$ ($r \ge s$) via $K_{P, R} = (2 - \delta_{\mu\nu})(C_{\mu r} C_{\nu s} + C_{\nu r} C_{\mu s}) / (1 + \delta_{\mu\nu})$.
pub fn transform_packed_ao_eri_blocks(
    packed_eri: &[Real],
    nao: usize,
    mo_act: &Array2<Real>,
    nocc: usize,
) -> Result<(
    Array4<Real>,
    Array4<Real>,
    Array4<Real>,
    Array4<Real>,
    Array4<Real>,
    Array4<Real>,
    Array4<Real>,
)> {
    let npair = nao * (nao + 1) / 2;
    let nquartets = npair * (npair + 1) / 2;
    if packed_eri.len() != nquartets {
        return Err(invalid(format!(
            "transform_packed_ao_eri_blocks expects {} packed ERI elements, got {}",
            nquartets,
            packed_eri.len()
        )));
    }
    let nmo = mo_act.ncols();
    let nvir = nmo.saturating_sub(nocc);
    if nocc == 0 || nvir == 0 {
        return Ok((
            Array4::zeros((nocc, nocc, nocc, nocc)),
            Array4::zeros((nocc, nvir, nocc, nocc)),
            Array4::zeros((nocc, nvir, nocc, nvir)),
            Array4::zeros((nocc, nocc, nvir, nvir)),
            Array4::zeros((nocc, nvir, nvir, nocc)),
            Array4::zeros((nocc, nvir, nvir, nvir)),
            Array4::zeros((nvir, nvir, nvir, nvir)),
        ));
    }
    let mo_packed = transform::staged_pairs(packed_eri, nao, mo_act)?;
    Ok(unpack_mo_eri_blocks(&mo_packed, nmo, nocc))
}

/// Unpack a symmetric active-space MO-pair ERI matrix `mo_packed` of shape `(n_mo_pair, n_mo_pair)`
/// (`n_mo_pair = nmo * (nmo + 1) / 2`) into the 7 required `RCCSD(T)` blocks
/// `(oooo, ovoo, ovov, oovv, ovvo, ovvv, vvvv)`.
pub fn unpack_mo_eri_blocks(
    mo_packed: &Array2<Real>,
    nmo: usize,
    nocc: usize,
) -> (
    Array4<Real>,
    Array4<Real>,
    Array4<Real>,
    Array4<Real>,
    Array4<Real>,
    Array4<Real>,
    Array4<Real>,
) {
    let nvir = nmo.saturating_sub(nocc);
    if nocc == 0 || nvir == 0 {
        return (
            Array4::zeros((nocc, nocc, nocc, nocc)),
            Array4::zeros((nocc, nvir, nocc, nocc)),
            Array4::zeros((nocc, nvir, nocc, nvir)),
            Array4::zeros((nocc, nocc, nvir, nvir)),
            Array4::zeros((nocc, nvir, nvir, nocc)),
            Array4::zeros((nocc, nvir, nvir, nvir)),
            Array4::zeros((nvir, nvir, nvir, nvir)),
        );
    }
    let n_mo_pair = nmo * (nmo + 1) / 2;
    let mp_s = mo_packed.as_slice().expect("contiguous mo_packed");
    let mut oooo = Array4::<Real>::zeros((nocc, nocc, nocc, nocc));
    let mut ovoo = Array4::<Real>::zeros((nocc, nvir, nocc, nocc));
    let mut ovov = Array4::<Real>::zeros((nocc, nvir, nocc, nvir));
    let mut oovv = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
    let mut ovvo = Array4::<Real>::zeros((nocc, nvir, nvir, nocc));
    let mut ovvv = Array4::<Real>::zeros((nocc, nvir, nvir, nvir));
    let mut vvvv = Array4::<Real>::zeros((nvir, nvir, nvir, nvir));

    for i in 0..nocc {
        for j in 0..nocc {
            let pij_row = &mp_s[sym_pair_idx(i, j) * n_mo_pair..(sym_pair_idx(i, j) + 1) * n_mo_pair];
            for k in 0..nocc {
                for l in 0..nocc {
                    oooo[[i, j, k, l]] = pij_row[sym_pair_idx(k, l)];
                }
            }
            for a in 0..nvir {
                let ma = nocc + a;
                for b in 0..nvir {
                    oovv[[i, j, a, b]] = pij_row[sym_pair_idx(ma, nocc + b)];
                }
            }
        }
        for a in 0..nvir {
            let pia = (nocc + a) * (nocc + a + 1) / 2 + i;
            let pia_row = &mp_s[pia * n_mo_pair..(pia + 1) * n_mo_pair];
            for j in 0..nocc {
                for k in 0..nocc {
                    ovoo[[i, a, j, k]] = pia_row[sym_pair_idx(j, k)];
                }
                for b in 0..nvir {
                    let pjb = (nocc + b) * (nocc + b + 1) / 2 + j;
                    let val = pia_row[pjb];
                    ovov[[i, a, j, b]] = val;
                    ovvo[[i, a, b, j]] = val;
                }
            }
            for b in 0..nvir {
                let mb = nocc + b;
                for c in 0..nvir {
                    ovvv[[i, a, b, c]] = pia_row[sym_pair_idx(mb, nocc + c)];
                }
            }
        }
    }
    for a in 0..nvir {
        let ma = nocc + a;
        for b in 0..nvir {
            let pab = sym_pair_idx(ma, nocc + b);
            let pab_row = &mp_s[pab * n_mo_pair..(pab + 1) * n_mo_pair];
            for c in 0..nvir {
                let mc = nocc + c;
                for d in 0..nvir {
                    vvvv[[a, b, c, d]] = pab_row[sym_pair_idx(mc, nocc + d)];
                }
            }
        }
    }

    (oooo, ovoo, ovov, oovv, ovvo, ovvv, vvvv)
}

// ============================================================================
// Restricted CCSD
// ============================================================================

/// Solver configuration for Restricted Coupled Cluster (`RCCSD`).
#[derive(Debug, Clone, Copy)]
pub struct RccsdOptions {
    /// Maximum number of CCSD iterations (PySCF default: `50`).
    pub max_cycles: usize,
    /// Energy convergence threshold `|ΔE|` in Hartree (PySCF default: `1e-7`).
    pub conv_tol: Real,
    /// Amplitude convergence threshold `||ΔT||_2` (PySCF default: `1e-5`).
    pub conv_tol_normt: Real,
    /// Enable DIIS amplitude extrapolation (PySCF default: `true`).
    pub diis: bool,
    /// Number of error/amplitude vectors retained in the DIIS subspace (PySCF default: `6`).
    pub diis_space: usize,
    /// 0-based cycle index at which DIIS extrapolation begins (PySCF default: `0`).
    pub diis_start_cycle: usize,
    /// Weight of the new amplitude update in `(0, 1]`; `< 1.0` applies linear damping
    /// `t = (1 - alpha) * t_old + alpha * t_new` (PySCF `iterative_damping`, default: `1.0`).
    pub iterative_damping: Real,
    /// Virtual orbital energy level shift in Hartree (PySCF `level_shift`, default: `0.0`).
    pub level_shift: Real,
    /// If `true`, return the one-shot MBPT2 (MP2) amplitudes and energy without iterating.
    pub mbpt2: bool,
    /// If `true` (default), compute `T1`, `D1`, and `D2` singular-value diagnostics upon convergence.
    pub compute_diagnostics: bool,
}

impl Default for RccsdOptions {
    fn default() -> Self {
        Self {
            max_cycles: 50,
            conv_tol: 1.0e-7,
            conv_tol_normt: 1.0e-5,
            diis: true,
            diis_space: 6,
            diis_start_cycle: 0,
            iterative_damping: 1.0,
            level_shift: 0.0,
            mbpt2: false,
            compute_diagnostics: true,
        }
    }
}

/// Chemist's MO integrals `(pq|rs)` and Fock matrix for Restricted CCSD (`pyscf.cc.ccsd._ChemistsERIs`).
#[derive(Debug, Clone)]
pub struct RccsdEris {
    /// Active-space MO Fock matrix `(nmo, nmo)` ordered as `[occupied, virtual]`.
    pub fock: Array2<Real>,
    /// Diagonal of the active-space MO Fock matrix `(nmo)`.
    pub mo_energy: Array1<Real>,
    /// Reference total energy in Hartree.
    pub e_hf: Real,
    /// Number of active doubly occupied spatial orbitals.
    pub nocc: usize,
    /// Number of active virtual spatial orbitals.
    pub nvir: usize,
    /// `(ij|kl)` block of shape `(nocc, nocc, nocc, nocc)`.
    pub oooo: Array4<Real>,
    /// `(ia|jk)` block of shape `(nocc, nvir, nocc, nocc)`.
    pub ovoo: Array4<Real>,
    /// `(ia|jb)` block of shape `(nocc, nvir, nocc, nvir)`.
    pub ovov: Array4<Real>,
    /// `(ij|ab)` block of shape `(nocc, nocc, nvir, nvir)`.
    pub oovv: Array4<Real>,
    /// `(ia|bj)` block of shape `(nocc, nvir, nvir, nocc)`.
    pub ovvo: Array4<Real>,
    /// `(ia|bc)` block of shape `(nocc, nvir, nvir, nvir)`.
    pub ovvv: Array4<Real>,
    /// `(ab|cd)` block of shape `(nvir, nvir, nvir, nvir)`.
    pub vvvv: Array4<Real>,
}

impl RccsdEris {
    /// Build [`RccsdEris`] from an AO Fock matrix, packed lower-triangular AO ERIs `(μν|λσ)`,
    /// and an active MO coefficient matrix `mo_act` `(nao, nocc + nvir)` ordered as `[occupied, virtual]`.
    ///

    pub fn from_packed_ao_eri(
        fock_ao: &Array2<Real>,
        packed_eri: &[Real],
        mo_act: &Array2<Real>,
        nocc: usize,
        e_hf: Real,
    ) -> Result<Self> {
        let nao = fock_ao.nrows();
        let nmo = mo_act.ncols();
        if fock_ao.ncols() != nao || mo_act.nrows() != nao {
            return Err(invalid("RccsdEris::from_packed_ao_eri dimension mismatch"));
        }
        if nocc == 0 || nocc >= nmo {
            return Err(invalid(
                "RccsdEris requires positive occupied and virtual orbital counts",
            ));
        }
        let nvir = nmo - nocc;
        let fock = mo_act.t().dot(&fock_ao.dot(mo_act));
        let mo_energy = Array1::from_iter((0..nmo).map(|p| fock[[p, p]]));
        let (oooo, ovoo, ovov, oovv, ovvo, ovvv, vvvv) =
            transform_packed_ao_eri_blocks(packed_eri, nao, mo_act, nocc)?;

        Ok(Self {
            fock,
            mo_energy,
            e_hf,
            nocc,
            nvir,
            oooo,
            ovoo,
            ovov,
            oovv,
            ovvo,
            ovvv,
            vvvv,
        })
    }

    /// Build [`RccsdEris`] directly from an active-space MO Fock matrix and chemist's MO ERI `(pq|rs)`.
    ///

    pub fn from_mo_integrals(
        fock: Array2<Real>,
        mo_eri: &Array4<Real>,
        nocc: usize,
        e_hf: Real,
    ) -> Result<Self> {
        let nmo = fock.nrows();
        if fock.ncols() != nmo || mo_eri.shape() != [nmo, nmo, nmo, nmo] {
            return Err(invalid(format!(
                "RccsdEris::from_mo_integrals shape mismatch: fock {:?}, mo_eri {:?}",
                fock.dim(),
                mo_eri.shape()
            )));
        }
        if nocc == 0 || nocc >= nmo {
            return Err(invalid(
                "RccsdEris requires positive occupied and virtual orbital counts",
            ));
        }
        let nvir = nmo - nocc;
        let mo_energy = Array1::from_iter((0..nmo).map(|p| fock[[p, p]]));
        let oooo = mo_eri
            .slice(ndarray::s![0..nocc, 0..nocc, 0..nocc, 0..nocc])
            .to_owned();
        let ovoo = mo_eri
            .slice(ndarray::s![0..nocc, nocc..nmo, 0..nocc, 0..nocc])
            .to_owned();
        let ovov = mo_eri
            .slice(ndarray::s![0..nocc, nocc..nmo, 0..nocc, nocc..nmo])
            .to_owned();
        let oovv = mo_eri
            .slice(ndarray::s![0..nocc, 0..nocc, nocc..nmo, nocc..nmo])
            .to_owned();
        let ovvo = mo_eri
            .slice(ndarray::s![0..nocc, nocc..nmo, nocc..nmo, 0..nocc])
            .to_owned();
        let ovvv = mo_eri
            .slice(ndarray::s![0..nocc, nocc..nmo, nocc..nmo, nocc..nmo])
            .to_owned();
        let vvvv = mo_eri
            .slice(ndarray::s![nocc..nmo, nocc..nmo, nocc..nmo, nocc..nmo])
            .to_owned();

        Ok(Self {
            fock,
            mo_energy,
            e_hf,
            nocc,
            nvir,
            oooo,
            ovoo,
            ovov,
            oovv,
            ovvo,
            ovvv,
            vvvv,
        })
    }
}

/// Spatial-orbital RCCSD cluster amplitudes (`t1` of shape `(nocc, nvir)`, `t2` of shape `(nocc, nocc, nvir, nvir)`).
#[derive(Debug, Clone)]
pub struct RccsdAmplitudes {
    /// Singles amplitudes `t_i^a` `(nocc, nvir)`.
    pub t1: Array2<Real>,
    /// Doubles amplitudes `t_{ij}^{ab}` `(nocc, nocc, nvir, nvir)`.
    pub t2: Array4<Real>,
}

/// Result of a Restricted CCSD (and optional perturbative `(T)`) calculation.
#[derive(Debug, Clone)]
pub struct RccsdResult {
    /// Whether the CCSD amplitude equations converged within `max_cycles`.
    pub converged: bool,
    /// Number of CCSD iterations executed.
    pub cycles: usize,
    /// Reference total energy in Hartree.
    pub e_hf: Real,
    /// Initial MP2 correlation energy in Hartree.
    pub e_mp2: Real,
    /// Converged CCSD correlation energy in Hartree.
    pub e_corr: Real,
    /// Total CCSD energy `e_hf + e_corr` in Hartree.
    pub e_tot: Real,
    /// Optional perturbative triples `(T)` energy correction in Hartree.
    pub e_t: Option<Real>,
    /// Final cluster amplitudes `(t1, t2)`.
    pub amplitudes: RccsdAmplitudes,
    /// Final L2 norm of the amplitude change `||t_new - t_old||_2`.
    pub norm_t: Real,
    /// Final energy change `|E_new - E_old|` in Hartree.
    pub energy_delta: Real,
    /// Lee-Taylor `T1` diagnostic `sqrt(||t1||^2 / (2 * nocc))`.
    pub t1_diagnostic: Real,
    /// Janssen-Nielsen `D1` diagnostic (largest singular value of `t1`).
    pub d1_diagnostic: Real,
    /// Nielsen-Janssen `D2` diagnostic (largest singular value of `t2`).
    pub d2_diagnostic: Real,
}

impl RccsdResult {
    /// Total CCSD(T) energy `e_tot + e_t.unwrap_or(0.0)`.
    #[inline]
    pub fn e_tot_ccsd_t(&self) -> Real {
        self.e_tot + self.e_t.unwrap_or(0.0)
    }
}

/// Pre-packed constant integral intermediates for [`Rccsd::update_amps`].
pub(crate) struct RccsdPrecomputed {
    pub(crate) theta_ovov: Array4<Real>,
    pub(crate) theta_klcd: Array4<Real>,
    pub(crate) theta_ovoo: Array4<Real>,
    pub(crate) th_klc_i: Array4<Real>,
    pub(crate) t1_voov_oovv: Array4<Real>,
    pub(crate) ovvo_k_ai_c: Array4<Real>,
    pub(crate) ovov_kl_cd: Array4<Real>,
    pub(crate) ovvv_plus: Array2<Real>,
    pub(crate) ovvv_minus: Array2<Real>,
    pub(crate) ovvv_kac_d: Array4<Real>,
    pub(crate) ovoo_lki_c: Array4<Real>,
    pub(crate) ovoo_kci_l: Array4<Real>,
    pub(crate) ovoo_kci_l_swap: Array4<Real>,
    pub(crate) g2_ovov: Array4<Real>,
    pub(crate) v_plus: Array2<Real>,
    pub(crate) v_minus: Array2<Real>,
}

impl RccsdPrecomputed {
    pub(crate) fn new(eris: &RccsdEris) -> Self {
        let nocc = eris.nocc;
        let nvir = eris.nvir;
        let v_p = nvir * (nvir + 1) / 2;
        let v_m = nvir * nvir.saturating_sub(1) / 2;
        let nov = nocc * nvir;
        let theta_ovov = Array4::from_shape_fn((nocc, nvir, nocc, nvir), |(k, c, l, d)| {
            2.0 * eris.ovov[[k, c, l, d]] - eris.ovov[[k, d, l, c]]
        });
        let theta_klcd = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(k, l, c, d)| {
            theta_ovov[[k, c, l, d]]
        });
        let theta_ovoo = Array4::from_shape_fn((nocc, nvir, nocc, nocc), |(l, c, k, i)| {
            2.0 * eris.ovoo[[l, c, k, i]] - eris.ovoo[[k, c, l, i]]
        });
        let th_klc_i = Array4::from_shape_fn((nocc, nocc, nvir, nocc), |(k, l, c, i)| {
            theta_ovoo[[k, c, l, i]]
        });
        let t1_voov_oovv = Array4::from_shape_fn((nocc, nvir, nocc, nvir), |(i, a, k, c)| {
            2.0 * eris.ovvo[[k, c, a, i]] - eris.oovv[[k, i, a, c]]
        });
        let ovvo_k_ai_c = Array4::from_shape_fn((nocc, nvir, nocc, nvir), |(k, a, i, c)| {
            eris.ovvo[[k, c, a, i]]
        });
        let ovov_kl_cd = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(k, l, c, d)| {
            eris.ovov[[k, c, l, d]]
        });
        let mut ovvv_plus = Array2::<Real>::zeros((v_p, nov));
        let mut ovvv_minus = Array2::<Real>::zeros((v_m, nov));
        let mut ovvv_kac_d = Array4::<Real>::zeros((nocc, nvir, nvir, nvir));
        if nocc > 0 && nvir > 0 {
            let ovvv_s = eris.ovvv.as_slice().expect("contiguous ovvv");
            let op_s = ovvv_plus.as_slice_mut().expect("contiguous ovvv_plus");
            let om_s = ovvv_minus.as_slice_mut().expect("contiguous ovvv_minus");
            let kac_d_s = ovvv_kac_d.as_slice_mut().expect("contiguous ovvv_kac_d");
            let v2 = nvir * nvir;
            let v3 = v2 * nvir;
            for k in 0..nocc {
                let k_v3 = k * v3;
                for a in 0..nvir {
                    let ak = a * nocc + k;
                    let kac_base = k_v3 + a * v2;
                    for c in 0..nvir {
                        let c_p = c * (c + 1) / 2;
                        let c_m = c * c.saturating_sub(1) / 2;
                        let kca_v = k_v3 + c * v2 + a * nvir;
                        for d in 0..=c {
                            let kdac = ovvv_s[k_v3 + d * v2 + a * nvir + c];
                            let kcad = ovvv_s[kca_v + d];
                            kac_d_s[kac_base + c * nvir + d] = kdac;
                            op_s[(c_p + d) * nov + ak] = kdac + kcad;
                            if c > d {
                                kac_d_s[kac_base + d * nvir + c] = kcad;
                                om_s[(c_m + d) * nov + ak] = kdac - kcad;
                            }
                        }
                    }
                }
            }
        }
        let ovoo_lki_c = Array4::from_shape_fn((nocc, nocc, nocc, nvir), |(l, k, i, c)| {
            eris.ovoo[[l, c, k, i]]
        });
        let ovoo_kci_l = Array4::from_shape_fn((nocc, nvir, nocc, nocc), |(k, c, i, l)| {
            eris.ovoo[[k, c, l, i]]
        });
        let ovoo_kci_l_swap = Array4::from_shape_fn((nocc, nvir, nocc, nocc), |(k, c, i, l)| {
            eris.ovoo[[l, c, k, i]]
        });
        let g2_ovov = Array4::from_shape_fn((nocc, nvir, nocc, nvir), |(l, d, k, c)| {
            eris.ovov[[l, c, k, d]]
        });

        let mut v_plus = Array2::<Real>::zeros((v_p, v_p));
        let mut v_minus = Array2::<Real>::zeros((v_m, v_m));
        if nvir > 0 {
            let vvvv_s = eris.vvvv.as_slice().expect("contiguous vvvv");
            let vp_s = v_plus.as_slice_mut().expect("contiguous v_plus");
            let v2 = nvir * nvir;
            let v3 = v2 * nvir;
            for a in 0..nvir {
                let a_base = a * (a + 1) / 2;
                let a_v3 = a * v3;
                for b in 0..=a {
                    let ab = a_base + b;
                    let b_v = b * nvir;
                    for c in 0..=a {
                        let c_base = c * (c + 1) / 2;
                        let ac_b = a_v3 + c * v2 + b_v;
                        let d_max = if c == a { b } else { c };
                        for d in 0..=d_max {
                            let cd = c_base + d;
                            let val = vvvv_s[ac_b + d] + vvvv_s[a_v3 + d * v2 + b_v + c];
                            vp_s[ab * v_p + cd] = val;
                            vp_s[cd * v_p + ab] = val;
                        }
                    }
                }
            }
            if v_m > 0 {
                let vm_s = v_minus.as_slice_mut().expect("contiguous v_minus");
                for a in 1..nvir {
                    let a_base = a * (a - 1) / 2;
                    let a_v3 = a * v3;
                    for b in 0..a {
                        let ab = a_base + b;
                        let b_v = b * nvir;
                        for c in 1..=a {
                            let c_base = c * (c - 1) / 2;
                            let ac_b = a_v3 + c * v2 + b_v;
                            let d_max = if c == a { b + 1 } else { c };
                            for d in 0..d_max {
                                let cd = c_base + d;
                                let val = vvvv_s[ac_b + d] - vvvv_s[a_v3 + d * v2 + b_v + c];
                                vm_s[ab * v_m + cd] = val;
                                vm_s[cd * v_m + ab] = val;
                            }
                        }
                    }
                }
            }
        }

        Self {
            theta_ovov,
            theta_klcd,
            theta_ovoo,
            th_klc_i,
            t1_voov_oovv,
            ovvo_k_ai_c,
            ovov_kl_cd,
            ovvv_plus,
            ovvv_minus,
            ovvv_kac_d,
            ovoo_lki_c,
            ovoo_kci_l,
            ovoo_kci_l_swap,
            g2_ovov,
            v_plus,
            v_minus,
        }
    }
}

/// Accumulated adjoints of [`RccsdEris`] blocks during reverse-mode differentiation.
#[derive(Debug, Clone)]
pub(crate) struct RccsdEriAdjoints {
    pub(crate) d_fock: Array2<Real>,
    pub(crate) d_mo_energy: Array1<Real>,
    pub(crate) d_oooo: Array4<Real>,
    pub(crate) d_ovoo: Array4<Real>,
    pub(crate) d_ovov: Array4<Real>,
    pub(crate) d_oovv: Array4<Real>,
    pub(crate) d_ovvo: Array4<Real>,
    pub(crate) d_ovvv: Array4<Real>,
    pub(crate) d_vvvv: Array4<Real>,
}

impl RccsdEriAdjoints {
    pub(crate) fn zeros(nocc: usize, nvir: usize) -> Self {
        let n = nocc + nvir;
        Self {
            d_fock: Array2::zeros((n, n)),
            d_mo_energy: Array1::zeros(n),
            d_oooo: Array4::zeros((nocc, nocc, nocc, nocc)),
            d_ovoo: Array4::zeros((nocc, nvir, nocc, nocc)),
            d_ovov: Array4::zeros((nocc, nvir, nocc, nvir)),
            d_oovv: Array4::zeros((nocc, nocc, nvir, nvir)),
            d_ovvo: Array4::zeros((nocc, nvir, nvir, nocc)),
            d_ovvv: Array4::zeros((nocc, nvir, nvir, nvir)),
            d_vvvv: Array4::zeros((nvir, nvir, nvir, nvir)),
        }
    }

    pub(crate) fn add_into_mo_eri(&self, d_g: &mut Array4<Real>) {
        let nocc = self.d_oooo.dim().0;
        let nvir = self.d_vvvv.dim().0;
        let nmo = nocc + nvir;
        d_g.slice_mut(ndarray::s![0..nocc, 0..nocc, 0..nocc, 0..nocc])
            .scaled_add(1.0, &self.d_oooo);
        d_g.slice_mut(ndarray::s![0..nocc, nocc..nmo, 0..nocc, 0..nocc])
            .scaled_add(1.0, &self.d_ovoo);
        d_g.slice_mut(ndarray::s![0..nocc, nocc..nmo, 0..nocc, nocc..nmo])
            .scaled_add(1.0, &self.d_ovov);
        d_g.slice_mut(ndarray::s![0..nocc, 0..nocc, nocc..nmo, nocc..nmo])
            .scaled_add(1.0, &self.d_oovv);
        d_g.slice_mut(ndarray::s![0..nocc, nocc..nmo, nocc..nmo, 0..nocc])
            .scaled_add(1.0, &self.d_ovvo);
        d_g.slice_mut(ndarray::s![0..nocc, nocc..nmo, nocc..nmo, nocc..nmo])
            .scaled_add(1.0, &self.d_ovvv);
        d_g.slice_mut(ndarray::s![nocc..nmo, nocc..nmo, nocc..nmo, nocc..nmo])
            .scaled_add(1.0, &self.d_vvvv);
    }
}

/// Spatial-orbital Restricted CCSD solver (`pyscf.cc.rccsd.RCCSD`).
#[derive(Debug, Clone)]
pub struct Rccsd {
    /// Prepared MO-basis Chemist's ERIs and Fock matrix.
    pub eris: RccsdEris,
    /// Solver options.
    pub options: RccsdOptions,
}

impl Rccsd {
    /// Create an [`Rccsd`] solver from precomputed [`RccsdEris`] and [`RccsdOptions`].
    pub fn new(eris: RccsdEris, options: RccsdOptions) -> Self {
        Self { eris, options }
    }

    /// Initialize MP2 amplitudes `(t1, t2)` and return `(emp2, RccsdAmplitudes)`
    /// (`pyscf/cc/ccsd.py::init_amps`).
    pub fn init_amps(&self) -> (Real, RccsdAmplitudes) {
        let nocc = self.eris.nocc;
        let nvir = self.eris.nvir;
        let mo_e_o = self.eris.mo_energy.slice(ndarray::s![0..nocc]);
        let mo_e_v = self.eris.mo_energy.slice(ndarray::s![nocc..nocc + nvir]);
        let fov = self
            .eris
            .fock
            .slice(ndarray::s![0..nocc, nocc..nocc + nvir]);

        let t1 =
            Array2::from_shape_fn((nocc, nvir), |(i, a)| fov[[i, a]] / (mo_e_o[i] - mo_e_v[a]));
        let mut t2 = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
        let mut emp2 = 0.0;
        for i in 0..nocc {
            for j in 0..nocc {
                let e_ij = mo_e_o[i] + mo_e_o[j];
                for a in 0..nvir {
                    let e_ija = e_ij - mo_e_v[a];
                    for b in 0..nvir {
                        let denom = e_ija - mo_e_v[b];
                        let g_iajb = self.eris.ovov[[i, a, j, b]];
                        let g_ibja = self.eris.ovov[[i, b, j, a]];
                        let t_ijab = g_iajb / denom;
                        t2[[i, j, a, b]] = t_ijab;
                        emp2 += t_ijab * (2.0 * g_iajb - g_ibja);
                    }
                }
            }
        }
        (emp2, RccsdAmplitudes { t1, t2 })
    }

    /// Evaluate the RCCSD correlation energy for given `(t1, t2)` amplitudes
    /// (`pyscf/cc/rccsd.py::energy`).
    pub fn energy(&self, amps: &RccsdAmplitudes) -> Real {
        let nocc = self.eris.nocc;
        let nvir = self.eris.nvir;
        let fov = self
            .eris
            .fock
            .slice(ndarray::s![0..nocc, nocc..nocc + nvir]);
        let mut e = 0.0;
        for i in 0..nocc {
            for a in 0..nvir {
                e += 2.0 * fov[[i, a]] * amps.t1[[i, a]];
            }
        }
        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    let t1_ia = amps.t1[[i, a]];
                    for b in 0..nvir {
                        let tau_ijab = amps.t2[[i, j, a, b]] + t1_ia * amps.t1[[j, b]];
                        e += tau_ijab
                            * (2.0 * self.eris.ovov[[i, a, j, b]] - self.eris.ovov[[i, b, j, a]]);
                    }
                }
            }
        }
        e
    }

    /// Perform one RCCSD amplitude update step `(t1, t2) -> (t1new, t2new)`
    /// (`pyscf/cc/rccsd.py::update_amps` and `pyscf/cc/rintermediates.py`).
    pub fn update_amps(&self, amps: &RccsdAmplitudes) -> Result<RccsdAmplitudes> {
        let pre = RccsdPrecomputed::new(&self.eris);
        self.update_amps_with_cache(amps, &pre)
    }

    pub(crate) fn update_amps_with_cache(
        &self,
        amps: &RccsdAmplitudes,
        pre: &RccsdPrecomputed,
    ) -> Result<RccsdAmplitudes> {
        let t1 = &amps.t1;
        let t2 = &amps.t2;
        let nocc = self.eris.nocc;
        let nvir = self.eris.nvir;
        let eris = &self.eris;

        let mo_e_o = eris.mo_energy.slice(ndarray::s![0..nocc]);
        let mo_e_v: Vec<Real> = (0..nvir)
            .map(|a| eris.mo_energy[nocc + a] + self.options.level_shift)
            .collect();

        let foo = eris.fock.slice(ndarray::s![0..nocc, 0..nocc]);
        let fov = eris.fock.slice(ndarray::s![0..nocc, nocc..nocc + nvir]);
        let fvv = eris
            .fock
            .slice(ndarray::s![nocc..nocc + nvir, nocc..nocc + nvir]);

        let nov = nocc * nvir;
        let o2 = nocc * nocc;
        let v2 = nvir * nvir;
        let o_p = nocc * (nocc + 1) / 2;
        let v_p = nvir * (nvir + 1) / 2;
        let o_m = nocc * nocc.saturating_sub(1) / 2;
        let v_m = nvir * nvir.saturating_sub(1) / 2;

        let mut tau = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
        let mut tau_plus = Array2::<Real>::zeros((o_p, v_p));
        let mut tau_minus = Array2::<Real>::zeros((o_m, v_m));
        if nocc > 0 && nvir > 0 {
            let t1_s = t1.as_slice().expect("contiguous t1");
            let t2_s = t2.as_slice().expect("contiguous t2");
            let tau_s = tau.as_slice_mut().expect("contiguous tau");
            for i in 0..nocc {
                let t1_i = &t1_s[i * nvir..(i + 1) * nvir];
                for j in 0..nocc {
                    let t1_j = &t1_s[j * nvir..(j + 1) * nvir];
                    let ij_off = (i * nocc + j) * v2;
                    for a in 0..nvir {
                        let t1_ia = t1_i[a];
                        let row = ij_off + a * nvir;
                        for b in 0..nvir {
                            tau_s[row + b] = t2_s[row + b] + t1_ia * t1_j[b];
                        }
                    }
                }
            }
            let tp_s = tau_plus.as_slice_mut().expect("contiguous tau_plus");
            for i in 0..nocc {
                let i_base = i * (i + 1) / 2;
                for j in 0..=i {
                    let ij_off = (i_base + j) * v_p;
                    let tau_ij = &tau_s[(i * nocc + j) * v2..(i * nocc + j + 1) * v2];
                    for c in 0..nvir {
                        let c_base = c * (c + 1) / 2;
                        let c_v = c * nvir;
                        for d in 0..c {
                            tp_s[ij_off + c_base + d] =
                                0.5 * (tau_ij[c_v + d] + tau_ij[d * nvir + c]);
                        }
                        tp_s[ij_off + c_base + c] = 0.5 * tau_ij[c_v + c];
                    }
                }
            }
            if o_m > 0 && v_m > 0 {
                let tm_s = tau_minus.as_slice_mut().expect("contiguous tau_minus");
                for i in 1..nocc {
                    let i_base = i * (i - 1) / 2;
                    for j in 0..i {
                        let ij_off = (i_base + j) * v_m;
                        let tau_ij = &tau_s[(i * nocc + j) * v2..(i * nocc + j + 1) * v2];
                        for c in 1..nvir {
                            let c_base = c * (c - 1) / 2;
                            let c_v = c * nvir;
                            for d in 0..c {
                                tm_s[ij_off + c_base + d] =
                                    0.5 * (tau_ij[c_v + d] - tau_ij[d * nvir + c]);
                            }
                        }
                    }
                }
            }
        }

        let mut f_ov = fov.to_owned();
        {
            let theta_2d = pre
                .theta_ovov
                .view()
                .into_shape_with_order((nov, nov))
                .unwrap();
            let t1_col = t1.view().into_shape_with_order((nov, 1)).unwrap();
            let mut fov_col = f_ov.view_mut().into_shape_with_order((nov, 1)).unwrap();
            gemm_view(1.0, theta_2d, t1_col, 1.0, fov_col.view_mut())
                .map_err(|e| invalid(format!("RCCSD Fov GEMM error: {e}")))?;
        }

        let mut f_oo = foo.to_owned();
        {
            let th_mat = pre
                .theta_klcd
                .view()
                .into_shape_with_order((nocc, nocc * v2))
                .unwrap();
            let tau_mat = tau.view().into_shape_with_order((nocc, nocc * v2)).unwrap();
            gemm_view(1.0, th_mat, tau_mat.t(), 1.0, f_oo.view_mut())
                .map_err(|e| invalid(format!("RCCSD Foo GEMM error: {e}")))?;
        }

        let mut f_vv = fvv.to_owned();
        {
            let tau_mat = tau.view().into_shape_with_order((o2 * nvir, nvir)).unwrap();
            let th_mat = pre
                .theta_klcd
                .view()
                .into_shape_with_order((o2 * nvir, nvir))
                .unwrap();
            gemm_view(-1.0, tau_mat.t(), th_mat, 1.0, f_vv.view_mut())
                .map_err(|e| invalid(format!("RCCSD Fvv GEMM error: {e}")))?;
        }

        let mut l_oo = f_oo.clone();
        gemm_view(1.0, fov, t1.t(), 1.0, l_oo.view_mut())
            .map_err(|e| invalid(format!("RCCSD Loo fov GEMM error: {e}")))?;
        {
            let t1_row = t1.view().into_shape_with_order((1, nov)).unwrap();
            let th_oo = pre
                .theta_ovoo
                .view()
                .into_shape_with_order((nov, o2))
                .unwrap();
            let mut loo_flat = l_oo.view_mut().into_shape_with_order((1, o2)).unwrap();
            gemm_view(1.0, t1_row, th_oo, 1.0, loo_flat.view_mut())
                .map_err(|e| invalid(format!("RCCSD Loo ovoo GEMM error: {e}")))?;
        }

        let mut v_t1 = Array2::<Real>::zeros((nocc * v2, nocc));
        {
            let ovvv_mat = eris
                .ovvv
                .view()
                .into_shape_with_order((nocc * v2, nvir))
                .unwrap();
            gemm_view(1.0, ovvv_mat, t1.t(), 0.0, v_t1.view_mut())
                .map_err(|e| invalid(format!("RCCSD v_t1 GEMM error: {e}")))?;
        }
        let v_t1_4d = v_t1
            .into_shape_with_order((nocc, nvir, nvir, nocc))
            .unwrap();

        let mut l_vv = f_vv.clone();
        gemm_view(-1.0, t1.t(), fov, 1.0, l_vv.view_mut())
            .map_err(|e| invalid(format!("RCCSD Lvv fov GEMM error: {e}")))?;
        {
            let t1_row = t1.view().into_shape_with_order((1, nov)).unwrap();
            let ovvv_2d = eris.ovvv.view().into_shape_with_order((nov, v2)).unwrap();
            let mut lvv_flat = l_vv.view_mut().into_shape_with_order((1, v2)).unwrap();
            gemm_view(2.0, t1_row, ovvv_2d, 1.0, lvv_flat.view_mut())
                .map_err(|e| invalid(format!("RCCSD Lvv ovvv GEMM error: {e}")))?;
            for k in 0..nocc {
                for c in 0..nvir {
                    for a in 0..nvir {
                        l_vv[[a, c]] -= v_t1_4d[[k, c, a, k]];
                    }
                }
            }
        }

        for i in 0..nocc {
            f_oo[[i, i]] -= mo_e_o[i];
            l_oo[[i, i]] -= mo_e_o[i];
        }
        for a in 0..nvir {
            f_vv[[a, a]] -= mo_e_v[a];
            l_vv[[a, a]] -= mo_e_v[a];
        }

        let mut m_mat = Array2::<Real>::zeros((o2, nov));
        if nocc > 0 && nvir > 0 {
            let mut m_plus = Array2::<Real>::zeros((o_p, nov));
            gemm_view(
                1.0,
                tau_plus.view(),
                pre.ovvv_plus.view(),
                0.0,
                m_plus.view_mut(),
            )
            .map_err(|e| invalid(format!("RCCSD m_plus GEMM error: {e}")))?;
            let m_minus = if o_m > 0 && v_m > 0 {
                let mut mm = Array2::<Real>::zeros((o_m, nov));
                gemm_view(
                    1.0,
                    tau_minus.view(),
                    pre.ovvv_minus.view(),
                    0.0,
                    mm.view_mut(),
                )
                .map_err(|e| invalid(format!("RCCSD m_minus GEMM error: {e}")))?;
                Some(mm)
            } else {
                None
            };
            let mp_s = m_plus.as_slice().expect("contiguous m_plus");
            let mm_s = m_minus
                .as_ref()
                .map(|m| m.as_slice().expect("contiguous m_minus"));
            let m_s = m_mat.as_slice_mut().expect("contiguous m_mat");
            for i in 0..nocc {
                let i_p = i * (i + 1) / 2;
                let i_m = i * i.saturating_sub(1) / 2;
                for j in 0..=i {
                    let mp_row = &mp_s[(i_p + j) * nov..(i_p + j + 1) * nov];
                    let ij_off = (i * nocc + j) * nov;
                    if i == j {
                        m_s[ij_off..ij_off + nov].copy_from_slice(mp_row);
                    } else {
                        let mm_row = &mm_s.unwrap()[(i_m + j) * nov..(i_m + j + 1) * nov];
                        let ji_off = (j * nocc + i) * nov;
                        for ak in 0..nov {
                            let vp = mp_row[ak];
                            let vm = mm_row[ak];
                            m_s[ij_off + ak] = vp + vm;
                            m_s[ji_off + ak] = vp - vm;
                        }
                    }
                }
            }
        }
        let m_4d = m_mat
            .view()
            .into_shape_with_order((nocc, nocc, nvir, nocc))
            .unwrap();

        let mut t1new = fov.to_owned();
        let fov_t1 = fov.dot(&t1.t());
        let f_ov_t1 = f_ov.dot(&t1.t());
        {
            let k_mat = -2.0 * &fov_t1 - &f_oo + &f_ov_t1;
            gemm_view(1.0, k_mat.t(), t1.view(), 1.0, t1new.view_mut())
                .map_err(|e| invalid(format!("RCCSD T1 k_mat GEMM: {e}")))?;
            gemm_view(1.0, t1.view(), f_vv.t(), 1.0, t1new.view_mut())
                .map_err(|e| invalid(format!("RCCSD T1 f_vv GEMM: {e}")))?;
            let t1_col = t1.view().into_shape_with_order((nov, 1)).unwrap();
            let voov_2d = pre
                .t1_voov_oovv
                .view()
                .into_shape_with_order((nov, nov))
                .unwrap();
            let mut t1new_col = t1new.view_mut().into_shape_with_order((nov, 1)).unwrap();
            gemm_view(1.0, voov_2d, t1_col, 1.0, t1new_col.view_mut())
                .map_err(|e| invalid(format!("RCCSD T1 voov GEMM: {e}")))?;
        }
        for i in 0..nocc {
            for a in 0..nvir {
                let mut val = 0.0;
                for k in 0..nocc {
                    val += 2.0 * m_4d[[i, k, a, k]] - m_4d[[k, i, a, k]];
                    for c in 0..nvir {
                        val += f_ov[[k, c]] * (2.0 * t2[[k, i, c, a]] - t2[[i, k, c, a]]);
                    }
                }
                t1new[[i, a]] += val;
            }
        }
        {
            let tau_mat = tau.view().into_shape_with_order((o2 * nvir, nvir)).unwrap();
            let th_mat = pre
                .th_klc_i
                .view()
                .into_shape_with_order((o2 * nvir, nocc))
                .unwrap();
            gemm_view(-1.0, th_mat.t(), tau_mat, 1.0, t1new.view_mut())
                .map_err(|e| invalid(format!("RCCSD T1 ovoo GEMM error: {e}")))?;
        }

        let mut t2new = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));

        let mut u_oovv = Array2::<Real>::zeros((o2 * nvir, nocc));
        {
            let oovv_mat = eris
                .oovv
                .view()
                .into_shape_with_order((o2 * nvir, nvir))
                .unwrap();
            gemm_view(1.0, oovv_mat, t1.t(), 0.0, u_oovv.view_mut())
                .map_err(|e| invalid(format!("RCCSD u_oovv GEMM error: {e}")))?;
        }
        let mut u_t1 = Array2::<Real>::zeros((nvir, nocc * nvir * nocc));
        {
            let u_mat = u_oovv
                .view()
                .into_shape_with_order((nocc, nocc * nvir * nocc))
                .unwrap();
            gemm_view(1.0, t1.t(), u_mat, 0.0, u_t1.view_mut())
                .map_err(|e| invalid(format!("RCCSD u_t1 GEMM error: {e}")))?;
        }
        let u_t1_4d = u_t1
            .into_shape_with_order((nvir, nocc, nvir, nocc))
            .unwrap();

        let mut ovvo_t1 = Array2::<Real>::zeros((nov * nocc, nocc));
        {
            let ovvo_mat = pre
                .ovvo_k_ai_c
                .view()
                .into_shape_with_order((nov * nocc, nvir))
                .unwrap();
            gemm_view(1.0, ovvo_mat, t1.t(), 0.0, ovvo_t1.view_mut())
                .map_err(|e| invalid(format!("RCCSD ovvo_t1 GEMM error: {e}")))?;
        }
        let ovvo_t1_4d = ovvo_t1
            .into_shape_with_order((nocc, nvir, nocc, nocc))
            .unwrap();
        let tmp2_o = Array4::from_shape_fn((nocc, nvir, nocc, nocc), |(k, a, i, j)| {
            eris.ovoo[[i, a, j, k]] + ovvo_t1_4d[[k, a, i, j]]
        });
        let mut o_t1 = Array2::<Real>::zeros((nvir, nvir * o2));
        {
            let tmp2_mat = tmp2_o
                .view()
                .into_shape_with_order((nocc, nvir * o2))
                .unwrap();
            gemm_view(1.0, t1.t(), tmp2_mat, 0.0, o_t1.view_mut())
                .map_err(|e| invalid(format!("RCCSD tmp2_o GEMM error: {e}")))?;
        }
        let o_t1_4d = o_t1
            .into_shape_with_order((nvir, nvir, nocc, nocc))
            .unwrap();
        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    for b in 0..nvir {
                        let s1 = v_t1_4d[[i, a, b, j]] - u_t1_4d[[a, i, b, j]];
                        let s2 = v_t1_4d[[j, b, a, i]] - u_t1_4d[[b, j, a, i]];
                        t2new[[i, j, a, b]] += s1 + s2 + eris.ovov[[i, a, j, b]]
                            - o_t1_4d[[b, a, i, j]]
                            - o_t1_4d[[a, b, j, i]];
                    }
                }
            }
        }

        let mut oo_t1 = Array2::<Real>::zeros((o2 * nocc, nocc));
        {
            let ovoo_mat = pre
                .ovoo_lki_c
                .view()
                .into_shape_with_order((o2 * nocc, nvir))
                .unwrap();
            gemm_view(1.0, ovoo_mat, t1.t(), 0.0, oo_t1.view_mut())
                .map_err(|e| invalid(format!("RCCSD Woooo ovoo GEMM: {e}")))?;
        }
        let oo_t1_4d = oo_t1
            .into_shape_with_order((nocc, nocc, nocc, nocc))
            .unwrap();
        let mut w_oooo = Array4::from_shape_fn((nocc, nocc, nocc, nocc), |(k, l, i, j)| {
            eris.oooo[[k, i, l, j]] + oo_t1_4d[[l, k, i, j]] + oo_t1_4d[[k, l, j, i]]
        });
        {
            let g_mat = pre
                .ovov_kl_cd
                .view()
                .into_shape_with_order((o2, v2))
                .unwrap();
            let tau_mat = tau.view().into_shape_with_order((o2, v2)).unwrap();
            let mut w_mat = w_oooo.view_mut().into_shape_with_order((o2, o2)).unwrap();
            gemm_view(1.0, g_mat, tau_mat.t(), 1.0, w_mat.view_mut())
                .map_err(|e| invalid(format!("RCCSD Woooo build GEMM error: {e}")))?;
        }

        {
            let w_mat = w_oooo.view().into_shape_with_order((o2, o2)).unwrap();
            let tau_mat = tau.view().into_shape_with_order((o2, v2)).unwrap();
            let mut t2_mat = t2new.view_mut().into_shape_with_order((o2, v2)).unwrap();
            gemm_view(1.0, w_mat.t(), tau_mat, 1.0, t2_mat.view_mut())
                .map_err(|e| invalid(format!("RCCSD Woooo GEMM error: {e}")))?;
        }

        if nocc > 0 && nvir > 0 {
            let mut out_plus = Array2::<Real>::zeros((o_p, v_p));
            gemm_view(
                1.0,
                tau_plus.view(),
                pre.v_plus.view(),
                0.0,
                out_plus.view_mut(),
            )
            .map_err(|e| invalid(format!("RCCSD v_plus GEMM error: {e}")))?;

            let out_minus = if o_m > 0 && v_m > 0 {
                let mut out_m = Array2::<Real>::zeros((o_m, v_m));
                gemm_view(
                    1.0,
                    tau_minus.view(),
                    pre.v_minus.view(),
                    0.0,
                    out_m.view_mut(),
                )
                .map_err(|e| invalid(format!("RCCSD v_minus GEMM error: {e}")))?;
                Some(out_m)
            } else {
                None
            };

            let op_s = out_plus.as_slice().expect("contiguous out_plus");
            let om_s = out_minus
                .as_ref()
                .map(|m| m.as_slice().expect("contiguous out_minus"));
            let t2_s = t2new.as_slice_mut().expect("contiguous t2new");
            for i in 0..nocc {
                let i_p = i * (i + 1) / 2;
                let i_m = i * i.saturating_sub(1) / 2;
                for j in 0..=i {
                    let ijp_off = (i_p + j) * v_p;
                    let ijm_off = (i_m + j) * v_m;
                    let ij_v2 = (i * nocc + j) * v2;
                    let ji_v2 = (j * nocc + i) * v2;
                    for a in 0..nvir {
                        let a_p = a * (a + 1) / 2;
                        let a_m = a * a.saturating_sub(1) / 2;
                        for b in 0..=a {
                            let vp = op_s[ijp_off + a_p + b];
                            let vm = if i > j && a > b {
                                om_s.unwrap()[ijm_off + a_m + b]
                            } else {
                                0.0
                            };
                            let ab = a * nvir + b;
                            let ba = b * nvir + a;
                            t2_s[ij_v2 + ab] += vp + vm;
                            if a != b {
                                t2_s[ij_v2 + ba] += vp - vm;
                            }
                            if i != j {
                                t2_s[ji_v2 + ab] += vp - vm;
                                if a != b {
                                    t2_s[ji_v2 + ba] += vp + vm;
                                }
                            }
                        }
                    }
                }
            }
        }
        {
            let m_3d = m_mat
                .view()
                .into_shape_with_order((o2 * nvir, nocc))
                .unwrap();
            let mut p_mat = Array2::<Real>::zeros((o2 * nvir, nvir));
            gemm_view(1.0, m_3d, t1.view(), 0.0, p_mat.view_mut())
                .map_err(|e| invalid(format!("RCCSD Wvvvv m*t1 GEMM error: {e}")))?;
            let p_s = p_mat.as_slice().expect("contiguous p_mat");
            let t2_s = t2new.as_slice_mut().expect("contiguous t2new");
            for i in 0..nocc {
                for j in 0..nocc {
                    let ij_v2 = (i * nocc + j) * v2;
                    let ji_v2 = (j * nocc + i) * v2;
                    for a in 0..nvir {
                        let a_v = a * nvir;
                        for b in 0..nvir {
                            t2_s[ij_v2 + a_v + b] -=
                                p_s[ij_v2 + a_v + b] + p_s[ji_v2 + b * nvir + a];
                        }
                    }
                }
            }
        }

        let mut v_t1_d = Array2::<Real>::zeros((nocc * v2, nocc));
        {
            let mat = pre
                .ovvv_kac_d
                .view()
                .into_shape_with_order((nocc * v2, nvir))
                .unwrap();
            gemm_view(1.0, mat, t1.t(), 0.0, v_t1_d.view_mut())
                .map_err(|e| invalid(format!("RCCSD v_t1_d GEMM error: {e}")))?;
        }
        let v_t1_d_4d = v_t1_d
            .into_shape_with_order((nocc, nvir, nvir, nocc))
            .unwrap();

        let mut ovoo_t1_1 = Array2::<Real>::zeros((nov * nocc, nvir));
        let mut ovoo_t1_2 = Array2::<Real>::zeros((nov * nocc, nvir));
        {
            let m1 = pre
                .ovoo_kci_l
                .view()
                .into_shape_with_order((nov * nocc, nocc))
                .unwrap();
            let m2 = pre
                .ovoo_kci_l_swap
                .view()
                .into_shape_with_order((nov * nocc, nocc))
                .unwrap();
            gemm_view(1.0, m1, t1.view(), 0.0, ovoo_t1_1.view_mut())
                .map_err(|e| invalid(format!("RCCSD ovoo_t1_1 GEMM: {e}")))?;
            gemm_view(1.0, m2, t1.view(), 0.0, ovoo_t1_2.view_mut())
                .map_err(|e| invalid(format!("RCCSD ovoo_t1_2 GEMM: {e}")))?;
        }
        let ovoo_t1_1_4d = ovoo_t1_1
            .into_shape_with_order((nocc, nvir, nocc, nvir))
            .unwrap();
        let ovoo_t1_2_4d = ovoo_t1_2
            .into_shape_with_order((nocc, nvir, nocc, nvir))
            .unwrap();

        let mut t2_ia_ld = Array2::<Real>::zeros((nov, nov));
        let mut tau_tilde = Array2::<Real>::zeros((nov, nov));
        if nocc > 0 && nvir > 0 {
            let t1_s = t1.as_slice().expect("contiguous t1");
            let t2_s = t2.as_slice().expect("contiguous t2");
            let iald_s = t2_ia_ld.as_slice_mut().expect("contiguous t2_ia_ld");
            let tt_s = tau_tilde.as_slice_mut().expect("contiguous tau_tilde");
            for i in 0..nocc {
                let t1_i = &t1_s[i * nvir..(i + 1) * nvir];
                for l in 0..nocc {
                    let t1_l = &t1_s[l * nvir..(l + 1) * nvir];
                    let il_off = (i * nocc + l) * v2;
                    for a in 0..nvir {
                        let ia_nov = (i * nvir + a) * nov + l * nvir;
                        let t1_la = t1_l[a];
                        let il_a = il_off + a * nvir;
                        for d in 0..nvir {
                            iald_s[ia_nov + d] = t2_s[il_a + d];
                            tt_s[ia_nov + d] = 0.5 * t2_s[il_off + d * nvir + a] + t1_i[d] * t1_la;
                        }
                    }
                }
            }
        }

        let mut voov_corr = Array2::<Real>::zeros((nov, nov));
        let mut vovo_corr = Array2::<Real>::zeros((nov, nov));
        {
            let th_mat = pre
                .theta_ovov
                .view()
                .into_shape_with_order((nov, nov))
                .unwrap();
            let g1_mat = eris.ovov.view().into_shape_with_order((nov, nov)).unwrap();
            let g2_mat = pre
                .g2_ovov
                .view()
                .into_shape_with_order((nov, nov))
                .unwrap();

            gemm_view(0.5, t2_ia_ld.view(), th_mat, 0.0, voov_corr.view_mut())
                .map_err(|e| invalid(format!("RCCSD voov GEMM 1: {e}")))?;
            gemm_view(-1.0, tau_tilde.view(), g1_mat, 1.0, voov_corr.view_mut())
                .map_err(|e| invalid(format!("RCCSD voov GEMM 2: {e}")))?;
            gemm_view(-1.0, tau_tilde.view(), g2_mat, 0.0, vovo_corr.view_mut())
                .map_err(|e| invalid(format!("RCCSD vovo GEMM: {e}")))?;
        }
        let voov_corr_4d = voov_corr
            .into_shape_with_order((nocc, nvir, nocc, nvir))
            .unwrap();
        let vovo_corr_4d = vovo_corr
            .into_shape_with_order((nocc, nvir, nocc, nvir))
            .unwrap();

        let mut w_voov_ia_kc = Array2::<Real>::zeros((nov, nov));
        let mut w_2w1_m_w2 = Array2::<Real>::zeros((nov, nov));
        let mut w_vovo_kc_ib = Array2::<Real>::zeros((nov, nov));
        {
            let w_voov_s = w_voov_ia_kc.as_slice_mut().expect("contiguous w_voov");
            let w_2w1_s = w_2w1_m_w2.as_slice_mut().expect("contiguous w_2w1");
            let w_vovo_s = w_vovo_kc_ib.as_slice_mut().expect("contiguous w_vovo");
            for i in 0..nocc {
                for a in 0..nvir {
                    let ia = i * nvir + a;
                    let ia_nov = ia * nov;
                    for k in 0..nocc {
                        for c in 0..nvir {
                            let kc = k * nvir + c;
                            let voov = eris.ovvo[[k, c, a, i]]
                                + v_t1_4d[[k, c, a, i]]
                                + voov_corr_4d[[i, a, k, c]]
                                - ovoo_t1_1_4d[[k, c, i, a]];
                            let vovo = eris.oovv[[k, i, a, c]]
                                + v_t1_d_4d[[k, a, c, i]]
                                + vovo_corr_4d[[i, a, k, c]]
                                - ovoo_t1_2_4d[[k, c, i, a]];
                            w_voov_s[ia_nov + kc] = voov;
                            w_2w1_s[ia_nov + kc] = 2.0 * voov - vovo;
                            w_vovo_s[kc * nov + ia] = vovo;
                        }
                    }
                }
            }
        }

        let mut tmp = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
        if nocc > 0 && nvir > 0 {
            let t2_o_ov2 = t2.view().into_shape_with_order((nocc, nocc * v2)).unwrap();
            let mut tmp_o_ov2 = tmp
                .view_mut()
                .into_shape_with_order((nocc, nocc * v2))
                .unwrap();
            gemm_view(-1.0, l_oo.t(), t2_o_ov2, 0.0, tmp_o_ov2.view_mut())
                .map_err(|e| invalid(format!("RCCSD Loo t2 GEMM: {e}")))?;
            let t2_3d = t2.view().into_shape_with_order((o2 * nvir, nvir)).unwrap();
            let mut tmp_3d = tmp
                .view_mut()
                .into_shape_with_order((o2 * nvir, nvir))
                .unwrap();
            gemm_view(1.0, t2_3d, l_vv.t(), 1.0, tmp_3d.view_mut())
                .map_err(|e| invalid(format!("RCCSD Lvv t2 GEMM: {e}")))?;
        }

        {
            let mut t2_kc_bj = Array2::<Real>::zeros((nov, nov));
            if nocc > 0 && nvir > 0 {
                let t2_s = t2.as_slice().expect("contiguous t2");
                let kcbj_s = t2_kc_bj.as_slice_mut().expect("contiguous t2_kc_bj");
                for k in 0..nocc {
                    for j in 0..nocc {
                        let kj_off = (k * nocc + j) * v2;
                        for b in 0..nvir {
                            let jb = j * nvir + b;
                            let kjb_off = kj_off + b * nvir;
                            for c in 0..nvir {
                                kcbj_s[(k * nvir + c) * nov + jb] = t2_s[kjb_off + c];
                            }
                        }
                    }
                }
            }

            let mut ring_ia_jb = Array2::<Real>::zeros((nov, nov));
            gemm_view(
                1.0,
                w_2w1_m_w2.view(),
                t2_ia_ld.view(),
                0.0,
                ring_ia_jb.view_mut(),
            )
            .map_err(|e| invalid(format!("RCCSD ring GEMM 1: {e}")))?;
            gemm_view(
                -1.0,
                w_voov_ia_kc.view(),
                t2_kc_bj.view(),
                1.0,
                ring_ia_jb.view_mut(),
            )
            .map_err(|e| invalid(format!("RCCSD ring GEMM 2: {e}")))?;

            let mut ring_ja_ib = Array2::<Real>::zeros((nov, nov));
            gemm_view(
                -1.0,
                t2_kc_bj.t(),
                w_vovo_kc_ib.view(),
                0.0,
                ring_ja_ib.view_mut(),
            )
            .map_err(|e| invalid(format!("RCCSD ring GEMM 3: {e}")))?;

            let r1_s = ring_ia_jb.as_slice().expect("contiguous ring_ia_jb");
            let r2_s = ring_ja_ib.as_slice().expect("contiguous ring_ja_ib");
            let tmp_s = tmp.as_slice_mut().expect("contiguous tmp");
            for i in 0..nocc {
                for j in 0..nocc {
                    let ij_v2 = (i * nocc + j) * v2;
                    for a in 0..nvir {
                        let ia_j = (i * nvir + a) * nov + j * nvir;
                        let ja_i = (j * nvir + a) * nov + i * nvir;
                        let ija_off = ij_v2 + a * nvir;
                        for b in 0..nvir {
                            tmp_s[ija_off + b] += r1_s[ia_j + b] + r2_s[ja_i + b];
                        }
                    }
                }
            }
        }

        for i in 0..nocc {
            for a in 0..nvir {
                let e_ia = mo_e_o[i] - mo_e_v[a];
                t1new[[i, a]] /= e_ia;
            }
        }
        {
            let tmp_s = tmp.as_slice().expect("contiguous tmp");
            let t2_s = t2new.as_slice_mut().expect("contiguous t2new");
            for i in 0..nocc {
                for j in 0..nocc {
                    let e_ij = mo_e_o[i] + mo_e_o[j];
                    let ij_v2 = (i * nocc + j) * v2;
                    let ji_v2 = (j * nocc + i) * v2;
                    for a in 0..nvir {
                        let e_ija = e_ij - mo_e_v[a];
                        let a_v = a * nvir;
                        for b in 0..nvir {
                            t2_s[ij_v2 + a_v + b] = (t2_s[ij_v2 + a_v + b]
                                + tmp_s[ij_v2 + a_v + b]
                                + tmp_s[ji_v2 + b * nvir + a])
                                / (e_ija - mo_e_v[b]);
                        }
                    }
                }
            }
        }

        Ok(RccsdAmplitudes {
            t1: t1new,
            t2: t2new,
        })
    }

    /// Reverse-mode VJP of [`Self::update_amps_with_cache`] at `amps`, accumulating cotangents
    /// `(d_u1, d_u2)` of the output `(t1new, t2new)` into `(d_t1, d_t2)` and `d_eris` / `d_mo_energy`.
    pub(crate) fn update_amps_vjp(
        &self,
        amps: &RccsdAmplitudes,
        u_out: &RccsdAmplitudes,
        d_u1: &Array2<Real>,
        d_u2: &Array4<Real>,
        d_eris: &mut RccsdEriAdjoints,
    ) -> Result<RccsdAmplitudes> {
        let t1 = &amps.t1;
        let t2 = &amps.t2;
        let nocc = self.eris.nocc;
        let nvir = self.eris.nvir;
        let eris = &self.eris;

        let mo_e_o = eris.mo_energy.slice(ndarray::s![0..nocc]);
        let mo_e_v: Vec<Real> = (0..nvir)
            .map(|a| eris.mo_energy[nocc + a] + self.options.level_shift)
            .collect();

        let foo = eris.fock.slice(ndarray::s![0..nocc, 0..nocc]);
        let fov = eris.fock.slice(ndarray::s![0..nocc, nocc..nocc + nvir]);
        let fvv = eris
            .fock
            .slice(ndarray::s![nocc..nocc + nvir, nocc..nocc + nvir]);

        let mut d_t1 = Array2::<Real>::zeros((nocc, nvir));
        let mut d_t2 = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
        let mut bar_tau = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));

        // Recompute lightweight forward intermediates needed in reverse pass
        let tau = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
            t2[[i, j, a, b]] + t1[[i, a]] * t1[[j, b]]
        });
        let theta_ovov = Array4::from_shape_fn((nocc, nvir, nocc, nvir), |(k, c, l, d)| {
            2.0 * eris.ovov[[k, c, l, d]] - eris.ovov[[k, d, l, c]]
        });
        let theta_ovoo = Array4::from_shape_fn((nocc, nvir, nocc, nocc), |(l, c, k, i)| {
            2.0 * eris.ovoo[[l, c, k, i]] - eris.ovoo[[k, c, l, i]]
        });

        let mut f_ov = fov.to_owned();
        for k in 0..nocc {
            for c in 0..nvir {
                let mut acc = 0.0;
                for l in 0..nocc {
                    for d in 0..nvir {
                        acc += theta_ovov[[k, c, l, d]] * t1[[l, d]];
                    }
                }
                f_ov[[k, c]] += acc;
            }
        }

        let mut f_oo = foo.to_owned();
        for k in 0..nocc {
            for i in 0..nocc {
                let mut acc = 0.0;
                for l in 0..nocc {
                    for c in 0..nvir {
                        for d in 0..nvir {
                            acc += theta_ovov[[k, c, l, d]] * tau[[i, l, c, d]];
                        }
                    }
                }
                f_oo[[k, i]] += acc;
            }
        }

        let mut f_vv = fvv.to_owned();
        for a in 0..nvir {
            for c in 0..nvir {
                let mut acc = 0.0;
                for k in 0..nocc {
                    for l in 0..nocc {
                        for d in 0..nvir {
                            acc -= tau[[k, l, d, a]] * theta_ovov[[k, d, l, c]];
                        }
                    }
                }
                f_vv[[a, c]] += acc;
            }
        }

        let mut l_oo = f_oo.clone();
        for k in 0..nocc {
            for i in 0..nocc {
                let mut acc = 0.0;
                for c in 0..nvir {
                    acc += fov[[k, c]] * t1[[i, c]];
                    for l in 0..nocc {
                        acc += t1[[l, c]] * theta_ovoo[[l, c, k, i]];
                    }
                }
                l_oo[[k, i]] += acc;
            }
        }

        let mut v_t1_4d = Array4::<Real>::zeros((nocc, nvir, nvir, nocc));
        for k in 0..nocc {
            for a in 0..nvir {
                for b in 0..nvir {
                    for j in 0..nocc {
                        let mut acc = 0.0;
                        for c in 0..nvir {
                            acc += eris.ovvv[[k, a, b, c]] * t1[[j, c]];
                        }
                        v_t1_4d[[k, a, b, j]] = acc;
                    }
                }
            }
        }

        let mut l_vv = f_vv.clone();
        for a in 0..nvir {
            for c in 0..nvir {
                let mut acc = 0.0;
                for k in 0..nocc {
                    acc -= t1[[k, a]] * fov[[k, c]];
                    acc -= v_t1_4d[[k, c, a, k]];
                    for d in 0..nvir {
                        acc += 2.0 * t1[[k, d]] * eris.ovvv[[k, d, a, c]];
                    }
                }
                l_vv[[a, c]] += acc;
            }
        }

        for i in 0..nocc {
            f_oo[[i, i]] -= mo_e_o[i];
            l_oo[[i, i]] -= mo_e_o[i];
        }
        for a in 0..nvir {
            f_vv[[a, a]] -= mo_e_v[a];
            l_vv[[a, a]] -= mo_e_v[a];
        }

        let mut m_4d = Array4::<Real>::zeros((nocc, nocc, nvir, nocc));
        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    for k in 0..nocc {
                        let mut acc = 0.0;
                        for c in 0..nvir {
                            for d in 0..nvir {
                                acc += tau[[i, j, c, d]] * eris.ovvv[[k, d, a, c]];
                            }
                        }
                        m_4d[[i, j, a, k]] = acc;
                    }
                }
            }
        }

        // Step 1: Denominator division VJP (lines 1515-1541)
        let mut bar_t1new = Array2::<Real>::zeros((nocc, nvir));
        for i in 0..nocc {
            for a in 0..nvir {
                let e_ia = mo_e_o[i] - mo_e_v[a];
                let bt1 = d_u1[[i, a]] / e_ia;
                bar_t1new[[i, a]] = bt1;
                let q1 = bt1 * u_out.t1[[i, a]];
                d_eris.d_mo_energy[i] -= q1;
                d_eris.d_mo_energy[nocc + a] += q1;
            }
        }
        let mut bar_t2new = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
        for i in 0..nocc {
            for j in 0..nocc {
                let e_ij = mo_e_o[i] + mo_e_o[j];
                for a in 0..nvir {
                    let e_ija = e_ij - mo_e_v[a];
                    for b in 0..nvir {
                        let denom = e_ija - mo_e_v[b];
                        let bt2 = d_u2[[i, j, a, b]] / denom;
                        bar_t2new[[i, j, a, b]] = bt2;
                        let q2 = bt2 * u_out.t2[[i, j, a, b]];
                        d_eris.d_mo_energy[i] -= q2;
                        d_eris.d_mo_energy[j] -= q2;
                        d_eris.d_mo_energy[nocc + a] += q2;
                        d_eris.d_mo_energy[nocc + b] += q2;
                    }
                }
            }
        }
        let bar_tmp = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
            bar_t2new[[i, j, a, b]] + bar_t2new[[j, i, b, a]]
        });

        // Step 2: Ring terms into `tmp` (lines 1308-1513)
        let mut v_t1_d_4d = Array4::<Real>::zeros((nocc, nvir, nvir, nocc));
        for k in 0..nocc {
            for a in 0..nvir {
                for c in 0..nvir {
                    for i in 0..nocc {
                        let mut acc = 0.0;
                        for d in 0..nvir {
                            acc += eris.ovvv[[k, d, a, c]] * t1[[i, d]];
                        }
                        v_t1_d_4d[[k, a, c, i]] = acc;
                    }
                }
            }
        }
        let mut ovoo_t1_1_4d = Array4::<Real>::zeros((nocc, nvir, nocc, nvir));
        let mut ovoo_t1_2_4d = Array4::<Real>::zeros((nocc, nvir, nocc, nvir));
        for k in 0..nocc {
            for c in 0..nvir {
                for i in 0..nocc {
                    for a in 0..nvir {
                        let mut a1 = 0.0;
                        let mut a2 = 0.0;
                        for l in 0..nocc {
                            a1 += eris.ovoo[[k, c, l, i]] * t1[[l, a]];
                            a2 += eris.ovoo[[l, c, k, i]] * t1[[l, a]];
                        }
                        ovoo_t1_1_4d[[k, c, i, a]] = a1;
                        ovoo_t1_2_4d[[k, c, i, a]] = a2;
                    }
                }
            }
        }
        let tau_tilde = Array4::from_shape_fn((nocc, nvir, nocc, nvir), |(i, a, l, d)| {
            0.5 * t2[[i, l, d, a]] + t1[[i, d]] * t1[[l, a]]
        });
        let mut voov_corr_4d = Array4::<Real>::zeros((nocc, nvir, nocc, nvir));
        let mut vovo_corr_4d = Array4::<Real>::zeros((nocc, nvir, nocc, nvir));
        for i in 0..nocc {
            for a in 0..nvir {
                for k in 0..nocc {
                    for c in 0..nvir {
                        let mut vc1 = 0.0;
                        let mut vc2 = 0.0;
                        for l in 0..nocc {
                            for d in 0..nvir {
                                vc1 += 0.5 * t2[[i, l, a, d]] * theta_ovov[[l, d, k, c]]
                                    - tau_tilde[[i, a, l, d]] * eris.ovov[[l, d, k, c]];
                                vc2 -= tau_tilde[[i, a, l, d]] * eris.ovov[[l, c, k, d]];
                            }
                        }
                        voov_corr_4d[[i, a, k, c]] = vc1;
                        vovo_corr_4d[[i, a, k, c]] = vc2;
                    }
                }
            }
        }
        let mut w_voov = Array4::<Real>::zeros((nocc, nvir, nocc, nvir));
        let mut w_vovo = Array4::<Real>::zeros((nocc, nvir, nocc, nvir));
        for i in 0..nocc {
            for a in 0..nvir {
                for k in 0..nocc {
                    for c in 0..nvir {
                        w_voov[[i, a, k, c]] = eris.ovvo[[k, c, a, i]]
                            + v_t1_4d[[k, c, a, i]]
                            + voov_corr_4d[[i, a, k, c]]
                            - ovoo_t1_1_4d[[k, c, i, a]];
                        w_vovo[[i, a, k, c]] = eris.oovv[[k, i, a, c]]
                            + v_t1_d_4d[[k, a, c, i]]
                            + vovo_corr_4d[[i, a, k, c]]
                            - ovoo_t1_2_4d[[k, c, i, a]];
                    }
                }
            }
        }

        // Ring contractions VJP:
        // tmp[[i, j, a, b]] += sum_{k,c} (2*w_voov[[i,a,k,c]] - w_vovo[[i,a,k,c]]) * t2[[k, j, c, b]]
        //                    - sum_{k,c} w_voov[[i,a,k,c]] * t2[[k, j, b, c]]
        //                    - sum_{k,c} t2[[k, j, a, c]] * w_vovo[[i,b,k,c]]
        let mut bar_w_voov = Array4::<Real>::zeros((nocc, nvir, nocc, nvir));
        let mut bar_w_vovo = Array4::<Real>::zeros((nocc, nvir, nocc, nvir));
        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    for b in 0..nvir {
                        let bt = bar_tmp[[i, j, a, b]];
                        for k in 0..nocc {
                            for c in 0..nvir {
                                let w1 = w_voov[[i, a, k, c]];
                                let w2 = w_vovo[[i, a, k, c]];
                                bar_w_voov[[i, a, k, c]] +=
                                    bt * (2.0 * t2[[k, j, c, b]] - t2[[k, j, b, c]]);
                                bar_w_vovo[[i, a, k, c]] -= bt * t2[[k, j, c, b]];
                                d_t2[[k, j, c, b]] += bt * (2.0 * w1 - w2);
                                d_t2[[k, j, b, c]] -= bt * w1;

                                bar_w_vovo[[i, b, k, c]] -= bt * t2[[k, j, a, c]];
                                d_t2[[k, j, a, c]] -= bt * w_vovo[[i, b, k, c]];
                            }
                        }
                    }
                }
            }
        }

        // Step 3: `l_oo` and `l_vv` into `tmp` (lines 1432-1448)
        let mut bar_l_oo = Array2::<Real>::zeros((nocc, nocc));
        let mut bar_l_vv = Array2::<Real>::zeros((nvir, nvir));
        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    for b in 0..nvir {
                        let bt = bar_tmp[[i, j, a, b]];
                        for k in 0..nocc {
                            bar_l_oo[[k, i]] -= bt * t2[[k, j, a, b]];
                            d_t2[[k, j, a, b]] -= l_oo[[k, i]] * bt;
                        }
                        for c in 0..nvir {
                            bar_l_vv[[b, c]] += bt * t2[[i, j, a, c]];
                            d_t2[[i, j, a, c]] += bt * l_vv[[b, c]];
                        }
                    }
                }
            }
        }

        // Step 4: Backpropagate `bar_w_voov` and `bar_w_vovo`
        let mut bar_v_t1_4d = Array4::<Real>::zeros((nocc, nvir, nvir, nocc));
        let mut bar_theta_ovov = Array4::<Real>::zeros((nocc, nvir, nocc, nvir));
        let mut bar_tau_tilde = Array4::<Real>::zeros((nocc, nvir, nocc, nvir));
        for i in 0..nocc {
            for a in 0..nvir {
                for k in 0..nocc {
                    for c in 0..nvir {
                        let bw1 = bar_w_voov[[i, a, k, c]];
                        let bw2 = bar_w_vovo[[i, a, k, c]];
                        d_eris.d_ovvo[[k, c, a, i]] += bw1;
                        bar_v_t1_4d[[k, c, a, i]] += bw1;
                        d_eris.d_oovv[[k, i, a, c]] += bw2;

                        // From v_t1_d_4d[[k, a, c, i]] = sum_d eris.ovvv[[k, d, a, c]] * t1[[i, d]]
                        for d in 0..nvir {
                            d_eris.d_ovvv[[k, d, a, c]] += bw2 * t1[[i, d]];
                            d_t1[[i, d]] += eris.ovvv[[k, d, a, c]] * bw2;
                        }
                        // From -ovoo_t1_1_4d and -ovoo_t1_2_4d
                        for l in 0..nocc {
                            d_eris.d_ovoo[[k, c, l, i]] -= bw1 * t1[[l, a]];
                            d_t1[[l, a]] -= eris.ovoo[[k, c, l, i]] * bw1;
                            d_eris.d_ovoo[[l, c, k, i]] -= bw2 * t1[[l, a]];
                            d_t1[[l, a]] -= eris.ovoo[[l, c, k, i]] * bw2;
                        }
                        // From voov_corr_4d and vovo_corr_4d
                        for l in 0..nocc {
                            for d in 0..nvir {
                                d_t2[[i, l, a, d]] += 0.5 * bw1 * theta_ovov[[l, d, k, c]];
                                bar_theta_ovov[[l, d, k, c]] += 0.5 * t2[[i, l, a, d]] * bw1;
                                bar_tau_tilde[[i, a, l, d]] -= bw1 * eris.ovov[[l, d, k, c]]
                                    + bw2 * eris.ovov[[l, c, k, d]];
                                d_eris.d_ovov[[l, d, k, c]] -= tau_tilde[[i, a, l, d]] * bw1;
                                d_eris.d_ovov[[l, c, k, d]] -= tau_tilde[[i, a, l, d]] * bw2;
                            }
                        }
                    }
                }
            }
        }
        for i in 0..nocc {
            for a in 0..nvir {
                for l in 0..nocc {
                    for d in 0..nvir {
                        let btt = bar_tau_tilde[[i, a, l, d]];
                        d_t2[[i, l, d, a]] += 0.5 * btt;
                        d_t1[[i, d]] += btt * t1[[l, a]];
                        d_t1[[l, a]] += btt * t1[[i, d]];
                    }
                }
            }
        }

        // Step 5: `p_mat = m_3d * t1` into `t2new` (lines 1283-1306)
        let mut bar_m_4d = Array4::<Real>::zeros((nocc, nocc, nvir, nocc));
        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    for b in 0..nvir {
                        let bp = -(bar_t2new[[i, j, a, b]] + bar_t2new[[j, i, b, a]]);
                        for k in 0..nocc {
                            bar_m_4d[[i, j, a, k]] += bp * t1[[k, b]];
                            d_t1[[k, b]] += m_4d[[i, j, a, k]] * bp;
                        }
                    }
                }
            }
        }

        // Step 6: `tau * vvvv` into `t2new` (lines 1217-1282)
        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    for b in 0..nvir {
                        let bt2 = bar_t2new[[i, j, a, b]];
                        for c in 0..nvir {
                            for d in 0..nvir {
                                bar_tau[[i, j, c, d]] += bt2 * eris.vvvv[[a, c, b, d]];
                                d_eris.d_vvvv[[a, c, b, d]] += tau[[i, j, c, d]] * bt2;
                            }
                        }
                    }
                }
            }
        }

        // Step 7: `w_oooo` into `t2new` (lines 1181-1215)
        let mut oo_t1_4d = Array4::<Real>::zeros((nocc, nocc, nocc, nocc));
        for l in 0..nocc {
            for k in 0..nocc {
                for i in 0..nocc {
                    for j in 0..nocc {
                        let mut acc = 0.0;
                        for c in 0..nvir {
                            acc += eris.ovoo[[l, c, k, i]] * t1[[j, c]];
                        }
                        oo_t1_4d[[l, k, i, j]] = acc;
                    }
                }
            }
        }
        let mut w_oooo = Array4::from_shape_fn((nocc, nocc, nocc, nocc), |(k, l, i, j)| {
            let mut acc = eris.oooo[[k, i, l, j]] + oo_t1_4d[[l, k, i, j]] + oo_t1_4d[[k, l, j, i]];
            for c in 0..nvir {
                for d in 0..nvir {
                    acc += eris.ovov[[k, c, l, d]] * tau[[i, j, c, d]];
                }
            }
            acc
        });
        let _ = &mut w_oooo;
        let mut bar_w_oooo = Array4::<Real>::zeros((nocc, nocc, nocc, nocc));
        for k in 0..nocc {
            for l in 0..nocc {
                for i in 0..nocc {
                    for j in 0..nocc {
                        let mut bw = 0.0;
                        for a in 0..nvir {
                            for b in 0..nvir {
                                bw += tau[[k, l, a, b]] * bar_t2new[[i, j, a, b]];
                                bar_tau[[k, l, a, b]] +=
                                    w_oooo[[k, l, i, j]] * bar_t2new[[i, j, a, b]];
                            }
                        }
                        bar_w_oooo[[k, l, i, j]] = bw;
                    }
                }
            }
        }
        for k in 0..nocc {
            for l in 0..nocc {
                for i in 0..nocc {
                    for j in 0..nocc {
                        let bw = bar_w_oooo[[k, l, i, j]];
                        d_eris.d_oooo[[k, i, l, j]] += bw;
                        let boo = bw + bar_w_oooo[[l, k, j, i]];
                        for c in 0..nvir {
                            d_eris.d_ovoo[[l, c, k, i]] += boo * t1[[j, c]];
                            d_t1[[j, c]] += eris.ovoo[[l, c, k, i]] * boo;
                            for d in 0..nvir {
                                d_eris.d_ovov[[k, c, l, d]] += bw * tau[[i, j, c, d]];
                                bar_tau[[i, j, c, d]] += bw * eris.ovov[[k, c, l, d]];
                            }
                        }
                    }
                }
            }
        }

        // Step 8: `u_t1`, `o_t1`, `v_t1`, `ovov` into `t2new` (lines 1116-1179)
        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    for b in 0..nvir {
                        let bt2 = bar_t2new[[i, j, a, b]];
                        let bt2_sym = bt2 + bar_t2new[[j, i, b, a]];
                        d_eris.d_ovov[[i, a, j, b]] += bt2;
                        bar_v_t1_4d[[i, a, b, j]] += bt2_sym;

                        // u_t1_4d[[a, i, b, j]] = sum_{k,c} t1[[k, a]] * eris.oovv[[k, i, b, c]] * t1[[j, c]]
                        let bu = -bt2_sym;
                        for k in 0..nocc {
                            for c in 0..nvir {
                                d_t1[[k, a]] += bu * eris.oovv[[k, i, b, c]] * t1[[j, c]];
                                d_eris.d_oovv[[k, i, b, c]] += bu * t1[[k, a]] * t1[[j, c]];
                                d_t1[[j, c]] += bu * t1[[k, a]] * eris.oovv[[k, i, b, c]];
                            }
                        }

                        // o_t1_4d[[b, a, i, j]] = sum_k t1[[k, b]] * (eris.ovoo[[i, a, j, k]] + sum_c eris.ovvo[[k, c, a, i]] * t1[[j, c]])
                        let bo = -bt2_sym;
                        for k in 0..nocc {
                            let mut tmp2_val = eris.ovoo[[i, a, j, k]];
                            for c in 0..nvir {
                                tmp2_val += eris.ovvo[[k, c, a, i]] * t1[[j, c]];
                            }
                            d_t1[[k, b]] += bo * tmp2_val;
                            let btmp2 = bo * t1[[k, b]];
                            d_eris.d_ovoo[[i, a, j, k]] += btmp2;
                            for c in 0..nvir {
                                d_eris.d_ovvo[[k, c, a, i]] += btmp2 * t1[[j, c]];
                                d_t1[[j, c]] += btmp2 * eris.ovvo[[k, c, a, i]];
                            }
                        }
                    }
                }
            }
        }

        // Step 9: `t1new` (lines 1072-1112)
        let fov_t1 = fov.dot(&t1.t());
        let f_ov_t1 = f_ov.dot(&t1.t());
        let k_mat = -2.0 * &fov_t1 - &f_oo + &f_ov_t1;
        let mut bar_f_oo = bar_l_oo.clone();
        let mut bar_f_vv = bar_l_vv.clone();
        let mut bar_f_ov = Array2::<Real>::zeros((nocc, nvir));
        let mut bar_theta_ovoo = Array4::<Real>::zeros((nocc, nvir, nocc, nocc));

        for i in 0..nocc {
            for a in 0..nvir {
                let bt1 = bar_t1new[[i, a]];
                d_eris.d_fock[[i, nocc + a]] += bt1;
                for k in 0..nocc {
                    d_t1[[k, a]] += k_mat[[k, i]] * bt1;
                    let bk = t1[[k, a]] * bt1;
                    bar_f_oo[[k, i]] -= bk;
                    for c in 0..nvir {
                        d_eris.d_fock[[k, nocc + c]] -= 2.0 * bk * t1[[i, c]];
                        d_t1[[i, c]] -= 2.0 * bk * fov[[k, c]];
                        bar_f_ov[[k, c]] += bk * t1[[i, c]];
                        d_t1[[i, c]] += bk * f_ov[[k, c]];

                        d_eris.d_ovvo[[k, c, a, i]] += 2.0 * bt1 * t1[[k, c]];
                        d_eris.d_oovv[[k, i, a, c]] -= bt1 * t1[[k, c]];
                        d_t1[[k, c]] += (2.0 * eris.ovvo[[k, c, a, i]] - eris.oovv[[k, i, a, c]]) * bt1;

                        bar_f_ov[[k, c]] += (2.0 * t2[[k, i, c, a]] - t2[[i, k, c, a]]) * bt1;
                        d_t2[[k, i, c, a]] += 2.0 * f_ov[[k, c]] * bt1;
                        d_t2[[i, k, c, a]] -= f_ov[[k, c]] * bt1;
                    }
                    bar_m_4d[[i, k, a, k]] += 2.0 * bt1;
                    bar_m_4d[[k, i, a, k]] -= bt1;
                    for l in 0..nocc {
                        for c in 0..nvir {
                            bar_theta_ovoo[[k, c, l, i]] -= tau[[k, l, c, a]] * bt1;
                            bar_tau[[k, l, c, a]] -= theta_ovoo[[k, c, l, i]] * bt1;
                        }
                    }
                }
                for c in 0..nvir {
                    d_t1[[i, c]] += bt1 * f_vv[[a, c]];
                    bar_f_vv[[a, c]] += bt1 * t1[[i, c]];
                }
            }
        }

        // Step 10: `m_4d` (lines 1016-1070)
        // Note: in `update_amps_with_cache`, `m_4d` is formed from `tau_plus` (`i >= j`) and `tau_minus` (`i > j`),
        // which equals `sum_{c,d} tau[[i, j, c, d]] * eris.ovvv[[k, d, a, c]]` since `tau` is symmetric.
        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    for k in 0..nocc {
                        let bm = bar_m_4d[[i, j, a, k]];
                        for c in 0..nvir {
                            for d in 0..nvir {
                                bar_tau[[i, j, c, d]] += bm * eris.ovvv[[k, d, a, c]];
                                d_eris.d_ovvv[[k, d, a, c]] += tau[[i, j, c, d]] * bm;
                            }
                        }
                    }
                }
            }
        }

        // Step 11: `l_vv`, `v_t1_4d`, `l_oo`, `f_vv`, `f_oo`, `f_ov` (lines 923-1015)
        for a in 0..nvir {
            for c in 0..nvir {
                let blvv = bar_l_vv[[a, c]];
                for k in 0..nocc {
                    d_t1[[k, a]] -= blvv * fov[[k, c]];
                    d_eris.d_fock[[k, nocc + c]] -= blvv * t1[[k, a]];
                    bar_v_t1_4d[[k, c, a, k]] -= blvv;
                    for d in 0..nvir {
                        d_t1[[k, d]] += 2.0 * blvv * eris.ovvv[[k, d, a, c]];
                        d_eris.d_ovvv[[k, d, a, c]] += 2.0 * blvv * t1[[k, d]];
                    }
                }
            }
        }
        for k in 0..nocc {
            for a in 0..nvir {
                for b in 0..nvir {
                    for j in 0..nocc {
                        let bv = bar_v_t1_4d[[k, a, b, j]];
                        for c in 0..nvir {
                            d_eris.d_ovvv[[k, a, b, c]] += bv * t1[[j, c]];
                            d_t1[[j, c]] += bv * eris.ovvv[[k, a, b, c]];
                        }
                    }
                }
            }
        }
        for k in 0..nocc {
            for i in 0..nocc {
                let bloo = bar_l_oo[[k, i]];
                for c in 0..nvir {
                    d_eris.d_fock[[k, nocc + c]] += bloo * t1[[i, c]];
                    d_t1[[i, c]] += bloo * fov[[k, c]];
                    for l in 0..nocc {
                        d_t1[[l, c]] += bloo * theta_ovoo[[l, c, k, i]];
                        bar_theta_ovoo[[l, c, k, i]] += bloo * t1[[l, c]];
                    }
                }
            }
        }
        for i in 0..nocc {
            d_eris.d_mo_energy[i] -= bar_f_oo[[i, i]];
        }
        for a in 0..nvir {
            d_eris.d_mo_energy[nocc + a] -= bar_f_vv[[a, a]];
        }
        for a in 0..nvir {
            for c in 0..nvir {
                let bfvv = bar_f_vv[[a, c]];
                d_eris.d_fock[[nocc + a, nocc + c]] += bfvv;
                for k in 0..nocc {
                    for l in 0..nocc {
                        for d in 0..nvir {
                            bar_tau[[k, l, d, a]] -= bfvv * theta_ovov[[k, d, l, c]];
                            bar_theta_ovov[[k, d, l, c]] -= bfvv * tau[[k, l, d, a]];
                        }
                    }
                }
            }
        }
        for k in 0..nocc {
            for i in 0..nocc {
                let bfoo = bar_f_oo[[k, i]];
                d_eris.d_fock[[k, i]] += bfoo;
                for l in 0..nocc {
                    for c in 0..nvir {
                        for d in 0..nvir {
                            bar_theta_ovov[[k, c, l, d]] += bfoo * tau[[i, l, c, d]];
                            bar_tau[[i, l, c, d]] += bfoo * theta_ovov[[k, c, l, d]];
                        }
                    }
                }
            }
        }
        for k in 0..nocc {
            for c in 0..nvir {
                let bfov = bar_f_ov[[k, c]];
                d_eris.d_fock[[k, nocc + c]] += bfov;
                for l in 0..nocc {
                    for d in 0..nvir {
                        bar_theta_ovov[[k, c, l, d]] += bfov * t1[[l, d]];
                        d_t1[[l, d]] += bfov * theta_ovov[[k, c, l, d]];
                    }
                }
            }
        }
        for l in 0..nocc {
            for c in 0..nvir {
                for k in 0..nocc {
                    for i in 0..nocc {
                        let bth = bar_theta_ovoo[[l, c, k, i]];
                        d_eris.d_ovoo[[l, c, k, i]] += 2.0 * bth;
                        d_eris.d_ovoo[[k, c, l, i]] -= bth;
                    }
                }
            }
        }
        for k in 0..nocc {
            for c in 0..nvir {
                for l in 0..nocc {
                    for d in 0..nvir {
                        let bth = bar_theta_ovov[[k, c, l, d]];
                        d_eris.d_ovov[[k, c, l, d]] += 2.0 * bth;
                        d_eris.d_ovov[[k, d, l, c]] -= bth;
                    }
                }
            }
        }

        // Step 12: `tau[[i, j, a, b]] = t2[[i, j, a, b]] + t1[[i, a]] * t1[[j, b]]`
        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    for b in 0..nvir {
                        let btau = bar_tau[[i, j, a, b]];
                        d_t2[[i, j, a, b]] += btau;
                        d_t1[[i, a]] += btau * t1[[j, b]];
                        d_t1[[j, b]] += btau * t1[[i, a]];
                    }
                }
            }
        }

        Ok(RccsdAmplitudes { t1: d_t1, t2: d_t2 })
    }

    /// Pack `(t1, t2)` into a 1D vector (`t1` plus lower-triangular `(ia >= jb)` pairs of `t2`),
    /// matching `pyscf/cc/ccsd.py::amplitudes_to_vector`.
    pub fn amplitudes_to_vector(amps: &RccsdAmplitudes) -> Vec<Real> {
        let (nocc, nvir) = amps.t1.dim();
        let nov = nocc * nvir;
        let mut vec = Vec::with_capacity(nov + nov * (nov + 1) / 2);
        vec.extend(amps.t1.iter().copied());
        for i in 0..nocc {
            for a in 0..nvir {
                let ia = i * nvir + a;
                for j in 0..nocc {
                    for b in 0..nvir {
                        let jb = j * nvir + b;
                        if ia >= jb {
                            vec.push(amps.t2[[i, j, a, b]]);
                        }
                    }
                }
            }
        }
        vec
    }

    /// Unpack a 1D vector into `(t1, t2)` with `t2[i, j, a, b] = t2[j, i, b, a]`,
    /// matching `pyscf/cc/ccsd.py::vector_to_amplitudes`.
    pub fn vector_to_amplitudes(&self, vec: &[Real]) -> Result<RccsdAmplitudes> {
        let nocc = self.eris.nocc;
        let nvir = self.eris.nvir;
        let nov = nocc * nvir;
        let expected = nov + nov * (nov + 1) / 2;
        if vec.len() != expected {
            return Err(invalid(format!(
                "Rccsd::vector_to_amplitudes length mismatch: expected {expected}, got {}",
                vec.len()
            )));
        }
        let t1 = Array2::from_shape_vec((nocc, nvir), vec[0..nov].to_vec())
            .map_err(|e| invalid(format!("t1 reshape error: {e}")))?;
        let mut t2 = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
        let mut idx = nov;
        for i in 0..nocc {
            for a in 0..nvir {
                let ia = i * nvir + a;
                for j in 0..nocc {
                    for b in 0..nvir {
                        let jb = j * nvir + b;
                        if ia >= jb {
                            let val = vec[idx];
                            idx += 1;
                            t2[[i, j, a, b]] = val;
                            t2[[j, i, b, a]] = val;
                        }
                    }
                }
            }
        }
        Ok(RccsdAmplitudes { t1, t2 })
    }

    /// Solve the RCCSD equations (`pyscf/cc/ccsd.py::_ccsd`).
    pub fn kernel(&self) -> Result<RccsdResult> {
        self.kernel_with_guess(None)
    }

    /// Solve the RCCSD equations starting from an optional amplitude guess.
    pub fn kernel_with_guess(&self, guess: Option<RccsdAmplitudes>) -> Result<RccsdResult> {
        #[cfg(any(test, feature = "test-instrumentation"))]
        super::execution_audit::record(1);
        let (e_mp2, mut amps) = match guess {
            Some(g) => (self.energy(&g), g),
            None => self.init_amps(),
        };
        if self.options.mbpt2 {
            let nocc = self.eris.nocc;
            let nvir = self.eris.nvir;
            return Ok(RccsdResult {
                converged: true,
                cycles: 0,
                e_hf: self.eris.e_hf,
                e_mp2,
                e_corr: e_mp2,
                e_tot: self.eris.e_hf + e_mp2,
                e_t: None,
                t1_diagnostic: t1_diagnostic(&amps.t1, nocc),
                d1_diagnostic: d1_diagnostic(&amps.t1),
                d2_diagnostic: d2_diagnostic(&amps.t2, nocc, nvir),
                amplitudes: amps,
                norm_t: 0.0,
                energy_delta: 0.0,
            });
        }

        let mut eold = self.energy(&amps);
        let mut diis = self
            .options
            .diis
            .then(|| CcDiis::new(self.options.diis_space));
        let alpha = self.options.iterative_damping;
        let mut converged = false;
        let mut cycles = 0usize;
        let mut norm_t = Real::INFINITY;
        let mut energy_delta = Real::INFINITY;

        let pre = RccsdPrecomputed::new(&self.eris);
        for istep in 0..self.options.max_cycles {
            let mut next_amps = self.update_amps_with_cache(&amps, &pre)?;
            let mut vec_old = Self::amplitudes_to_vector(&amps);
            let mut vec_new = Self::amplitudes_to_vector(&next_amps);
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
                next_amps = self.vector_to_amplitudes(&vec_new)?;
            }

            if let Some(diis_state) = diis.as_mut() {
                if istep >= self.options.diis_start_cycle {
                    diis_state.update(&mut vec_new)?;
                    next_amps = self.vector_to_amplitudes(&vec_new)?;
                }
            }
            let _ = &mut vec_old;

            amps = next_amps;
            let eccsd = self.energy(&amps);
            if !eccsd.is_finite() || !norm_t.is_finite() {
                return Err(invalid(
                    "RCCSD iteration produced non-finite energy or amplitude norm",
                ));
            }
            energy_delta = (eccsd - eold).abs();
            eold = eccsd;
            cycles = istep + 1;

            if energy_delta < self.options.conv_tol && norm_t < self.options.conv_tol_normt {
                converged = true;
                break;
            }
        }

        let e_corr = self.energy(&amps);
        let nocc = self.eris.nocc;
        let nvir = self.eris.nvir;
        let (t1_diag, d1_diag, d2_diag) = if self.options.compute_diagnostics {
            (
                t1_diagnostic(&amps.t1, nocc),
                d1_diagnostic(&amps.t1),
                d2_diagnostic(&amps.t2, nocc, nvir),
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        Ok(RccsdResult {
            converged,
            cycles,
            e_hf: self.eris.e_hf,
            e_mp2,
            e_corr,
            e_tot: self.eris.e_hf + e_corr,
            e_t: None,
            t1_diagnostic: t1_diag,
            d1_diagnostic: d1_diag,
            d2_diagnostic: d2_diag,
            amplitudes: amps,
            norm_t,
            energy_delta,
        })
    }

    /// Solve RCCSD and immediately evaluate the perturbative `(T)` triples correction.
    pub fn kernel_with_t(&self) -> Result<RccsdResult> {
        let mut res = self.kernel()?;
        let e_t = ccsd_t(&self.eris, &res.amplitudes)?;
        res.e_t = Some(e_t);
        Ok(res)
    }
}

/// Compute the Lee-Taylor `T1` diagnostic `sqrt(||t1||^2 / (2 * nocc))` (`pyscf/cc/ccsd.py::get_t1_diagnostic`).
pub fn t1_diagnostic(t1: &Array2<Real>, nocc: usize) -> Real {
    if nocc == 0 {
        return 0.0;
    }
    let sum_sq: Real = t1.iter().map(|&x| x * x).sum();
    (sum_sq / ((2 * nocc) as Real)).sqrt()
}

/// Compute the Janssen-Nielsen `D1` diagnostic (`pyscf/cc/ccsd.py::get_d1_diagnostic`).
pub fn d1_diagnostic(t1: &Array2<Real>) -> Real {
    if t1.is_empty() {
        return 0.0;
    }
    let gram = t1.dot(&t1.t());
    let Ok((evals, _)) = symmetric_eigenvalues_eigenvectors(&gram) else {
        return 0.0;
    };
    evals.iter().copied().fold(0.0, Real::max).sqrt()
}

/// Compute the Nielsen-Janssen `D2` diagnostic (`pyscf/cc/ccsd.py::get_d2_diagnostic`).
pub fn d2_diagnostic(t2: &Array4<Real>, nocc: usize, nvir: usize) -> Real {
    if nocc == 0 || nvir == 0 || t2.is_empty() {
        return 0.0;
    }
    let cols1 = nocc * nvir * nvir;
    let mut mat1 = Array2::<Real>::zeros((nocc, cols1));
    for i in 0..nocc {
        for j in 0..nocc {
            for a in 0..nvir {
                for b in 0..nvir {
                    mat1[[i, (j * nvir + a) * nvir + b]] = t2[[i, j, a, b]];
                }
            }
        }
    }
    let mut gram1 = Array2::<Real>::zeros((nocc, nocc));
    let _ = gemm_view(1.0, mat1.view(), mat1.t(), 0.0, gram1.view_mut());
    let Ok((evals1, _)) = symmetric_eigenvalues_eigenvectors(&gram1) else {
        return 0.0;
    };

    let cols2 = nocc * nocc * nvir;
    let mut mat2 = Array2::<Real>::zeros((nvir, cols2));
    for a in 0..nvir {
        for i in 0..nocc {
            for j in 0..nocc {
                for b in 0..nvir {
                    mat2[[a, (i * nocc + j) * nvir + b]] = t2[[i, j, a, b]];
                }
            }
        }
    }
    let mut gram2 = Array2::<Real>::zeros((nvir, nvir));
    let _ = gemm_view(1.0, mat2.view(), mat2.t(), 0.0, gram2.view_mut());
    let Ok((evals2, _)) = symmetric_eigenvalues_eigenvectors(&gram2) else {
        return 0.0;
    };

    let max_ev = evals1
        .iter()
        .chain(evals2.iter())
        .copied()
        .fold(0.0, Real::max);
    max_ev.sqrt()
}

// ============================================================================
// Perturbative Triples `CCSD(T)`
// ============================================================================

/// Evaluate the Restricted `CCSD(T)` perturbative triples energy correction in Hartree
/// (`pyscf/cc/ccsd_t.py::kernel`).
pub fn ccsd_t(eris: &RccsdEris, amps: &RccsdAmplitudes) -> Result<Real> {
    #[cfg(any(test, feature = "test-instrumentation"))]
    super::execution_audit::record(2);
    let t1 = &amps.t1;
    let t2 = &amps.t2;
    let nocc = eris.nocc;
    let nvir = eris.nvir;
    if nocc <= 1 || nvir == 0 {
        return Ok(0.0);
    }

    let o2 = nocc * nocc;
    let e_occ = eris.mo_energy.slice(ndarray::s![0..nocc]);
    let e_vir = eris.mo_energy.slice(ndarray::s![nocc..nocc + nvir]);
    let fov = eris.fock.slice(ndarray::s![0..nocc, nocc..nocc + nvir]);

    // Pre-pack contiguous 2D slices so every get_w(a, b, c) and V_sym(a, b, c) is a
    // contiguous inner-product loop with zero per-triple heap allocations or 4D indexing.
    let t1_a: Vec<Vec<Real>> = (0..nvir)
        .map(|a| (0..nocc).map(|i| t1[[i, a]]).collect())
        .collect();
    let fov_a: Vec<Vec<Real>> = (0..nvir)
        .map(|a| (0..nocc).map(|i| fov[[i, a]]).collect())
        .collect();
    let ovov_ab: Vec<Vec<Real>> = (0..nvir * nvir)
        .map(|ab| {
            let a = ab / nvir;
            let b = ab % nvir;
            let mut buf = vec![0.0; o2];
            for i in 0..nocc {
                for j in 0..nocc {
                    buf[i * nocc + j] = eris.ovov[[i, a, j, b]];
                }
            }
            buf
        })
        .collect();
    let t2_ab: Vec<Vec<Real>> = (0..nvir * nvir)
        .map(|ab| {
            let a = ab / nvir;
            let b = ab % nvir;
            let mut buf = vec![0.0; o2];
            for i in 0..nocc {
                for j in 0..nocc {
                    buf[i * nocc + j] = t2[[i, j, a, b]];
                }
            }
            buf
        })
        .collect();
    let ovvv_ab: Vec<Vec<Real>> = (0..nvir * nvir)
        .map(|ab| {
            let a = ab / nvir;
            let b = ab % nvir;
            let mut buf = vec![0.0; nocc * nvir];
            for i in 0..nocc {
                for f in 0..nvir {
                    buf[i * nvir + f] = eris.ovvv[[i, a, f, b]];
                }
            }
            buf
        })
        .collect();
    let t2_c: Vec<Vec<Real>> = (0..nvir)
        .map(|c| {
            let mut buf = vec![0.0; o2 * nvir];
            for jk in 0..o2 {
                let j = jk / nocc;
                let k = jk % nocc;
                for f in 0..nvir {
                    buf[jk * nvir + f] = t2[[k, j, c, f]];
                }
            }
            buf
        })
        .collect();
    let ovoo_a: Vec<Vec<Real>> = (0..nvir)
        .map(|a| {
            let mut buf = vec![0.0; o2 * nocc];
            for ij in 0..o2 {
                let i = ij / nocc;
                let j = ij % nocc;
                for m in 0..nocc {
                    buf[ij * nocc + m] = eris.ovoo[[i, a, j, m]];
                }
            }
            buf
        })
        .collect();
    let t2_bc: Vec<Vec<Real>> = (0..nvir * nvir)
        .map(|bc| {
            let b = bc / nvir;
            let c = bc % nvir;
            let mut buf = vec![0.0; o2];
            for k in 0..nocc {
                for m in 0..nocc {
                    buf[k * nocc + m] = t2[[m, k, b, c]];
                }
            }
            buf
        })
        .collect();

    let fill_w = |a: usize, b: usize, c: usize, w: &mut [Real]| {
        let v_ab = &ovvv_ab[a * nvir + b];
        let t_c = &t2_c[c];
        let o_a = &ovoo_a[a];
        let t_bc = &t2_bc[b * nvir + c];
        for i in 0..nocc {
            let v_row = &v_ab[i * nvir..(i + 1) * nvir];
            let i_o2 = i * o2;
            for jk in 0..o2 {
                let t_row = &t_c[jk * nvir..(jk + 1) * nvir];
                let mut s = 0.0;
                for f in 0..nvir {
                    s += v_row[f] * t_row[f];
                }
                w[i_o2 + jk] = s;
            }
        }
        for ij in 0..o2 {
            let o_row = &o_a[ij * nocc..(ij + 1) * nocc];
            let ij_n = ij * nocc;
            for k in 0..nocc {
                let t_row = &t_bc[k * nocc..(k + 1) * nocc];
                let mut s = 0.0;
                for m in 0..nocc {
                    s += o_row[m] * t_row[m];
                }
                w[ij_n + k] -= s;
            }
        }
    };

    let o3 = o2 * nocc;
    let mut wabc = vec![0.0; o3];
    let mut wacb = vec![0.0; o3];
    let mut wbac = vec![0.0; o3];
    let mut wbca = vec![0.0; o3];
    let mut wcab = vec![0.0; o3];
    let mut wcba = vec![0.0; o3];
    let mut w_sym = vec![0.0; o3];
    let mut u_sym = vec![0.0; o3];

    let mut et_half = 0.0;
    for a in 0..nvir {
        let t1_va = &t1_a[a];
        let f_va = &fov_a[a];
        for b in 0..=a {
            let t1_vb = &t1_a[b];
            let f_vb = &fov_a[b];
            let v_ab_s = &ovov_ab[a * nvir + b];
            let t_ab_s = &t2_ab[a * nvir + b];
            for c in 0..=b {
                let sym_fac = if a == c {
                    6.0
                } else if a == b || b == c {
                    2.0
                } else {
                    1.0
                };
                let e_abc = e_vir[a] + e_vir[b] + e_vir[c];
                let t1_vc = &t1_a[c];
                let f_vc = &fov_a[c];
                let v_ac_s = &ovov_ab[a * nvir + c];
                let t_ac_s = &t2_ab[a * nvir + c];
                let v_bc_s = &ovov_ab[b * nvir + c];
                let t_bc_s = &t2_ab[b * nvir + c];

                if a == c {
                    fill_w(a, a, a, &mut wabc);
                    wacb.copy_from_slice(&wabc);
                    wbac.copy_from_slice(&wabc);
                    wbca.copy_from_slice(&wabc);
                    wcab.copy_from_slice(&wabc);
                    wcba.copy_from_slice(&wabc);
                } else if a == b {
                    fill_w(a, a, c, &mut wabc);
                    fill_w(a, c, a, &mut wacb);
                    fill_w(c, a, a, &mut wcab);
                    wbac.copy_from_slice(&wabc);
                    wbca.copy_from_slice(&wacb);
                    wcba.copy_from_slice(&wcab);
                } else if b == c {
                    fill_w(a, b, b, &mut wabc);
                    fill_w(b, a, b, &mut wbac);
                    fill_w(b, b, a, &mut wbca);
                    wacb.copy_from_slice(&wabc);
                    wcab.copy_from_slice(&wbac);
                    wcba.copy_from_slice(&wbca);
                } else {
                    fill_w(a, b, c, &mut wabc);
                    fill_w(a, c, b, &mut wacb);
                    fill_w(b, a, c, &mut wbac);
                    fill_w(b, c, a, &mut wbca);
                    fill_w(c, a, b, &mut wcab);
                    fill_w(c, b, a, &mut wcba);
                }

                // Exploit S_3-equivariance of the central spin-summed triples projector
                // P = 4 e + (123) + (132) - 2((12) + (23) + (13)) in Z(R[S_3]):
                // Build W_sym(i, j, k) = \sum_{\sigma \in S_3} W^{\sigma(a,b,c)}_{\sigma(i,j,k)}
                // and U_sym(i, j, k) = W_sym(i, j, k) + V_sym(i, j, k) once per triple.
                for i in 0..nocc {
                    let t1_ia = t1_va[i];
                    let f_ia = f_va[i];
                    let i_n = i * nocc;
                    for j in 0..nocc {
                        let ij = i_n + j;
                        let j_n = j * nocc;
                        let t1_jb = t1_vb[j];
                        let f_jb = f_vb[j];
                        let v_ij = v_ab_s[ij];
                        let t_ij = t_ab_s[ij];
                        for k in 0..nocc {
                            let ijk = ij * nocc + k;
                            let ikj = (i_n + k) * nocc + j;
                            let jik = (j_n + i) * nocc + k;
                            let jki = (j_n + k) * nocc + i;
                            let kij = (k * nocc + i) * nocc + j;
                            let kji = (k * nocc + j) * nocc + i;

                            let ws = wabc[ijk]
                                + wacb[ikj]
                                + wbac[jik]
                                + wbca[jki]
                                + wcab[kij]
                                + wcba[kji];
                            w_sym[ijk] = ws;

                            let ik = i_n + k;
                            let jk = j_n + k;
                            let vs = (v_ij * t1_vc[k] + t_ij * f_vc[k])
                                + (v_ac_s[ik] * t1_jb + t_ac_s[ik] * f_jb)
                                + (v_bc_s[jk] * t1_ia + t_bc_s[jk] * f_ia);
                            u_sym[ijk] = ws + vs;
                        }
                    }
                }

                let mut contrib = 0.0;
                for i in 0..nocc {
                    let ei = e_occ[i];
                    for j in 0..nocc {
                        let eij = ei + e_occ[j];
                        for k in 0..nocc {
                            let d3 = (eij + e_occ[k] - e_abc) * sym_fac;
                            let ijk = (i * nocc + j) * nocc + k;
                            let ikj = (i * nocc + k) * nocc + j;
                            let jik = (j * nocc + i) * nocc + k;
                            let jki = (j * nocc + k) * nocc + i;
                            let kij = (k * nocc + i) * nocc + j;
                            let kji = (k * nocc + j) * nocc + i;
                            let p_u = 4.0 * u_sym[ijk] + u_sym[jki] + u_sym[kij]
                                - 2.0 * (u_sym[kji] + u_sym[ikj] + u_sym[jik]);
                            contrib += w_sym[ijk] * (p_u / d3);
                        }
                    }
                }
                et_half += contrib;
            }
        }
    }

    Ok(2.0 * et_half)
}

// ============================================================================
// Unrelaxed 1-RDM
// ============================================================================

/// One-particle density matrix intermediates `(doo, dov, dvo, dvv)` in active MO basis
/// (`pyscf/cc/ccsd_rdm.py::_gamma1_intermediates`).
#[derive(Debug, Clone)]
pub struct RccsdGamma1 {
    /// Occupied-occupied block `doo` of shape `(nocc, nocc)`.
    pub doo: Array2<Real>,
    /// Occupied-virtual block `dov` of shape `(nocc, nvir)`.
    pub dov: Array2<Real>,
    /// Virtual-occupied block `dvo` of shape `(nvir, nocc)`.
    pub dvo: Array2<Real>,
    /// Virtual-virtual block `dvv` of shape `(nvir, nvir)`.
    pub dvv: Array2<Real>,
}

/// Compute Restricted CCSD 1-RDM intermediates `(doo, dov, dvo, dvv)` using
/// perturbation-approximate de-excitation amplitudes `l1 = t1`, `l2 = t2`
/// (`pyscf/cc/ccsd_rdm.py::_gamma1_intermediates`).
pub fn rccsd_gamma1_unrelaxed(amps: &RccsdAmplitudes) -> RccsdGamma1 {
    let t1 = &amps.t1;
    let t2 = &amps.t2;
    let l1 = t1;
    let l2 = t2;
    let (nocc, nvir) = t1.dim();
    if nocc == 0 || nvir == 0 {
        return RccsdGamma1 {
            doo: Array2::zeros((nocc, nocc)),
            dov: l1.clone(),
            dvo: Array2::zeros((nvir, nocc)),
            dvv: Array2::zeros((nvir, nvir)),
        };
    }

    let theta = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
        2.0 * t2[[i, j, a, b]] - t2[[i, j, b, a]]
    });

    // xtv[i, m] = sum_e t1[i, e] * l1[m, e]
    let mut xtv = Array2::<Real>::zeros((nocc, nocc));
    let _ = gemm_view(1.0, t1.view(), l1.t(), 0.0, xtv.view_mut());

    // xt1[m, i] = sum_{n, e, f} l2[m, n, e, f] * theta[i, n, e, f]
    let ov2 = nocc * nvir * nvir;
    let mut xt1 = Array2::<Real>::zeros((nocc, nocc));
    if let (Some(l2_s), Some(th_s)) = (l2.as_slice(), theta.as_slice()) {
        let l2_v = ArrayView2::from_shape((nocc, ov2), l2_s).expect("l2 view");
        let th_v = ArrayView2::from_shape((nocc, ov2), th_s).expect("th view");
        let _ = gemm_view(1.0, l2_v, th_v.t(), 0.0, xt1.view_mut());
    } else {
        for m in 0..nocc {
            for i in 0..nocc {
                let mut acc = 0.0;
                for n in 0..nocc {
                    for e in 0..nvir {
                        for f in 0..nvir {
                            acc += l2[[m, n, e, f]] * theta[[i, n, e, f]];
                        }
                    }
                }
                xt1[[m, i]] = acc;
            }
        }
    }

    // doo[i, j] = -xtv[j, i] - xt1[i, j]
    let mut doo = Array2::<Real>::zeros((nocc, nocc));
    for i in 0..nocc {
        for j in 0..nocc {
            doo[[i, j]] = -xtv[[j, i]] - xt1[[i, j]];
        }
    }

    // xt2[e, a] = sum_{m, n, f} theta[m, n, e, f] * l2[m, n, a, f]
    let o2 = nocc * nocc;
    let mut xt2 = Array2::<Real>::zeros((nvir, nvir));
    if let (Some(l2_s), Some(th_s)) = (l2.as_slice(), theta.as_slice()) {
        for mn in 0..o2 {
            let base = mn * nvir * nvir;
            let th_mn =
                ArrayView2::from_shape((nvir, nvir), &th_s[base..base + nvir * nvir]).expect("th");
            let l2_mn =
                ArrayView2::from_shape((nvir, nvir), &l2_s[base..base + nvir * nvir]).expect("l2");
            let _ = gemm_view(1.0, th_mn, l2_mn.t(), 1.0, xt2.view_mut());
        }
    } else {
        for e in 0..nvir {
            for a in 0..nvir {
                let mut acc = 0.0;
                for m in 0..nocc {
                    for n in 0..nocc {
                        for f in 0..nvir {
                            acc += l2[[m, n, a, f]] * theta[[m, n, e, f]];
                        }
                    }
                }
                xt2[[e, a]] = acc;
            }
        }
    }

    // dvv[a, b] = sum_i t1[i, a] * l1[i, b] + xt2[a, b]
    let mut dvv = xt2.clone();
    let _ = gemm_view(1.0, t1.t(), l1.view(), 1.0, dvv.view_mut());

    let mut dvo = Array2::<Real>::zeros((nvir, nocc));
    for a in 0..nvir {
        for i in 0..nocc {
            let mut acc = t1[[i, a]];
            for m in 0..nocc {
                acc -= (xtv[[i, m]] + xt1[[m, i]]) * t1[[m, a]];
                for e in 0..nvir {
                    acc += theta[[i, m, a, e]] * l1[[m, e]];
                }
            }
            for e in 0..nvir {
                acc -= t1[[i, e]] * xt2[[a, e]];
            }
            dvo[[a, i]] = acc;
        }
    }

    RccsdGamma1 {
        doo,
        dov: l1.clone(),
        dvo,
        dvv,
    }
}

/// Assemble the spin-traced 1-RDM from [`RccsdGamma1`] (`pyscf/cc/ccsd_rdm.py::_make_rdm1`).
pub fn build_rccsd_rdm1(
    d1: &RccsdGamma1,
    mo_coeff: Option<&Array2<Real>>,
    with_mf: bool,
) -> Array2<Real> {
    let (nocc, nvir) = d1.dov.dim();
    let nmo_act = nocc + nvir;
    let mut dm1 = Array2::<Real>::zeros((nmo_act, nmo_act));

    for i in 0..nocc {
        for j in 0..nocc {
            dm1[[i, j]] = d1.doo[[i, j]] + d1.doo[[j, i]];
        }
        if with_mf {
            dm1[[i, i]] += 2.0;
        }
        for a in 0..nvir {
            let val = d1.dov[[i, a]] + d1.dvo[[a, i]];
            dm1[[i, nocc + a]] = val;
            dm1[[nocc + a, i]] = val;
        }
    }
    for a in 0..nvir {
        for b in 0..nvir {
            dm1[[nocc + a, nocc + b]] = d1.dvv[[a, b]] + d1.dvv[[b, a]];
        }
    }

    if let Some(mo) = mo_coeff {
        dm1 = mo.dot(&dm1.dot(&mo.t()));
    }
    dm1
}
