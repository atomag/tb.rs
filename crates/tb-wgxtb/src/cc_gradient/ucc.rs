// SPDX-License-Identifier: MPL-2.0
//! Reverse-mode differentiation of spin-orbital / unrestricted `UCCSD(T)` (`Uccsd`)
//! for the open-shell `wgxtb` correlation energy (`evaluate_subspace_uccsd_t_with_frame`).

use super::{invalid, CcModelWeights, DiisStepRecord, Real};
use crate::ccsd::{
    symmetric_eigenvalues_eigenvectors, uccsd_t, RccsdOptions, Uccsd, UccsdAmplitudes, UccsdEris,
    UccsdResult, DIIS_LINDEP,
};
use ndarray::{Array1, Array2, Array4, ArrayView2, ArrayViewMut2};
use tb_core::error::Result;

#[inline]
fn gemm_view(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    beta: Real,
    mut c: ArrayViewMut2<'_, Real>,
) -> std::result::Result<(), &'static str> {
    ndarray::linalg::general_mat_mul(alpha, &a, &b, beta, &mut c);
    Ok(())
}

/// Active-space orbital partition for open-shell `UCCSD(T)` in `wgxtb`.
#[derive(Debug, Clone, Copy)]
pub struct UccPartition {
    /// Active alpha occupied orbitals.
    pub noa: usize,
    /// Active alpha native (`V_P`) virtual orbitals.
    pub nvp_a: usize,
    /// Active alpha external (`V_Q`) virtual orbitals.
    pub nvq_a: usize,
    /// Active beta occupied orbitals.
    pub nob: usize,
    /// Active beta native (`V_P`) virtual orbitals.
    pub nvp_b: usize,
    /// Active beta external (`V_Q`) virtual orbitals.
    pub nvq_b: usize,
    /// Number of unpaired electrons in the fragment/subspace (`occ_cols[0].len() - occ_cols[1].len()`).
    pub n_unpaired_sub: usize,
}

impl UccPartition {
    /// Total alpha virtual orbitals `nvp_a + nvq_a`.
    #[inline]
    pub fn nva(&self) -> usize {
        self.nvp_a + self.nvq_a
    }

    /// Total beta virtual orbitals `nvp_b + nvq_b`.
    #[inline]
    pub fn nvb(&self) -> usize {
        self.nvp_b + self.nvq_b
    }

    /// Total spin-orbital occupied count `noa + nob`.
    #[inline]
    pub fn nocc(&self) -> usize {
        self.noa + self.nob
    }

    /// Total spin-orbital virtual count `nva + nvb`.
    #[inline]
    pub fn nvir(&self) -> usize {
        self.nva() + self.nvb()
    }
}

/// Decomposed energy terms of the open-shell `wgxtb` `UCCSD(T)` functional.
#[derive(Debug, Clone, Copy)]
pub struct UccEnergyTerms {
    /// UMP2 correlation energy.
    pub e_mp2: Real,
    /// UCCSD correlation energy.
    pub e_corr: Real,
    /// Perturbative triples `(T)` energy.
    pub e_t: Real,
    /// Native-virtual (`V_P`) pair correlation energy.
    pub e_pp: Real,
    /// Native-virtual (`V_P`) UMP2 pair correlation energy.
    pub e_mp2_pp: Real,
    /// Open-shell bond-stretch correction in `V_P`.
    pub e_stretch_pp: Real,
    /// Higher-order `V_P` correlation `e_pp - e_mp2_pp`.
    pub de_ho_pp: Real,
    /// Higher-order external correlation `(e_corr - e_mp2) - de_ho_pp`.
    pub de_ho_ext: Real,
    /// One-electron / SOMO self-Coulomb correction.
    pub e_self_int: Real,
    /// Total weighted open-shell correlation increment `de_cc`.
    pub total: Real,
}

/// Reverse-mode adjoints of `UccsdEris` tensors.
#[derive(Debug, Clone)]
pub struct UccsdEriAdjoints {
    /// Adjoint of spin-orbital `fock` `(nmo, nmo)`.
    pub d_fock: Array2<Real>,
    /// Adjoint of spin-orbital `mo_energy` `(nmo,)`.
    pub d_mo_energy: Array1<Real>,
    /// Adjoint of `oooo` `(nocc, nocc, nocc, nocc)`.
    pub d_oooo: Array4<Real>,
    /// Adjoint of `ooov` `(nocc, nocc, nocc, nvir)`.
    pub d_ooov: Array4<Real>,
    /// Adjoint of `oovv` `(nocc, nocc, nvir, nvir)`.
    pub d_oovv: Array4<Real>,
    /// Adjoint of `ovvo` `(nocc, nvir, nvir, nocc)`.
    pub d_ovvo: Array4<Real>,
    /// Adjoint of `ovvv` `(nocc, nvir, nvir, nvir)`.
    pub d_ovvv: Array4<Real>,
    /// Adjoint of `vvvv` `(nvir, nvir, nvir, nvir)`.
    pub d_vvvv: Array4<Real>,
}

impl UccsdEriAdjoints {
    /// Allocate zero-initialized spin-orbital ERI adjoints.
    pub fn zeros(nocc: usize, nvir: usize) -> Self {
        let nmo = nocc + nvir;
        Self {
            d_fock: Array2::zeros((nmo, nmo)),
            d_mo_energy: Array1::zeros(nmo),
            d_oooo: Array4::zeros((nocc, nocc, nocc, nocc)),
            d_ooov: Array4::zeros((nocc, nocc, nocc, nvir)),
            d_oovv: Array4::zeros((nocc, nocc, nvir, nvir)),
            d_ovvo: Array4::zeros((nocc, nvir, nvir, nocc)),
            d_ovvv: Array4::zeros((nocc, nvir, nvir, nvir)),
            d_vvvv: Array4::zeros((nvir, nvir, nvir, nvir)),
        }
    }
}

/// Output of `ucc_adjoints_unrolled`: derivatives of `de_cc` with respect to the spatial
/// UHF inputs `(fock_a, fock_b, eri_aa, eri_ab, eri_bb)`.
#[derive(Debug, Clone)]
pub struct UccAdjoints {
    /// Forward energy breakdown.
    pub terms: UccEnergyTerms,
    /// Partial derivative `d(de_cc)/d(fock_a)` `(ma, ma)` at fixed `eri_aa`.
    pub d_fock_a: Array2<Real>,
    /// Partial derivative `d(de_cc)/d(fock_b)` `(mb, mb)` at fixed `eri_bb`.
    pub d_fock_b: Array2<Real>,
    /// Partial derivative `d(de_cc)/d(eri_aa)` `(mp_a, mp_a)` at fixed `fock_a`.
    pub d_eri_aa: Array2<Real>,
    /// Partial derivative `d(de_cc)/d(eri_ab)` `(mp_a, mp_b)`.
    pub d_eri_ab: Array2<Real>,
    /// Partial derivative `d(de_cc)/d(eri_bb)` `(mp_b, mp_b)` at fixed `fock_b`.
    pub d_eri_bb: Array2<Real>,
    /// Partition metadata.
    pub part: UccPartition,
}

impl UccAdjoints {
    /// Return `(d_eri_aa, d_eri_ab, d_eri_bb)` with the pseudo-Fock diagonal self-Coulomb
    /// shift `fock_s[[p, p]] = f_base_s[p] -/+ 0.5 * (pp|pp)_s` folded into the diagonal
    /// pair entries of `d_eri_aa` and `d_eri_bb`.
    pub fn d_eri_folded(&self) -> [Array2<Real>; 3] {
        let mut d_aa = self.d_eri_aa.clone();
        let mut d_bb = self.d_eri_bb.clone();
        let ma = self.part.noa + self.part.nva();
        let mb = self.part.nob + self.part.nvb();
        for p in 0..ma {
            let pp = sym_pair_idx(p, p);
            let c = if p < self.part.noa { -0.5 } else { 0.5 };
            d_aa[[pp, pp]] += c * self.d_fock_a[[p, p]];
        }
        for p in 0..mb {
            let pp = sym_pair_idx(p, p);
            let c = if p < self.part.nob { -0.5 } else { 0.5 };
            d_bb[[pp, pp]] += c * self.d_fock_b[[p, p]];
        }
        [d_aa, self.d_eri_ab.clone(), d_bb]
    }
}

#[inline]
fn sym_pair_idx(p: usize, q: usize) -> usize {
    if p >= q {
        p * (p + 1) / 2 + q
    } else {
        q * (q + 1) / 2 + p
    }
}

#[inline]
fn is_same_spin_occ(eris: &UccsdEris, i: usize, j: usize) -> bool {
    (i < eris.noa) == (j < eris.noa)
}

#[inline]
fn is_same_spin_vir(eris: &UccsdEris, a: usize, b: usize) -> bool {
    (a < eris.nva) == (b < eris.nva)
}

#[inline]
fn is_same_spin_ov(eris: &UccsdEris, i: usize, a: usize) -> bool {
    (i < eris.noa) == (a < eris.nva)
}

fn vector_to_amplitudes_vjp(eris: &UccsdEris, d_amps: &UccsdAmplitudes) -> Vec<Real> {
    let nocc = eris.nocc;
    let nvir = eris.nvir;
    let mut d_vec = Vec::new();
    for i in 0..nocc {
        for a in 0..nvir {
            if is_same_spin_ov(eris, i, a) {
                d_vec.push(d_amps.t1[[i, a]]);
            }
        }
    }
    for i in 0..nocc {
        for j in 0..i {
            let s_ij = (i < eris.noa) as u8 + (j < eris.noa) as u8;
            for a in 0..nvir {
                for b in 0..a {
                    let s_ab = (a < eris.nva) as u8 + (b < eris.nva) as u8;
                    if s_ij == s_ab {
                        d_vec.push(
                            d_amps.t2[[i, j, a, b]]
                                - d_amps.t2[[j, i, a, b]]
                                - d_amps.t2[[i, j, b, a]]
                                + d_amps.t2[[j, i, b, a]],
                        );
                    }
                }
            }
        }
    }
    d_vec
}

fn amplitudes_to_vector_vjp(eris: &UccsdEris, d_vec: &[Real], d_amps: &mut UccsdAmplitudes) {
    let nocc = eris.nocc;
    let nvir = eris.nvir;
    let mut idx = 0usize;
    for i in 0..nocc {
        for a in 0..nvir {
            if is_same_spin_ov(eris, i, a) {
                d_amps.t1[[i, a]] += d_vec[idx];
                idx += 1;
            }
        }
    }
    for i in 0..nocc {
        for j in 0..i {
            let s_ij = (i < eris.noa) as u8 + (j < eris.noa) as u8;
            for a in 0..nvir {
                for b in 0..a {
                    let s_ab = (a < eris.nva) as u8 + (b < eris.nva) as u8;
                    if s_ij == s_ab {
                        d_amps.t2[[i, j, a, b]] += d_vec[idx];
                        idx += 1;
                    }
                }
            }
        }
    }
}

struct UccSectorPlan {
    opairs: [Vec<(usize, usize)>; 3],
    vpairs: [Vec<(usize, usize)>; 3],
    ov_by_spinsum: [Vec<(usize, usize)>; 3],
    ph_sectors: [Vec<(usize, usize)>; 3],
    vvvv_blk: [Array2<Real>; 3],
    ovvv_blk: [Array2<Real>; 3],
    oovv_blk: [Array2<Real>; 3],
    oooo_blk: [Array2<Real>; 3],
    ph_oovv_blk: [Array2<Real>; 3],
    ph_ovvo_blk: [Array2<Real>; 3],
}

fn build_sector_plan(eris: &UccsdEris) -> UccSectorPlan {
    let nocc = eris.nocc;
    let nvir = eris.nvir;
    let mut opairs: [Vec<(usize, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut vpairs: [Vec<(usize, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut ov_by_spinsum: [Vec<(usize, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut ph_sectors: [Vec<(usize, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];

    for i in 1..nocc {
        let si = (i < eris.noa) as usize;
        for j in 0..i {
            opairs[si + (j < eris.noa) as usize].push((i, j));
        }
    }
    for a in 1..nvir {
        let sa = (a < eris.nva) as usize;
        for b in 0..a {
            vpairs[sa + (b < eris.nva) as usize].push((a, b));
        }
    }
    for m in 0..nocc {
        let sm = m < eris.noa;
        for e in 0..nvir {
            let se = e < eris.nva;
            ov_by_spinsum[(sm as usize) + (se as usize)].push((m, e));
            let ph_sec = if sm == se {
                0
            } else if sm {
                1
            } else {
                2
            };
            ph_sectors[ph_sec].push((m, e));
        }
    }

    let vvvv_blk = std::array::from_fn(|s| {
        let vp = &vpairs[s];
        let nv_p = vp.len();
        let mut blk = Array2::<Real>::zeros((nv_p, nv_p));
        for (r_idx, &(a, b)) in vp.iter().enumerate() {
            for (c_idx, &(e, f)) in vp.iter().enumerate() {
                blk[[r_idx, c_idx]] = eris.vvvv[[a, b, e, f]];
            }
        }
        blk
    });

    let ovvv_blk = std::array::from_fn(|s| {
        let ov_list = &ov_by_spinsum[s];
        let vp = &vpairs[s];
        let mut blk = Array2::<Real>::zeros((ov_list.len(), vp.len()));
        for (r_idx, &(m, a)) in ov_list.iter().enumerate() {
            for (c_idx, &(e, f)) in vp.iter().enumerate() {
                blk[[r_idx, c_idx]] = eris.ovvv[[m, a, e, f]];
            }
        }
        blk
    });

    let oovv_blk = std::array::from_fn(|s| {
        let op = &opairs[s];
        let vp = &vpairs[s];
        let mut blk = Array2::<Real>::zeros((op.len(), vp.len()));
        for (r_idx, &(i, j)) in op.iter().enumerate() {
            for (c_idx, &(e, f)) in vp.iter().enumerate() {
                blk[[r_idx, c_idx]] = eris.oovv[[i, j, e, f]];
            }
        }
        blk
    });

    let oooo_blk = std::array::from_fn(|s| {
        let op = &opairs[s];
        let no_p = op.len();
        let mut blk = Array2::<Real>::zeros((no_p, no_p));
        for (r_idx, &(m, n)) in op.iter().enumerate() {
            for (c_idx, &(i, j)) in op.iter().enumerate() {
                blk[[r_idx, c_idx]] = eris.oooo[[m, n, i, j]];
            }
        }
        blk
    });

    let ph_pairs = [(0usize, 0usize), (1, 2), (2, 1)];
    let ph_oovv_blk = std::array::from_fn(|idx| {
        let (sec_ia, sec_me) = ph_pairs[idx];
        let ia_list = &ph_sectors[sec_ia];
        let me_list = &ph_sectors[sec_me];
        let mut blk = Array2::<Real>::zeros((me_list.len(), ia_list.len()));
        for (r_idx, &(m, e)) in me_list.iter().enumerate() {
            for (c_idx, &(n, f)) in ia_list.iter().enumerate() {
                blk[[r_idx, c_idx]] = eris.oovv[[m, n, e, f]];
            }
        }
        blk
    });

    let ph_ovvo_blk = std::array::from_fn(|idx| {
        let (_, sec_me) = ph_pairs[idx];
        let me_list = &ph_sectors[sec_me];
        let n_me = me_list.len();
        let mut blk = Array2::<Real>::zeros((n_me, n_me));
        for (r_idx, &(m, e)) in me_list.iter().enumerate() {
            for (c_idx, &(j, b)) in me_list.iter().enumerate() {
                blk[[r_idx, c_idx]] = eris.ovvo[[m, b, e, j]];
            }
        }
        blk
    });

    UccSectorPlan {
        opairs,
        vpairs,
        ov_by_spinsum,
        ph_sectors,
        vvvv_blk,
        ovvv_blk,
        oovv_blk,
        oooo_blk,
        ph_oovv_blk,
        ph_ovvo_blk,
    }
}

/// Exact reverse-mode VJP of `Uccsd::update_amps_with_plan`.
fn update_amps_vjp(
    eris: &UccsdEris,
    options: &RccsdOptions,
    plan: &UccSectorPlan,
    amps: &UccsdAmplitudes,
    next_amps: &UccsdAmplitudes,
    d_t1new: &Array2<Real>,
    d_t2new: &Array4<Real>,
    d_eris: &mut UccsdEriAdjoints,
) -> Result<UccsdAmplitudes> {
    let t1 = &amps.t1;
    let t2 = &amps.t2;
    let nocc = eris.nocc;
    let nvir = eris.nvir;
    if nocc == 0 || nvir == 0 {
        return Ok(UccsdAmplitudes {
            t1: d_t1new.clone(),
            t2: d_t2new.clone(),
        });
    }

    let has_t1 = t1.iter().any(|&x| x != 0.0);
    let mo_e_o: Vec<Real> = (0..nocc).map(|i| eris.mo_energy[i]).collect();
    let mo_e_v: Vec<Real> = (0..nvir)
        .map(|a| eris.mo_energy[nocc + a] + options.level_shift)
        .collect();

    let foo = eris.fock.slice(ndarray::s![0..nocc, 0..nocc]);
    let fov = eris.fock.slice(ndarray::s![0..nocc, nocc..nocc + nvir]);
    let fvv = eris.fock.slice(ndarray::s![nocc..nocc + nvir, nocc..nocc + nvir]);

    let opairs = &plan.opairs;
    let vpairs = &plan.vpairs;
    let ov_by_spinsum = &plan.ov_by_spinsum;
    let ph_sectors = &plan.ph_sectors;

    // Recompute forward intermediates needed for VJP
    let mut tau_tilde = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
    if has_t1 {
        for s in 0..3 {
            for &(i, j) in &opairs[s] {
                for &(a, b) in &vpairs[s] {
                    let disc = t1[[i, a]] * t1[[j, b]] - t1[[i, b]] * t1[[j, a]];
                    let val = t2[[i, j, a, b]] + 0.5 * disc;
                    tau_tilde[[i, j, a, b]] = val;
                    tau_tilde[[j, i, a, b]] = -val;
                    tau_tilde[[i, j, b, a]] = -val;
                    tau_tilde[[j, i, b, a]] = val;
                }
            }
        }
    }
    let tau_tilde_ref = if has_t1 { &tau_tilde } else { t2 };

    let mut f_me = fov.to_owned();
    if has_t1 {
        for m in 0..nocc {
            for e in 0..nvir {
                if !is_same_spin_ov(eris, m, e) {
                    continue;
                }
                let mut acc = 0.0;
                for &(n, f) in &ph_sectors[0] {
                    acc += t1[[n, f]] * eris.oovv[[m, n, e, f]];
                }
                f_me[[m, e]] += acc;
            }
        }
    }

    let nov = nocc * nvir;

    let mut f_ae = fvv.to_owned();
    for a in 0..nvir {
        f_ae[[a, a]] -= mo_e_v[a];
    }
    for a in 0..nvir {
        let sa = (a < eris.nva) as usize;
        for e in 0..nvir {
            if !is_same_spin_vir(eris, a, e) {
                continue;
            }
            let mut acc = 0.0;
            if has_t1 {
                for m in 0..nocc {
                    if is_same_spin_ov(eris, m, e) {
                        acc -= 0.5 * fov[[m, e]] * t1[[m, a]];
                    }
                }
                for &(m, f) in &ph_sectors[0] {
                    acc += t1[[m, f]] * eris.ovvv[[m, a, f, e]];
                }
            }
            for f in 0..nvir {
                let s_af = sa + (f < eris.nva) as usize;
                for &(m, n) in &opairs[s_af] {
                    acc -= tau_tilde_ref[[m, n, a, f]] * eris.oovv[[m, n, e, f]];
                }
            }
            f_ae[[a, e]] += acc;
        }
    }

    let mut f_mi = foo.to_owned();
    for i in 0..nocc {
        f_mi[[i, i]] -= mo_e_o[i];
    }
    for m in 0..nocc {
        for i in 0..nocc {
            if !is_same_spin_occ(eris, m, i) {
                continue;
            }
            let si = (i < eris.noa) as usize;
            let mut acc = 0.0;
            if has_t1 {
                for e in 0..nvir {
                    if is_same_spin_ov(eris, i, e) {
                        acc += 0.5 * t1[[i, e]] * fov[[m, e]];
                    }
                }
                for &(n, e) in &ph_sectors[0] {
                    acc += t1[[n, e]] * eris.ooov[[m, n, i, e]];
                }
            }
            for n in 0..nocc {
                if n == i || n == m {
                    continue;
                }
                let s_in = si + (n < eris.noa) as usize;
                for &(e, f) in &vpairs[s_in] {
                    acc += tau_tilde_ref[[i, n, e, f]] * eris.oovv[[m, n, e, f]];
                }
            }
            f_mi[[m, i]] += acc;
        }
    }

    let mut f_be_mod = f_ae.clone();
    let mut f_mj_mod = f_mi.clone();
    if has_t1 {
        for b in 0..nvir {
            for e in 0..nvir {
                if !is_same_spin_vir(eris, b, e) {
                    continue;
                }
                let mut acc = 0.0;
                for m in 0..nocc {
                    acc -= 0.5 * t1[[m, b]] * f_me[[m, e]];
                }
                f_be_mod[[b, e]] += acc;
            }
        }
        for m in 0..nocc {
            for j in 0..nocc {
                if !is_same_spin_occ(eris, m, j) {
                    continue;
                }
                let mut acc = 0.0;
                for e in 0..nvir {
                    acc += 0.5 * t1[[j, e]] * f_me[[m, e]];
                }
                f_mj_mod[[m, j]] += acc;
            }
        }
    }

    // Adjoint accumulators
    let mut d_t1 = Array2::<Real>::zeros((nocc, nvir));
    let mut d_t2 = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
    let mut d_mo_e_o = vec![0.0; nocc];
    let mut d_mo_e_v = vec![0.0; nvir];
    let mut d_f_be_mod = Array2::<Real>::zeros((nvir, nvir));
    let mut d_f_mj_mod = Array2::<Real>::zeros((nocc, nocc));
    let mut d_h_ring = Array2::<Real>::zeros((nov, nov));
    let mut d_tau_ovvv = if has_t1 {
        Array4::<Real>::zeros((nocc, nocc, nocc, nvir))
    } else {
        Array4::<Real>::zeros((0, 0, 0, 0))
    };

    // Reverse of Eq. (2) sector loop (for s in 0..3)
    for s in 0..3 {
        let op = &opairs[s];
        let vp = &vpairs[s];
        if op.is_empty() || vp.is_empty() {
            continue;
        }
        let no_p = op.len();
        let nv_p = vp.len();
        let mut tau_blk = Array2::<Real>::zeros((no_p, nv_p));
        if has_t1 {
            for (r_idx, &(i, j)) in op.iter().enumerate() {
                for (c_idx, &(e, f)) in vp.iter().enumerate() {
                    let disc = t1[[i, e]] * t1[[j, f]] - t1[[i, f]] * t1[[j, e]];
                    tau_blk[[r_idx, c_idx]] = t2[[i, j, e, f]] + disc;
                }
            }
        } else {
            for (r_idx, &(i, j)) in op.iter().enumerate() {
                for (c_idx, &(e, f)) in vp.iter().enumerate() {
                    tau_blk[[r_idx, c_idx]] = t2[[i, j, e, f]];
                }
            }
        }

        let oovv_blk = &plan.oovv_blk[s];
        let v_blk = &plan.vvvv_blk[s];
        let ov_list = &ov_by_spinsum[s];

        let mut tau_ovvv_s = Array4::<Real>::zeros((0, 0, 0, 0));
        if has_t1 && !ov_list.is_empty() {
            tau_ovvv_s = Array4::<Real>::zeros((nocc, nocc, nocc, nvir));
            let nov_s = ov_list.len();
            let ovvv_blk = &plan.ovvv_blk[s];
            let mut dst_ovvv = Array2::<Real>::zeros((no_p, nov_s));
            gemm_view(
                1.0,
                tau_blk.view(),
                ovvv_blk.t(),
                0.0,
                dst_ovvv.view_mut(),
            )
            .map_err(|e| invalid(format!("UCCSD VJP tau_ovvv GEMM: {e}")))?;
            for (r_idx, &(i, j)) in op.iter().enumerate() {
                for (c_idx, &(m, a)) in ov_list.iter().enumerate() {
                    tau_ovvv_s[[i, j, m, a]] = dst_ovvv[[r_idx, c_idx]];
                }
            }
        }

        let mut w_blk = plan.oooo_blk[s].clone();
        if has_t1 {
            for (r_idx, &(m, n)) in op.iter().enumerate() {
                for (c_idx, &(i, j)) in op.iter().enumerate() {
                    let mut acc = 0.0;
                    for e in 0..nvir {
                        acc += t1[[j, e]] * eris.ooov[[m, n, i, e]]
                            - t1[[i, e]] * eris.ooov[[m, n, j, e]];
                    }
                    w_blk[[r_idx, c_idx]] += acc;
                }
            }
        }
        gemm_view(1.0, oovv_blk.view(), tau_blk.t(), 1.0, w_blk.view_mut())
            .map_err(|e| invalid(format!("UCCSD VJP W_mnij GEMM: {e}")))?;

        let mut d_dst_ladder = Array2::<Real>::zeros((no_p, nv_p));
        for (r_idx, &(i, j)) in op.iter().enumerate() {
            let e_ij = mo_e_o[i] + mo_e_o[j];
            for (c_idx, &(a, b)) in vp.iter().enumerate() {
                let d_val = d_t2new[[i, j, a, b]]
                    - d_t2new[[j, i, a, b]]
                    - d_t2new[[i, j, b, a]]
                    + d_t2new[[j, i, b, a]];
                if d_val == 0.0 {
                    continue;
                }
                let denom = e_ij - mo_e_v[a] - mo_e_v[b];
                let d_r = d_val / denom;
                let q = d_r * next_amps.t2[[i, j, a, b]];
                d_mo_e_o[i] -= q;
                d_mo_e_o[j] -= q;
                d_mo_e_v[a] += q;
                d_mo_e_v[b] += q;

                d_dst_ladder[[r_idx, c_idx]] += d_r;
                let ia = i * nvir + a;
                let ja = j * nvir + a;
                let ib = i * nvir + b;
                let jb = j * nvir + b;
                d_h_ring[[ia, jb]] += d_r;
                d_h_ring[[ja, ib]] -= d_r;
                d_h_ring[[ib, ja]] -= d_r;
                d_h_ring[[jb, ia]] += d_r;

                if has_t1 {
                    for e in 0..nvir {
                        d_t2[[i, j, a, e]] += d_r * f_be_mod[[b, e]];
                        d_f_be_mod[[b, e]] += d_r * t2[[i, j, a, e]];
                        d_t2[[i, j, b, e]] -= d_r * f_be_mod[[a, e]];
                        d_f_be_mod[[a, e]] -= d_r * t2[[i, j, b, e]];

                        d_t1[[i, e]] -= d_r * eris.ovvv[[j, e, a, b]];
                        d_eris.d_ovvv[[j, e, a, b]] -= d_r * t1[[i, e]];
                        d_t1[[j, e]] += d_r * eris.ovvv[[i, e, a, b]];
                        d_eris.d_ovvv[[i, e, a, b]] += d_r * t1[[j, e]];
                    }
                    for m in 0..nocc {
                        d_t2[[i, m, a, b]] -= d_r * f_mj_mod[[m, j]];
                        d_f_mj_mod[[m, j]] -= d_r * t2[[i, m, a, b]];
                        d_t2[[j, m, a, b]] += d_r * f_mj_mod[[m, i]];
                        d_f_mj_mod[[m, i]] += d_r * t2[[j, m, a, b]];

                        d_t1[[m, a]] -= d_r * eris.ooov[[i, j, m, b]];
                        d_eris.d_ooov[[i, j, m, b]] -= d_r * t1[[m, a]];
                        d_t1[[m, b]] += d_r * eris.ooov[[i, j, m, a]];
                        d_eris.d_ooov[[i, j, m, a]] += d_r * t1[[m, b]];

                        d_t1[[m, b]] += d_r * tau_ovvv_s[[i, j, m, a]];
                        d_tau_ovvv[[i, j, m, a]] += d_r * t1[[m, b]];
                        d_t1[[m, a]] -= d_r * tau_ovvv_s[[i, j, m, b]];
                        d_tau_ovvv[[i, j, m, b]] -= d_r * t1[[m, a]];
                    }
                } else {
                    for e in 0..nvir {
                        d_t2[[i, j, a, e]] += d_r * f_be_mod[[b, e]];
                        d_f_be_mod[[b, e]] += d_r * t2[[i, j, a, e]];
                        d_t2[[i, j, b, e]] -= d_r * f_be_mod[[a, e]];
                        d_f_be_mod[[a, e]] -= d_r * t2[[i, j, b, e]];
                    }
                    for m in 0..nocc {
                        d_t2[[i, m, a, b]] -= d_r * f_mj_mod[[m, j]];
                        d_f_mj_mod[[m, j]] -= d_r * t2[[i, m, a, b]];
                        d_t2[[j, m, a, b]] += d_r * f_mj_mod[[m, i]];
                        d_f_mj_mod[[m, i]] += d_r * t2[[j, m, a, b]];
                    }
                }
            }
        }

        // Reverse: dst_ladder += w_blk^T * tau_blk
        let mut d_w_blk = Array2::<Real>::zeros((no_p, no_p));
        let mut d_tau_blk = Array2::<Real>::zeros((no_p, nv_p));
        gemm_view(
            1.0,
            tau_blk.view(),
            d_dst_ladder.t(),
            0.0,
            d_w_blk.view_mut(),
        )
        .map_err(|e| invalid(format!("UCCSD VJP d_w_blk GEMM: {e}")))?;
        gemm_view(
            1.0,
            w_blk.view(),
            d_dst_ladder.view(),
            0.0,
            d_tau_blk.view_mut(),
        )
        .map_err(|e| invalid(format!("UCCSD VJP d_tau_blk GEMM 1: {e}")))?;

        // Reverse: w_blk += oovv_blk * tau_blk^T
        let mut d_oovv_blk = d_dst_ladder.clone();
        gemm_view(
            1.0,
            d_w_blk.view(),
            tau_blk.view(),
            1.0,
            d_oovv_blk.view_mut(),
        )
        .map_err(|e| invalid(format!("UCCSD VJP d_oovv_blk GEMM: {e}")))?;
        gemm_view(
            1.0,
            d_w_blk.t(),
            oovv_blk.view(),
            1.0,
            d_tau_blk.view_mut(),
        )
        .map_err(|e| invalid(format!("UCCSD VJP d_tau_blk GEMM 2: {e}")))?;

        if has_t1 {
            for (r_idx, &(m, n)) in op.iter().enumerate() {
                for (c_idx, &(i, j)) in op.iter().enumerate() {
                    let dw = d_w_blk[[r_idx, c_idx]];
                    if dw == 0.0 {
                        continue;
                    }
                    for e in 0..nvir {
                        d_t1[[j, e]] += dw * eris.ooov[[m, n, i, e]];
                        d_eris.d_ooov[[m, n, i, e]] += dw * t1[[j, e]];
                        d_t1[[i, e]] -= dw * eris.ooov[[m, n, j, e]];
                        d_eris.d_ooov[[m, n, j, e]] -= dw * t1[[i, e]];
                    }
                }
            }
        }
        for (r_idx, &(m, n)) in op.iter().enumerate() {
            for (c_idx, &(i, j)) in op.iter().enumerate() {
                d_eris.d_oooo[[m, n, i, j]] += d_w_blk[[r_idx, c_idx]];
            }
        }

        // Reverse: dst_ovvv = tau_blk * ovvv_blk^T
        if has_t1 && !ov_list.is_empty() {
            let nov_s = ov_list.len();
            let ovvv_blk = &plan.ovvv_blk[s];
            let mut d_dst_ovvv = Array2::<Real>::zeros((no_p, nov_s));
            for (r_idx, &(i, j)) in op.iter().enumerate() {
                for (c_idx, &(m, a)) in ov_list.iter().enumerate() {
                    d_dst_ovvv[[r_idx, c_idx]] = d_tau_ovvv[[i, j, m, a]];
                }
            }
            gemm_view(
                1.0,
                d_dst_ovvv.view(),
                ovvv_blk.view(),
                1.0,
                d_tau_blk.view_mut(),
            )
            .map_err(|e| invalid(format!("UCCSD VJP d_tau_blk ovvv GEMM: {e}")))?;
            let mut d_ovvv_blk = Array2::<Real>::zeros((nov_s, nv_p));
            gemm_view(
                1.0,
                d_dst_ovvv.t(),
                tau_blk.view(),
                0.0,
                d_ovvv_blk.view_mut(),
            )
            .map_err(|e| invalid(format!("UCCSD VJP d_ovvv_blk GEMM: {e}")))?;
            for (r_idx, &(m, a)) in ov_list.iter().enumerate() {
                for (c_idx, &(e, f)) in vp.iter().enumerate() {
                    d_eris.d_ovvv[[m, a, e, f]] += d_ovvv_blk[[r_idx, c_idx]];
                }
            }
        }

        // Reverse: dst_ladder = oovv_blk + tau_blk * v_blk^T
        gemm_view(
            1.0,
            d_dst_ladder.view(),
            v_blk.view(),
            1.0,
            d_tau_blk.view_mut(),
        )
        .map_err(|e| invalid(format!("UCCSD VJP d_tau_blk vvvv GEMM: {e}")))?;
        let mut d_vvvv_blk = Array2::<Real>::zeros((nv_p, nv_p));
        gemm_view(
            1.0,
            d_dst_ladder.t(),
            tau_blk.view(),
            0.0,
            d_vvvv_blk.view_mut(),
        )
        .map_err(|e| invalid(format!("UCCSD VJP d_vvvv_blk GEMM: {e}")))?;
        for (r_idx, &(a, b)) in vp.iter().enumerate() {
            for (c_idx, &(e, f)) in vp.iter().enumerate() {
                d_eris.d_vvvv[[a, b, e, f]] += d_vvvv_blk[[r_idx, c_idx]];
            }
        }
        for (r_idx, &(i, j)) in op.iter().enumerate() {
            for (c_idx, &(e, f)) in vp.iter().enumerate() {
                d_eris.d_oovv[[i, j, e, f]] += d_oovv_blk[[r_idx, c_idx]];
            }
        }

        // Reverse: tau_blk -> t2, t1
        if has_t1 {
            for (r_idx, &(i, j)) in op.iter().enumerate() {
                for (c_idx, &(e, f)) in vp.iter().enumerate() {
                    let dt = d_tau_blk[[r_idx, c_idx]];
                    d_t2[[i, j, e, f]] += dt;
                    d_t1[[i, e]] += dt * t1[[j, f]];
                    d_t1[[j, f]] += dt * t1[[i, e]];
                    d_t1[[i, f]] -= dt * t1[[j, e]];
                    d_t1[[j, e]] -= dt * t1[[i, f]];
                }
            }
        } else {
            for (r_idx, &(i, j)) in op.iter().enumerate() {
                for (c_idx, &(e, f)) in vp.iter().enumerate() {
                    d_t2[[i, j, e, f]] += d_tau_blk[[r_idx, c_idx]];
                }
            }
        }
    }

    // Reverse of h_ring across particle-hole sectors
    let ovvv_s = eris.ovvv.as_slice().expect("contiguous ovvv");
    let t1_s = t1.as_slice().expect("contiguous t1");
    let v3 = nvir * nvir * nvir;
    let v2 = nvir * nvir;
    let ph_pairs = [(0usize, 0usize), (1, 2), (2, 1)];
    for (ph_idx, &(sec_ia, sec_me)) in ph_pairs.iter().enumerate() {
        let ia_list = &ph_sectors[sec_ia];
        let me_list = &ph_sectors[sec_me];
        if ia_list.is_empty() || me_list.is_empty() {
            continue;
        }
        let n_ia = ia_list.len();
        let n_me = me_list.len();
        let v_blk = &plan.ph_oovv_blk[ph_idx];
        let g_blk = &plan.ph_ovvo_blk[ph_idx];

        let mut d_h_blk = Array2::<Real>::zeros((n_ia, n_me));
        for (r_idx, &(i, a)) in ia_list.iter().enumerate() {
            let ia = i * nvir + a;
            for (c_idx, &(j, b)) in me_list.iter().enumerate() {
                d_h_blk[[r_idx, c_idx]] = d_h_ring[[ia, j * nvir + b]];
            }
        }

        let mut t_blk = Array2::<Real>::zeros((n_ia, n_me));
        let mut w_blk = Array2::<Real>::zeros((n_me, n_me));
        if has_t1 {
            let mut x_blk = Array2::<Real>::zeros((n_ia, n_me));
            let mut u_blk = Array2::<Real>::zeros((n_ia, n_me));
            for (r_idx, &(n, f)) in ia_list.iter().enumerate() {
                for (c_idx, &(m, e)) in me_list.iter().enumerate() {
                    let t_val = t2[[n, m, f, e]];
                    let x_val = t1[[n, e]] * t1[[m, f]];
                    t_blk[[r_idx, c_idx]] = t_val;
                    x_blk[[r_idx, c_idx]] = x_val;
                    u_blk[[r_idx, c_idx]] = -0.5 * t_val + x_val;
                }
            }
            gemm_view(-1.0, v_blk.view(), u_blk.view(), 0.0, w_blk.view_mut())
                .map_err(|e| invalid(format!("UCCSD VJP W_mbej oovv GEMM: {e}")))?;
            for (r_idx, &(m, e)) in me_list.iter().enumerate() {
                for (c_idx, &(j, b)) in me_list.iter().enumerate() {
                    let (f_start, f_end) = if j < eris.noa {
                        (0, eris.nva)
                    } else {
                        (eris.nva, nvir)
                    };
                    let n_range = if b < eris.nva {
                        0..eris.noa
                    } else {
                        eris.noa..nocc
                    };
                    let mut acc = g_blk[[r_idx, c_idx]];
                    let mbe_off = m * v3 + b * v2 + e * nvir;
                    let ovvv_row = &ovvv_s[mbe_off + f_start..mbe_off + f_end];
                    let t1_row = &t1_s[j * nvir + f_start..j * nvir + f_end];
                    for (&v_val, &t_val) in ovvv_row.iter().zip(t1_row.iter()) {
                        acc += v_val * t_val;
                    }
                    for n in n_range {
                        acc += eris.ooov[[m, n, j, e]] * t1[[n, b]];
                    }
                    w_blk[[r_idx, c_idx]] += acc;
                }
            }

            // Reverse h_blk = t_blk * w_blk - x_blk * g_blk
            let mut d_t_blk = Array2::<Real>::zeros((n_ia, n_me));
            let mut d_w_blk = Array2::<Real>::zeros((n_me, n_me));
            let mut d_x_blk = Array2::<Real>::zeros((n_ia, n_me));
            let mut d_g_blk = Array2::<Real>::zeros((n_me, n_me));

            gemm_view(1.0, d_h_blk.view(), w_blk.t(), 0.0, d_t_blk.view_mut())
                .map_err(|e| invalid(format!("UCCSD VJP d_t_blk GEMM: {e}")))?;
            gemm_view(1.0, t_blk.t(), d_h_blk.view(), 0.0, d_w_blk.view_mut())
                .map_err(|e| invalid(format!("UCCSD VJP d_w_blk h GEMM: {e}")))?;
            gemm_view(-1.0, d_h_blk.view(), g_blk.t(), 0.0, d_x_blk.view_mut())
                .map_err(|e| invalid(format!("UCCSD VJP d_x_blk GEMM: {e}")))?;
            gemm_view(-1.0, x_blk.t(), d_h_blk.view(), 0.0, d_g_blk.view_mut())
                .map_err(|e| invalid(format!("UCCSD VJP d_g_blk GEMM: {e}")))?;

            for (r_idx, &(m, e)) in me_list.iter().enumerate() {
                for (c_idx, &(j, b)) in me_list.iter().enumerate() {
                    let dw = d_w_blk[[r_idx, c_idx]];
                    d_g_blk[[r_idx, c_idx]] += dw;
                    if dw == 0.0 {
                        continue;
                    }
                    let (f_start, f_end) = if j < eris.noa {
                        (0, eris.nva)
                    } else {
                        (eris.nva, nvir)
                    };
                    let n_range = if b < eris.nva {
                        0..eris.noa
                    } else {
                        eris.noa..nocc
                    };
                    for f in f_start..f_end {
                        d_eris.d_ovvv[[m, b, e, f]] += dw * t1[[j, f]];
                        d_t1[[j, f]] += dw * eris.ovvv[[m, b, e, f]];
                    }
                    for n in n_range {
                        d_eris.d_ooov[[m, n, j, e]] += dw * t1[[n, b]];
                        d_t1[[n, b]] += dw * eris.ooov[[m, n, j, e]];
                    }
                }
            }

            // Reverse w_blk_init = -v_blk * u_blk
            let mut d_v_blk = Array2::<Real>::zeros((n_me, n_ia));
            let mut d_u_blk = Array2::<Real>::zeros((n_ia, n_me));
            gemm_view(-1.0, d_w_blk.view(), u_blk.t(), 0.0, d_v_blk.view_mut())
                .map_err(|e| invalid(format!("UCCSD VJP d_v_blk GEMM: {e}")))?;
            gemm_view(-1.0, v_blk.t(), d_w_blk.view(), 0.0, d_u_blk.view_mut())
                .map_err(|e| invalid(format!("UCCSD VJP d_u_blk GEMM: {e}")))?;

            for (r_idx, &(n, f)) in ia_list.iter().enumerate() {
                for (c_idx, &(m, e)) in me_list.iter().enumerate() {
                    let du = d_u_blk[[r_idx, c_idx]];
                    let dt = d_t_blk[[r_idx, c_idx]] - 0.5 * du;
                    let dx = d_x_blk[[r_idx, c_idx]] + du;
                    d_t2[[n, m, f, e]] += dt;
                    d_t1[[n, e]] += dx * t1[[m, f]];
                    d_t1[[m, f]] += dx * t1[[n, e]];
                }
            }
            for (r_idx, &(m, e)) in me_list.iter().enumerate() {
                for (c_idx, &(n, f)) in ia_list.iter().enumerate() {
                    d_eris.d_oovv[[m, n, e, f]] += d_v_blk[[r_idx, c_idx]];
                }
            }
            for (r_idx, &(m, e)) in me_list.iter().enumerate() {
                for (c_idx, &(j, b)) in me_list.iter().enumerate() {
                    d_eris.d_ovvo[[m, b, e, j]] += d_g_blk[[r_idx, c_idx]];
                }
            }
        } else {
            for (r_idx, &(n, f)) in ia_list.iter().enumerate() {
                for (c_idx, &(m, e)) in me_list.iter().enumerate() {
                    t_blk[[r_idx, c_idx]] = t2[[n, m, f, e]];
                }
            }
            gemm_view(0.5, v_blk.view(), t_blk.view(), 0.0, w_blk.view_mut())
                .map_err(|e| invalid(format!("UCCSD VJP W_mbej oovv GEMM: {e}")))?;
            w_blk += g_blk;

            let mut d_t_blk = Array2::<Real>::zeros((n_ia, n_me));
            let mut d_w_blk = Array2::<Real>::zeros((n_me, n_me));
            gemm_view(1.0, d_h_blk.view(), w_blk.t(), 0.0, d_t_blk.view_mut())
                .map_err(|e| invalid(format!("UCCSD VJP d_t_blk GEMM: {e}")))?;
            gemm_view(1.0, t_blk.t(), d_h_blk.view(), 0.0, d_w_blk.view_mut())
                .map_err(|e| invalid(format!("UCCSD VJP d_w_blk GEMM: {e}")))?;

            let mut d_v_blk = Array2::<Real>::zeros((n_me, n_ia));
            gemm_view(0.5, d_w_blk.view(), t_blk.t(), 0.0, d_v_blk.view_mut())
                .map_err(|e| invalid(format!("UCCSD VJP d_v_blk GEMM: {e}")))?;
            gemm_view(0.5, v_blk.t(), d_w_blk.view(), 1.0, d_t_blk.view_mut())
                .map_err(|e| invalid(format!("UCCSD VJP d_t_blk 2 GEMM: {e}")))?;

            for (r_idx, &(n, f)) in ia_list.iter().enumerate() {
                for (c_idx, &(m, e)) in me_list.iter().enumerate() {
                    d_t2[[n, m, f, e]] += d_t_blk[[r_idx, c_idx]];
                }
            }
            for (r_idx, &(m, e)) in me_list.iter().enumerate() {
                for (c_idx, &(n, f)) in ia_list.iter().enumerate() {
                    d_eris.d_oovv[[m, n, e, f]] += d_v_blk[[r_idx, c_idx]];
                }
            }
            for (r_idx, &(m, e)) in me_list.iter().enumerate() {
                for (c_idx, &(j, b)) in me_list.iter().enumerate() {
                    d_eris.d_ovvo[[m, b, e, j]] += d_w_blk[[r_idx, c_idx]];
                }
            }
        }
    }

    // Reverse f_be_mod and f_mj_mod
    let mut d_f_ae = d_f_be_mod.clone();
    let mut d_f_mi = d_f_mj_mod.clone();
    let mut d_f_me = Array2::<Real>::zeros((nocc, nvir));
    if has_t1 {
        for b in 0..nvir {
            for e in 0..nvir {
                if !is_same_spin_vir(eris, b, e) {
                    continue;
                }
                let df = d_f_be_mod[[b, e]];
                if df == 0.0 {
                    continue;
                }
                for m in 0..nocc {
                    d_t1[[m, b]] -= 0.5 * df * f_me[[m, e]];
                    d_f_me[[m, e]] -= 0.5 * df * t1[[m, b]];
                }
            }
        }
        for m in 0..nocc {
            for j in 0..nocc {
                if !is_same_spin_occ(eris, m, j) {
                    continue;
                }
                let df = d_f_mj_mod[[m, j]];
                if df == 0.0 {
                    continue;
                }
                for e in 0..nvir {
                    d_t1[[j, e]] += 0.5 * df * f_me[[m, e]];
                    d_f_me[[m, e]] += 0.5 * df * t1[[j, e]];
                }
            }
        }
    }

    // Reverse Eq. (1): t1new
    for i in 0..nocc {
        let si = (i < eris.noa) as usize;
        for a in 0..nvir {
            if !is_same_spin_ov(eris, i, a) {
                continue;
            }
            let dt1 = d_t1new[[i, a]];
            if dt1 == 0.0 {
                continue;
            }
            let sa = (a < eris.nva) as usize;
            let denom = mo_e_o[i] - mo_e_v[a];
            let d_r = dt1 / denom;
            let q = d_r * next_amps.t1[[i, a]];
            d_mo_e_o[i] -= q;
            d_mo_e_v[a] += q;

            d_eris.d_fock[[i, nocc + a]] += d_r;
            if has_t1 {
                for e in 0..nvir {
                    if is_same_spin_vir(eris, a, e) {
                        d_t1[[i, e]] += d_r * f_ae[[a, e]];
                        d_f_ae[[a, e]] += d_r * t1[[i, e]];
                    }
                }
                for m in 0..nocc {
                    if is_same_spin_occ(eris, m, i) {
                        d_t1[[m, a]] -= d_r * f_mi[[m, i]];
                        d_f_mi[[m, i]] -= d_r * t1[[m, a]];
                    }
                }
                for &(m, e) in &ph_sectors[0] {
                    d_t2[[i, m, a, e]] += d_r * f_me[[m, e]];
                    d_f_me[[m, e]] += d_r * t2[[i, m, a, e]];
                    d_t1[[m, e]] += d_r * eris.ovvo[[m, a, e, i]];
                    d_eris.d_ovvo[[m, a, e, i]] += d_r * t1[[m, e]];
                }
            } else {
                for &(m, e) in &ph_sectors[0] {
                    d_t2[[i, m, a, e]] += d_r * f_me[[m, e]];
                    d_f_me[[m, e]] += d_r * t2[[i, m, a, e]];
                }
            }
            for m in 0..nocc {
                let sm = (m < eris.noa) as usize;
                for &(e, f) in &vpairs[si + sm] {
                    d_t2[[i, m, e, f]] -= d_r * eris.ovvv[[m, a, e, f]];
                    d_eris.d_ovvv[[m, a, e, f]] -= d_r * t2[[i, m, e, f]];
                }
            }
            for e in 0..nvir {
                let se = (e < eris.nva) as usize;
                for &(m, n) in &opairs[sa + se] {
                    d_t2[[m, n, a, e]] -= d_r * eris.ooov[[m, n, i, e]];
                    d_eris.d_ooov[[m, n, i, e]] -= d_r * t2[[m, n, a, e]];
                }
            }
        }
    }

    // Reverse Eq. (4): f_mi
    let mut d_tau_tilde = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
    for m in 0..nocc {
        for i in 0..nocc {
            let df = d_f_mi[[m, i]];
            if df == 0.0 {
                continue;
            }
            d_eris.d_fock[[m, i]] += df;
            if m == i {
                d_mo_e_o[i] -= df;
            }
            if !is_same_spin_occ(eris, m, i) {
                continue;
            }
            let si = (i < eris.noa) as usize;
            if has_t1 {
                for e in 0..nvir {
                    if is_same_spin_ov(eris, i, e) {
                        d_t1[[i, e]] += 0.5 * df * fov[[m, e]];
                        d_eris.d_fock[[m, nocc + e]] += 0.5 * df * t1[[i, e]];
                    }
                }
                for &(n, e) in &ph_sectors[0] {
                    d_t1[[n, e]] += df * eris.ooov[[m, n, i, e]];
                    d_eris.d_ooov[[m, n, i, e]] += df * t1[[n, e]];
                }
            }
            for n in 0..nocc {
                if n == i || n == m {
                    continue;
                }
                let s_in = si + (n < eris.noa) as usize;
                for &(e, f) in &vpairs[s_in] {
                    if has_t1 {
                        d_tau_tilde[[i, n, e, f]] += df * eris.oovv[[m, n, e, f]];
                    } else {
                        d_t2[[i, n, e, f]] += df * eris.oovv[[m, n, e, f]];
                    }
                    d_eris.d_oovv[[m, n, e, f]] += df * tau_tilde_ref[[i, n, e, f]];
                }
            }
        }
    }

    // Reverse Eq. (3): f_ae
    for a in 0..nvir {
        let sa = (a < eris.nva) as usize;
        for e in 0..nvir {
            let df = d_f_ae[[a, e]];
            if df == 0.0 {
                continue;
            }
            d_eris.d_fock[[nocc + a, nocc + e]] += df;
            if a == e {
                d_mo_e_v[a] -= df;
            }
            if !is_same_spin_vir(eris, a, e) {
                continue;
            }
            if has_t1 {
                for m in 0..nocc {
                    if is_same_spin_ov(eris, m, e) {
                        d_eris.d_fock[[m, nocc + e]] -= 0.5 * df * t1[[m, a]];
                        d_t1[[m, a]] -= 0.5 * df * fov[[m, e]];
                    }
                }
                for &(m, f) in &ph_sectors[0] {
                    d_t1[[m, f]] += df * eris.ovvv[[m, a, f, e]];
                    d_eris.d_ovvv[[m, a, f, e]] += df * t1[[m, f]];
                }
            }
            for f in 0..nvir {
                let s_af = sa + (f < eris.nva) as usize;
                for &(m, n) in &opairs[s_af] {
                    if has_t1 {
                        d_tau_tilde[[m, n, a, f]] -= df * eris.oovv[[m, n, e, f]];
                    } else {
                        d_t2[[m, n, a, f]] -= df * eris.oovv[[m, n, e, f]];
                    }
                    d_eris.d_oovv[[m, n, e, f]] -= df * tau_tilde_ref[[m, n, a, f]];
                }
            }
        }
    }

    // Reverse Eq. (5): f_me
    for m in 0..nocc {
        for e in 0..nvir {
            let df = d_f_me[[m, e]];
            if df == 0.0 {
                continue;
            }
            d_eris.d_fock[[m, nocc + e]] += df;
            if has_t1 && is_same_spin_ov(eris, m, e) {
                for &(n, f) in &ph_sectors[0] {
                    d_t1[[n, f]] += df * eris.oovv[[m, n, e, f]];
                    d_eris.d_oovv[[m, n, e, f]] += df * t1[[n, f]];
                }
            }
        }
    }

    // Reverse tau_tilde
    if has_t1 {
        for s in 0..3 {
            for &(i, j) in &opairs[s] {
                for &(a, b) in &vpairs[s] {
                    let d_val = d_tau_tilde[[i, j, a, b]]
                        - d_tau_tilde[[j, i, a, b]]
                        - d_tau_tilde[[i, j, b, a]]
                        + d_tau_tilde[[j, i, b, a]];
                    if d_val == 0.0 {
                        continue;
                    }
                    d_t2[[i, j, a, b]] += d_val;
                    let hd = 0.5 * d_val;
                    d_t1[[i, a]] += hd * t1[[j, b]];
                    d_t1[[j, b]] += hd * t1[[i, a]];
                    d_t1[[i, b]] -= hd * t1[[j, a]];
                    d_t1[[j, a]] -= hd * t1[[i, b]];
                }
            }
        }
    }

    for i in 0..nocc {
        d_eris.d_mo_energy[i] += d_mo_e_o[i];
    }
    for a in 0..nvir {
        d_eris.d_mo_energy[nocc + a] += d_mo_e_v[a];
    }

    Ok(UccsdAmplitudes {
        t1: d_t1,
        t2: d_t2,
    })
}

/// Exact reverse-mode VJP of `uccsd_t(eris, amps)` (`uccsd.rs:1486-1675`).
fn uccsd_t_vjp(
    eris: &UccsdEris,
    amps: &UccsdAmplitudes,
    d_et: Real,
    d_amps: &mut UccsdAmplitudes,
    d_eris: &mut UccsdEriAdjoints,
) {
    let nocc = eris.nocc;
    let nvir = eris.nvir;
    if d_et == 0.0 || nocc < 3 || nvir < 3 {
        return;
    }
    let t1_s = amps.t1.as_slice().expect("contiguous t1");
    let t2_s = amps.t2.as_slice().expect("contiguous t2");
    let ovvv_s = eris.ovvv.as_slice().expect("contiguous ovvv");
    let ooov_s = eris.ooov.as_slice().expect("contiguous ooov");
    let oovv_s = eris.oovv.as_slice().expect("contiguous oovv");
    let fov = eris.fock.slice(ndarray::s![0..nocc, nocc..nocc + nvir]);
    let e_occ: Vec<Real> = (0..nocc).map(|i| eris.mo_energy[i]).collect();
    let e_vir: Vec<Real> = (0..nvir).map(|a| eris.mo_energy[nocc + a]).collect();

    let v2 = nvir * nvir;
    let npair_v = nvir * (nvir - 1) / 2;
    let mut p_buf = vec![0.0; nvir * npair_v];
    let mut d_p_buf = vec![0.0; nvir * npair_v];

    let mut vpairs_by_spin: [Vec<(usize, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for b in 1..nvir {
        let sb = (b < eris.nva) as usize;
        for c in 0..b {
            let sc = (c < eris.nva) as usize;
            vpairs_by_spin[sb + sc].push((b, c));
        }
    }
    let mut pair_idx = vec![0usize; v2];
    let mut spin_pair_range: [std::ops::Range<usize>; 3] = [0..0, 0..0, 0..0];
    let mut ordered_vpairs = Vec::with_capacity(npair_v);
    for s in 0..3 {
        let start = ordered_vpairs.len();
        for &(b, c) in &vpairs_by_spin[s] {
            let idx = ordered_vpairs.len();
            pair_idx[b * nvir + c] = idx;
            ordered_vpairs.push((b, c));
        }
        spin_pair_range[s] = start..ordered_vpairs.len();
    }

    let mut ovvv_pack = vec![0.0; nocc * nvir * npair_v];
    for pe in 0..(nocc * nvir) {
        let src = &ovvv_s[pe * v2..(pe + 1) * v2];
        let dst = &mut ovvv_pack[pe * npair_v..(pe + 1) * npair_v];
        for (idx, &(b, c)) in ordered_vpairs.iter().enumerate() {
            dst[idx] = src[b * nvir + c];
        }
    }
    let mut t2_pack = vec![0.0; nocc * nocc * npair_v];
    for pm in 0..(nocc * nocc) {
        let src = &t2_s[pm * v2..(pm + 1) * v2];
        let dst = &mut t2_pack[pm * npair_v..(pm + 1) * npair_v];
        for (idx, &(b, c)) in ordered_vpairs.iter().enumerate() {
            dst[idx] = src[b * nvir + c];
        }
    }
    let mut d_ovvv_pack = vec![0.0; nocc * nvir * npair_v];
    let mut d_t2_pack = vec![0.0; nocc * nocc * npair_v];

    let mut vtriples_by_spin: [Vec<(usize, usize, usize, usize, usize, usize)>; 4] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for a in 2..nvir {
        let sa = (a < eris.nva) as usize;
        for b in 1..a {
            let sab = sa + (b < eris.nva) as usize;
            let ab_idx = pair_idx[a * nvir + b];
            for c in 0..b {
                let s_abc = sab + (c < eris.nva) as usize;
                let bc_idx = pair_idx[b * nvir + c];
                let ac_idx = pair_idx[a * nvir + c];
                vtriples_by_spin[s_abc].push((a, b, c, bc_idx, ac_idx, ab_idx));
            }
        }
    }

    let d_term = |i: usize, j: usize, k: usize, a: usize, b: usize, c: usize| -> Real {
        let jk_bc = ((j * nocc + k) * nvir + b) * nvir + c;
        let ia = i * nvir + a;
        t1_s[ia] * oovv_s[jk_bc] + fov[[i, a]] * t2_s[jk_bc]
    };

    for i in 2..nocc {
        let si = (i < eris.noa) as usize;
        for j in 1..i {
            let sij = si + (j < eris.noa) as usize;
            for k in 0..j {
                let s_ijk = sij + (k < eris.noa) as usize;
                if vtriples_by_spin[s_ijk].is_empty() {
                    continue;
                }
                let e_ijk = e_occ[i] + e_occ[j] + e_occ[k];

                let v_ranges = [eris.nva..nvir, 0..eris.nva];
                let o_ranges = [eris.noa..nocc, 0..eris.noa];
                for sa in [0usize, 1usize] {
                    if s_ijk < sa || s_ijk - sa > 2 {
                        continue;
                    }
                    let s_bc = s_ijk - sa;
                    let range = &spin_pair_range[s_bc];
                    if range.is_empty() {
                        continue;
                    }
                    for a in v_ranges[sa].clone() {
                        p_buf[a * npair_v + range.start..a * npair_v + range.end].fill(0.0);
                        d_p_buf[a * npair_v + range.start..a * npair_v + range.end].fill(0.0);
                    }
                }

                for (p, q, r, sign) in [(i, j, k, -1.0), (j, i, k, 1.0), (k, j, i, 1.0)] {
                    let sp = (p < eris.noa) as usize;
                    let qr_off = (q * nocc + r) * v2;
                    let qr_ooov_off = (q * nocc + r) * nocc * nvir;
                    for sa in [0usize, 1usize] {
                        if s_ijk < sa || s_ijk - sa > 2 {
                            continue;
                        }
                        let s_bc = s_ijk - sa;
                        if s_bc < sp || s_bc - sp > 1 {
                            continue;
                        }
                        let se = s_bc - sp;
                        let sm = s_bc - sp;
                        let range = &spin_pair_range[s_bc];
                        if range.is_empty() {
                            continue;
                        }
                        for a in v_ranges[sa].clone() {
                            let a_buf = &mut p_buf[a * npair_v..(a + 1) * npair_v];
                            let a_slice = &mut a_buf[range.start..range.end];
                            let qra_off = qr_off + a * nvir;
                            for e in v_ranges[se].clone() {
                                let t_val = sign * t2_s[qra_off + e];
                                if t_val == 0.0 {
                                    continue;
                                }
                                let pe_base = (p * nvir + e) * npair_v;
                                let v_slice = &ovvv_pack[pe_base + range.start..pe_base + range.end];
                                for (dst, &v) in a_slice.iter_mut().zip(v_slice.iter()) {
                                    *dst += t_val * v;
                                }
                            }
                        }
                        for m in o_ranges[sm].clone() {
                            let pm_base = (p * nocc + m) * npair_v;
                            let t_slice = &t2_pack[pm_base + range.start..pm_base + range.end];
                            let qrm_off = qr_ooov_off + m * nvir;
                            for a in v_ranges[sa].clone() {
                                let g_val = sign * ooov_s[qrm_off + a];
                                if g_val == 0.0 {
                                    continue;
                                }
                                let a_buf = &mut p_buf[a * npair_v..(a + 1) * npair_v];
                                let a_slice = &mut a_buf[range.start..range.end];
                                for (dst, &v) in a_slice.iter_mut().zip(t_slice.iter()) {
                                    *dst += g_val * v;
                                }
                            }
                        }
                    }
                }

                let mut add_d_term_vjp =
                    |p: usize, q: usize, r: usize, x: usize, y: usize, z: usize, weight: Real| {
                        d_amps.t1[[p, x]] += weight * eris.oovv[[q, r, y, z]];
                        d_eris.d_oovv[[q, r, y, z]] += weight * amps.t1[[p, x]];
                        d_eris.d_fock[[p, nocc + x]] += weight * amps.t2[[q, r, y, z]];
                        d_amps.t2[[q, r, y, z]] += weight * fov[[p, x]];
                    };

                for &(a, b, c, bc_idx, ac_idx, ab_idx) in &vtriples_by_spin[s_ijk] {
                    let w = p_buf[a * npair_v + bc_idx]
                        - p_buf[b * npair_v + ac_idx]
                        + p_buf[c * npair_v + ab_idx];

                    let d_i_abc = d_term(i, j, k, a, b, c)
                        - d_term(j, i, k, a, b, c)
                        - d_term(k, j, i, a, b, c);
                    let d_i_bac = d_term(i, j, k, b, a, c)
                        - d_term(j, i, k, b, a, c)
                        - d_term(k, j, i, b, a, c);
                    let d_i_cba = d_term(i, j, k, c, b, a)
                        - d_term(j, i, k, c, b, a)
                        - d_term(k, j, i, c, b, a);
                    let v = w + (d_i_abc - d_i_bac - d_i_cba);

                    let denom = e_ijk - (e_vir[a] + e_vir[b] + e_vir[c]);
                    let d_val = d_et / denom;
                    let d_w = d_val * (v + w);
                    let d_disc = d_val * w;
                    let d_denom = -d_et * (w * v) / (denom * denom);

                    d_eris.d_mo_energy[i] += d_denom;
                    d_eris.d_mo_energy[j] += d_denom;
                    d_eris.d_mo_energy[k] += d_denom;
                    d_eris.d_mo_energy[nocc + a] -= d_denom;
                    d_eris.d_mo_energy[nocc + b] -= d_denom;
                    d_eris.d_mo_energy[nocc + c] -= d_denom;

                    d_p_buf[a * npair_v + bc_idx] += d_w;
                    d_p_buf[b * npair_v + ac_idx] -= d_w;
                    d_p_buf[c * npair_v + ab_idx] += d_w;

                    add_d_term_vjp(i, j, k, a, b, c, d_disc);
                    add_d_term_vjp(j, i, k, a, b, c, -d_disc);
                    add_d_term_vjp(k, j, i, a, b, c, -d_disc);

                    add_d_term_vjp(i, j, k, b, a, c, -d_disc);
                    add_d_term_vjp(j, i, k, b, a, c, d_disc);
                    add_d_term_vjp(k, j, i, b, a, c, d_disc);

                    add_d_term_vjp(i, j, k, c, b, a, -d_disc);
                    add_d_term_vjp(j, i, k, c, b, a, d_disc);
                    add_d_term_vjp(k, j, i, c, b, a, d_disc);
                }

                // Reverse p_buf accumulation
                for (p, q, r, sign) in [(i, j, k, -1.0), (j, i, k, 1.0), (k, j, i, 1.0)] {
                    let sp = (p < eris.noa) as usize;
                    let qr_off = (q * nocc + r) * v2;
                    let qr_ooov_off = (q * nocc + r) * nocc * nvir;
                    for sa in [0usize, 1usize] {
                        if s_ijk < sa || s_ijk - sa > 2 {
                            continue;
                        }
                        let s_bc = s_ijk - sa;
                        if s_bc < sp || s_bc - sp > 1 {
                            continue;
                        }
                        let se = s_bc - sp;
                        let sm = s_bc - sp;
                        let range = &spin_pair_range[s_bc];
                        if range.is_empty() {
                            continue;
                        }
                        for a in v_ranges[sa].clone() {
                            let dp_slice =
                                &d_p_buf[a * npair_v + range.start..a * npair_v + range.end];
                            let qra_off = qr_off + a * nvir;
                            for e in v_ranges[se].clone() {
                                let pe_base = (p * nvir + e) * npair_v;
                                let v_slice =
                                    &ovvv_pack[pe_base + range.start..pe_base + range.end];
                                let mut dot = 0.0;
                                for (&dp, &v) in dp_slice.iter().zip(v_slice.iter()) {
                                    dot += dp * v;
                                }
                                d_amps.t2[[q, r, a, e]] += sign * dot;
                                let t_val = sign * t2_s[qra_off + e];
                                if t_val != 0.0 {
                                    let dv_slice = &mut d_ovvv_pack
                                        [pe_base + range.start..pe_base + range.end];
                                    for (dv, &dp) in dv_slice.iter_mut().zip(dp_slice.iter()) {
                                        *dv += t_val * dp;
                                    }
                                }
                            }
                        }
                        for m in o_ranges[sm].clone() {
                            let pm_base = (p * nocc + m) * npair_v;
                            let t_slice = &t2_pack[pm_base + range.start..pm_base + range.end];
                            let qrm_off = qr_ooov_off + m * nvir;
                            for a in v_ranges[sa].clone() {
                                let dp_slice =
                                    &d_p_buf[a * npair_v + range.start..a * npair_v + range.end];
                                let mut dot = 0.0;
                                for (&dp, &tv) in dp_slice.iter().zip(t_slice.iter()) {
                                    dot += dp * tv;
                                }
                                d_eris.d_ooov[[q, r, m, a]] += sign * dot;
                                let g_val = sign * ooov_s[qrm_off + a];
                                if g_val != 0.0 {
                                    let dt_slice =
                                        &mut d_t2_pack[pm_base + range.start..pm_base + range.end];
                                    for (dt, &dp) in dt_slice.iter_mut().zip(dp_slice.iter()) {
                                        *dt += g_val * dp;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Unpack d_ovvv_pack and d_t2_pack
    for p in 0..nocc {
        for e in 0..nvir {
            let pe = p * nvir + e;
            let src = &d_ovvv_pack[pe * npair_v..(pe + 1) * npair_v];
            for (idx, &(b, c)) in ordered_vpairs.iter().enumerate() {
                d_eris.d_ovvv[[p, e, b, c]] += src[idx];
            }
        }
        for m in 0..nocc {
            let pm = p * nocc + m;
            let src = &d_t2_pack[pm * npair_v..(pm + 1) * npair_v];
            for (idx, &(b, c)) in ordered_vpairs.iter().enumerate() {
                d_amps.t2[[p, m, b, c]] += src[idx];
            }
        }
    }
}

/// Exact reverse-mode VJP of `UccsdEris::from_uhf_spatial_pairs` (`uccsd.rs:317-546`).
#[allow(clippy::too_many_arguments)]
fn from_uhf_spatial_pairs_vjp(
    d_eris: &UccsdEriAdjoints,
    noa: usize,
    nva: usize,
    nob: usize,
    nvb: usize,
    d_fock_a: &mut Array2<Real>,
    d_fock_b: &mut Array2<Real>,
    d_eri_aa: &mut Array2<Real>,
    d_eri_ab: &mut Array2<Real>,
    d_eri_bb: &mut Array2<Real>,
) {
    let ma = noa + nva;
    let mb = nob + nvb;
    let mp_a = ma * (ma + 1) / 2;
    let mp_b = mb * (mb + 1) / 2;
    let nocc = noa + nob;
    let nvir = nva + nvb;
    let nmo = nocc + nvir;

    let mut d_fock = d_eris.d_fock.clone();
    for p in 0..nmo {
        d_fock[[p, p]] += d_eris.d_mo_energy[p];
    }

    for i in 0..noa {
        for j in 0..noa {
            d_fock_a[[i, j]] += d_fock[[i, j]];
        }
        for a in 0..nva {
            d_fock_a[[i, noa + a]] += d_fock[[i, nocc + a]];
            d_fock_a[[noa + a, i]] += d_fock[[nocc + a, i]];
        }
    }
    for a in 0..nva {
        for b in 0..nva {
            d_fock_a[[noa + a, noa + b]] += d_fock[[nocc + a, nocc + b]];
        }
    }
    for i in 0..nob {
        for j in 0..nob {
            d_fock_b[[i, j]] += d_fock[[noa + i, noa + j]];
        }
        for a in 0..nvb {
            d_fock_b[[i, nob + a]] += d_fock[[noa + i, nocc + nva + a]];
            d_fock_b[[nob + a, i]] += d_fock[[nocc + nva + a, noa + i]];
        }
    }
    for a in 0..nvb {
        for b in 0..nvb {
            d_fock_b[[nob + a, nob + b]] += d_fock[[nocc + nva + a, nocc + nva + b]];
        }
    }

    let mut occ_col = Vec::with_capacity(nocc);
    let mut occ_spin = Vec::with_capacity(nocc);
    for i in 0..noa {
        occ_col.push(i);
        occ_spin.push(0u8);
    }
    for i in 0..nob {
        occ_col.push(i);
        occ_spin.push(1u8);
    }

    let mut vir_col = Vec::with_capacity(nvir);
    let mut vir_spin = Vec::with_capacity(nvir);
    for a in 0..nva {
        vir_col.push(noa + a);
        vir_spin.push(0u8);
    }
    for a in 0..nvb {
        vir_col.push(nob + a);
        vir_spin.push(1u8);
    }

    let aa_s = d_eri_aa.as_slice_mut().expect("contiguous d_eri_aa");
    let ab_s = d_eri_ab.as_slice_mut().expect("contiguous d_eri_ab");
    let bb_s = d_eri_bb.as_slice_mut().expect("contiguous d_eri_bb");
    let mut add_coulomb_vjp =
        |p: usize, sp: u8, r: usize, q: usize, sq: u8, s: usize, dv: Real| {
            let pr = sym_pair_idx(p, r);
            let qs = sym_pair_idx(q, s);
            match (sp, sq) {
                (0, 0) => aa_s[pr * mp_a + qs] += dv,
                (0, 1) => ab_s[pr * mp_b + qs] += dv,
                (1, 0) => ab_s[qs * mp_b + pr] += dv,
                _ => bb_s[pr * mp_b + qs] += dv,
            }
        };
    let mut add_antisym_vjp = |c_p: usize,
                               s_p: u8,
                               c_q: usize,
                               s_q: u8,
                               c_r: usize,
                               s_r: u8,
                               c_s: usize,
                               s_s: u8,
                               dv: Real| {
        if dv == 0.0 {
            return;
        }
        if s_p == s_r && s_q == s_s {
            add_coulomb_vjp(c_p, s_p, c_r, c_q, s_q, c_s, dv);
        }
        if s_p == s_s && s_q == s_r {
            add_coulomb_vjp(c_p, s_p, c_s, c_q, s_q, c_r, -dv);
        }
    };

    for m in 1..nocc {
        let (cm, sm) = (occ_col[m], occ_spin[m]);
        for n in 0..m {
            let (cn, sn) = (occ_col[n], occ_spin[n]);
            let s_mn = sm + sn;
            for i in 1..nocc {
                let (ci, si) = (occ_col[i], occ_spin[i]);
                for j in 0..i {
                    if s_mn == si + occ_spin[j] {
                        let dv = d_eris.d_oooo[[m, n, i, j]]
                            - d_eris.d_oooo[[n, m, i, j]]
                            - d_eris.d_oooo[[m, n, j, i]]
                            + d_eris.d_oooo[[n, m, j, i]];
                        add_antisym_vjp(cm, sm, cn, sn, ci, si, occ_col[j], occ_spin[j], dv);
                    }
                }
            }
            for i in 0..nocc {
                let (ci, si) = (occ_col[i], occ_spin[i]);
                for e in 0..nvir {
                    if s_mn == si + vir_spin[e] {
                        let dv = d_eris.d_ooov[[m, n, i, e]] - d_eris.d_ooov[[n, m, i, e]];
                        add_antisym_vjp(cm, sm, cn, sn, ci, si, vir_col[e], vir_spin[e], dv);
                    }
                }
            }
            for e in 1..nvir {
                let (ce, se) = (vir_col[e], vir_spin[e]);
                for f in 0..e {
                    if s_mn == se + vir_spin[f] {
                        let dv = d_eris.d_oovv[[m, n, e, f]]
                            - d_eris.d_oovv[[n, m, e, f]]
                            - d_eris.d_oovv[[m, n, f, e]]
                            + d_eris.d_oovv[[n, m, f, e]];
                        add_antisym_vjp(cm, sm, cn, sn, ce, se, vir_col[f], vir_spin[f], dv);
                    }
                }
            }
        }
    }
    for m in 0..nocc {
        let (cm, sm) = (occ_col[m], occ_spin[m]);
        for b in 0..nvir {
            let (cb, sb) = (vir_col[b], vir_spin[b]);
            let s_mb = sm + sb;
            for e in 0..nvir {
                let (ce, se) = (vir_col[e], vir_spin[e]);
                for j in 0..nocc {
                    if s_mb == se + occ_spin[j] {
                        let dv = d_eris.d_ovvo[[m, b, e, j]];
                        add_antisym_vjp(cm, sm, cb, sb, ce, se, occ_col[j], occ_spin[j], dv);
                    }
                }
            }
            for e in 1..nvir {
                let (ce, se) = (vir_col[e], vir_spin[e]);
                for f in 0..e {
                    if s_mb == se + vir_spin[f] {
                        let dv = d_eris.d_ovvv[[m, b, e, f]] - d_eris.d_ovvv[[m, b, f, e]];
                        add_antisym_vjp(cm, sm, cb, sb, ce, se, vir_col[f], vir_spin[f], dv);
                    }
                }
            }
        }
    }
    for a in 1..nvir {
        let (ca, sa) = (vir_col[a], vir_spin[a]);
        for b in 0..a {
            let (cb, sb) = (vir_col[b], vir_spin[b]);
            let s_ab = sa + sb;
            for e in 1..=a {
                let (ce, se) = (vir_col[e], vir_spin[e]);
                let f_end = if e == a { b + 1 } else { e };
                for f in 0..f_end {
                    if s_ab == se + vir_spin[f] {
                        let mut dv = d_eris.d_vvvv[[a, b, e, f]]
                            - d_eris.d_vvvv[[b, a, e, f]]
                            - d_eris.d_vvvv[[a, b, f, e]]
                            + d_eris.d_vvvv[[b, a, f, e]];
                        if (a, b) != (e, f) {
                            dv += d_eris.d_vvvv[[e, f, a, b]]
                                - d_eris.d_vvvv[[f, e, a, b]]
                                - d_eris.d_vvvv[[e, f, b, a]]
                                + d_eris.d_vvvv[[f, e, b, a]];
                        }
                        add_antisym_vjp(ca, sa, cb, sb, ce, se, vir_col[f], vir_spin[f], dv);
                    }
                }
            }
        }
    }
}

/// Run the exact `Uccsd::kernel_with_t` forward pass (`max_cycles`, `iterative_damping`,
/// `level_shift`, `diis`) from UHF spatial inputs `(fock_a, fock_b, eri_aa, eri_ab, eri_bb)`
/// and differentiate the open-shell `de_cc` functional in reverse mode through all unrolled
/// amplitude updates, DIIS extrapolations, `(T)` triples, and spin-orbital ERI assembly.
#[allow(clippy::too_many_arguments)]
pub fn ucc_adjoints_unrolled(
    fock_a: &Array2<Real>,
    fock_b: &Array2<Real>,
    eri_aa: &Array2<Real>,
    eri_ab: &Array2<Real>,
    eri_bb: &Array2<Real>,
    part: UccPartition,
    options: RccsdOptions,
    e_hf: Real,
    w: CcModelWeights,
) -> Result<(UccsdResult, UccsdEris, UccAdjoints)> {
    let noa = part.noa;
    let nva = part.nva();
    let nob = part.nob;
    let nvb = part.nvb();
    let eris = UccsdEris::from_uhf_spatial_pairs(
        fock_a, fock_b, eri_aa, eri_ab, eri_bb, noa, nva, nob, nvb, e_hf,
    )?;
    let solver = Uccsd::new(eris, options);
    let eris = &solver.eris;
    let nocc = eris.nocc;
    let nvir = eris.nvir;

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

    let plan = build_sector_plan(eris);
    let max_cycles = if solver.options.mbpt2 || nocc == 0 || nvir == 0 {
        0
    } else {
        solver.options.max_cycles
    };

    let mut t_in_hist: Vec<UccsdAmplitudes> = Vec::with_capacity(max_cycles);
    let mut u_out_hist: Vec<UccsdAmplitudes> = Vec::with_capacity(max_cycles);
    let mut vec_damped_hist: Vec<Vec<Real>> = Vec::with_capacity(max_cycles);
    let mut vec_err_hist: Vec<Vec<Real>> = Vec::with_capacity(max_cycles);
    let mut diis_records: Vec<DiisStepRecord> = Vec::with_capacity(max_cycles);

    for istep in 0..max_cycles {
        t_in_hist.push(amps.clone());
        let next_u = solver.update_amps(&amps)?;
        u_out_hist.push(next_u.clone());
        let vec_old = solver.amplitudes_to_vector(&amps);
        let mut vec_new = solver.amplitudes_to_vector(&next_u);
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
                "UCCSD iteration produced non-finite energy or amplitude norm",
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

    let e_corr = eold;
    let sum_sq: Real = amps.t1.iter().map(|&x| x * x).sum();
    let t1_diag = if nocc > 0 {
        (sum_sq / ((2 * nocc) as Real)).sqrt()
    } else {
        0.0
    };
    let e_t = if solver.options.mbpt2 {
        0.0
    } else {
        uccsd_t(eris, &amps)?
    };
    let res = UccsdResult {
        converged: if solver.options.mbpt2 || nocc == 0 || nvir == 0 {
            true
        } else {
            converged
        },
        cycles,
        e_hf: eris.e_hf,
        e_mp2,
        e_corr,
        e_tot: eris.e_hf + e_corr,
        e_t: Some(e_t),
        amplitudes: amps,
        norm_t: if max_cycles == 0 { 0.0 } else { norm_t },
        energy_delta: if max_cycles == 0 { 0.0 } else { energy_delta },
        t1_diagnostic: t1_diag,
    };

    // Forward open-shell model terms (wb97mv.rs:6158-6244)
    let t = &res.amplitudes;
    let nvp_a = part.nvp_a;
    let nvp_b = part.nvp_b;
    let vp_indices: Vec<usize> = (0..nvp_a).chain(nva..nva + nvp_b).collect();

    let mut e_pp = 0.0;
    let mut e_mp2_pp = 0.0;
    for i in 0..nocc {
        for j in 0..nocc {
            let e_ij = eris.mo_energy[i] + eris.mo_energy[j];
            for &a in &vp_indices {
                for &b in &vp_indices {
                    let tau = t.t2[[i, j, a, b]] + t.t1[[i, a]] * t.t1[[j, b]]
                        - t.t1[[i, b]] * t.t1[[j, a]];
                    let v = eris.oovv[[i, j, a, b]];
                    e_pp += 0.25 * tau * v;
                    let denom = e_ij - eris.mo_energy[nocc + a] - eris.mo_energy[nocc + b];
                    e_mp2_pp += 0.25 * (v * v) / denom;
                }
            }
        }
    }

    let mut sum_t2_sq_ab = 0.0_f64;
    for i in 0..noa {
        for j in 0..nob {
            let jb = noa + j;
            for a in 0..nvp_a {
                for b in 0..nvp_b {
                    let bv = nva + b;
                    let v = t.t2[[i, jb, a, bv]];
                    sum_t2_sq_ab += v * v;
                }
            }
        }
    }
    let mut e_stretch_pp = 0.0;
    let mut stretch_factor = 0.0;
    let mut tau_rms_ab = 0.0;
    let mut c_ab = 0.0;
    if part.n_unpaired_sub <= 1 && nob >= 2 {
        let n_pair_ch = (nob * nvp_a).max(1) as f64;
        tau_rms_ab = (sum_t2_sq_ab / n_pair_ch).sqrt();
        if tau_rms_ab > 0.0565 {
            c_ab = 7.40 / (1.0 + 0.028 * (nvp_a.saturating_sub(1) as f64));
            stretch_factor += (tau_rms_ab - 0.0565) * c_ab;
            e_stretch_pp += (tau_rms_ab - 0.0565) * (c_ab * e_pp);
        }
    }

    let mut sum_t2_sq_bb = 0.0_f64;
    let mut tau_bb = 0.0;
    if part.n_unpaired_sub >= 2 {
        for i in 0..nob {
            let io = noa + i;
            for j in (i + 1)..nob {
                let jo = noa + j;
                for a in 0..nvp_b {
                    let av = nva + a;
                    for b in (a + 1)..nvp_b {
                        let bv = nva + b;
                        let v = t.t2[[io, jo, av, bv]];
                        sum_t2_sq_bb += v * v;
                    }
                }
            }
        }
        tau_bb = sum_t2_sq_bb.sqrt();
        if tau_bb > 0.128 {
            stretch_factor += (tau_bb - 0.128) * 3.21;
            e_stretch_pp += (tau_bb - 0.128) * (3.21 * e_pp);
        }
    }

    let de_ho_pp = e_pp - e_mp2_pp;
    let de_ho_ext = (e_corr - e_mp2) - de_ho_pp;
    let mut e_self_int = 0.0;
    if noa == 1 && nob == 0 && nvp_a >= 1 {
        let j00 = eri_aa[[0, 0]];
        e_self_int = -0.195 * (0.6710 - j00).max(0.0);
    } else if noa == 2 && nob == 1 && nvp_a >= 1 {
        let j_somo = eri_aa[[2, 2]];
        e_self_int = 0.032 * (0.6250 - j_somo).max(0.0);
    }
    let total =
        w.w_pp * de_ho_pp + w.w_ext * de_ho_ext + w.w_t * e_t + w.w_stretch * e_stretch_pp
            + e_self_int;
    let terms = UccEnergyTerms {
        e_mp2,
        e_corr,
        e_t,
        e_pp,
        e_mp2_pp,
        e_stretch_pp,
        de_ho_pp,
        de_ho_ext,
        e_self_int,
        total,
    };

    // Terminal derivatives wrt (e_corr, e_mp2, e_t, e_pp, e_mp2_pp, t1, t2, eris)
    let d_e_corr = w.w_ext;
    let d_e_mp2 = -w.w_ext;
    let d_e_t = if solver.options.mbpt2 { 0.0 } else { w.w_t };
    let d_e_pp = (w.w_pp - w.w_ext) + w.w_stretch * stretch_factor;
    let d_e_mp2_pp = -(w.w_pp - w.w_ext);

    let mut bar_amps = UccsdAmplitudes {
        t1: Array2::zeros((nocc, nvir)),
        t2: Array4::zeros((nocc, nocc, nvir, nvir)),
    };
    let mut d_eris = UccsdEriAdjoints::zeros(nocc, nvir);

    // 1. Stretch amplitude derivatives
    if part.n_unpaired_sub <= 1 && nob >= 2 && tau_rms_ab > 0.0565 {
        let n_pair_ch = (nob * nvp_a).max(1) as f64;
        let d_tau_rms = w.w_stretch * c_ab * e_pp;
        let scale = d_tau_rms / (n_pair_ch * tau_rms_ab);
        for i in 0..noa {
            for j in 0..nob {
                let jb = noa + j;
                for a in 0..nvp_a {
                    for b in 0..nvp_b {
                        let bv = nva + b;
                        bar_amps.t2[[i, jb, a, bv]] += scale * t.t2[[i, jb, a, bv]];
                    }
                }
            }
        }
    }
    if part.n_unpaired_sub >= 2 && tau_bb > 0.128 {
        let d_tau_bb = w.w_stretch * 3.21 * e_pp;
        let scale = d_tau_bb / tau_bb;
        for i in 0..nob {
            let io = noa + i;
            for j in (i + 1)..nob {
                let jo = noa + j;
                for a in 0..nvp_b {
                    let av = nva + a;
                    for b in (a + 1)..nvp_b {
                        let bv = nva + b;
                        bar_amps.t2[[io, jo, av, bv]] += scale * t.t2[[io, jo, av, bv]];
                    }
                }
            }
        }
    }

    // 2. e_pp and e_mp2_pp derivatives
    for i in 0..nocc {
        for j in 0..nocc {
            let e_ij = eris.mo_energy[i] + eris.mo_energy[j];
            for &a in &vp_indices {
                for &b in &vp_indices {
                    let tau = t.t2[[i, j, a, b]] + t.t1[[i, a]] * t.t1[[j, b]]
                        - t.t1[[i, b]] * t.t1[[j, a]];
                    let v = eris.oovv[[i, j, a, b]];
                    let w_v = 0.25 * d_e_pp * v;
                    bar_amps.t2[[i, j, a, b]] += w_v;
                    bar_amps.t1[[i, a]] += w_v * t.t1[[j, b]];
                    bar_amps.t1[[j, b]] += w_v * t.t1[[i, a]];
                    bar_amps.t1[[i, b]] -= w_v * t.t1[[j, a]];
                    bar_amps.t1[[j, a]] -= w_v * t.t1[[i, b]];
                    d_eris.d_oovv[[i, j, a, b]] += 0.25 * d_e_pp * tau;

                    let denom = e_ij - eris.mo_energy[nocc + a] - eris.mo_energy[nocc + b];
                    let d_mp2_val = 0.25 * d_e_mp2_pp / denom;
                    d_eris.d_oovv[[i, j, a, b]] += d_mp2_val * 2.0 * v;
                    let d_denom = -d_mp2_val * (v * v) / denom;
                    d_eris.d_mo_energy[i] += d_denom;
                    d_eris.d_mo_energy[j] += d_denom;
                    d_eris.d_mo_energy[nocc + a] -= d_denom;
                    d_eris.d_mo_energy[nocc + b] -= d_denom;
                }
            }
        }
    }

    // 3. e_corr = solver.energy(&t) derivatives (uccsd.rs:821-852)
    for i in 0..nocc {
        for a in 0..nvir {
            if is_same_spin_ov(eris, i, a) {
                d_eris.d_fock[[i, nocc + a]] += d_e_corr * t.t1[[i, a]];
                bar_amps.t1[[i, a]] += d_e_corr * eris.fock[[i, nocc + a]];
            }
        }
    }
    for i in 1..nocc {
        let si = (i < eris.noa) as u8;
        for j in 0..i {
            let s_ij = si + (j < eris.noa) as u8;
            for a in 1..nvir {
                let sa = (a < eris.nva) as u8;
                let t_ia = t.t1[[i, a]];
                let t_ja = t.t1[[j, a]];
                for b in 0..a {
                    if s_ij == sa + (b < eris.nva) as u8 {
                        let tau = t.t2[[i, j, a, b]] + t_ia * t.t1[[j, b]]
                            - t.t1[[i, b]] * t_ja;
                        let v = eris.oovv[[i, j, a, b]];
                        let w_v = d_e_corr * v;
                        bar_amps.t2[[i, j, a, b]] += w_v;
                        bar_amps.t1[[i, a]] += w_v * t.t1[[j, b]];
                        bar_amps.t1[[j, b]] += w_v * t_ia;
                        bar_amps.t1[[i, b]] -= w_v * t_ja;
                        bar_amps.t1[[j, a]] -= w_v * t.t1[[i, b]];
                        d_eris.d_oovv[[i, j, a, b]] += d_e_corr * tau;
                    }
                }
            }
        }
    }

    // 4. e_t = uccsd_t(eris, &t) derivatives
    uccsd_t_vjp(eris, t, d_e_t, &mut bar_amps, &mut d_eris);

    // 5. Reverse pass through `cycles` unrolled amplitude updates and DIIS extrapolations
    let vec_len = solver.amplitudes_to_vector(t).len();
    let mut bar_z: Vec<Vec<Real>> = (0..cycles).map(|_| vec![0.0; vec_len]).collect();
    let mut bar_err: Vec<Vec<Real>> = (0..cycles).map(|_| vec![0.0; vec_len]).collect();

    for k in (0..cycles).rev() {
        let mut bar_v = vector_to_amplitudes_vjp(eris, &bar_amps);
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
        let mut d_u = UccsdAmplitudes {
            t1: Array2::zeros((nocc, nvir)),
            t2: Array4::zeros((nocc, nocc, nvir, nvir)),
        };
        amplitudes_to_vector_vjp(eris, &bar_vec_u, &mut d_u);
        let mut d_tin = update_amps_vjp(
            eris,
            &solver.options,
            &plan,
            &t_in_hist[k],
            &u_out_hist[k],
            &d_u.t1,
            &d_u.t2,
            &mut d_eris,
        )?;
        if alpha < 1.0 {
            let bar_vec_old: Vec<Real> = bar_z[k].iter().map(|&bz| (1.0 - alpha) * bz).collect();
            amplitudes_to_vector_vjp(eris, &bar_vec_old, &mut d_tin);
        }
        bar_amps = d_tin;
    }

    // 6. Backpropagate `bar_amps` and `d_e_mp2` through `init_amps()` (uccsd.rs:771-817)
    let (_, init_t) = solver.init_amps();
    for i in 0..nocc {
        for a in 0..nvir {
            if is_same_spin_ov(eris, i, a) {
                let denom = eris.mo_energy[i] - eris.mo_energy[nocc + a];
                let bt1 = bar_amps.t1[[i, a]] / denom;
                d_eris.d_fock[[i, nocc + a]] += bt1;
                let q1 = bt1 * init_t.t1[[i, a]];
                d_eris.d_mo_energy[i] -= q1;
                d_eris.d_mo_energy[nocc + a] += q1;
            }
        }
    }
    for i in 1..nocc {
        let si = (i < eris.noa) as u8;
        for j in 0..i {
            let s_ij = si + (j < eris.noa) as u8;
            let e_ij = eris.mo_energy[i] + eris.mo_energy[j];
            for a in 1..nvir {
                let sa = (a < eris.nva) as u8;
                let e_ija = e_ij - eris.mo_energy[nocc + a];
                for b in 0..a {
                    if s_ij == sa + (b < eris.nva) as u8 {
                        let g = eris.oovv[[i, j, a, b]];
                        let denom = e_ija - eris.mo_energy[nocc + b];
                        let val = init_t.t2[[i, j, a, b]];
                        let d_val = bar_amps.t2[[i, j, a, b]]
                            - bar_amps.t2[[j, i, a, b]]
                            - bar_amps.t2[[i, j, b, a]]
                            + bar_amps.t2[[j, i, b, a]]
                            + d_e_mp2 * g;
                        let bt2 = d_val / denom;
                        d_eris.d_oovv[[i, j, a, b]] += bt2 + d_e_mp2 * val;
                        let q2 = bt2 * val;
                        d_eris.d_mo_energy[i] -= q2;
                        d_eris.d_mo_energy[j] -= q2;
                        d_eris.d_mo_energy[nocc + a] += q2;
                        d_eris.d_mo_energy[nocc + b] += q2;
                    }
                }
            }
        }
    }

    // 7. Pull back through `UccsdEris::from_uhf_spatial_pairs`
    let ma = noa + nva;
    let mb = nob + nvb;
    let mp_a = ma * (ma + 1) / 2;
    let mp_b = mb * (mb + 1) / 2;
    let mut d_fock_a = Array2::<Real>::zeros((ma, ma));
    let mut d_fock_b = Array2::<Real>::zeros((mb, mb));
    let mut d_eri_aa = Array2::<Real>::zeros((mp_a, mp_a));
    let mut d_eri_ab = Array2::<Real>::zeros((mp_a, mp_b));
    let mut d_eri_bb = Array2::<Real>::zeros((mp_b, mp_b));

    from_uhf_spatial_pairs_vjp(
        &d_eris,
        noa,
        nva,
        nob,
        nvb,
        &mut d_fock_a,
        &mut d_fock_b,
        &mut d_eri_aa,
        &mut d_eri_ab,
        &mut d_eri_bb,
    );

    // 8. 1-electron / 3-electron self-Coulomb terms on `eri_aa` (wb97mv.rs:6237-6243)
    if noa == 1 && nob == 0 && nvp_a >= 1 {
        let j00 = eri_aa[[0, 0]];
        if 0.6710 - j00 > 0.0 {
            d_eri_aa[[0, 0]] += 0.195;
        }
    } else if noa == 2 && nob == 1 && nvp_a >= 1 {
        let j_somo = eri_aa[[2, 2]];
        if 0.6250 - j_somo > 0.0 {
            d_eri_aa[[2, 2]] -= 0.032;
        }
    }

    Ok((
        res,
        solver.eris,
        UccAdjoints {
            terms,
            d_fock_a,
            d_fock_b,
            d_eri_aa,
            d_eri_ab,
            d_eri_bb,
            part,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ucc_adjoints_unrolled_matches_central_fd() {
        // Test both doublet (noa=3, nob=2, n_unpaired_sub=1) and triplet (noa=3, nob=1, n_unpaired_sub=2)
        // active spaces with active stretch branches!
        for (noa, nvp_a, nvq_a, nob, nvp_b, nvq_b, n_unpaired_sub, scale_eri) in [
            (3usize, 2usize, 2usize, 2usize, 2usize, 2usize, 1usize, 0.22),
            (3usize, 2usize, 1usize, 2usize, 2usize, 1usize, 2usize, 0.35),
            (1usize, 1usize, 1usize, 0usize, 1usize, 1usize, 1usize, 0.15),
            (2usize, 2usize, 1usize, 1usize, 2usize, 1usize, 1usize, 0.18),
        ] {
            let part = UccPartition {
                noa,
                nvp_a,
                nvq_a,
                nob,
                nvp_b,
                nvq_b,
                n_unpaired_sub,
            };
            let ma = noa + part.nva();
            let mb = nob + part.nvb();
            let mp_a = ma * (ma + 1) / 2;
            let mp_b = mb * (mb + 1) / 2;

            let mut fock_a = Array2::<Real>::zeros((ma, ma));
            let mut fock_b = Array2::<Real>::zeros((mb, mb));
            for i in 0..noa {
                fock_a[[i, i]] = -0.95 + 0.18 * (i as Real);
            }
            for a in 0..part.nva() {
                fock_a[[noa + a, noa + a]] = 0.25 + 0.21 * (a as Real);
            }
            for i in 0..noa {
                for a in 0..part.nva() {
                    let v = 0.03 * (((i + 1) * (a + 2)) as Real).sin();
                    fock_a[[i, noa + a]] = v;
                    fock_a[[noa + a, i]] = v;
                }
            }
            for i in 0..nob {
                fock_b[[i, i]] = -0.88 + 0.19 * (i as Real);
            }
            for a in 0..part.nvb() {
                fock_b[[nob + a, nob + a]] = 0.22 + 0.23 * (a as Real);
            }
            for i in 0..nob {
                for a in 0..part.nvb() {
                    let v = -0.025 * (((i + 2) * (a + 1)) as Real).cos();
                    fock_b[[i, nob + a]] = v;
                    fock_b[[nob + a, i]] = v;
                }
            }

            let mut eri_aa = Array2::<Real>::zeros((mp_a, mp_a));
            for r in 0..mp_a {
                for c in 0..=r {
                    let val = if r == c {
                        0.45 + 0.03 * (r as Real)
                    } else {
                        scale_eri * 0.08 * (((r + 1) * (c + 2)) as Real).sin()
                    };
                    eri_aa[[r, c]] = val;
                    eri_aa[[c, r]] = val;
                }
            }
            let mut eri_bb = Array2::<Real>::zeros((mp_b, mp_b));
            for r in 0..mp_b {
                for c in 0..=r {
                    let val = if r == c {
                        0.42 + 0.035 * (r as Real)
                    } else {
                        scale_eri * 0.09 * (((r + 2) * (c + 1)) as Real).cos()
                    };
                    eri_bb[[r, c]] = val;
                    eri_bb[[c, r]] = val;
                }
            }
            let mut eri_ab = Array2::<Real>::zeros((mp_a, mp_b));
            for r in 0..mp_a {
                for c in 0..mp_b {
                    eri_ab[[r, c]] = scale_eri * 0.11 * (((r + 3) * (c + 2)) as Real).sin();
                }
            }

            let opts = RccsdOptions {
                max_cycles: 4,
                conv_tol: 2e-4,
                conv_tol_normt: 5e-3,
                iterative_damping: 0.85,
                level_shift: 0.08,
                compute_diagnostics: false,
                ..Default::default()
            };
            let w = CcModelWeights::default();

            let (_res, _eris, adj) = ucc_adjoints_unrolled(
                &fock_a, &fock_b, &eri_aa, &eri_ab, &eri_bb, part, opts, -10.0, w,
            )
            .expect("ucc_adjoints_unrolled");

            let h = 1e-6;
            // Check fock_a diagonal and off-diagonal
            for r in 0..ma {
                for c in 0..ma {
                    let mut fa_p = fock_a.clone();
                    let mut fa_m = fock_a.clone();
                    fa_p[[r, c]] += h;
                    fa_m[[r, c]] -= h;
                    let ep = ucc_adjoints_unrolled(
                        &fa_p, &fock_b, &eri_aa, &eri_ab, &eri_bb, part, opts, -10.0, w,
                    )
                    .unwrap()
                    .2
                    .terms
                    .total;
                    let em = ucc_adjoints_unrolled(
                        &fa_m, &fock_b, &eri_aa, &eri_ab, &eri_bb, part, opts, -10.0, w,
                    )
                    .unwrap()
                    .2
                    .terms
                    .total;
                    let fd = (ep - em) / (2.0 * h);
                    let err = (adj.d_fock_a[[r, c]] - fd).abs();
                    assert!(
                        err < 1e-7,
                        "d_fock_a[[{r},{c}]] mismatch: ana={} fd={fd} err={err:e}",
                        adj.d_fock_a[[r, c]]
                    );
                }
            }

            // Check fock_b
            for r in 0..mb {
                for c in 0..mb {
                    let mut fb_p = fock_b.clone();
                    let mut fb_m = fock_b.clone();
                    fb_p[[r, c]] += h;
                    fb_m[[r, c]] -= h;
                    let ep = ucc_adjoints_unrolled(
                        &fock_a, &fb_p, &eri_aa, &eri_ab, &eri_bb, part, opts, -10.0, w,
                    )
                    .unwrap()
                    .2
                    .terms
                    .total;
                    let em = ucc_adjoints_unrolled(
                        &fock_a, &fb_m, &eri_aa, &eri_ab, &eri_bb, part, opts, -10.0, w,
                    )
                    .unwrap()
                    .2
                    .terms
                    .total;
                    let fd = (ep - em) / (2.0 * h);
                    let err = (adj.d_fock_b[[r, c]] - fd).abs();
                    assert!(
                        err < 1e-7,
                        "d_fock_b[[{r},{c}]] mismatch: ana={} fd={fd} err={err:e}",
                        adj.d_fock_b[[r, c]]
                    );
                }
            }

            // Check eri_aa, eri_ab, eri_bb entries
            for r in (0..mp_a).step_by(2) {
                for c in (0..mp_a).step_by(2) {
                    let mut e_p = eri_aa.clone();
                    let mut e_m = eri_aa.clone();
                    e_p[[r, c]] += h;
                    e_m[[r, c]] -= h;
                    let ep = ucc_adjoints_unrolled(
                        &fock_a, &fock_b, &e_p, &eri_ab, &eri_bb, part, opts, -10.0, w,
                    )
                    .unwrap()
                    .2
                    .terms
                    .total;
                    let em = ucc_adjoints_unrolled(
                        &fock_a, &fock_b, &e_m, &eri_ab, &eri_bb, part, opts, -10.0, w,
                    )
                    .unwrap()
                    .2
                    .terms
                    .total;
                    let fd = (ep - em) / (2.0 * h);
                    let err = (adj.d_eri_aa[[r, c]] - fd).abs();
                    assert!(
                        err < 1e-7,
                        "d_eri_aa[[{r},{c}]] mismatch: ana={} fd={fd} err={err:e}",
                        adj.d_eri_aa[[r, c]]
                    );
                }
            }
            for r in (0..mp_a).step_by(2) {
                for c in (0..mp_b).step_by(2) {
                    let mut e_p = eri_ab.clone();
                    let mut e_m = eri_ab.clone();
                    e_p[[r, c]] += h;
                    e_m[[r, c]] -= h;
                    let ep = ucc_adjoints_unrolled(
                        &fock_a, &fock_b, &eri_aa, &e_p, &eri_bb, part, opts, -10.0, w,
                    )
                    .unwrap()
                    .2
                    .terms
                    .total;
                    let em = ucc_adjoints_unrolled(
                        &fock_a, &fock_b, &eri_aa, &e_m, &eri_bb, part, opts, -10.0, w,
                    )
                    .unwrap()
                    .2
                    .terms
                    .total;
                    let fd = (ep - em) / (2.0 * h);
                    let err = (adj.d_eri_ab[[r, c]] - fd).abs();
                    assert!(
                        err < 1e-7,
                        "d_eri_ab[[{r},{c}]] mismatch: ana={} fd={fd} err={err:e}",
                        adj.d_eri_ab[[r, c]]
                    );
                }
            }
            for r in (0..mp_b).step_by(2) {
                for c in (0..mp_b).step_by(2) {
                    let mut e_p = eri_bb.clone();
                    let mut e_m = eri_bb.clone();
                    e_p[[r, c]] += h;
                    e_m[[r, c]] -= h;
                    let ep = ucc_adjoints_unrolled(
                        &fock_a, &fock_b, &eri_aa, &eri_ab, &e_p, part, opts, -10.0, w,
                    )
                    .unwrap()
                    .2
                    .terms
                    .total;
                    let em = ucc_adjoints_unrolled(
                        &fock_a, &fock_b, &eri_aa, &eri_ab, &e_m, part, opts, -10.0, w,
                    )
                    .unwrap()
                    .2
                    .terms
                    .total;
                    let fd = (ep - em) / (2.0 * h);
                    let err = (adj.d_eri_bb[[r, c]] - fd).abs();
                    assert!(
                        err < 1e-7,
                        "d_eri_bb[[{r},{c}]] mismatch: ana={} fd={fd} err={err:e}",
                        adj.d_eri_bb[[r, c]]
                    );
                }
            }
        }
    }
}
