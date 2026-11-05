// SPDX-License-Identifier: MPL-2.0
//! Unrestricted / Spin-Orbital Coupled Cluster Singles and Doubles (`UCCSD`),
//! perturbative triples (`UCCSD(T)`), and unrelaxed spin-resolved 1-RDM (`ΔP_α, ΔP_β`).
//!
//! Implements the exact Stanton–Gauss–Watts–Bartlett spin-orbital / unrestricted CCSD
//! and CCSD(T) equations:
//! - J. F. Stanton, J. Gauss, J. D. Watts, and R. J. Bartlett,
//!   *J. Chem. Phys.* **94**, 4334–4345 (1991).
//! - J. D. Watts, J. Gauss, and R. J. Bartlett,
//!   *J. Chem. Phys.* **98**, 8718–8733 (1993).
//! - `pyscf/cc/gccsd.py`, `pyscf/cc/uccsd.py`, `pyscf/cc/gccsd_t.py`, `pyscf/cc/gccsd_rdm.py`.

use super::*;

/// Transform packed lower-triangular AO ERIs `packed_eri` (`[npair * (npair + 1) / 2]`)
/// into the symmetric MO pair matrix `mo_packed` (`[mp, mp]`, `mp = m * (m + 1) / 2`)
/// for a spatial orbital basis `mo_act` (`(nao, m)`).
///
/// Entry `mo_packed[[sym_pair_idx(p, q), sym_pair_idx(r, s)]]` equals the chemist's
/// 2-electron integral `(pq|rs)`.
pub fn transform_packed_ao_eri_pairs(
    packed_eri: &[Real],
    nao: usize,
    mo_act: &Array2<Real>,
) -> Result<Array2<Real>> {
    transform::staged_pairs(packed_eri, nao, mo_act)
}

/// Transform packed lower-triangular AO ERIs `packed_eri` into the three spin-conserving
/// MO pair blocks `(eri_aa, eri_ab, eri_bb)` of shapes `(mp_a, mp_a)`, `(mp_a, mp_b)`,
/// `(mp_b, mp_b)` for α spatial MOs `mo_a` (`(nao, m_a)`) and β spatial MOs `mo_b` (`(nao, m_b)`).
pub fn transform_packed_ao_eri_spin_pairs(
    packed_eri: &[Real],
    nao: usize,
    mo_a: &Array2<Real>,
    mo_b: &Array2<Real>,
) -> Result<(Array2<Real>, Array2<Real>, Array2<Real>)> {
    transform::staged_spin_pairs(packed_eri, nao, mo_a, mo_b)
}

/// Antisymmetrized spin-orbital ERIs `<pq||rs>` and Fock matrix for Unrestricted CCSD (`UCCSD`).
///
/// Spin-orbitals are ordered with occupied orbitals `[0..noa (α), noa..noa+nob (β)]`
/// and virtual orbitals `[0..nva (α), nva..nva+nvb (β)]`. All spin-flip integral blocks
/// vanish identically by collinear spin orthogonality.
#[derive(Debug, Clone)]
pub struct UccsdEris {
    /// Spin-orbital Fock matrix `(nmo, nmo)` where `nmo = nocc + nvir`.
    pub fock: Array2<Real>,
    /// Diagonal of the spin-orbital Fock matrix `(nmo)`.
    pub mo_energy: Array1<Real>,
    /// Reference total energy in Hartree.
    pub e_hf: Real,
    /// Number of active α occupied orbitals.
    pub noa: usize,
    /// Number of active β occupied orbitals.
    pub nob: usize,
    /// Number of active α virtual orbitals.
    pub nva: usize,
    /// Number of active β virtual orbitals.
    pub nvb: usize,
    /// Total active occupied spin-orbitals `noa + nob`.
    pub nocc: usize,
    /// Total active virtual spin-orbitals `nva + nvb`.
    pub nvir: usize,
    /// `<mn||ij>` of shape `(nocc, nocc, nocc, nocc)`.
    pub oooo: Array4<Real>,
    /// `<mn||ie>` of shape `(nocc, nocc, nocc, nvir)`.
    pub ooov: Array4<Real>,
    /// `<mn||ef>` of shape `(nocc, nocc, nvir, nvir)`.
    pub oovv: Array4<Real>,
    /// `<mb||ej>` of shape `(nocc, nvir, nvir, nocc)`.
    pub ovvo: Array4<Real>,
    /// `<mb||ef>` of shape `(nocc, nvir, nvir, nvir)`.
    pub ovvv: Array4<Real>,
    /// `<ab||ef>` of shape `(nvir, nvir, nvir, nvir)`.
    pub vvvv: Array4<Real>,
}

impl UccsdEris {
    /// Build [`UccsdEris`] from a pre-transformed spatial MO pair matrix `mo_packed`
    /// (`[mp, mp]`, returned by [`transform_packed_ao_eri_pairs`]) and spin-resolved
    /// active-space Fock matrices `fock_a` (`(noa + nva, noa + nva)`) and
    /// `fock_b` (`(nob + nvb, nob + nvb)`).
    ///
    /// `occ_a`, `vir_a`, `occ_b`, `vir_b` specify the column indices in the spatial
    /// active basis `mo_act` (`0..nmo_spatial`) corresponding to the α occupied,
    /// α virtual, β occupied, and β virtual orbitals respectively. This allows
    /// either a shared QRO spatial basis or distinct unrestricted α/β spatial columns
    /// in `mo_act` using a single AO-to-MO ERI transform.
    #[allow(clippy::too_many_arguments)]
    pub fn from_spatial_mo_pairs(
        fock_a: &Array2<Real>,
        fock_b: &Array2<Real>,
        mo_packed: &Array2<Real>,
        nmo_spatial: usize,
        occ_a: &[usize],
        vir_a: &[usize],
        occ_b: &[usize],
        vir_b: &[usize],
        e_hf: Real,
    ) -> Result<Self> {
        let noa = occ_a.len();
        let nva = vir_a.len();
        let nob = occ_b.len();
        let nvb = vir_b.len();
        let nmo_a = noa + nva;
        let nmo_b = nob + nvb;
        if fock_a.dim() != (nmo_a, nmo_a) || fock_b.dim() != (nmo_b, nmo_b) {
            return Err(invalid("UccsdEris::from_spatial_mo_pairs Fock dimension mismatch"));
        }
        let mp = nmo_spatial * (nmo_spatial + 1) / 2;
        if mo_packed.dim() != (mp, mp) {
            return Err(invalid("UccsdEris::from_spatial_mo_pairs mo_packed dimension mismatch"));
        }
        for &idx in occ_a.iter().chain(vir_a.iter()).chain(occ_b.iter()).chain(vir_b.iter()) {
            if idx >= nmo_spatial {
                return Err(invalid("UccsdEris::from_spatial_mo_pairs spatial index out of bounds"));
            }
        }

        let nocc = noa + nob;
        let nvir = nva + nvb;
        let nmo = nocc + nvir;
        let mut fock = Array2::<Real>::zeros((nmo, nmo));
        // Occupied α: 0..noa, Occupied β: noa..nocc
        // Virtual α: nocc..nocc+nva, Virtual β: nocc+nva..nmo
        for i in 0..noa {
            for j in 0..noa {
                fock[[i, j]] = fock_a[[i, j]];
            }
            for a in 0..nva {
                fock[[i, nocc + a]] = fock_a[[i, noa + a]];
                fock[[nocc + a, i]] = fock_a[[noa + a, i]];
            }
        }
        for a in 0..nva {
            for b in 0..nva {
                fock[[nocc + a, nocc + b]] = fock_a[[noa + a, noa + b]];
            }
        }
        for i in 0..nob {
            for j in 0..nob {
                fock[[noa + i, noa + j]] = fock_b[[i, j]];
            }
            for a in 0..nvb {
                fock[[noa + i, nocc + nva + a]] = fock_b[[i, nob + a]];
                fock[[nocc + nva + a, noa + i]] = fock_b[[nob + a, i]];
            }
        }
        for a in 0..nvb {
            for b in 0..nvb {
                fock[[nocc + nva + a, nocc + nva + b]] = fock_b[[nob + a, nob + b]];
            }
        }
        let mo_energy = Array1::from_iter((0..nmo).map(|p| fock[[p, p]]));

        let mut occ_col = Vec::with_capacity(nocc);
        let mut occ_spin = Vec::with_capacity(nocc);
        for &c in occ_a {
            occ_col.push(c);
            occ_spin.push(0u8);
        }
        for &c in occ_b {
            occ_col.push(c);
            occ_spin.push(1u8);
        }

        let mut vir_col = Vec::with_capacity(nvir);
        let mut vir_spin = Vec::with_capacity(nvir);
        for &c in vir_a {
            vir_col.push(c);
            vir_spin.push(0u8);
        }
        for &c in vir_b {
            vir_col.push(c);
            vir_spin.push(1u8);
        }

        let mp_s = mo_packed.as_slice().expect("contiguous mo_packed");
        let antisym = |c_p: usize, s_p: u8, c_q: usize, s_q: u8, c_r: usize, s_r: u8, c_s: usize, s_s: u8| -> Real {
            let mut val = 0.0;
            if s_p == s_r && s_q == s_s {
                val += mp_s[sym_pair_idx(c_p, c_r) * mp + sym_pair_idx(c_q, c_s)];
            }
            if s_p == s_s && s_q == s_r {
                val -= mp_s[sym_pair_idx(c_p, c_s) * mp + sym_pair_idx(c_q, c_r)];
            }
            val
        };

        let mut oooo = Array4::<Real>::zeros((nocc, nocc, nocc, nocc));
        let mut ooov = Array4::<Real>::zeros((nocc, nocc, nocc, nvir));
        let mut oovv = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
        let mut ovvo = Array4::<Real>::zeros((nocc, nvir, nvir, nocc));
        let mut ovvv = Array4::<Real>::zeros((nocc, nvir, nvir, nvir));
        let mut vvvv = Array4::<Real>::zeros((nvir, nvir, nvir, nvir));

        for m in 1..nocc {
            let (cm, sm) = (occ_col[m], occ_spin[m]);
            for n in 0..m {
                let (cn, sn) = (occ_col[n], occ_spin[n]);
                let s_mn = sm + sn;
                for i in 1..nocc {
                    let (ci, si) = (occ_col[i], occ_spin[i]);
                    for j in 0..i {
                        if s_mn == si + occ_spin[j] {
                            let v = antisym(cm, sm, cn, sn, ci, si, occ_col[j], occ_spin[j]);
                            oooo[[m, n, i, j]] = v;
                            oooo[[n, m, i, j]] = -v;
                            oooo[[m, n, j, i]] = -v;
                            oooo[[n, m, j, i]] = v;
                        }
                    }
                }
                for i in 0..nocc {
                    let (ci, si) = (occ_col[i], occ_spin[i]);
                    for e in 0..nvir {
                        if s_mn == si + vir_spin[e] {
                            let v = antisym(cm, sm, cn, sn, ci, si, vir_col[e], vir_spin[e]);
                            ooov[[m, n, i, e]] = v;
                            ooov[[n, m, i, e]] = -v;
                        }
                    }
                }
                for e in 1..nvir {
                    let (ce, se) = (vir_col[e], vir_spin[e]);
                    for f in 0..e {
                        if s_mn == se + vir_spin[f] {
                            let v = antisym(cm, sm, cn, sn, ce, se, vir_col[f], vir_spin[f]);
                            oovv[[m, n, e, f]] = v;
                            oovv[[n, m, e, f]] = -v;
                            oovv[[m, n, f, e]] = -v;
                            oovv[[n, m, f, e]] = v;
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
                            ovvo[[m, b, e, j]] =
                                antisym(cm, sm, cb, sb, ce, se, occ_col[j], occ_spin[j]);
                        }
                    }
                }
                for e in 1..nvir {
                    let (ce, se) = (vir_col[e], vir_spin[e]);
                    for f in 0..e {
                        if s_mb == se + vir_spin[f] {
                            let v = antisym(cm, sm, cb, sb, ce, se, vir_col[f], vir_spin[f]);
                            ovvv[[m, b, e, f]] = v;
                            ovvv[[m, b, f, e]] = -v;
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
                            let v = antisym(ca, sa, cb, sb, ce, se, vir_col[f], vir_spin[f]);
                            vvvv[[a, b, e, f]] = v;
                            vvvv[[b, a, e, f]] = -v;
                            vvvv[[a, b, f, e]] = -v;
                            vvvv[[b, a, f, e]] = v;
                            if (a, b) != (e, f) {
                                vvvv[[e, f, a, b]] = v;
                                vvvv[[f, e, a, b]] = -v;
                                vvvv[[e, f, b, a]] = -v;
                                vvvv[[f, e, b, a]] = v;
                            }
                        }
                    }
                }
            }
        }

        Ok(Self {
            fock,
            mo_energy,
            e_hf,
            noa,
            nob,
            nva,
            nvb,
            nocc,
            nvir,
            oooo,
            ooov,
            oovv,
            ovvo,
            ovvv,
            vvvv,
        })
    }

    /// Build [`UccsdEris`] from spin-separated MO pair blocks `(eri_aa, eri_ab, eri_bb)`
    /// returned by [`transform_packed_ao_eri_spin_pairs`], where `mo_a` has `noa` occupied
    /// followed by `nva` virtual orbitals and `mo_b` has `nob` occupied followed by `nvb`
    /// virtual orbitals.
    #[allow(clippy::too_many_arguments)]
    pub fn from_uhf_spatial_pairs(
        fock_a: &Array2<Real>,
        fock_b: &Array2<Real>,
        eri_aa: &Array2<Real>,
        eri_ab: &Array2<Real>,
        eri_bb: &Array2<Real>,
        noa: usize,
        nva: usize,
        nob: usize,
        nvb: usize,
        e_hf: Real,
    ) -> Result<Self> {
        let ma = noa + nva;
        let mb = nob + nvb;
        let mp_a = ma * (ma + 1) / 2;
        let mp_b = mb * (mb + 1) / 2;
        if fock_a.dim() != (ma, ma) || fock_b.dim() != (mb, mb) {
            return Err(invalid(
                "UccsdEris::from_uhf_spatial_pairs Fock dimension mismatch",
            ));
        }
        if eri_aa.dim() != (mp_a, mp_a)
            || eri_ab.dim() != (mp_a, mp_b)
            || eri_bb.dim() != (mp_b, mp_b)
        {
            return Err(invalid(
                "UccsdEris::from_uhf_spatial_pairs ERI pair block dimension mismatch",
            ));
        }

        let nocc = noa + nob;
        let nvir = nva + nvb;
        let nmo = nocc + nvir;
        let mut fock = Array2::<Real>::zeros((nmo, nmo));
        for i in 0..noa {
            for j in 0..noa {
                fock[[i, j]] = fock_a[[i, j]];
            }
            for a in 0..nva {
                fock[[i, nocc + a]] = fock_a[[i, noa + a]];
                fock[[nocc + a, i]] = fock_a[[noa + a, i]];
            }
        }
        for a in 0..nva {
            for b in 0..nva {
                fock[[nocc + a, nocc + b]] = fock_a[[noa + a, noa + b]];
            }
        }
        for i in 0..nob {
            for j in 0..nob {
                fock[[noa + i, noa + j]] = fock_b[[i, j]];
            }
            for a in 0..nvb {
                fock[[noa + i, nocc + nva + a]] = fock_b[[i, nob + a]];
                fock[[nocc + nva + a, noa + i]] = fock_b[[nob + a, i]];
            }
        }
        for a in 0..nvb {
            for b in 0..nvb {
                fock[[nocc + nva + a, nocc + nva + b]] = fock_b[[nob + a, nob + b]];
            }
        }
        let mo_energy = Array1::from_iter((0..nmo).map(|p| fock[[p, p]]));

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

        let aa_s = eri_aa.as_slice().expect("contiguous eri_aa");
        let ab_s = eri_ab.as_slice().expect("contiguous eri_ab");
        let bb_s = eri_bb.as_slice().expect("contiguous eri_bb");
        let coulomb = |p: usize, sp: u8, r: usize, q: usize, sq: u8, s: usize| -> Real {
            let pr = sym_pair_idx(p, r);
            let qs = sym_pair_idx(q, s);
            match (sp, sq) {
                (0, 0) => aa_s[pr * mp_a + qs],
                (0, 1) => ab_s[pr * mp_b + qs],
                (1, 0) => ab_s[qs * mp_b + pr],
                _ => bb_s[pr * mp_b + qs],
            }
        };
        let antisym =
            |c_p: usize, s_p: u8, c_q: usize, s_q: u8, c_r: usize, s_r: u8, c_s: usize, s_s: u8| -> Real {
                let mut val = 0.0;
                if s_p == s_r && s_q == s_s {
                    val += coulomb(c_p, s_p, c_r, c_q, s_q, c_s);
                }
                if s_p == s_s && s_q == s_r {
                    val -= coulomb(c_p, s_p, c_s, c_q, s_q, c_r);
                }
                val
            };

        let mut oooo = Array4::<Real>::zeros((nocc, nocc, nocc, nocc));
        let mut ooov = Array4::<Real>::zeros((nocc, nocc, nocc, nvir));
        let mut oovv = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
        let mut ovvo = Array4::<Real>::zeros((nocc, nvir, nvir, nocc));
        let mut ovvv = Array4::<Real>::zeros((nocc, nvir, nvir, nvir));
        let mut vvvv = Array4::<Real>::zeros((nvir, nvir, nvir, nvir));

        for m in 1..nocc {
            let (cm, sm) = (occ_col[m], occ_spin[m]);
            for n in 0..m {
                let (cn, sn) = (occ_col[n], occ_spin[n]);
                let s_mn = sm + sn;
                for i in 1..nocc {
                    let (ci, si) = (occ_col[i], occ_spin[i]);
                    for j in 0..i {
                        if s_mn == si + occ_spin[j] {
                            let v = antisym(cm, sm, cn, sn, ci, si, occ_col[j], occ_spin[j]);
                            oooo[[m, n, i, j]] = v;
                            oooo[[n, m, i, j]] = -v;
                            oooo[[m, n, j, i]] = -v;
                            oooo[[n, m, j, i]] = v;
                        }
                    }
                }
                for i in 0..nocc {
                    let (ci, si) = (occ_col[i], occ_spin[i]);
                    for e in 0..nvir {
                        if s_mn == si + vir_spin[e] {
                            let v = antisym(cm, sm, cn, sn, ci, si, vir_col[e], vir_spin[e]);
                            ooov[[m, n, i, e]] = v;
                            ooov[[n, m, i, e]] = -v;
                        }
                    }
                }
                for e in 1..nvir {
                    let (ce, se) = (vir_col[e], vir_spin[e]);
                    for f in 0..e {
                        if s_mn == se + vir_spin[f] {
                            let v = antisym(cm, sm, cn, sn, ce, se, vir_col[f], vir_spin[f]);
                            oovv[[m, n, e, f]] = v;
                            oovv[[n, m, e, f]] = -v;
                            oovv[[m, n, f, e]] = -v;
                            oovv[[n, m, f, e]] = v;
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
                            ovvo[[m, b, e, j]] =
                                antisym(cm, sm, cb, sb, ce, se, occ_col[j], occ_spin[j]);
                        }
                    }
                }
                for e in 1..nvir {
                    let (ce, se) = (vir_col[e], vir_spin[e]);
                    for f in 0..e {
                        if s_mb == se + vir_spin[f] {
                            let v = antisym(cm, sm, cb, sb, ce, se, vir_col[f], vir_spin[f]);
                            ovvv[[m, b, e, f]] = v;
                            ovvv[[m, b, f, e]] = -v;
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
                            let v = antisym(ca, sa, cb, sb, ce, se, vir_col[f], vir_spin[f]);
                            vvvv[[a, b, e, f]] = v;
                            vvvv[[b, a, e, f]] = -v;
                            vvvv[[a, b, f, e]] = -v;
                            vvvv[[b, a, f, e]] = v;
                            if (a, b) != (e, f) {
                                vvvv[[e, f, a, b]] = v;
                                vvvv[[f, e, a, b]] = -v;
                                vvvv[[e, f, b, a]] = -v;
                                vvvv[[f, e, b, a]] = v;
                            }
                        }
                    }
                }
            }
        }

        Ok(Self {
            fock,
            mo_energy,
            e_hf,
            noa,
            nob,
            nva,
            nvb,
            nocc,
            nvir,
            oooo,
            ooov,
            oovv,
            ovvo,
            ovvv,
            vvvv,
        })
    }
}

/// Spin-orbital / Unrestricted CCSD cluster amplitudes (`t1` of shape `(nocc, nvir)`,
/// `t2` of shape `(nocc, nocc, nvir, nvir)`).
///
/// Spin-conserving blocks are:
/// - `t1_alpha`: `t1[0..noa, 0..nva]`
/// - `t1_beta`: `t1[noa..nocc, nva..nvir]`
/// - `t2_aa`: `t2[0..noa, 0..noa, 0..nva, 0..nva]`
/// - `t2_ab`: `t2[0..noa, noa..nocc, 0..nva, nva..nvir]`
/// - `t2_bb`: `t2[noa..nocc, noa..nocc, nva..nvir, nva..nvir]`
#[derive(Debug, Clone)]
pub struct UccsdAmplitudes {
    /// Singles amplitudes `t_i^a` `(nocc, nvir)`.
    pub t1: Array2<Real>,
    /// Antisymmetric doubles amplitudes `t_{ij}^{ab}` `(nocc, nocc, nvir, nvir)`.
    pub t2: Array4<Real>,
}

/// Result of an Unrestricted CCSD (and optional perturbative `(T)`) calculation.
#[derive(Debug, Clone)]
pub struct UccsdResult {
    /// Whether the UCCSD amplitude equations converged within `max_cycles`.
    pub converged: bool,
    /// Number of UCCSD iterations executed.
    pub cycles: usize,
    /// Reference total energy in Hartree.
    pub e_hf: Real,
    /// Initial UMP2 correlation energy in Hartree.
    pub e_mp2: Real,
    /// Converged UCCSD correlation energy in Hartree.
    pub e_corr: Real,
    /// Total UCCSD energy `e_hf + e_corr` in Hartree.
    pub e_tot: Real,
    /// Optional perturbative triples `(T)` energy correction in Hartree.
    pub e_t: Option<Real>,
    /// Final cluster amplitudes `(t1, t2)`.
    pub amplitudes: UccsdAmplitudes,
    /// Final L2 norm of the amplitude change `||t_new - t_old||_2`.
    pub norm_t: Real,
    /// Final energy change `|E_new - E_old|` in Hartree.
    pub energy_delta: Real,
    /// Open-shell `T1` diagnostic `sqrt((||t1_α||^2 + ||t1_β||^2) / (noa + nob))`.
    pub t1_diagnostic: Real,
}

impl UccsdResult {
    /// Total UCCSD(T) energy `e_tot + e_t.unwrap_or(0.0)`.
    #[inline]
    pub fn e_tot_ccsd_t(&self) -> Real {
        self.e_tot + self.e_t.unwrap_or(0.0)
    }
}

/// Unrestricted / Spin-Orbital CCSD solver (`Stanton, Gauss, Watts & Bartlett 1991`).
#[derive(Debug, Clone)]
pub struct Uccsd {
    /// Prepared antisymmetrized spin-orbital ERIs and Fock matrix.
    pub eris: UccsdEris,
    /// Solver options (reuses [`RccsdOptions`]).
    pub options: RccsdOptions,
}

struct UccsdSectorPlan {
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

impl Uccsd {
    /// Create a [`Uccsd`] solver from precomputed [`UccsdEris`] and [`RccsdOptions`].
    pub fn new(eris: UccsdEris, options: RccsdOptions) -> Self {
        Self { eris, options }
    }

    #[inline]
    fn is_same_spin_occ(&self, i: usize, j: usize) -> bool {
        (i < self.eris.noa) == (j < self.eris.noa)
    }

    #[inline]
    fn is_same_spin_vir(&self, a: usize, b: usize) -> bool {
        (a < self.eris.nva) == (b < self.eris.nva)
    }

    #[inline]
    fn is_same_spin_ov(&self, i: usize, a: usize) -> bool {
        (i < self.eris.noa) == (a < self.eris.nva)
    }

    fn build_sector_plan(&self) -> UccsdSectorPlan {
        let eris = &self.eris;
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

        UccsdSectorPlan {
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

    /// Initialize UMP2 amplitudes `(t1, t2)` and return `(emp2, UccsdAmplitudes)`.
    pub fn init_amps(&self) -> (Real, UccsdAmplitudes) {
        let nocc = self.eris.nocc;
        let nvir = self.eris.nvir;
        let mo_e_o = self.eris.mo_energy.slice(ndarray::s![0..nocc]);
        let mo_e_v = self.eris.mo_energy.slice(ndarray::s![nocc..nocc + nvir]);
        let fov = self.eris.fock.slice(ndarray::s![0..nocc, nocc..nocc + nvir]);

        let mut t1 = Array2::<Real>::zeros((nocc, nvir));
        for i in 0..nocc {
            for a in 0..nvir {
                if self.is_same_spin_ov(i, a) {
                    let f_ia = fov[[i, a]];
                    if f_ia != 0.0 {
                        t1[[i, a]] = f_ia / (mo_e_o[i] - mo_e_v[a]);
                    }
                }
            }
        }

        let mut t2 = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
        let mut emp2 = 0.0;
        for i in 1..nocc {
            let si = (i < self.eris.noa) as u8;
            for j in 0..i {
                let s_ij = si + (j < self.eris.noa) as u8;
                let e_ij = mo_e_o[i] + mo_e_o[j];
                for a in 1..nvir {
                    let sa = (a < self.eris.nva) as u8;
                    let e_ija = e_ij - mo_e_v[a];
                    for b in 0..a {
                        if s_ij == sa + (b < self.eris.nva) as u8 {
                            let g = self.eris.oovv[[i, j, a, b]];
                            if g != 0.0 {
                                let val = g / (e_ija - mo_e_v[b]);
                                t2[[i, j, a, b]] = val;
                                t2[[j, i, a, b]] = -val;
                                t2[[i, j, b, a]] = -val;
                                t2[[j, i, b, a]] = val;
                                emp2 += val * g;
                            }
                        }
                    }
                }
            }
        }
        (emp2, UccsdAmplitudes { t1, t2 })
    }

    /// Evaluate the UCCSD correlation energy for given `(t1, t2)` amplitudes:
    /// `E = \sum_{ia} f_{ia} t_i^a + \frac{1}{4} \sum_{ijab} <ij||ab> \tau_{ij}^{ab}`.
    pub fn energy(&self, amps: &UccsdAmplitudes) -> Real {
        let nocc = self.eris.nocc;
        let nvir = self.eris.nvir;
        let fov = self.eris.fock.slice(ndarray::s![0..nocc, nocc..nocc + nvir]);
        let mut e = 0.0;
        for i in 0..nocc {
            for a in 0..nvir {
                if self.is_same_spin_ov(i, a) {
                    e += fov[[i, a]] * amps.t1[[i, a]];
                }
            }
        }
        for i in 1..nocc {
            let si = (i < self.eris.noa) as u8;
            for j in 0..i {
                let s_ij = si + (j < self.eris.noa) as u8;
                for a in 1..nvir {
                    let sa = (a < self.eris.nva) as u8;
                    let t_ia = amps.t1[[i, a]];
                    let t_ja = amps.t1[[j, a]];
                    for b in 0..a {
                        if s_ij == sa + (b < self.eris.nva) as u8 {
                            let tau = amps.t2[[i, j, a, b]] + t_ia * amps.t1[[j, b]]
                                - amps.t1[[i, b]] * t_ja;
                            e += tau * self.eris.oovv[[i, j, a, b]];
                        }
                    }
                }
            }
        }
        e
    }

    /// Perform one Stanton–Gauss–Watts–Bartlett amplitude update step `(t1, t2) -> (t1new, t2new)`.
    pub fn update_amps(&self, amps: &UccsdAmplitudes) -> Result<UccsdAmplitudes> {
        let plan = self.build_sector_plan();
        self.update_amps_with_plan(amps, &plan)
    }

    fn update_amps_with_plan(
        &self,
        amps: &UccsdAmplitudes,
        plan: &UccsdSectorPlan,
    ) -> Result<UccsdAmplitudes> {
        let t1 = &amps.t1;
        let t2 = &amps.t2;
        let eris = &self.eris;
        let nocc = eris.nocc;
        let nvir = eris.nvir;
        if nocc == 0 || nvir == 0 {
            return Ok(amps.clone());
        }

        let has_t1 = t1.iter().any(|&x| x != 0.0);
        let mo_e_o: Vec<Real> = (0..nocc).map(|i| eris.mo_energy[i]).collect();
        let mo_e_v: Vec<Real> = (0..nvir)
            .map(|a| eris.mo_energy[nocc + a] + self.options.level_shift)
            .collect();

        let foo = eris.fock.slice(ndarray::s![0..nocc, 0..nocc]);
        let fov = eris.fock.slice(ndarray::s![0..nocc, nocc..nocc + nvir]);
        let fvv = eris.fock.slice(ndarray::s![nocc..nocc + nvir, nocc..nocc + nvir]);

        let opairs = &plan.opairs;
        let vpairs = &plan.vpairs;
        let ov_by_spinsum = &plan.ov_by_spinsum;
        let ph_sectors = &plan.ph_sectors;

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

        // Eq. (5): F_me[m, e] = f_me + \sum_{nf} t_n^f <mn||ef>
        let mut f_me = fov.to_owned();
        if has_t1 {
            for m in 0..nocc {
                for e in 0..nvir {
                    if !self.is_same_spin_ov(m, e) {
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

        // Eq. (3): F_ae[a, e]
        let mut f_ae = fvv.to_owned();
        for a in 0..nvir {
            f_ae[[a, a]] -= mo_e_v[a];
        }
        for a in 0..nvir {
            let sa = (a < eris.nva) as usize;
            for e in 0..nvir {
                if !self.is_same_spin_vir(a, e) {
                    continue;
                }
                let mut acc = 0.0;
                if has_t1 {
                    for m in 0..nocc {
                        if self.is_same_spin_ov(m, e) {
                            acc -= 0.5 * fov[[m, e]] * t1[[m, a]];
                        }
                    }
                    for &(m, f) in &ph_sectors[0] {
                        acc += t1[[m, f]] * eris.ovvv[[m, a, f, e]];
                    }
                }
                // -1/2 \sum_{mnf} \tilde{\tau}_{mn}^{af} <mn||ef> = -\sum_f \sum_{m > n} \tilde{\tau}_{mn}^{af} <mn||ef>
                for f in 0..nvir {
                    let s_af = sa + (f < eris.nva) as usize;
                    for &(m, n) in &opairs[s_af] {
                        acc -= tau_tilde_ref[[m, n, a, f]] * eris.oovv[[m, n, e, f]];
                    }
                }
                f_ae[[a, e]] += acc;
            }
        }

        // Eq. (4): F_mi[m, i]
        let mut f_mi = foo.to_owned();
        for i in 0..nocc {
            f_mi[[i, i]] -= mo_e_o[i];
        }
        for m in 0..nocc {
            for i in 0..nocc {
                if !self.is_same_spin_occ(m, i) {
                    continue;
                }
                let si = (i < eris.noa) as usize;
                let mut acc = 0.0;
                if has_t1 {
                    for e in 0..nvir {
                        if self.is_same_spin_ov(i, e) {
                            acc += 0.5 * t1[[i, e]] * fov[[m, e]];
                        }
                    }
                    for &(n, e) in &ph_sectors[0] {
                        acc += t1[[n, e]] * eris.ooov[[m, n, i, e]];
                    }
                }
                // +1/2 \sum_{nef} \tilde{\tau}_{in}^{ef} <mn||ef> = +\sum_n \sum_{e > f} \tilde{\tau}_{in}^{ef} <mn||ef>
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

        // Eq. (1): Singles residual r_i^a
        let mut t1new = Array2::<Real>::zeros((nocc, nvir));
        for i in 0..nocc {
            let si = (i < eris.noa) as usize;
            for a in 0..nvir {
                if !self.is_same_spin_ov(i, a) {
                    continue;
                }
                let sa = (a < eris.nva) as usize;
                let mut r = fov[[i, a]];
                if has_t1 {
                    for e in 0..nvir {
                        if self.is_same_spin_vir(a, e) {
                            r += t1[[i, e]] * f_ae[[a, e]];
                        }
                    }
                    for m in 0..nocc {
                        if self.is_same_spin_occ(m, i) {
                            r -= t1[[m, a]] * f_mi[[m, i]];
                        }
                    }
                    for &(m, e) in &ph_sectors[0] {
                        r += t2[[i, m, a, e]] * f_me[[m, e]];
                        r += t1[[m, e]] * eris.ovvo[[m, a, e, i]];
                    }
                } else {
                    for &(m, e) in &ph_sectors[0] {
                        let f_val = f_me[[m, e]];
                        if f_val != 0.0 {
                            r += t2[[i, m, a, e]] * f_val;
                        }
                    }
                }
                for m in 0..nocc {
                    let sm = (m < eris.noa) as usize;
                    // -1/2 \sum_{ef} t_{im}^{ef} <ma||ef> = -\sum_{e > f} t_{im}^{ef} <ma||ef>
                    for &(e, f) in &vpairs[si + sm] {
                        r -= t2[[i, m, e, f]] * eris.ovvv[[m, a, e, f]];
                    }
                }
                // -1/2 \sum_{mne} t_{mn}^{ae} <mn||ie> = -\sum_e \sum_{m > n} t_{mn}^{ae} <mn||ie>
                for e in 0..nvir {
                    let se = (e < eris.nva) as usize;
                    for &(m, n) in &opairs[sa + se] {
                        r -= t2[[m, n, a, e]] * eris.ooov[[m, n, i, e]];
                    }
                }
                t1new[[i, a]] = r / (mo_e_o[i] - mo_e_v[a]);
            }
        }

        // Modified Fock intermediates for Eq. (2):
        // \tilde{F}_{be} = F_{be} - 1/2 \sum_m t_m^b F_{me}
        // \tilde{F}_{mj} = F_{mj} + 1/2 \sum_e t_j^e F_{me}
        let mut f_be_mod = f_ae.clone();
        let mut f_mj_mod = f_mi.clone();
        if has_t1 {
            for b in 0..nvir {
                for e in 0..nvir {
                    if !self.is_same_spin_vir(b, e) {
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
                    if !self.is_same_spin_occ(m, j) {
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

        let ovvv_s = eris.ovvv.as_slice().expect("contiguous ovvv");
        let t1_s = t1.as_slice().expect("contiguous t1");
        let v3 = nvir * nvir * nvir;
        let v2 = nvir * nvir;

        // Precompute ring intermediate H[(i, a), (j, b)] = \sum_{me} (t_{im}^{ae} W_{mbej} - t_i^e t_m^a <mb||ej>)
        // fused with W_{mbej} across particle-hole spin-charge sectors (0, 0), (1, 2), (2, 1):
        let mut h_ring = Array2::<Real>::zeros((nov, nov));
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

            let mut t_blk = Array2::<Real>::zeros((n_ia, n_me));
            let mut w_blk = Array2::<Real>::zeros((n_me, n_me));
            let mut h_blk = Array2::<Real>::zeros((n_ia, n_me));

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
                    .map_err(|e| invalid(format!("UCCSD W_mbej oovv GEMM: {e}")))?;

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
                gemm_view(1.0, t_blk.view(), w_blk.view(), 0.0, h_blk.view_mut())
                    .map_err(|e| invalid(format!("UCCSD h_ring GEMM 1: {e}")))?;
                gemm_view(-1.0, x_blk.view(), g_blk.view(), 1.0, h_blk.view_mut())
                    .map_err(|e| invalid(format!("UCCSD h_ring GEMM 2: {e}")))?;
            } else {
                for (r_idx, &(n, f)) in ia_list.iter().enumerate() {
                    for (c_idx, &(m, e)) in me_list.iter().enumerate() {
                        t_blk[[r_idx, c_idx]] = t2[[n, m, f, e]];
                    }
                }
                gemm_view(0.5, v_blk.view(), t_blk.view(), 0.0, w_blk.view_mut())
                    .map_err(|e| invalid(format!("UCCSD W_mbej oovv GEMM: {e}")))?;
                w_blk += g_blk;
                gemm_view(1.0, t_blk.view(), w_blk.view(), 0.0, h_blk.view_mut())
                    .map_err(|e| invalid(format!("UCCSD h_ring GEMM 1: {e}")))?;
            }

            for (r_idx, &(i, a)) in ia_list.iter().enumerate() {
                let ia = i * nvir + a;
                for (c_idx, &(j, b)) in me_list.iter().enumerate() {
                    h_ring[[ia, j * nvir + b]] = h_blk[[r_idx, c_idx]];
                }
            }
        }

        // Eq. (2): Doubles residual R_{ij}^{ab} assembled sector-by-sector for s in 0..3:
        let mut t2new = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
        let mut tau_ovvv = if has_t1 {
            Array4::<Real>::zeros((nocc, nocc, nocc, nvir))
        } else {
            Array4::<Real>::zeros((0, 0, 0, 0))
        };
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

            // 1. tau_vvvv on spin sector s:
            let mut dst_ladder = oovv_blk.clone();
            gemm_view(1.0, tau_blk.view(), v_blk.t(), 1.0, dst_ladder.view_mut())
                .map_err(|e| invalid(format!("UCCSD tau_vvvv GEMM: {e}")))?;

            // 2. tau_ovvv on spin sector s (only needed when t1 != 0):
            let ov_list = &ov_by_spinsum[s];
            if has_t1 && !ov_list.is_empty() {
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
                .map_err(|e| invalid(format!("UCCSD tau_ovvv GEMM: {e}")))?;
                for (r_idx, &(i, j)) in op.iter().enumerate() {
                    for (c_idx, &(m, a)) in ov_list.iter().enumerate() {
                        tau_ovvv[[i, j, m, a]] = dst_ovvv[[r_idx, c_idx]];
                    }
                }
            }

            // 3. W_{mnij} and tau_wmnij accumulated directly into dst_ladder:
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
                .map_err(|e| invalid(format!("UCCSD W_mnij GEMM: {e}")))?;
            gemm_view(1.0, w_blk.t(), tau_blk.view(), 1.0, dst_ladder.view_mut())
                .map_err(|e| invalid(format!("UCCSD tau_wmnij GEMM: {e}")))?;

            for (r_idx, &(i, j)) in op.iter().enumerate() {
                let e_ij = mo_e_o[i] + mo_e_o[j];
                for (c_idx, &(a, b)) in vp.iter().enumerate() {
                    let ia = i * nvir + a;
                    let ja = j * nvir + a;
                    let ib = i * nvir + b;
                    let jb = j * nvir + b;
                    let mut r = dst_ladder[[r_idx, c_idx]]
                        + (h_ring[[ia, jb]] - h_ring[[ja, ib]])
                        - (h_ring[[ib, ja]] - h_ring[[jb, ia]]);

                    if has_t1 {
                        for e in 0..nvir {
                            r += t2[[i, j, a, e]] * f_be_mod[[b, e]]
                                - t2[[i, j, b, e]] * f_be_mod[[a, e]];
                            r += -t1[[i, e]] * eris.ovvv[[j, e, a, b]]
                                + t1[[j, e]] * eris.ovvv[[i, e, a, b]];
                        }
                        for m in 0..nocc {
                            r -= t2[[i, m, a, b]] * f_mj_mod[[m, j]]
                                - t2[[j, m, a, b]] * f_mj_mod[[m, i]];
                            r += -t1[[m, a]] * eris.ooov[[i, j, m, b]]
                                + t1[[m, b]] * eris.ooov[[i, j, m, a]];
                            r += t1[[m, b]] * tau_ovvv[[i, j, m, a]]
                                - t1[[m, a]] * tau_ovvv[[i, j, m, b]];
                        }
                    } else {
                        for e in 0..nvir {
                            r += t2[[i, j, a, e]] * f_be_mod[[b, e]]
                                - t2[[i, j, b, e]] * f_be_mod[[a, e]];
                        }
                        for m in 0..nocc {
                            r -= t2[[i, m, a, b]] * f_mj_mod[[m, j]]
                                - t2[[j, m, a, b]] * f_mj_mod[[m, i]];
                        }
                    }

                    let val = r / (e_ij - mo_e_v[a] - mo_e_v[b]);
                    t2new[[i, j, a, b]] = val;
                    t2new[[j, i, a, b]] = -val;
                    t2new[[i, j, b, a]] = -val;
                    t2new[[j, i, b, a]] = val;
                }
            }
        }

        Ok(UccsdAmplitudes {
            t1: t1new,
            t2: t2new,
        })
    }

    /// Pack `(t1, t2)` into a 1D vector of unique spin-conserving amplitudes (`t1` + `i > j, a > b` of `t2`).
    pub fn amplitudes_to_vector(&self, amps: &UccsdAmplitudes) -> Vec<Real> {
        let nocc = self.eris.nocc;
        let nvir = self.eris.nvir;
        let mut vec = Vec::new();
        for i in 0..nocc {
            for a in 0..nvir {
                if self.is_same_spin_ov(i, a) {
                    vec.push(amps.t1[[i, a]]);
                }
            }
        }
        for i in 0..nocc {
            for j in 0..i {
                let s_ij = (i < self.eris.noa) as u8 + (j < self.eris.noa) as u8;
                for a in 0..nvir {
                    for b in 0..a {
                        let s_ab = (a < self.eris.nva) as u8 + (b < self.eris.nva) as u8;
                        if s_ij == s_ab {
                            vec.push(amps.t2[[i, j, a, b]]);
                        }
                    }
                }
            }
        }
        vec
    }

    /// Unpack a 1D vector of unique spin-conserving amplitudes back into [`UccsdAmplitudes`].
    pub fn vector_to_amplitudes(&self, vec: &[Real]) -> Result<UccsdAmplitudes> {
        let nocc = self.eris.nocc;
        let nvir = self.eris.nvir;
        let mut t1 = Array2::<Real>::zeros((nocc, nvir));
        let mut t2 = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
        let mut idx = 0usize;
        for i in 0..nocc {
            for a in 0..nvir {
                if self.is_same_spin_ov(i, a) {
                    if idx >= vec.len() {
                        return Err(invalid("Uccsd::vector_to_amplitudes buffer underrun in t1"));
                    }
                    t1[[i, a]] = vec[idx];
                    idx += 1;
                }
            }
        }
        for i in 0..nocc {
            for j in 0..i {
                let s_ij = (i < self.eris.noa) as u8 + (j < self.eris.noa) as u8;
                for a in 0..nvir {
                    for b in 0..a {
                        let s_ab = (a < self.eris.nva) as u8 + (b < self.eris.nva) as u8;
                        if s_ij == s_ab {
                            if idx >= vec.len() {
                                return Err(invalid(
                                    "Uccsd::vector_to_amplitudes buffer underrun in t2",
                                ));
                            }
                            let val = vec[idx];
                            idx += 1;
                            t2[[i, j, a, b]] = val;
                            t2[[j, i, a, b]] = -val;
                            t2[[i, j, b, a]] = -val;
                            t2[[j, i, b, a]] = val;
                        }
                    }
                }
            }
        }
        if idx != vec.len() {
            return Err(invalid("Uccsd::vector_to_amplitudes length mismatch"));
        }
        Ok(UccsdAmplitudes { t1, t2 })
    }

    /// Run the iterative UCCSD solver to convergence.
    pub fn kernel(&self) -> Result<UccsdResult> {
        let (e_mp2, mut amps) = self.init_amps();
        let nocc = self.eris.nocc;
        if self.options.mbpt2 || nocc == 0 || self.eris.nvir == 0 {
            let e_corr = self.energy(&amps);
            let sum_sq: Real = amps.t1.iter().map(|&x| x * x).sum();
            let t1_diag = if nocc > 0 {
                (sum_sq / ((2 * nocc) as Real)).sqrt()
            } else {
                0.0
            };
            return Ok(UccsdResult {
                converged: true,
                cycles: 0,
                e_hf: self.eris.e_hf,
                e_mp2,
                e_corr,
                e_tot: self.eris.e_hf + e_corr,
                e_t: None,
                amplitudes: amps,
                norm_t: 0.0,
                energy_delta: 0.0,
                t1_diagnostic: t1_diag,
            });
        }

        let mut eold = self.energy(&amps);
        let plan = self.build_sector_plan();
        let mut diis = self
            .options
            .diis
            .then(|| CcDiis::new(self.options.diis_space));
        let alpha = self.options.iterative_damping;
        let mut converged = false;
        let mut cycles = 0usize;
        let mut norm_t = Real::INFINITY;
        let mut energy_delta = Real::INFINITY;

        for istep in 0..self.options.max_cycles {
            let mut next_amps = self.update_amps_with_plan(&amps, &plan)?;
            let vec_old = self.amplitudes_to_vector(&amps);
            let mut vec_new = self.amplitudes_to_vector(&next_amps);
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

            amps = next_amps;
            let eccsd = self.energy(&amps);
            if !eccsd.is_finite() || !norm_t.is_finite() {
                return Err(invalid(
                    "UCCSD iteration produced non-finite energy or amplitude norm",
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

        let e_corr = eold;
        let sum_sq: Real = amps.t1.iter().map(|&x| x * x).sum();
        let t1_diag = if nocc > 0 {
            (sum_sq / ((2 * nocc) as Real)).sqrt()
        } else {
            0.0
        };
        Ok(UccsdResult {
            converged,
            cycles,
            e_hf: self.eris.e_hf,
            e_mp2,
            e_corr,
            e_tot: self.eris.e_hf + e_corr,
            e_t: None,
            amplitudes: amps,
            norm_t,
            energy_delta,
            t1_diagnostic: t1_diag,
        })
    }

    /// Solve UCCSD and immediately evaluate the perturbative `(T)` triples correction.
    pub fn kernel_with_t(&self) -> Result<UccsdResult> {
        let mut res = self.kernel()?;
        let e_t = uccsd_t(&self.eris, &res.amplitudes)?;
        res.e_t = Some(e_t);
        Ok(res)
    }
}

/// Evaluate the Unrestricted `UCCSD(T)` perturbative triples energy correction in Hartree
/// (`Watts, Gauss & Bartlett, J. Chem. Phys. 98, 8718 (1993)` / `pyscf/cc/gccsd_t.py`).
pub fn uccsd_t(eris: &UccsdEris, amps: &UccsdAmplitudes) -> Result<Real> {
    let nocc = eris.nocc;
    let nvir = eris.nvir;
    if nocc < 3 || nvir < 3 {
        return Ok(0.0);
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

    // Order virtual pairs (b > c) contiguously by spin sum s_b + s_c in {0, 1, 2}
    // so inner contractions become contiguous SIMD-friendly slice DAXPYs:
    let mut vpairs_by_spin: [Vec<(usize, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for b in 1..nvir {
        let sb = (b < eris.nva) as usize;
        for c in 0..b {
            let sc = (c < eris.nva) as usize;
            vpairs_by_spin[sb + sc].push((b, c));
        }
    }
    let mut pair_idx = vec![0usize; v2];
    let mut spin_pair_range: [ std::ops::Range<usize>; 3 ] = [0..0, 0..0, 0..0];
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

    // Pre-pack ovvv[p, e, bc] and t2[p, m, bc] along the spin-ordered bc pairs:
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

    // Pre-classify virtual triples (a > b > c) by total spin s_a + s_b + s_c in {0, 1, 2, 3}:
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

    let mut et = 0.0;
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
                    }
                }
                // P(i/jk) X(i, j, k, a, b, c) = X(i, j, k, a, b, c) - X(j, i, k, a, b, c) - X(k, j, i, a, b, c)
                // where X(p, q, r, a, b, c) = -\sum_e t_{qr}^{ae} <pe||bc> - \sum_m t_{pm}^{bc} <qr||ma>.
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

                for &(a, b, c, bc_idx, ac_idx, ab_idx) in &vtriples_by_spin[s_ijk] {
                    // Since b > c, a > c, and a > b (so p_i(c, b, a) = -p_i(c, a, b)):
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
                    et += (w * v) / denom;
                }
            }
        }
    }
    Ok(et)
}

/// Spin-orbital unrelaxed 1-RDM blocks `(doo, dov, dvo, dvv)` (`pyscf/cc/gccsd_rdm.py`).
#[derive(Debug, Clone)]
pub struct UccsdGamma1 {
    /// Occupied-occupied block `(nocc, nocc)`.
    pub doo: Array2<Real>,
    /// Occupied-virtual block `(nocc, nvir)`.
    pub dov: Array2<Real>,
    /// Virtual-occupied block `(nvir, nocc)`.
    pub dvo: Array2<Real>,
    /// Virtual-virtual block `(nvir, nvir)`.
    pub dvv: Array2<Real>,
}

/// Compute unrelaxed [`UccsdGamma1`] using perturbation-approximate `l1 = t1`, `l2 = t2`.
pub fn uccsd_gamma1_unrelaxed(amps: &UccsdAmplitudes) -> UccsdGamma1 {
    let t1 = &amps.t1;
    let t2 = &amps.t2;
    let (nocc, nvir) = t1.dim();
    if nocc == 0 || nvir == 0 {
        return UccsdGamma1 {
            doo: Array2::zeros((nocc, nocc)),
            dov: t1.clone(),
            dvo: Array2::zeros((nvir, nocc)),
            dvv: Array2::zeros((nvir, nvir)),
        };
    }

    let mut xtv = Array2::<Real>::zeros((nocc, nocc));
    let _ = gemm_view(1.0, t1.view(), t1.t(), 0.0, xtv.view_mut());

    // xt1[m, i] = 1/2 \sum_{nef} l2[m, n, e, f] * t2[i, n, e, f]
    let mut xt1 = Array2::<Real>::zeros((nocc, nocc));
    {
        let t2_o = t2
            .view()
            .into_shape_with_order((nocc, nocc * nvir * nvir))
            .unwrap();
        let _ = gemm_view(0.5, t2_o, t2_o.t(), 0.0, xt1.view_mut());
    }

    let mut doo = Array2::<Real>::zeros((nocc, nocc));
    for i in 0..nocc {
        for j in 0..nocc {
            doo[[i, j]] = -xtv[[j, i]] - xt1[[i, j]];
        }
    }

    // xt2[e, a] = 1/2 \sum_{mnf} t2[m, n, e, f] * l2[m, n, a, f] = 1/2 \sum_{mnf} t2[m, n, f, e] * t2[m, n, f, a]
    let mut xt2 = Array2::<Real>::zeros((nvir, nvir));
    {
        let t2_v = t2
            .view()
            .into_shape_with_order((nocc * nocc * nvir, nvir))
            .unwrap();
        let _ = gemm_view(0.5, t2_v.t(), t2_v, 0.0, xt2.view_mut());
    }

    let mut dvv = xt2.clone();
    let _ = gemm_view(1.0, t1.t(), t1.view(), 1.0, dvv.view_mut());

    let mut dvo = Array2::<Real>::zeros((nvir, nocc));
    for a in 0..nvir {
        for i in 0..nocc {
            let mut acc = t1[[i, a]];
            for m in 0..nocc {
                acc -= (xtv[[i, m]] + xt1[[m, i]]) * t1[[m, a]];
                for e in 0..nvir {
                    acc += t2[[i, m, a, e]] * t1[[m, e]];
                }
            }
            for e in 0..nvir {
                acc -= t1[[i, e]] * xt2[[a, e]];
            }
            dvo[[a, i]] = acc;
        }
    }

    UccsdGamma1 {
        doo,
        dov: t1.clone(),
        dvo,
        dvv,
    }
}

/// Assemble the spin-resolved α and β 1-RDM matrices `[dm_alpha, dm_beta]` from [`UccsdGamma1`].
///
/// When `mo_coeff_a` and `mo_coeff_b` are provided (`(nao, noa + nva)` and `(nao, nob + nvb)`),
/// returns `[ΔP_α^AO, ΔP_β^AO]` in the AO basis. In the closed-shell limit (`noa == nob`,
/// `F_α == F_β`), `dm_alpha + dm_beta` reproduces [`build_rccsd_rdm1`] to machine precision.
pub fn build_uccsd_rdm1(
    d1: &UccsdGamma1,
    noa: usize,
    nob: usize,
    nva: usize,
    nvb: usize,
    mo_coeff: Option<(&Array2<Real>, &Array2<Real>)>,
    with_mf: bool,
) -> [Array2<Real>; 2] {
    let nmo_a = noa + nva;
    let nmo_b = nob + nvb;
    let mut dma = Array2::<Real>::zeros((nmo_a, nmo_a));
    let mut dmb = Array2::<Real>::zeros((nmo_b, nmo_b));

    for i in 0..noa {
        for j in 0..noa {
            dma[[i, j]] = 0.5 * (d1.doo[[i, j]] + d1.doo[[j, i]]);
        }
        if with_mf {
            dma[[i, i]] += 1.0;
        }
        for a in 0..nva {
            let val = 0.5 * (d1.dov[[i, a]] + d1.dvo[[a, i]]);
            dma[[i, noa + a]] = val;
            dma[[noa + a, i]] = val;
        }
    }
    for a in 0..nva {
        for b in 0..nva {
            dma[[noa + a, noa + b]] = 0.5 * (d1.dvv[[a, b]] + d1.dvv[[b, a]]);
        }
    }

    for i in 0..nob {
        let io = noa + i;
        for j in 0..nob {
            let jo = noa + j;
            dmb[[i, j]] = 0.5 * (d1.doo[[io, jo]] + d1.doo[[jo, io]]);
        }
        if with_mf {
            dmb[[i, i]] += 1.0;
        }
        for a in 0..nvb {
            let av = nva + a;
            let val = 0.5 * (d1.dov[[io, av]] + d1.dvo[[av, io]]);
            dmb[[i, nob + a]] = val;
            dmb[[nob + a, i]] = val;
        }
    }
    for a in 0..nvb {
        let av = nva + a;
        for b in 0..nvb {
            let bv = nva + b;
            dmb[[nob + a, nob + b]] = 0.5 * (d1.dvv[[av, bv]] + d1.dvv[[bv, av]]);
        }
    }

    if let Some((mo_a, mo_b)) = mo_coeff {
        dma = mo_a.dot(&dma.dot(&mo_a.t()));
        dmb = mo_b.dot(&dmb.dot(&mo_b.t()));
    }
    [dma, dmb]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_packed_eri_and_mo(nao: usize, nmo: usize) -> (Vec<Real>, Array2<Real>) {
        let np = nao * (nao + 1) / 2;
        let eri: Vec<Real> = (0..np * (np + 1) / 2)
            .map(|i| {
                let diag = {
                    let mut p = 0usize;
                    while (p + 1) * (p + 2) / 2 <= i {
                        p += 1;
                    }
                    i == p * (p + 1) / 2 + p
                };
                if diag {
                    0.35 + 0.02 * ((i % 13) as Real)
                } else {
                    0.015 * (((i * 19 + 5) % 43) as Real - 21.0) / 21.0
                }
            })
            .collect();
        let mo = Array2::from_shape_fn((nao, nmo), |(mu, p)| {
            if mu == p {
                0.9
            } else {
                0.08 * (((mu * 7 + p * 13 + 3) as Real).sin())
            }
        });
        (eri, mo)
    }

    #[test]
    fn uccsd_matches_rccsd_and_ccsd_t_in_closed_shell_limit() {
        let nao = 6;
        let nmo = 5;
        let nocc = 2;
        let nvir = nmo - nocc;
        let (packed_eri, mo_act) = synthetic_packed_eri_and_mo(nao, nmo);

        let mut fock_mo = Array2::<Real>::zeros((nmo, nmo));
        let diag = [-1.45, -0.82, 0.45, 0.95, 1.55];
        for p in 0..nmo {
            fock_mo[[p, p]] = diag[p];
            for q in 0..p {
                let v = 0.01 * (((p * 5 + q * 3 + 1) as Real).cos());
                fock_mo[[p, q]] = v;
                fock_mo[[q, p]] = v;
            }
        }
        let e_hf = -4.25;

        let (oooo, ovoo, ovov, oovv, ovvo, ovvv, vvvv) =
            transform_packed_ao_eri_blocks(&packed_eri, nao, &mo_act, nocc).unwrap();
        let r_eris = RccsdEris {
            fock: fock_mo.clone(),
            mo_energy: Array1::from_iter((0..nmo).map(|p| fock_mo[[p, p]])),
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
        };

        let mo_packed = transform_packed_ao_eri_pairs(&packed_eri, nao, &mo_act).unwrap();
        let occ_idx: Vec<usize> = (0..nocc).collect();
        let vir_idx: Vec<usize> = (nocc..nmo).collect();
        let u_eris = UccsdEris::from_spatial_mo_pairs(
            &fock_mo, &fock_mo, &mo_packed, nmo, &occ_idx, &vir_idx, &occ_idx, &vir_idx, e_hf,
        )
        .unwrap();

        for level_shift in [0.0, 0.08] {
            let opts = RccsdOptions {
                max_cycles: 50,
                conv_tol: 1e-13,
                conv_tol_normt: 1e-12,
                level_shift,
                ..Default::default()
            };
            let r_solver = Rccsd::new(r_eris.clone(), opts);
            let u_solver = Uccsd::new(u_eris.clone(), opts);
            let (_, r_a0) = r_solver.init_amps();
            let (_, u_a0) = u_solver.init_amps();
            let r_a1 = r_solver.update_amps(&r_a0).unwrap();
            let u_a1 = u_solver.update_amps(&u_a0).unwrap();
            assert!(
                (r_solver.energy(&r_a1) - u_solver.energy(&u_a1)).abs() < 1e-14,
                "1st step energy mismatch: {} vs {}",
                r_solver.energy(&r_a1),
                u_solver.energy(&u_a1)
            );
            let r_res = r_solver.kernel_with_t().unwrap();
            let u_res = u_solver.kernel_with_t().unwrap();

            assert!(r_res.converged && u_res.converged);
            assert!(
                (r_res.e_mp2 - u_res.e_mp2).abs() < 1e-13,
                "MP2 mismatch: {} vs {}",
                r_res.e_mp2,
                u_res.e_mp2
            );
            assert!(
                (r_res.e_corr - u_res.e_corr).abs() < 1e-12,
                "CCSD mismatch (shift={level_shift}): {} vs {}",
                r_res.e_corr,
                u_res.e_corr
            );
            assert!(
                (r_res.e_t.unwrap() - u_res.e_t.unwrap()).abs() < 1e-12,
                "CCSD(T) mismatch (shift={level_shift}): {} vs {}",
                r_res.e_t.unwrap(),
                u_res.e_t.unwrap()
            );
            assert!((r_res.t1_diagnostic - u_res.t1_diagnostic).abs() < 1e-12);

            let r_gamma1 = rccsd_gamma1_unrelaxed(&r_res.amplitudes);
            let r_dm = build_rccsd_rdm1(&r_gamma1, Some(&mo_act), false);
            let u_gamma1 = uccsd_gamma1_unrelaxed(&u_res.amplitudes);
            let [u_dma, u_dmb] = build_uccsd_rdm1(
                &u_gamma1,
                nocc,
                nocc,
                nvir,
                nvir,
                Some((&mo_act, &mo_act)),
                false,
            );
            let u_dm_tot = &u_dma + &u_dmb;
            let max_dm_diff = (&r_dm - &u_dm_tot)
                .iter()
                .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
            assert!(
                max_dm_diff < 1e-12,
                "1-RDM mismatch: max_diff = {max_dm_diff}"
            );
        }
    }

    #[test]
    fn uccsd_open_shell_doublet_and_spin_swap_symmetry() {
        let nao = 6;
        let nmo = 5;
        let noa = 2;
        let nob = 1;
        let nva = nmo - noa;
        let nvb = nmo - nob;
        let (packed_eri, mo_act) = synthetic_packed_eri_and_mo(nao, nmo);
        let mo_packed = transform_packed_ao_eri_pairs(&packed_eri, nao, &mo_act).unwrap();

        let fock_a = Array2::from_diag(&Array1::from_vec(vec![-1.35, -0.55, 0.42, 0.91, 1.48]));
        let fock_b = Array2::from_diag(&Array1::from_vec(vec![-1.28, 0.15, 0.50, 0.96, 1.54]));
        let occ_a: Vec<usize> = (0..noa).collect();
        let vir_a: Vec<usize> = (noa..nmo).collect();
        let occ_b: Vec<usize> = (0..nob).collect();
        let vir_b: Vec<usize> = (nob..nmo).collect();

        let eris_ab = UccsdEris::from_spatial_mo_pairs(
            &fock_a, &fock_b, &mo_packed, nmo, &occ_a, &vir_a, &occ_b, &vir_b, -3.5,
        )
        .unwrap();
        let eris_ba = UccsdEris::from_spatial_mo_pairs(
            &fock_b, &fock_a, &mo_packed, nmo, &occ_b, &vir_b, &occ_a, &vir_a, -3.5,
        )
        .unwrap();

        let opts = RccsdOptions {
            max_cycles: 40,
            conv_tol: 1e-11,
            conv_tol_normt: 1e-10,
            ..Default::default()
        };
        let res_ab = Uccsd::new(eris_ab, opts).kernel_with_t().unwrap();
        let res_ba = Uccsd::new(eris_ba, opts).kernel_with_t().unwrap();

        assert!(res_ab.converged && res_ba.converged);
        assert!(res_ab.e_corr < 0.0);
        assert!((res_ab.e_mp2 - res_ba.e_mp2).abs() < 1e-14);
        assert!((res_ab.e_corr - res_ba.e_corr).abs() < 1e-12);
        assert!((res_ab.e_t.unwrap() - res_ba.e_t.unwrap()).abs() < 1e-13);

        let g_ab = uccsd_gamma1_unrelaxed(&res_ab.amplitudes);
        let [dma_ab, dmb_ab] =
            build_uccsd_rdm1(&g_ab, noa, nob, nva, nvb, Some((&mo_act, &mo_act)), false);
        let g_ba = uccsd_gamma1_unrelaxed(&res_ba.amplitudes);
        let [dma_ba, dmb_ba] =
            build_uccsd_rdm1(&g_ba, nob, noa, nvb, nva, Some((&mo_act, &mo_act)), false);

        for ((&x, &y), (&u, &v)) in dma_ab
            .iter()
            .zip(dmb_ba.iter())
            .zip(dmb_ab.iter().zip(dma_ba.iter()))
        {
            assert!((x - y).abs() < 1e-12);
            assert!((u - v).abs() < 1e-12);
        }
    }
}
