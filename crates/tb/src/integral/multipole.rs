//! Multipole integrals
//!
//! Reference: tblite/src/tblite/integral/multipole.f90

use mctc::env::{Error as MctcError, Real};
use mctc::io::{Lattice, Structure};
use ndarray::{Array1, Array2, ArrayView2};
use std::array::from_fn;
use std::sync::OnceLock;

use crate::adjlist::AdjacencyList;
use crate::basis::r#type::BasisSet;
use crate::basis::r#type::Cgto;
use crate::integral::dipole::{Basis as DipoleBasis, DipoleIntegrals};
use crate::integral::overlap::Basis as OverlapBasis;
use crate::integral::overlap::{
    form_product, horizontal_shift, overlap_1d, transform0, LMAP, LX, MAXL, MAXL2, MLAO, MSAO,
    SQRT_PI3,
};
use crate::integral::quadrupole::QuadrupoleIntegrals;

/// Multipole integrals container
pub struct MultipoleIntegrals {
    /// Monopole (overlap) integrals
    pub overlap: Array2<Real>,
    /// Dipole integrals [x, y, z]
    pub dipole: DipoleIntegrals,
    /// Quadrupole integrals [xx, xy, xz, yy, yz, zz]
    pub quadrupole: QuadrupoleIntegrals,
}

/// Workspace-backed multipole kernel output and scratch buffers.
///
/// The kernel evaluates overlap, dipole and quadrupole together for one shell pair,
/// reusing the primitive recurrences across all operator components.
#[derive(Debug, Clone)]
pub struct MultipoleCgtoWorkspace {
    nao_i: usize,
    nao_j: usize,
    cart_rows: usize,
    cart_cols: usize,
    /// Overlap block in spherical AO basis [nao_j, nao_i]
    pub overlap: Array2<Real>,
    /// Dipole blocks in spherical AO basis [3][nao_j, nao_i]
    pub dipole: DipoleIntegrals,
    /// Quadrupole blocks in spherical AO basis [6][nao_j, nao_i]
    pub quadrupole: QuadrupoleIntegrals,
    overlap_cart: Array2<Real>,
    dipole_cart: [Array2<Real>; 3],
    quadrupole_cart: [Array2<Real>; 6],
}

impl Default for MultipoleCgtoWorkspace {
    fn default() -> Self {
        Self {
            nao_i: 0,
            nao_j: 0,
            cart_rows: 0,
            cart_cols: 0,
            overlap: Array2::zeros((0, 0)),
            dipole: zeros_array2::<3>(0, 0),
            quadrupole: zeros_array2::<6>(0, 0),
            overlap_cart: Array2::zeros((0, 0)),
            dipole_cart: zeros_array2::<3>(0, 0),
            quadrupole_cart: zeros_array2::<6>(0, 0),
        }
    }
}

impl MultipoleCgtoWorkspace {
    fn ensure_dims(&mut self, nao_i: usize, nao_j: usize, cart_rows: usize, cart_cols: usize) {
        let same_dims = self.nao_i == nao_i
            && self.nao_j == nao_j
            && self.cart_rows == cart_rows
            && self.cart_cols == cart_cols;
        if same_dims {
            return;
        }

        self.nao_i = nao_i;
        self.nao_j = nao_j;
        self.cart_rows = cart_rows;
        self.cart_cols = cart_cols;

        self.overlap = Array2::zeros((nao_j, nao_i));
        self.dipole = zeros_array2::<3>(nao_j, nao_i);
        self.quadrupole = zeros_array2::<6>(nao_j, nao_i);

        self.overlap_cart = Array2::zeros((cart_rows, cart_cols));
        self.dipole_cart = zeros_array2::<3>(cart_rows, cart_cols);
        self.quadrupole_cart = zeros_array2::<6>(cart_rows, cart_cols);
    }

    fn reset(&mut self) {
        self.overlap.fill(0.0);
        fill_array2(&mut self.dipole, 0.0);
        fill_array2(&mut self.quadrupole, 0.0);
        self.overlap_cart.fill(0.0);
        fill_array2(&mut self.dipole_cart, 0.0);
        fill_array2(&mut self.quadrupole_cart, 0.0);
    }
}

fn zeros_array2<const N: usize>(rows: usize, cols: usize) -> [Array2<Real>; N] {
    from_fn(|_| Array2::zeros((rows, cols)))
}

fn fill_array2<const N: usize>(items: &mut [Array2<Real>; N], value: Real) {
    for item in items.iter_mut() {
        item.fill(value);
    }
}

/// Compute overlap, dipole and quadrupole blocks together for a CGTO pair.
///
/// The operator center matches tblite: moments are built around the `i` center.
pub(crate) fn multipole_cgto_into(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    workspace: &mut MultipoleCgtoWorkspace,
) {
    let nao_i = MSAO[cgto_i.angular];
    let nao_j = MSAO[cgto_j.angular];
    let cart_rows = MLAO[cgto_j.angular];
    let cart_cols = MLAO[cgto_i.angular];
    workspace.ensure_dims(nao_i, nao_j, cart_rows, cart_cols);
    workspace.reset();

    let max_lsum = cgto_i.angular + cgto_j.angular;

    // Hoist the Cartesian exponent tables out of the primitive loops: they depend
    // only on the shell angular momenta, so recomputing them per primitive pair
    // repeated the same `LX`/`LMAP` lookups. Values and traversal order are
    // unchanged.
    let mut li_cart = [[0usize; 3]; MLAO[MAXL]];
    let mut lj_cart = [[0usize; 3]; MLAO[MAXL]];
    for (cart, entry) in li_cart.iter_mut().enumerate().take(cart_cols) {
        let idx = cart + LMAP[cgto_i.angular];
        *entry = [LX[0][idx], LX[1][idx], LX[2][idx]];
    }
    for (cart, entry) in lj_cart.iter_mut().enumerate().take(cart_rows) {
        let idx = cart + LMAP[cgto_j.angular];
        *entry = [LX[0][idx], LX[1][idx], LX[2][idx]];
    }

    // Slice the primitive tables to `nprim` once so the primitive loops walk
    // slices instead of indexing `Vec`s whose length the optimizer cannot relate
    // to `nprim`. Traversal order is unchanged.
    let exponents_i = &cgto_i.exponents[..cgto_i.nprim];
    let coefficients_i = &cgto_i.coefficients[..cgto_i.nprim];
    let exponents_j = &cgto_j.exponents[..cgto_j.nprim];
    let coefficients_j = &cgto_j.coefficients[..cgto_j.nprim];

    for (&ai, &ci) in exponents_i.iter().zip(coefficients_i) {
        for (&aj, &cj) in exponents_j.iter().zip(coefficients_j) {
            let eab = ai + aj;
            let oab: Real = 1.0 / eab;
            let est = ai * aj * r2 * oab;
            if est > intcut {
                continue;
            }

            let pre = (-est).exp() * SQRT_PI3 * oab.sqrt().powi(3);
            let rpi = [-vec[0] * aj * oab, -vec[1] * aj * oab, -vec[2] * aj * oab];
            let rpj = [vec[0] * ai * oab, vec[1] * ai * oab, vec[2] * ai * oab];

            let mut s1d = [0.0; MAXL2 + 3];
            for (l, value) in s1d.iter_mut().enumerate().take(max_lsum + 3) {
                *value = overlap_1d(l, eab);
            }
            let cc = ci * cj * pre;

            for (mli, li) in li_cart.iter().enumerate().take(cart_cols) {
                for (mlj, lj) in lj_cart.iter().enumerate().take(cart_rows) {
                    let mut m0 = [0.0; 3];
                    let mut m1 = [0.0; 3];
                    let mut m2 = [0.0; 3];

                    for k in 0..3 {
                        let mut vv = [0.0; MAXL2 + 1];
                        let mut vi = [0.0; MAXL + 1];
                        let mut vj = [0.0; MAXL + 1];
                        vi[li[k]] = 1.0;
                        vj[lj[k]] = 1.0;

                        horizontal_shift(rpi[k], li[k], &mut vi);
                        horizontal_shift(rpj[k], lj[k], &mut vj);
                        form_product(&vi, &vj, li[k], lj[k], &mut vv);

                        // `windows(3)` hands the (l, l+1, l+2) triple of `s1d` to
                        // the body as one fixed-length slice, so the three shifted
                        // reads need no separate bounds check.
                        for (&coeff, s) in vv[..=li[k] + lj[k]].iter().zip(s1d.windows(3)) {
                            m0[k] += s[0] * coeff;
                            m1[k] += s[1] * coeff;
                            m2[k] += s[2] * coeff;
                        }
                    }

                    let overlap = m0[0] * m0[1] * m0[2];
                    let mx1 = m1[0] * m0[1] * m0[2];
                    let my1 = m0[0] * m1[1] * m0[2];
                    let mz1 = m0[0] * m0[1] * m1[2];
                    let mxx = m2[0] * m0[1] * m0[2];
                    let myy = m0[0] * m2[1] * m0[2];
                    let mzz = m0[0] * m0[1] * m2[2];
                    let mxy = m1[0] * m1[1] * m0[2];
                    let mxz = m1[0] * m0[1] * m1[2];
                    let myz = m0[0] * m1[1] * m1[2];

                    let px = rpi[0];
                    let py = rpi[1];
                    let pz = rpi[2];

                    let dipole_x = (m1[0] + px * m0[0]) * m0[1] * m0[2];
                    let dipole_y = m0[0] * (m1[1] + py * m0[1]) * m0[2];
                    let dipole_z = m0[0] * m0[1] * (m1[2] + pz * m0[2]);

                    let xx = px * px * overlap + 2.0 * px * mx1 + mxx;
                    let yy = py * py * overlap + 2.0 * py * my1 + myy;
                    let zz = pz * pz * overlap + 2.0 * pz * mz1 + mzz;
                    let xy = px * py * overlap + px * my1 + py * mx1 + mxy;
                    let xz = px * pz * overlap + px * mz1 + pz * mx1 + mxz;
                    let yz = py * pz * overlap + py * mz1 + pz * my1 + myz;

                    workspace.overlap_cart[[mlj, mli]] += cc * overlap;
                    workspace.dipole_cart[0][[mlj, mli]] += cc * dipole_x;
                    workspace.dipole_cart[1][[mlj, mli]] += cc * dipole_y;
                    workspace.dipole_cart[2][[mlj, mli]] += cc * dipole_z;
                    workspace.quadrupole_cart[0][[mlj, mli]] += cc * xx;
                    workspace.quadrupole_cart[1][[mlj, mli]] += cc * xy;
                    workspace.quadrupole_cart[2][[mlj, mli]] += cc * xz;
                    workspace.quadrupole_cart[3][[mlj, mli]] += cc * yy;
                    workspace.quadrupole_cart[4][[mlj, mli]] += cc * yz;
                    workspace.quadrupole_cart[5][[mlj, mli]] += cc * zz;
                }
            }
        }
    }

    transform0(
        cgto_j.angular,
        cgto_i.angular,
        &workspace.overlap_cart,
        &mut workspace.overlap,
    );
    for k in 0..3 {
        transform0(
            cgto_j.angular,
            cgto_i.angular,
            &workspace.dipole_cart[k],
            &mut workspace.dipole[k],
        );
    }
    for k in 0..6 {
        transform0(
            cgto_j.angular,
            cgto_i.angular,
            &workspace.quadrupole_cart[k],
            &mut workspace.quadrupole[k],
        );
    }

    apply_traceless_cartesian_projection(&mut workspace.quadrupole);
}

fn apply_traceless_cartesian_projection(quadrupole: &mut QuadrupoleIntegrals) {
    let (nao_j, nao_i) = quadrupole[0].dim();
    for j in 0..nao_j {
        for i in 0..nao_i {
            let qxx = quadrupole[0][[j, i]];
            let qxy = quadrupole[1][[j, i]];
            let qxz = quadrupole[2][[j, i]];
            let qyy = quadrupole[3][[j, i]];
            let qyz = quadrupole[4][[j, i]];
            let qzz = quadrupole[5][[j, i]];
            let tr = 0.5 * (qxx + qyy + qzz);

            quadrupole[0][[j, i]] = 1.5 * qxx - tr;
            quadrupole[1][[j, i]] = 1.5 * qxy;
            quadrupole[2][[j, i]] = 1.5 * qxz;
            quadrupole[3][[j, i]] = 1.5 * qyy - tr;
            quadrupole[4][[j, i]] = 1.5 * qyz;
            quadrupole[5][[j, i]] = 1.5 * qzz - tr;
        }
    }
}

struct BasisAdapter<'a> {
    basis: &'a BasisSet,
    ntypes: usize,
}

impl<'a> BasisAdapter<'a> {
    #[cfg(test)]
    fn new(basis: &'a BasisSet) -> Self {
        let ntypes = basis.nsh_id.len();
        Self { basis, ntypes }
    }

    fn validate_for_structure(basis: &BasisSet, structure: &Structure) -> mctc::env::Result<()> {
        if basis.nsh_id.is_empty() {
            return Err(MctcError::InvalidInput(
                "basis.nsh_id is empty; cannot map shell types to species".to_string(),
            ));
        }

        for iat in 0..structure.natoms {
            let nsh_at = *basis.nsh_at.get(iat).ok_or_else(|| {
                MctcError::InvalidInput(format!(
                    "missing nsh_at mapping for atom {} (natoms={})",
                    iat, structure.natoms
                ))
            })?;
            let ish_at = *basis.ish_at.get(iat).ok_or_else(|| {
                MctcError::InvalidInput(format!(
                    "missing ish_at mapping for atom {} (natoms={})",
                    iat, structure.natoms
                ))
            })?;

            for local_ish in 0..nsh_at {
                let ish = ish_at + local_ish;
                let ityp = *basis.sh2type.get(ish).ok_or_else(|| {
                    MctcError::InvalidInput(format!(
                        "missing sh2type mapping for global shell {}",
                        ish
                    ))
                })?;
                if ityp >= basis.nsh_id.len() {
                    return Err(MctcError::InvalidInput(format!(
                        "invalid shell type index {} for shell {} (nsh_id len {})",
                        ityp,
                        ish,
                        basis.nsh_id.len()
                    )));
                }

                let nsh_for_type = basis.nsh_id[ityp];
                if local_ish >= nsh_for_type {
                    return Err(MctcError::InvalidInput(format!(
                        "local shell {} out of range for type {} (nsh_id={})",
                        local_ish, ityp, nsh_for_type
                    )));
                }

                let idx = local_ish
                    .checked_mul(basis.nsh_id.len())
                    .and_then(|v| v.checked_add(ityp))
                    .ok_or_else(|| {
                        MctcError::InvalidInput(format!(
                            "cgto index overflow for local shell {} type {}",
                            local_ish, ityp
                        ))
                    })?;
                let shells = basis.cgtos.get(idx).ok_or_else(|| {
                    MctcError::InvalidInput(format!(
                        "missing cgtos entry for local shell {} type {} (flat index {})",
                        local_ish, ityp, idx
                    ))
                })?;
                if shells.is_empty() {
                    return Err(MctcError::InvalidInput(format!(
                        "missing CGTO mapping for local shell {} type {}",
                        local_ish, ityp
                    )));
                }
            }
        }

        Ok(())
    }

    fn cgto_for_shell(&self, ish: usize, ityp: usize) -> &Cgto {
        let idx = ish
            .checked_mul(self.ntypes)
            .and_then(|v| v.checked_add(ityp))
            .expect("validated basis: cgto index overflow");
        self.basis
            .cgtos
            .get(idx)
            .and_then(|shells| shells.first())
            .expect("validated basis: missing CGTO mapping")
    }
}

impl<'a> OverlapBasis for BasisAdapter<'a> {
    fn nao(&self) -> usize {
        self.basis.nao()
    }

    fn nsh_id(&self, izp: usize) -> usize {
        *self
            .basis
            .nsh_id
            .get(izp)
            .expect("validated basis: missing nsh_id mapping")
    }

    fn nsh_at(&self, iat: usize) -> usize {
        *self
            .basis
            .nsh_at
            .get(iat)
            .expect("validated basis: missing nsh_at mapping")
    }

    fn ish_at(&self, iat: usize) -> usize {
        *self
            .basis
            .ish_at
            .get(iat)
            .expect("validated basis: missing ish_at mapping")
    }

    fn sh2type(&self, ish: usize) -> usize {
        *self
            .basis
            .sh2type
            .get(ish)
            .expect("validated basis: missing sh2type mapping")
    }

    fn iao_sh(&self, ish: usize) -> usize {
        *self
            .basis
            .iao_sh
            .get(ish)
            .expect("validated basis: missing iao_sh mapping")
    }

    fn cgto(&self, ish: usize, izp: usize) -> &Cgto {
        self.cgto_for_shell(ish, izp)
    }

    fn intcut(&self) -> Real {
        self.basis.intcut
    }

    fn cutoff(&self) -> Real {
        self.basis.realspace_cutoff(None)
    }
}

impl<'a> DipoleBasis for BasisAdapter<'a> {
    fn nao(&self) -> usize {
        self.basis.nao()
    }

    fn nsh_id(&self, izp: usize) -> usize {
        *self
            .basis
            .nsh_id
            .get(izp)
            .expect("validated basis: missing nsh_id mapping")
    }

    fn nsh_at(&self, iat: usize) -> usize {
        *self
            .basis
            .nsh_at
            .get(iat)
            .expect("validated basis: missing nsh_at mapping")
    }

    fn ish_at(&self, iat: usize) -> usize {
        *self
            .basis
            .ish_at
            .get(iat)
            .expect("validated basis: missing ish_at mapping")
    }

    fn sh2type(&self, ish: usize) -> usize {
        *self
            .basis
            .sh2type
            .get(ish)
            .expect("validated basis: missing sh2type mapping")
    }

    fn iao_sh(&self, ish: usize) -> usize {
        *self
            .basis
            .iao_sh
            .get(ish)
            .expect("validated basis: missing iao_sh mapping")
    }

    fn cgto(&self, ish: usize, izp: usize) -> &Cgto {
        self.cgto_for_shell(ish, izp)
    }

    fn intcut(&self) -> Real {
        self.basis.intcut
    }

    fn cutoff(&self) -> Real {
        self.basis.realspace_cutoff(None)
    }
}

const MULTIPOLE_OWNER_COMPONENTS: usize = 11;
const MULTIPOLE_OWNER_H1_COMPONENT: usize = 10;
const MULTIPOLE_OWNER_BATCH_BYTES: usize = 4 * 1024 * 1024;
const MULTIPOLE_OWNER_JOB_I_IS_HI: u32 = 1 << 31;

#[derive(Clone, Copy)]
#[repr(transparent)]
struct MultipoleOwnerJob(u32);

impl MultipoleOwnerJob {
    #[inline]
    fn new(translation_index: usize, i_is_hi: bool) -> Self {
        let translation_index =
            u32::try_from(translation_index).expect("multipole translation index exceeds u32");
        assert!(
            translation_index < MULTIPOLE_OWNER_JOB_I_IS_HI,
            "multipole translation index uses the owner orientation bit"
        );
        Self(translation_index | u32::from(i_is_hi) * MULTIPOLE_OWNER_JOB_I_IS_HI)
    }

    #[inline]
    fn translation_index(self) -> usize {
        (self.0 & !MULTIPOLE_OWNER_JOB_I_IS_HI) as usize
    }

    #[inline]
    fn i_is_hi(self) -> bool {
        self.0 & MULTIPOLE_OWNER_JOB_I_IS_HI != 0
    }
}

struct MultipoleShellPairOwner<'a> {
    lo_shell: usize,
    hi_shell: usize,
    lo_atom: usize,
    hi_atom: usize,
    lo_start: usize,
    hi_start: usize,
    lo_nao: usize,
    hi_nao: usize,
    cgto_lo: &'a Cgto,
    cgto_hi: &'a Cgto,
    jobs: Vec<MultipoleOwnerJob>,
    work: usize,
}

impl MultipoleShellPairOwner<'_> {
    #[inline]
    fn directed_value_count(&self) -> usize {
        self.lo_nao * self.hi_nao
    }

    #[inline]
    fn output_value_count(&self) -> usize {
        let directions = if self.lo_shell == self.hi_shell { 1 } else { 2 };
        directions * self.directed_value_count()
    }

    #[inline]
    fn estimated_output_bytes(&self) -> usize {
        self.output_value_count()
            .saturating_mul(std::mem::size_of::<[Real; MULTIPOLE_OWNER_COMPONENTS]>())
    }
}

struct MultipoleOwnerBlock {
    values: Vec<[Real; MULTIPOLE_OWNER_COMPONENTS]>,
}

impl MultipoleOwnerBlock {
    fn new(owner: &MultipoleShellPairOwner<'_>) -> Self {
        Self {
            values: vec![[0.0; MULTIPOLE_OWNER_COMPONENTS]; owner.output_value_count()],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_workspace_into_owner_direction(
    workspace: &MultipoleCgtoWorkspace,
    vec: &[Real; 3],
    field_i: Option<[Real; 3]>,
    field_j: Option<[Real; 3]>,
    direct: &mut [[Real; MULTIPOLE_OWNER_COMPONENTS]],
    mut reverse: Option<&mut [[Real; MULTIPOLE_OWNER_COMPONENTS]]>,
) {
    let (nao_j, nao_i) = workspace.overlap.dim();
    debug_assert_eq!(direct.len(), nao_j * nao_i);
    if let Some(reverse_values) = reverse.as_deref() {
        debug_assert_eq!(reverse_values.len(), nao_i * nao_j);
    }

    for jao in 0..nao_j {
        for iao in 0..nao_i {
            let s = workspace.overlap[[jao, iao]];
            let di = [
                workspace.dipole[0][[jao, iao]],
                workspace.dipole[1][[jao, iao]],
                workspace.dipole[2][[jao, iao]],
            ];
            let qi = [
                workspace.quadrupole[0][[jao, iao]],
                workspace.quadrupole[1][[jao, iao]],
                workspace.quadrupole[2][[jao, iao]],
                workspace.quadrupole[3][[jao, iao]],
                workspace.quadrupole[4][[jao, iao]],
                workspace.quadrupole[5][[jao, iao]],
            ];
            let needs_shift = reverse.is_some() || field_i.is_some();
            let (dj, qj) = if needs_shift {
                shift_operator_values(vec, s, &di, &qi)
            } else {
                ([0.0; 3], [0.0; 6])
            };

            let mut h1_value = 0.0;
            if let (Some(field_i), Some(field_j)) = (field_i, field_j) {
                for component in 0..3 {
                    h1_value -= 0.5
                        * (field_i[component] * di[component] + field_j[component] * dj[component]);
                }
            }

            let direct_value = &mut direct[jao * nao_i + iao];
            direct_value[0] += s;
            for component in 0..3 {
                direct_value[1 + component] += di[component];
            }
            for component in 0..6 {
                direct_value[4 + component] += qi[component];
            }
            direct_value[MULTIPOLE_OWNER_H1_COMPONENT] += h1_value;

            if let Some(reverse_values) = reverse.as_deref_mut() {
                let reverse_value = &mut reverse_values[iao * nao_j + jao];
                reverse_value[0] += s;
                for component in 0..3 {
                    reverse_value[1 + component] += dj[component];
                }
                for component in 0..6 {
                    reverse_value[4 + component] += qj[component];
                }
                reverse_value[MULTIPOLE_OWNER_H1_COMPONENT] += h1_value;
            }
        }
    }
}

fn compute_offsite_multipole_owner(
    owner: &MultipoleShellPairOwner<'_>,
    structure: &Structure,
    translations: &Array2<Real>,
    local_centered_vector_field: Option<&ArrayView2<'_, Real>>,
    intcut: Real,
    workspace: &mut MultipoleCgtoWorkspace,
) -> MultipoleOwnerBlock {
    let mut block = MultipoleOwnerBlock::new(owner);
    let field_lo = local_centered_vector_field.map(|field| {
        [
            field[[owner.lo_atom, 0]],
            field[[owner.lo_atom, 1]],
            field[[owner.lo_atom, 2]],
        ]
    });
    let field_hi = local_centered_vector_field.map(|field| {
        [
            field[[owner.hi_atom, 0]],
            field[[owner.hi_atom, 1]],
            field[[owner.hi_atom, 2]],
        ]
    });
    let directed_values = owner.directed_value_count();

    for &job in &owner.jobs {
        let (iat, jat, cgto_i, cgto_j, field_i, field_j, direct_is_lo_to_hi) = if job.i_is_hi() {
            (
                owner.hi_atom,
                owner.lo_atom,
                owner.cgto_hi,
                owner.cgto_lo,
                field_hi,
                field_lo,
                true,
            )
        } else {
            (
                owner.lo_atom,
                owner.hi_atom,
                owner.cgto_lo,
                owner.cgto_hi,
                field_lo,
                field_hi,
                false,
            )
        };
        let itr = job.translation_index();
        let pos_i = structure.positions[iat];
        let pos_j = structure.positions[jat];
        let vec = [
            pos_i[0] - pos_j[0] - translations[[0, itr]],
            pos_i[1] - pos_j[1] - translations[[1, itr]],
            pos_i[2] - pos_j[2] - translations[[2, itr]],
        ];
        let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
        if r2 <= Real::EPSILON {
            continue;
        }

        multipole_cgto_into(cgto_j, cgto_i, r2, &vec, intcut, workspace);
        if owner.lo_shell == owner.hi_shell {
            accumulate_workspace_into_owner_direction(
                workspace,
                &vec,
                field_i,
                field_j,
                &mut block.values,
                None,
            );
            continue;
        }

        let (lo_to_hi, hi_to_lo) = block.values.split_at_mut(directed_values);
        if direct_is_lo_to_hi {
            let reverse = if iat != jat { Some(hi_to_lo) } else { None };
            accumulate_workspace_into_owner_direction(
                workspace, &vec, field_i, field_j, lo_to_hi, reverse,
            );
        } else {
            let reverse = if iat != jat { Some(lo_to_hi) } else { None };
            accumulate_workspace_into_owner_direction(
                workspace, &vec, field_i, field_j, hi_to_lo, reverse,
            );
        }
    }

    block
}

#[allow(clippy::too_many_arguments)]
fn assign_owner_direction(
    values: &[[Real; MULTIPOLE_OWNER_COMPONENTS]],
    row_start: usize,
    nrows: usize,
    col_start: usize,
    ncols: usize,
    overlap: &mut Array2<Real>,
    dipole: &mut DipoleIntegrals,
    quadrupole: &mut QuadrupoleIntegrals,
    local_centered_vector_matrix: &mut Option<Array2<Real>>,
) {
    debug_assert_eq!(values.len(), nrows * ncols);
    for local_row in 0..nrows {
        for local_col in 0..ncols {
            let row = row_start + local_row;
            let col = col_start + local_col;
            let value = values[local_row * ncols + local_col];
            overlap[[row, col]] = value[0];
            for component in 0..3 {
                dipole[component][[row, col]] = value[1 + component];
            }
            for component in 0..6 {
                quadrupole[component][[row, col]] = value[4 + component];
            }
            if let Some(matrix) = local_centered_vector_matrix.as_mut() {
                matrix[[row, col]] = value[MULTIPOLE_OWNER_H1_COMPONENT];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn materialize_multipole_owner(
    owner: &MultipoleShellPairOwner<'_>,
    block: &MultipoleOwnerBlock,
    overlap: &mut Array2<Real>,
    dipole: &mut DipoleIntegrals,
    quadrupole: &mut QuadrupoleIntegrals,
    local_centered_vector_matrix: &mut Option<Array2<Real>>,
) {
    let directed_values = owner.directed_value_count();
    assign_owner_direction(
        &block.values[..directed_values],
        owner.lo_start,
        owner.lo_nao,
        owner.hi_start,
        owner.hi_nao,
        overlap,
        dipole,
        quadrupole,
        local_centered_vector_matrix,
    );
    if owner.lo_shell != owner.hi_shell {
        assign_owner_direction(
            &block.values[directed_values..],
            owner.hi_start,
            owner.hi_nao,
            owner.lo_start,
            owner.lo_nao,
            overlap,
            dipole,
            quadrupole,
            local_centered_vector_matrix,
        );
    }
}

/// Compute all multipole integrals using fused kernel
///
/// Reference: tblite/src/tblite/integral/multipole.f90::get_multipole_integrals_lat
///
/// This function computes overlap, dipole, and quadrupole integrals in a single
/// pass over shell pairs, using the fused multipole_cgto_into kernel.
fn compute_multipole_fused_impl<F>(
    basis: &BasisSet,
    structure: &Structure,
    lattice: Option<&Lattice>,
    local_centered_vector_field: Option<ArrayView2<'_, Real>>,
    local_centered_vector_density: Option<ArrayView2<'_, Real>>,
    parallel_workers: usize,
    mut image_sink: F,
) -> mctc::env::Result<(
    MultipoleIntegrals,
    Option<Array2<Real>>,
    Option<Array2<Real>>,
)>
where
    F: FnMut([Real; 3], usize, usize, usize, usize, &[Real; 3], &MultipoleCgtoWorkspace, bool),
{
    use mctc::lattice::get_lattice_points_cutoff;

    BasisAdapter::validate_for_structure(basis, structure)?;
    let parallel_workers = parallel_workers.max(1);

    let nao = basis.nao();
    let mut overlap = Array2::zeros((nao, nao));
    let mut dipole = zeros_array2::<3>(nao, nao);
    let mut quadrupole = zeros_array2::<6>(nao, nao);
    if let Some(field) = local_centered_vector_field {
        if field.dim() != (structure.natoms, 3) {
            return Err(MctcError::InvalidInput(format!(
                "local-centered vector field expected ({}, 3), got {:?}",
                structure.natoms,
                field.dim()
            )));
        }
        if !field.iter().all(|value| value.is_finite()) {
            return Err(MctcError::InvalidInput(
                "local-centered vector field contains non-finite values".to_string(),
            ));
        }
    }
    let mut local_centered_vector_matrix =
        local_centered_vector_field.map(|_| Array2::zeros((nao, nao)));
    if let Some(density) = local_centered_vector_density {
        if density.dim() != (nao, nao) {
            return Err(MctcError::InvalidInput(format!(
                "local-centered vector adjoint density expected ({nao}, {nao}), got {:?}",
                density.dim()
            )));
        }
        if !density.iter().all(|value| value.is_finite()) {
            return Err(MctcError::InvalidInput(
                "local-centered vector adjoint density contains non-finite values".to_string(),
            ));
        }
    }
    let mut local_centered_vector_adjoint =
        local_centered_vector_density.map(|_| Array2::zeros((structure.natoms, 3)));

    // Get lattice translations (following Fortran pattern exactly)
    let translations = if let Some(lat) = lattice {
        let periodic = structure.periodic;
        let periodic_flags = match periodic {
            mctc::io::PeriodicBoundary::None => [false, false, false],
            mctc::io::PeriodicBoundary::Chain => [true, false, false],
            mctc::io::PeriodicBoundary::Slab => [true, true, false],
            mctc::io::PeriodicBoundary::Bulk => [true, true, true],
        };
        if periodic_flags.iter().any(|&p| p) {
            let lat_array = ndarray::Array2::from_shape_vec(
                (3, 3),
                vec![
                    lat.vectors[(0, 0)],
                    lat.vectors[(0, 1)],
                    lat.vectors[(0, 2)],
                    lat.vectors[(1, 0)],
                    lat.vectors[(1, 1)],
                    lat.vectors[(1, 2)],
                    lat.vectors[(2, 0)],
                    lat.vectors[(2, 1)],
                    lat.vectors[(2, 2)],
                ],
            )
            .map_err(|e| MctcError::InvalidInput(format!("invalid lattice shape: {e}")))?;
            let trans = get_lattice_points_cutoff(
                &periodic_flags,
                lat_array.view(),
                basis.realspace_cutoff(None),
            )?;
            let mut out = Vec::with_capacity(trans.ncols());
            for i in 0..trans.ncols() {
                out.push([trans[[0, i]], trans[[1, i]], trans[[2, i]]]);
            }
            out
        } else {
            vec![[0.0, 0.0, 0.0]]
        }
    } else {
        vec![[0.0, 0.0, 0.0]]
    };

    let cutoff = basis.realspace_cutoff(None);
    let intcut = basis.intcut;
    let mut translations_arr = Array2::zeros((3, translations.len().max(1)));
    for (itr, tr) in translations.iter().enumerate() {
        translations_arr[[0, itr]] = tr[0];
        translations_arr[[1, itr]] = tr[1];
        translations_arr[[2, itr]] = tr[2];
    }
    let adjacency = AdjacencyList::from_structure_with_cartesian_translations(
        structure,
        &translations_arr,
        cutoff,
        false,
    );

    // Allocate workspace for CGTO computation
    let mut workspace = MultipoleCgtoWorkspace::default();

    // Canonical half-pair traversal:
    // - offsite shell pairs from adjacency + mirrored matrix fill for i != j
    // - onsite (r = 0) shell-pair triangle with mirrored fill
    let ntypes = basis.nsh_id.len();
    let nat = structure.natoms;
    if parallel_workers == 1 || local_centered_vector_density.is_some() {
        for iat in 0..nat {
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            let pos_i = structure.positions[iat];
            let start = adjacency.inl()[iat];
            let end = adjacency.inl()[iat + 1];

            for idx in start..end {
                let jat = adjacency.nlat()[idx];
                let itr = adjacency.nltr()[idx];
                let js = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let pos_j = structure.positions[jat];
                let vec = [
                    pos_i[0] - pos_j[0] - translations_arr[[0, itr]],
                    pos_i[1] - pos_j[1] - translations_arr[[1, itr]],
                    pos_i[2] - pos_j[2] - translations_arr[[2, itr]],
                ];
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
                if r2 <= Real::EPSILON {
                    continue;
                }

                for ish in 0..nsh_i {
                    let i_shell = is + ish;
                    let i_type = basis.sh2type[i_shell];
                    let ii = basis.iao_sh[i_shell];
                    let cgto_i = basis
                        .cgtos
                        .get(ish * ntypes + i_type)
                        .and_then(|shell| shell.first())
                        .expect("basis internal CGTO missing");

                    for jsh in 0..nsh_j {
                        let j_shell = js + jsh;
                        let j_type = basis.sh2type[j_shell];
                        let jj = basis.iao_sh[j_shell];
                        let cgto_j = basis
                            .cgtos
                            .get(jsh * ntypes + j_type)
                            .and_then(|shell| shell.first())
                            .expect("basis internal CGTO missing");

                        multipole_cgto_into(cgto_j, cgto_i, r2, &vec, intcut, &mut workspace);
                        // A_(j0,iR): the recurrence's j center is translated by
                        // +T, so the column image relative to the row is -T.
                        // A zero-sized no-op sink compiles out in ordinary calls.
                        image_sink(
                            [-translations_arr[[0, itr]], -translations_arr[[1, itr]], -translations_arr[[2, itr]]],
                            jj, ii, jat, iat, &vec, &workspace, iat != jat,
                        );
                        let s_block = &workspace.overlap;
                        let d_block = &workspace.dipole;
                        let q_block = &workspace.quadrupole;
                        let (nao_j, nao_i) = s_block.dim();
                        for iao in 0..nao_i {
                            for jao in 0..nao_j {
                                let row = jj + jao;
                                let col = ii + iao;
                                let s = s_block[[jao, iao]];
                                overlap[[row, col]] += s;
                                for dim in 0..3 {
                                    dipole[dim][[row, col]] += d_block[dim][[jao, iao]];
                                }
                                for dim in 0..6 {
                                    quadrupole[dim][[row, col]] += q_block[dim][[jao, iao]];
                                }

                                if let (Some(field), Some(matrix)) = (
                                    local_centered_vector_field,
                                    local_centered_vector_matrix.as_mut(),
                                ) {
                                    let di = [
                                        d_block[0][[jao, iao]],
                                        d_block[1][[jao, iao]],
                                        d_block[2][[jao, iao]],
                                    ];
                                    let qi = [
                                        q_block[0][[jao, iao]],
                                        q_block[1][[jao, iao]],
                                        q_block[2][[jao, iao]],
                                        q_block[3][[jao, iao]],
                                        q_block[4][[jao, iao]],
                                        q_block[5][[jao, iao]],
                                    ];
                                    let (dj, _) = shift_operator_values(&vec, s, &di, &qi);
                                    let mut value = 0.0;
                                    for component in 0..3 {
                                        value -= 0.5
                                            * (field[[iat, component]] * di[component]
                                                + field[[jat, component]] * dj[component]);
                                    }
                                    matrix[[row, col]] += value;
                                    if iat != jat {
                                        matrix[[col, row]] += value;
                                    }
                                }

                                if let (Some(density), Some(adjoint)) = (
                                    local_centered_vector_density,
                                    local_centered_vector_adjoint.as_mut(),
                                ) {
                                    let di = [
                                        d_block[0][[jao, iao]],
                                        d_block[1][[jao, iao]],
                                        d_block[2][[jao, iao]],
                                    ];
                                    let qi = [
                                        q_block[0][[jao, iao]],
                                        q_block[1][[jao, iao]],
                                        q_block[2][[jao, iao]],
                                        q_block[3][[jao, iao]],
                                        q_block[4][[jao, iao]],
                                        q_block[5][[jao, iao]],
                                    ];
                                    let (dj, _) = shift_operator_values(&vec, s, &di, &qi);
                                    // Match the H1 matrix writer above: translated self
                                    // images contribute once; distinct atoms also write
                                    // the transposed AO block. Both local field endpoints
                                    // remain active even when they refer to the same atom.
                                    let mut weight = density[[row, col]];
                                    if iat != jat {
                                        weight += density[[col, row]];
                                    }
                                    for component in 0..3 {
                                        adjoint[[iat, component]] -=
                                            0.5 * weight * di[component];
                                        adjoint[[jat, component]] -=
                                            0.5 * weight * dj[component];
                                    }
                                }

                                if iat != jat {
                                    let di = [
                                        d_block[0][[jao, iao]],
                                        d_block[1][[jao, iao]],
                                        d_block[2][[jao, iao]],
                                    ];
                                    let qi = [
                                        q_block[0][[jao, iao]],
                                        q_block[1][[jao, iao]],
                                        q_block[2][[jao, iao]],
                                        q_block[3][[jao, iao]],
                                        q_block[4][[jao, iao]],
                                        q_block[5][[jao, iao]],
                                    ];
                                    let (dj, qj) = shift_operator_values(&vec, s, &di, &qi);
                                    overlap[[col, row]] += s;
                                    for dim in 0..3 {
                                        dipole[dim][[col, row]] += dj[dim];
                                    }
                                    for dim in 0..6 {
                                        quadrupole[dim][[col, row]] += qj[dim];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        // Each canonical shell pair owns both directed AO blocks. Periodic-image
        // contributions are reduced into cache-local owner blocks, so workers
        // never share output elements and global materialization is assignment.
        let mut owners = Vec::<MultipoleShellPairOwner<'_>>::new();
        for iat in 0..nat {
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            let pos_i = structure.positions[iat];
            let start = adjacency.inl()[iat];
            let end = adjacency.inl()[iat + 1];
            let mut distinct_owner_indices = vec![usize::MAX; nsh_i * basis.nsh];
            let mut self_owner_indices = vec![usize::MAX; nsh_i * nsh_i];
            let mut image_counts = vec![0usize; nat];
            for &jat in &adjacency.nlat()[start..end] {
                image_counts[jat] += 1;
            }

            for idx in start..end {
                let jat = adjacency.nlat()[idx];
                let itr = adjacency.nltr()[idx];
                let js = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let pos_j = structure.positions[jat];
                let vec = [
                    pos_i[0] - pos_j[0] - translations_arr[[0, itr]],
                    pos_i[1] - pos_j[1] - translations_arr[[1, itr]],
                    pos_i[2] - pos_j[2] - translations_arr[[2, itr]],
                ];
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
                if r2 <= Real::EPSILON {
                    continue;
                }

                for local_ish in 0..nsh_i {
                    let i_shell = is + local_ish;
                    let i_type = basis.sh2type[i_shell];
                    let ii = basis.iao_sh[i_shell];
                    let cgto_i = basis
                        .cgtos
                        .get(local_ish * ntypes + i_type)
                        .and_then(|shell| shell.first())
                        .expect("basis internal CGTO missing");

                    for local_jsh in 0..nsh_j {
                        let j_shell = js + local_jsh;
                        let j_type = basis.sh2type[j_shell];
                        let jj = basis.iao_sh[j_shell];
                        let cgto_j = basis
                            .cgtos
                            .get(local_jsh * ntypes + j_type)
                            .and_then(|shell| shell.first())
                            .expect("basis internal CGTO missing");
                        let work = cgto_i
                            .nprim
                            .saturating_mul(cgto_j.nprim)
                            .saturating_mul(MLAO[cgto_i.angular])
                            .saturating_mul(MLAO[cgto_j.angular])
                            .max(1);
                        let i_is_hi = i_shell >= j_shell;
                        let (lo_shell, hi_shell) = if i_is_hi {
                            (j_shell, i_shell)
                        } else {
                            (i_shell, j_shell)
                        };
                        let (owner_indices, owner_key) = if iat == jat {
                            let lo_local = local_ish.min(local_jsh);
                            let hi_local = local_ish.max(local_jsh);
                            (&mut self_owner_indices, lo_local * nsh_i + hi_local)
                        } else {
                            (&mut distinct_owner_indices, local_ish * basis.nsh + j_shell)
                        };
                        let owner_index = if owner_indices[owner_key] == usize::MAX {
                            let owner_index = owners.len();
                            let (
                                lo_atom,
                                hi_atom,
                                lo_start,
                                hi_start,
                                lo_nao,
                                hi_nao,
                                cgto_lo,
                                cgto_hi,
                            ) = if i_is_hi {
                                (
                                    jat,
                                    iat,
                                    jj,
                                    ii,
                                    basis.nao_sh[j_shell],
                                    basis.nao_sh[i_shell],
                                    cgto_j,
                                    cgto_i,
                                )
                            } else {
                                (
                                    iat,
                                    jat,
                                    ii,
                                    jj,
                                    basis.nao_sh[i_shell],
                                    basis.nao_sh[j_shell],
                                    cgto_i,
                                    cgto_j,
                                )
                            };
                            owners.push(MultipoleShellPairOwner {
                                lo_shell,
                                hi_shell,
                                lo_atom,
                                hi_atom,
                                lo_start,
                                hi_start,
                                lo_nao,
                                hi_nao,
                                cgto_lo,
                                cgto_hi,
                                jobs: Vec::with_capacity(image_counts[jat].saturating_mul(
                                    if iat == jat && lo_shell != hi_shell {
                                        2
                                    } else {
                                        1
                                    },
                                )),
                                work: 0,
                            });
                            owner_indices[owner_key] = owner_index;
                            owner_index
                        } else {
                            owner_indices[owner_key]
                        };
                        let owner = &mut owners[owner_index];
                        owner.jobs.push(MultipoleOwnerJob::new(itr, i_is_hi));
                        owner.work = owner.work.saturating_add(work);
                    }
                }
            }
        }

        let mut batch_start = 0usize;
        while batch_start < owners.len() {
            let mut batch_end = batch_start;
            let mut batch_bytes = 0usize;
            while batch_end < owners.len() {
                let owner_bytes = owners[batch_end].estimated_output_bytes();
                if batch_end > batch_start
                    && batch_bytes.saturating_add(owner_bytes) > MULTIPOLE_OWNER_BATCH_BYTES
                {
                    break;
                }
                batch_bytes = batch_bytes.saturating_add(owner_bytes);
                batch_end += 1;
            }

            let batch = &owners[batch_start..batch_end];
            let item_work = batch.iter().map(|owner| owner.work).collect::<Vec<_>>();
            let worker_count = parallel_workers.min(batch.len()).max(1);
            let ranges = crate::parallel::balanced_ranges(&item_work, worker_count);
            let slots = (0..batch.len())
                .map(|_| OnceLock::<MultipoleOwnerBlock>::new())
                .collect::<Vec<_>>();

            crate::parallel::parallel_for(ranges.len(), |worker| {
                let mut worker_workspace = MultipoleCgtoWorkspace::default();
                for local_owner_index in ranges[worker].clone() {
                    let owner = &batch[local_owner_index];
                    let block = compute_offsite_multipole_owner(
                        owner,
                        structure,
                        &translations_arr,
                        local_centered_vector_field.as_ref(),
                        intcut,
                        &mut worker_workspace,
                    );
                    if slots[local_owner_index].set(block).is_err() {
                        panic!(
                            "normal multipole owner {local_owner_index} was evaluated more than once"
                        );
                    }
                }
            });

            for (owner, slot) in batch.iter().zip(slots.into_iter()) {
                let block = slot
                    .into_inner()
                    .expect("normal multipole worker did not produce its assigned owner");
                materialize_multipole_owner(
                    owner,
                    &block,
                    &mut overlap,
                    &mut dipole,
                    &mut quadrupole,
                    &mut local_centered_vector_matrix,
                );
            }
            batch_start = batch_end;
        }
    }

    // Onsite zero-vector pass.
    let vec0 = [0.0, 0.0, 0.0];
    for iat in 0..nat {
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        for local_ish in 0..nsh_i {
            let ish = is + local_ish;
            let i_type = basis.sh2type[ish];
            let ii = basis.iao_sh[ish];
            let cgto_i = basis
                .cgtos
                .get(local_ish * ntypes + i_type)
                .and_then(|shell| shell.first())
                .expect("basis internal CGTO missing");

            for local_jsh in 0..=local_ish {
                let jsh = is + local_jsh;
                let j_type = basis.sh2type[jsh];
                let jj = basis.iao_sh[jsh];
                let cgto_j = basis
                    .cgtos
                    .get(local_jsh * ntypes + j_type)
                    .and_then(|shell| shell.first())
                    .expect("basis internal CGTO missing");

                multipole_cgto_into(cgto_j, cgto_i, 0.0, &vec0, intcut, &mut workspace);
                image_sink([0.0; 3], jj, ii, iat, iat, &vec0, &workspace, local_ish != local_jsh);
                let s_block = &workspace.overlap;
                let d_block = &workspace.dipole;
                let q_block = &workspace.quadrupole;
                let (nao_j, nao_i) = s_block.dim();
                for iao in 0..nao_i {
                    for jao in 0..nao_j {
                        let row = jj + jao;
                        let col = ii + iao;
                        let s = s_block[[jao, iao]];
                        overlap[[row, col]] += s;
                        for dim in 0..3 {
                            dipole[dim][[row, col]] += d_block[dim][[jao, iao]];
                        }
                        for dim in 0..6 {
                            quadrupole[dim][[row, col]] += q_block[dim][[jao, iao]];
                        }

                        if let (Some(field), Some(matrix)) = (
                            local_centered_vector_field,
                            local_centered_vector_matrix.as_mut(),
                        ) {
                            let mut value = 0.0;
                            for component in 0..3 {
                                value -= field[[iat, component]] * d_block[component][[jao, iao]];
                            }
                            matrix[[row, col]] += value;
                            if local_ish != local_jsh {
                                matrix[[col, row]] += value;
                            }
                        }

                        if let (Some(density), Some(adjoint)) = (
                            local_centered_vector_density,
                            local_centered_vector_adjoint.as_mut(),
                        ) {
                            let mut weight = density[[row, col]];
                            if local_ish != local_jsh {
                                weight += density[[col, row]];
                            }
                            for component in 0..3 {
                                adjoint[[iat, component]] -=
                                    weight * d_block[component][[jao, iao]];
                            }
                        }

                        if local_ish != local_jsh {
                            overlap[[col, row]] += s;
                            for dim in 0..3 {
                                dipole[dim][[col, row]] += d_block[dim][[jao, iao]];
                            }
                            for dim in 0..6 {
                                quadrupole[dim][[col, row]] += q_block[dim][[jao, iao]];
                            }
                        }
                    }
                }
            }
        }
    }

    Ok((
        MultipoleIntegrals {
            overlap,
            dipole,
            quadrupole,
        },
        local_centered_vector_matrix,
        local_centered_vector_adjoint,
    ))
}

pub fn compute_multipole_fused(
    basis: &BasisSet,
    structure: &Structure,
    lattice: Option<&Lattice>,
) -> mctc::env::Result<MultipoleIntegrals> {
    Ok(compute_multipole_fused_impl(basis, structure, lattice, None, None, 1, |_, _, _, _, _, _, _, _| {})?.0)
}

/// One directed shell/image block before Gamma folding. Dipoles and
/// quadrupoles use the same column-center convention as the fused writer.
#[derive(Debug, Clone)]
pub struct ImageMultipoleBlock {
    pub translation: [i32; 3],
    pub row_start: usize,
    pub col_start: usize,
    pub overlap: Array2<Real>,
    pub dipole: [Array2<Real>; 3],
    pub quadrupole: [Array2<Real>; 6],
    pub local_vector_h0: Array2<Real>,
}

/// Coordinate/strain derivative of a scalar linear in the image integrals.
/// The callback supplies overlap, three dipole and six quadrupole weights
/// for A_(row0,colR). Integral descriptors/basis coefficients are held fixed.
/// Every shell/image recurrence is evaluated once for all ten components.
pub fn image_multipole_response<F>(
    basis:&BasisSet,structure:&Structure,mut weight:F,
)->mctc::env::Result<(Array2<Real>,Array2<Real>)>
where F:FnMut([i32;3],usize,usize)->[Real;10],
{
    BasisAdapter::validate_for_structure(basis,structure)?;
    let pairs=crate::periodic_pair::PeriodicPairList::new(structure,basis.realspace_cutoff(None))?;
    let mut gradient=Array2::<Real>::zeros((structure.natoms,3));
    let mut sigma=Array2::<Real>::zeros((3,3));
    let types=basis.nsh_id.len();
    for iat in 0..structure.natoms {for pair in pairs.pairs_for_atom(iat) {
        if pair.is_central_self(){continue;}
        let jat=pair.jat;let v=pair.displacement(structure);let r2=v.iter().map(|x|x*x).sum();
        for il in 0..basis.nsh_at[iat] {for jl in 0..basis.nsh_at[jat] {
            let ish=basis.ish_at[iat]+il;let jsh=basis.ish_at[jat]+jl;
            let ci=&basis.cgtos[il*types+basis.sh2type[ish]][0];
            let cj=&basis.cgtos[jl*types+basis.sh2type[jsh]][0];
            let(_,_,_,ds,di,dj,qi,qj)=crate::integral::multipole_grad::multipole_grad_cgto_gxtb_ordered(cj,ci,r2,&v,basis.intcut);
            for mu in 0..basis.nao_sh[ish] {for nu in 0..basis.nao_sh[jsh] {
                let row=basis.iao_sh[jsh]+nu;let col=basis.iao_sh[ish]+mu;
                let direct=weight(pair.image.map(|x|-x),row,col);
                let reverse=if iat!=jat {weight(pair.image,col,row)}else{[0.0;10]};
                if direct.iter().chain(reverse.iter()).any(|x|!x.is_finite()) {
                    return Err(MctcError::InvalidInput("nonfinite image integral adjoint".into()));
                }
                for axis in 0..3 {
                    let mut g=(direct[0]+reverse[0])*ds[axis][[nu,mu]];
                    for a in 0..3 {g+=direct[1+a]*di[axis][a][[nu,mu]]+reverse[1+a]*dj[axis][a][[nu,mu]];}
                    for a in 0..6 {g+=direct[4+a]*qi[axis][a][[nu,mu]]+reverse[4+a]*qj[axis][a][[nu,mu]];}
                    gradient[[iat,axis]]+=g;gradient[[jat,axis]]-=g;
                    for b in 0..3 {sigma[[axis,b]]+=g*v[b];}
                }
            }}
        }}
    }}
    Ok((gradient,sigma))
}

/// Contract the exact coefficient derivative of each atom's local basis with
/// image-integral weights. Gaussian integrals are bilinear in the two CGTO
/// coefficient vectors, so replacing one endpoint by dC gives its derivative
/// without a difference step or an additional SCF.
pub fn image_multipole_basis_response<F>(
    basis:&BasisSet,structure:&Structure,derivatives:&[Vec<Cgto>],mut weight:F,
)->mctc::env::Result<Array1<Real>>
where F:FnMut([i32;3],usize,usize)->[Real;10],
{
    BasisAdapter::validate_for_structure(basis,structure)?;
    if derivatives.len()!=structure.natoms || derivatives.iter().enumerate().any(|(a,d)|d.len()!=basis.nsh_at[a]) {
        return Err(MctcError::InvalidInput("invalid image basis derivative layout".into()));
    }
    let pairs=crate::periodic_pair::PeriodicPairList::new(structure,basis.realspace_cutoff(None))?;
    let types=basis.nsh_id.len();let mut result=Array1::zeros(structure.natoms);
    let mut work=MultipoleCgtoWorkspace::default();
    for iat in 0..structure.natoms {for pair in pairs.pairs_for_atom(iat) {
        let jat=pair.jat;let v=pair.displacement(structure);let r2=v.iter().map(|x|x*x).sum();
        for il in 0..basis.nsh_at[iat] {for jl in 0..basis.nsh_at[jat] {
            let ish=basis.ish_at[iat]+il;let jsh=basis.ish_at[jat]+jl;
            let ci=&basis.cgtos[il*types+basis.sh2type[ish]][0];
            let cj=&basis.cgtos[jl*types+basis.sh2type[jsh]][0];
            for (owner,left,right) in [(iat,cj,&derivatives[iat][il]),(jat,&derivatives[jat][jl],ci)] {
                multipole_cgto_into(left,right,r2,&v,basis.intcut,&mut work);
                for ((nu,mu),&s) in work.overlap.indexed_iter() {
                    let row=basis.iao_sh[jsh]+nu;let col=basis.iao_sh[ish]+mu;
                    let w=weight(pair.image.map(|x|-x),row,col);
                    let d=std::array::from_fn(|a|work.dipole[a][[nu,mu]]);
                    let q=std::array::from_fn(|a|work.quadrupole[a][[nu,mu]]);
                    let mut value=w[0]*s+(0..3).map(|a|w[1+a]*d[a]).sum::<Real>()+(0..6).map(|a|w[4+a]*q[a]).sum::<Real>();
                    if iat!=jat {
                        let w=weight(pair.image,col,row);let(d,q)=shift_operator_values(&v,s,&d,&q);
                        value+=w[0]*s+(0..3).map(|a|w[1+a]*d[a]).sum::<Real>()+(0..6).map(|a|w[4+a]*q[a]).sum::<Real>();
                    }
                    result[owner]+=value;
                }
            }
        }}
    }}
    Ok(result)
}

/// Retain shell/image products during their existing recurrence evaluation.
/// The returned dense bundle is the sum of the captured directed blocks.
/// No second integral pass or inferred decomposition of a Gamma matrix occurs.
/// Serial capture currently uses the canonical serial recurrence order.
pub fn compute_multipole_fused_images(
    basis: &BasisSet,
    structure: &Structure,
    field: Option<ArrayView2<'_, Real>>,
) -> mctc::env::Result<(MultipoleIntegrals, Vec<ImageMultipoleBlock>)> {
    let inverse = match structure.lattice.as_ref() {
        Some(cell) => Some(cell.vectors.try_inverse().ok_or_else(||
            MctcError::InvalidInput("singular image-integral lattice".into()))?),
        None => None,
    };
    let mut blocks = Vec::new();
    let mut invalid_translation = false;
    let (integrals, _, _) = compute_multipole_fused_impl(
        basis, structure, structure.lattice.as_ref(), field, None, 1,
        |cartesian, row, col, row_atom, col_atom, delta, work, mirror| {
            let fractional = inverse.map_or(nalgebra::Vector3::zeros(), |inverse|
                inverse * nalgebra::Vector3::from(cartesian));
            if fractional.iter().any(|x| !x.is_finite() || x.abs() > (i32::MAX - 1) as f64
                || (x - x.round()).abs() > 1e-8) {
                invalid_translation = true;
                return;
            }
            let translation = std::array::from_fn(|a| fractional[a].round() as i32);
            let shape = work.overlap.dim();
            let mut reverse_d = zeros_array2::<3>(shape.1, shape.0);
            let mut reverse_q = zeros_array2::<6>(shape.1, shape.0);
            let mut h1 = Array2::zeros(shape);
            for ((i, j), &s) in work.overlap.indexed_iter() {
                let di = std::array::from_fn(|a| work.dipole[a][[i, j]]);
                let qi = std::array::from_fn(|a| work.quadrupole[a][[i, j]]);
                let (dj, qj) = shift_operator_values(delta, s, &di, &qi);
                for a in 0..3 { reverse_d[a][[j, i]] = dj[a]; }
                for a in 0..6 { reverse_q[a][[j, i]] = qj[a]; }
                if let Some(field) = field {
                    h1[[i, j]] = -0.5 * (0..3).map(|a|
                        field[[col_atom, a]] * di[a] + field[[row_atom, a]] * dj[a]).sum::<Real>();
                }
            }
            if mirror {
                blocks.push(ImageMultipoleBlock {
                    translation: translation.map(|x| -x), row_start: col, col_start: row,
                    overlap: work.overlap.t().to_owned(), dipole: reverse_d,
                    quadrupole: reverse_q, local_vector_h0: h1.t().to_owned(),
                });
            }
            blocks.push(ImageMultipoleBlock {
                translation, row_start: row, col_start: col,
                overlap: work.overlap.clone(), dipole: work.dipole.clone(),
                quadrupole: work.quadrupole.clone(), local_vector_h0: h1,
            });
        },
    )?;
    if invalid_translation {
        return Err(MctcError::InvalidInput("image integral translation is not a finite lattice integer".into()));
    }
    Ok((integrals, blocks))
}

/// Compute the normal multipole bundle and the released-binary H0 vector
/// callback contraction in the same explicit-image traversal.
///
/// The extra matrix is not a paper/SI term. Its per-image subtraction is the
/// `get_hamiltonian_.A` worker contract and is kept separate from the rendered
/// SI Eq. 64 EHT matrix.
/// Evaluate independent offsite shell/image recurrences concurrently and
/// accumulate their blocks in the original canonical order.
pub(crate) fn compute_multipole_fused_with_local_centered_vector_field_and_workers(
    basis: &BasisSet,
    structure: &Structure,
    lattice: Option<&Lattice>,
    field: ArrayView2<'_, Real>,
    workers: usize,
) -> mctc::env::Result<(MultipoleIntegrals, Array2<Real>)> {
    let (integrals, matrix, _) =
        compute_multipole_fused_impl(basis, structure, lattice, Some(field), None, workers, |_, _, _, _, _, _, _, _| {})?;
    Ok((
        integrals,
        matrix.expect("local-centered vector matrix requested from fused traversal"),
    ))
}

/// Contract a fixed AO density into the exact per-image local-centered vector
/// coefficients used by the released H0 gradient writer.
///
/// This must share the released derivative traversal.  The normal q-vSZP CGTO
/// owner is dynamically pinned by the x86 `multipole_grad_cgto` entry capture.
/// Local tblite and x86 worker `FUN_01391b30` skip the nonzero-image
/// `iat == jat` branch, while a distinct central onsite shell pass remains
/// active.  That split cannot be reconstructed from already-summed dense
/// dipole integrals.
pub(crate) fn compute_multipole_fused_local_centered_vector_field_adjoint(
    basis: &BasisSet,
    structure: &Structure,
    lattice: Option<&Lattice>,
    density: ArrayView2<'_, Real>,
) -> mctc::env::Result<Array2<Real>> {
    let (_, _, adjoint) =
        compute_multipole_fused_impl(basis, structure, lattice, None, Some(density), 1, |_, _, _, _, _, _, _, _| {})?;
    Ok(adjoint.expect("local-centered vector adjoint requested from fused traversal"))
}

pub(crate) fn shift_operator_values(
    vec: &[Real; 3],
    s: Real,
    di: &[Real; 3],
    qi: &[Real; 6],
) -> ([Real; 3], [Real; 6]) {
    let dj = [di[0] + vec[0] * s, di[1] + vec[1] * s, di[2] + vec[2] * s];

    let qxx = 2.0 * vec[0] * di[0] + vec[0] * vec[0] * s;
    let qyy = 2.0 * vec[1] * di[1] + vec[1] * vec[1] * s;
    let qzz = 2.0 * vec[2] * di[2] + vec[2] * vec[2] * s;
    let qxy = vec[0] * di[1] + vec[1] * di[0] + vec[0] * vec[1] * s;
    let qxz = vec[0] * di[2] + vec[2] * di[0] + vec[0] * vec[2] * s;
    let qyz = vec[1] * di[2] + vec[2] * di[1] + vec[1] * vec[2] * s;
    let tr = 0.5 * (qxx + qyy + qzz);

    // Internal order: [xx, xy, xz, yy, yz, zz].
    let qj = [
        qi[0] + 1.5 * qxx - tr,
        qi[1] + 1.5 * qxy,
        qi[2] + 1.5 * qxz,
        qi[3] + 1.5 * qyy - tr,
        qi[4] + 1.5 * qyz,
        qi[5] + 1.5 * qzz - tr,
    ];

    (dj, qj)
}

/// Compute all multipole integrals
pub fn compute_multipole(
    basis: &BasisSet,
    structure: &Structure,
    lattice: Option<&Lattice>,
) -> mctc::env::Result<MultipoleIntegrals> {
    // Use the fused implementation for better performance
    compute_multipole_fused(basis, structure, lattice)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integral::dipole::dipole_cgto;
    use crate::integral::quadrupole::quadrupole_cgto;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn image_capture_folds_to_existing_integrals_and_reverses_overlap() {
        use nalgebra::Matrix3;
        let structure = Structure::new(
            vec![Element::C, Element::Hydrogen],
            vec![Point3::new(0.3, 0.2, 0.1), Point3::new(2.0, 0.7, 0.4)],
        ).unwrap().with_lattice(
            Lattice::new(Matrix3::new(7.0, 0.4, 0.2, 0.0, 8.0, 0.3, 0.0, 0.0, 9.0)),
            mctc::io::PeriodicBoundary::Bulk,
        );
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let field = ndarray::array![[0.02, -0.03, 0.01], [-0.01, 0.04, 0.03]];
        let (reference, reference_h1) = compute_multipole_fused_with_local_centered_vector_field_and_workers(
            &basis, &structure, structure.lattice.as_ref(), field.view(), 1,
        ).unwrap();
        let (captured, images) = compute_multipole_fused_images(&basis, &structure, Some(field.view())).unwrap();
        assert!(images.iter().any(|b| b.translation != [0; 3]));
        let n = basis.nao;
        let mut folded = vec![Array2::<Real>::zeros((n, n)); 11];
        let mut overlap_blocks = std::collections::BTreeMap::<[i32; 3], Array2<Real>>::new();
        for b in images {
            let block = overlap_blocks.entry(b.translation).or_insert_with(|| Array2::zeros((n, n)));
            for ((i, j), &s) in b.overlap.indexed_iter() {
                let index = [b.row_start + i, b.col_start + j];
                block[index] += s;
                folded[0][index] += s;
                for a in 0..3 { folded[1 + a][index] += b.dipole[a][[i, j]]; }
                for a in 0..6 { folded[4 + a][index] += b.quadrupole[a][[i, j]]; }
                folded[10][index] += b.local_vector_h0[[i, j]];
            }
        }
        let compare = |a: &Array2<Real>, b: &Array2<Real>| {
            let error = a.iter().zip(b).map(|(a, b)| (a-b).abs()).fold(0.0, Real::max);
            assert!(error < 1e-12, "image folding error {error:e}");
        };
        compare(&captured.overlap, &reference.overlap);
        compare(&folded[0], &reference.overlap);
        for a in 0..3 { compare(&folded[1+a], &reference.dipole[a]); }
        for a in 0..6 { compare(&folded[4+a], &reference.quadrupole[a]); }
        compare(&folded[10], &reference_h1);
        for (r, a) in &overlap_blocks {
            compare(a, &overlap_blocks[&r.map(|x| -x)].t().to_owned());
        }
        let weight=|r:[i32;3],i:usize,j:usize|std::array::from_fn(|c|
            0.01*((r[0]*3+r[1]*5+r[2]*7) as f64+0.4*i as f64+0.7*j as f64+c as f64).cos());
        let(g,sigma)=image_multipole_response(&basis,&structure,weight).unwrap();
        let scalar=|s:&Structure|{
            let(_,images)=compute_multipole_fused_images(&basis,s,None).unwrap();
            images.iter().map(|b|b.overlap.indexed_iter().map(|((i,j),&v)|{
                let w=weight(b.translation,b.row_start+i,b.col_start+j);
                w[0]*v+(0..3).map(|a|w[1+a]*b.dipole[a][[i,j]]).sum::<f64>()
                    +(0..6).map(|a|w[4+a]*b.quadrupole[a][[i,j]]).sum::<f64>()
            }).sum::<f64>()).sum::<f64>()
        };
        let h=1e-5;let mut plus=structure.clone();plus.positions[1].x+=h;
        let mut minus=structure.clone();minus.positions[1].x-=h;
        let fd=(scalar(&plus)-scalar(&minus))/(2.0*h);
        for component in 0..10 {
            let wc=|r,i,j|{let mut w=weight(r,i,j);for c in 0..10{if c!=component{w[c]=0.0;}}w};
            let gc=image_multipole_response(&basis,&structure,wc).unwrap().0[[1,0]];
            let ec=|s:&Structure|{
                let(_,images)=compute_multipole_fused_images(&basis,s,None).unwrap();
                images.iter().map(|b|b.overlap.indexed_iter().map(|((i,j),&v)|{
                    let w=wc(b.translation,b.row_start+i,b.col_start+j);
                    w[0]*v+(0..3).map(|a|w[1+a]*b.dipole[a][[i,j]]).sum::<f64>()+(0..6).map(|a|w[4+a]*b.quadrupole[a][[i,j]]).sum::<f64>()
                }).sum::<f64>()).sum::<f64>()
            };
            let fd=(ec(&plus)-ec(&minus))/(2.0*h);
            assert!((fd-gc).abs()<1e-8,"image component {component}: {fd:e} != {gc:e}");
        }
        assert!((fd-g[[1,0]]).abs()<1e-8,"multipole image derivative {fd:e} != {:e}",g[[1,0]]);
        let strained=|sign:f64|{
            let mut f=Matrix3::identity();f[(0,1)]+=sign*h;let mut s=structure.clone();
            s.lattice.as_mut().unwrap().vectors=f*structure.lattice.as_ref().unwrap().vectors;
            for p in &mut s.positions{*p=Point3::from(f*p.coords);}
            scalar(&s)
        };
        assert!(((strained(1.0)-strained(-1.0))/(2.0*h)-sigma[[0,1]]).abs()<1e-8);
        let derivatives:Vec<_>=(0..structure.natoms).map(|a|(0..basis.nsh_at[a]).map(|l|{
            let shell=basis.ish_at[a]+l;
            let mut cgto=basis.cgtos[l*basis.nsh_id.len()+basis.sh2type[shell]][0].clone();
            for c in &mut cgto.coefficients{*c*=0.13;}
            cgto
        }).collect()).collect();
        let response=image_multipole_basis_response(&basis,&structure,&derivatives,weight).unwrap();
        // Scale every AO coefficient together. Bilinearity makes this an
        // independent exact derivative of the entire image-integral scalar.
        assert!((response.sum()-0.26*scalar(&structure)).abs()<1e-10);
    }

    #[test]
    fn test_multipole_fails_on_missing_cgto_mapping() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut broken_basis = basis.clone();
        let ish = broken_basis.ish_at[0];
        let ityp = broken_basis.sh2type[ish];
        let idx = ityp;
        broken_basis.cgtos[idx].clear();

        let result = compute_multipole(&broken_basis, &structure, None);
        assert!(
            result.is_err(),
            "missing shell/type mapping must fail explicitly"
        );
        let err = result.err().unwrap();
        match err {
            MctcError::InvalidInput(msg) => assert!(msg.contains("missing CGTO mapping")),
            other => panic!("expected InvalidInput error, got {:?}", other),
        }
    }

    #[test]
    fn test_workspace_kernel_matches_split_pair_kernels() {
        let cgto_i = Cgto {
            angular: 2,
            nprim: 2,
            exponents: vec![0.7, 0.25],
            coefficients: vec![1.0, 0.8],
            gamma: 0.0,
        };
        let cgto_j = Cgto {
            angular: 1,
            nprim: 2,
            exponents: vec![1.2, 0.45],
            coefficients: vec![0.9, 1.1],
            gamma: 0.0,
        };
        let vec = [0.8, -0.35, 0.15];
        let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

        let mut workspace = MultipoleCgtoWorkspace::default();
        multipole_cgto_into(&cgto_j, &cgto_i, r2, &vec, 1.0e12, &mut workspace);

        let (s_ref, d_ref) = dipole_cgto(&cgto_j, &cgto_i, r2, &vec, 1.0e12);
        let q_ref = quadrupole_cgto(&cgto_j, &cgto_i, r2, &vec, 1.0e12);

        let max_abs_diff = |a: &Array2<Real>, b: &Array2<Real>| -> Real {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, Real::max)
        };

        assert!(max_abs_diff(&workspace.overlap, &s_ref) < 1.0e-12);
        for k in 0..3 {
            assert!(max_abs_diff(&workspace.dipole[k], &d_ref[k]) < 1.0e-12);
        }
        for k in 0..6 {
            assert!(max_abs_diff(&workspace.quadrupole[k], &q_ref[k]) < 1.0e-12);
        }
    }

    #[test]
    fn test_fused_multipole_matches_separate_builders() {
        use crate::basis::r#type::BasisSet;
        use crate::integral::dipole::compute_dipole;
        use crate::integral::overlap::compute_overlap;
        use mctc::io::Element;
        use nalgebra::Point3;

        // Water molecule test case
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        // Compute using fused implementation
        let fused = compute_multipole_fused(&basis, &structure, None).unwrap();

        // Compute using separate builders (the old way)
        let adapter = BasisAdapter::new(&basis);
        let overlap_sep = compute_overlap(&adapter, &structure, None).unwrap();
        let dipole_sep = compute_dipole(&adapter, &structure, None).unwrap();
        let quadrupole_sep =
            crate::integral::quadrupole::compute_quadrupole(&basis, &structure, None).unwrap();

        // Helper to compute max absolute difference
        fn max_abs_diff(a: &Array2<Real>, b: &Array2<Real>) -> Real {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, Real::max)
        }

        // Compare overlap
        let diff_overlap = max_abs_diff(&fused.overlap, &overlap_sep);
        assert!(diff_overlap < 1.0e-12, "overlap max diff: {}", diff_overlap);

        // Compare dipole
        for k in 0..3 {
            let diff_dipole = max_abs_diff(&fused.dipole[k], &dipole_sep[k]);
            assert!(
                diff_dipole < 1.0e-12,
                "dipole[{}] max diff: {}",
                k,
                diff_dipole
            );
        }

        // Compare quadrupole
        for k in 0..6 {
            let diff_quad = max_abs_diff(&fused.quadrupole[k], &quadrupole_sep[k]);
            assert!(
                diff_quad < 1.0e-12,
                "quadrupole[{}] max diff: {}",
                k,
                diff_quad
            );
        }
    }

    #[test]
    fn test_fused_multipole_ethanol() {
        use crate::basis::r#type::BasisSet;
        use crate::integral::dipole::compute_dipole;
        use crate::integral::overlap::compute_overlap;
        use mctc::io::Element;
        use nalgebra::Point3;

        // Ethanol molecule (larger test case)
        let elements = vec![
            Element::Carbon,
            Element::Carbon,
            Element::Oxygen,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
        ];
        let positions = vec![
            Point3::new(0.0000, 0.0000, 0.0000),   // C
            Point3::new(1.5400, 0.0000, 0.0000),   // C
            Point3::new(2.1000, 1.2400, 0.0000),   // O
            Point3::new(-0.3600, -0.8900, 0.5200), // H
            Point3::new(-0.3600, 0.8900, 0.5200),  // H
            Point3::new(0.0000, 0.0000, -1.0600),  // H
            Point3::new(1.8900, -0.5200, 0.8900),  // H
            Point3::new(1.8900, -0.5200, -0.8900), // H
            Point3::new(1.7000, 2.0700, 0.2600),   // H
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        // Compute using fused implementation
        let fused = compute_multipole_fused(&basis, &structure, None).unwrap();

        // Compute using separate builders
        let adapter = BasisAdapter::new(&basis);
        let overlap_sep = compute_overlap(&adapter, &structure, None).unwrap();
        let dipole_sep = compute_dipole(&adapter, &structure, None).unwrap();
        let quadrupole_sep =
            crate::integral::quadrupole::compute_quadrupole(&basis, &structure, None).unwrap();

        // Helper to compute max absolute difference
        fn max_abs_diff(a: &Array2<Real>, b: &Array2<Real>) -> Real {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, Real::max)
        }

        // Compare overlap
        let diff_overlap = max_abs_diff(&fused.overlap, &overlap_sep);
        assert!(
            diff_overlap < 1.0e-12,
            "ethanol overlap max diff: {}",
            diff_overlap
        );

        // Compare dipole
        for k in 0..3 {
            let diff_dipole = max_abs_diff(&fused.dipole[k], &dipole_sep[k]);
            assert!(
                diff_dipole < 1.0e-12,
                "ethanol dipole[{}] max diff: {}",
                k,
                diff_dipole
            );
        }

        // Compare quadrupole
        for k in 0..6 {
            let diff_quad = max_abs_diff(&fused.quadrupole[k], &quadrupole_sep[k]);
            assert!(
                diff_quad < 1.0e-12,
                "ethanol quadrupole[{}] max diff: {}",
                k,
                diff_quad
            );
        }
    }

    #[test]
    fn parallel_periodic_field_traversal_stays_within_relative_error_bound() {
        use mctc::io::PeriodicBoundary;
        use nalgebra::Matrix3;

        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(4);
        if workers < 2 {
            return;
        }

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.2, -0.1)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 12.0),
            PeriodicBoundary::Bulk,
        );
        let lattice = structure.lattice.as_ref().expect("periodic test lattice");
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let field = Array2::from_shape_fn((structure.natoms, 3), |(iat, component)| {
            (iat as Real + 1.0) * (component as Real + 0.25) * 0.03125
        });

        let (serial, serial_h1) =
            compute_multipole_fused_with_local_centered_vector_field_and_workers(
                &basis,
                &structure,
                Some(lattice),
                field.view(),
                1,
            )
            .unwrap();
        let (parallel, parallel_h1) =
            compute_multipole_fused_with_local_centered_vector_field_and_workers(
                &basis,
                &structure,
                Some(lattice),
                field.view(),
                workers,
            )
            .unwrap();

        fn assert_relative_error(label: &str, lhs: &Array2<Real>, rhs: &Array2<Real>) {
            const MAX_RELATIVE_ERROR: Real = 1.0e-3;
            assert_eq!(lhs.dim(), rhs.dim(), "{label} dimensions differ");
            let mut difference_norm2 = 0.0;
            let mut lhs_norm2 = 0.0;
            let mut rhs_norm2 = 0.0;
            for (&lhs_value, &rhs_value) in lhs.iter().zip(rhs.iter()) {
                let difference = lhs_value - rhs_value;
                difference_norm2 += difference * difference;
                lhs_norm2 += lhs_value * lhs_value;
                rhs_norm2 += rhs_value * rhs_value;
            }
            let scale = lhs_norm2.sqrt().max(rhs_norm2.sqrt()).max(1.0e-30);
            let relative_error = difference_norm2.sqrt() / scale;
            eprintln!("{label} relative_frobenius_error={relative_error:.16e}");
            assert!(
                relative_error <= MAX_RELATIVE_ERROR,
                "{label} relative Frobenius error {relative_error:.16e} exceeds {MAX_RELATIVE_ERROR:.1e}"
            );
        }

        assert_relative_error("overlap", &serial.overlap, &parallel.overlap);
        for component in 0..3 {
            assert_relative_error(
                &format!("dipole[{component}]"),
                &serial.dipole[component],
                &parallel.dipole[component],
            );
        }
        for component in 0..6 {
            assert_relative_error(
                &format!("quadrupole[{component}]"),
                &serial.quadrupole[component],
                &parallel.quadrupole[component],
            );
        }
        assert_relative_error("local-centered H1", &serial_h1, &parallel_h1);
    }
}
