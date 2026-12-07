//! Multipole CGTO kernel and workspace
//!
//! Reference: tblite/src/tblite/integral/multipole.f90

use ndarray::Array2;
use std::array::from_fn;

use super::dipole::DipoleIntegrals;
use super::overlap::{
    form_product, horizontal_shift, overlap_1d, transform0, LMAP, LX, MAXL, MAXL2, MLAO, MSAO,
    SQRT_PI3,
};
use super::quadrupole::QuadrupoleIntegrals;
use super::{Cgto, Real};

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
    /// Angular momenta `(l_i, l_j)` the blocks below are shaped for.
    shape: Option<(usize, usize)>,
    /// Overlap block in spherical AO basis [nao_j, nao_i]
    pub overlap: Array2<Real>,
    /// Dipole blocks in spherical AO basis [3][nao_j, nao_i]
    pub dipole: DipoleIntegrals,
    /// Quadrupole blocks in spherical AO basis [6][nao_j, nao_i]
    pub quadrupole: QuadrupoleIntegrals,
    overlap_cart: Array2<Real>,
    dipole_cart: [Array2<Real>; 3],
    quadrupole_cart: [Array2<Real>; 6],
    /// Blocks of the other shell-pair shapes, indexed by `l_i * (MAXL + 1) + l_j`.
    /// Shell pairs alternate shapes, and reallocating the twenty blocks on
    /// every change cost a fifth of the g-xTB multipole setup.
    parked: Vec<Option<MultipoleBlocks>>,
    /// Per primitive pair, the 1D moments `[m0, m1, m2]` indexed
    /// `[axis][l_j][l_i]`. Each pair rewrites every entry it reads.
    moments_1d: [[[[Real; 3]; MAXL + 1]; MAXL + 1]; 3],
}

#[derive(Debug, Clone)]
struct MultipoleBlocks {
    overlap: Array2<Real>,
    dipole: DipoleIntegrals,
    quadrupole: QuadrupoleIntegrals,
    overlap_cart: Array2<Real>,
    dipole_cart: [Array2<Real>; 3],
    quadrupole_cart: [Array2<Real>; 6],
}

impl Default for MultipoleCgtoWorkspace {
    fn default() -> Self {
        Self {
            shape: None,
            overlap: Array2::zeros((0, 0)),
            dipole: zeros_array2::<3>(0, 0),
            quadrupole: zeros_array2::<6>(0, 0),
            overlap_cart: Array2::zeros((0, 0)),
            dipole_cart: zeros_array2::<3>(0, 0),
            quadrupole_cart: zeros_array2::<6>(0, 0),
            parked: Vec::new(),
            moments_1d: [[[[0.0; 3]; MAXL + 1]; MAXL + 1]; 3],
        }
    }
}

impl MultipoleCgtoWorkspace {
    fn ensure_shape(&mut self, li: usize, lj: usize) {
        if self.shape == Some((li, lj)) {
            return;
        }
        if self.parked.is_empty() {
            self.parked.resize_with((MAXL + 1) * (MAXL + 1), || None);
        }
        let incoming = self.parked[li * (MAXL + 1) + lj].take().unwrap_or_else(|| {
            let (nao_i, nao_j) = (MSAO[li], MSAO[lj]);
            let (cart_rows, cart_cols) = (MLAO[lj], MLAO[li]);
            MultipoleBlocks {
                overlap: Array2::zeros((nao_j, nao_i)),
                dipole: zeros_array2::<3>(nao_j, nao_i),
                quadrupole: zeros_array2::<6>(nao_j, nao_i),
                overlap_cart: Array2::zeros((cart_rows, cart_cols)),
                dipole_cart: zeros_array2::<3>(cart_rows, cart_cols),
                quadrupole_cart: zeros_array2::<6>(cart_rows, cart_cols),
            }
        });
        let outgoing = MultipoleBlocks {
            overlap: std::mem::replace(&mut self.overlap, incoming.overlap),
            dipole: std::mem::replace(&mut self.dipole, incoming.dipole),
            quadrupole: std::mem::replace(&mut self.quadrupole, incoming.quadrupole),
            overlap_cart: std::mem::replace(&mut self.overlap_cart, incoming.overlap_cart),
            dipole_cart: std::mem::replace(&mut self.dipole_cart, incoming.dipole_cart),
            quadrupole_cart: std::mem::replace(&mut self.quadrupole_cart, incoming.quadrupole_cart),
        };
        if let Some((old_i, old_j)) = self.shape {
            self.parked[old_i * (MAXL + 1) + old_j] = Some(outgoing);
        }
        self.shape = Some((li, lj));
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
pub fn multipole_cgto_into(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    workspace: &mut MultipoleCgtoWorkspace,
) {
    let cart_rows = MLAO[cgto_j.angular];
    let cart_cols = MLAO[cgto_i.angular];
    workspace.ensure_shape(cgto_i.angular, cgto_j.angular);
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

            // The 1D moments depend only on (axis, l_j, l_i), not on the
            // Cartesian component: evaluate each once per primitive pair. Every
            // entry is the same arithmetic the per-component loop did.
            for (k, axis) in workspace.moments_1d.iter_mut().enumerate() {
                for (lj, row) in axis.iter_mut().enumerate().take(cgto_j.angular + 1) {
                    for (li, entry) in row.iter_mut().enumerate().take(cgto_i.angular + 1) {
                        let mut vv = [0.0; MAXL2 + 1];
                        let mut vi = [0.0; MAXL + 1];
                        let mut vj = [0.0; MAXL + 1];
                        vi[li] = 1.0;
                        vj[lj] = 1.0;

                        horizontal_shift(rpi[k], li, &mut vi);
                        horizontal_shift(rpj[k], lj, &mut vj);
                        form_product(&vi, &vj, li, lj, &mut vv);

                        // `windows(3)` hands the (l, l+1, l+2) triple of `s1d` to
                        // the body as one fixed-length slice, so the three shifted
                        // reads need no separate bounds check.
                        let mut moments = [0.0; 3];
                        for (&coeff, s) in vv[..=li + lj].iter().zip(s1d.windows(3)) {
                            moments[0] += s[0] * coeff;
                            moments[1] += s[1] * coeff;
                            moments[2] += s[2] * coeff;
                        }
                        *entry = moments;
                    }
                }
            }

            for (mli, li) in li_cart.iter().enumerate().take(cart_cols) {
                for (mlj, lj) in lj_cart.iter().enumerate().take(cart_rows) {
                    let t = [
                        workspace.moments_1d[0][lj[0]][li[0]],
                        workspace.moments_1d[1][lj[1]][li[1]],
                        workspace.moments_1d[2][lj[2]][li[2]],
                    ];
                    let m0 = [t[0][0], t[1][0], t[2][0]];
                    let m1 = [t[0][1], t[1][1], t[2][1]];
                    let m2 = [t[0][2], t[1][2], t[2][2]];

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

pub fn shift_operator_values(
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
