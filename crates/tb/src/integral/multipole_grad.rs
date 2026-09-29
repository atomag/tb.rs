//! Multipole integral gradients
//!
//! Reference: tblite/src/tblite/integral/multipole.f90::multipole_grad_cgto
//!
//! Calculates gradients of overlap, dipole, and quadrupole integrals with respect to atomic positions
//! using Gaussian type orbitals. These gradients are essential for stress tensor calculations.

use crate::basis::r#type::Cgto;
use crate::integral::overlap::{
    form_product, horizontal_shift, overlap_1d, transform0_back_row_major_pair_into, LMAP, LX,
    MAXL, MAXL2, MLAO, MSAO,
};
use crate::integral::recurrence::form_product_gxtb_ordered;
use mctc::env::Real;
use ndarray::Array2;
use std::array::from_fn;

#[inline(always)]
fn cartesian_exponent(angular: usize, cart: usize) -> [usize; 3] {
    let idx = cart + LMAP[angular];
    [LX[0][idx], LX[1][idx], LX[2][idx]]
}

#[inline(always)]
fn cartesian_exponents<const ANGULAR: usize, const CART: usize>() -> [[usize; 3]; CART] {
    from_fn(|cart| cartesian_exponent(ANGULAR, cart))
}

#[inline(always)]
fn cartesian_exponent_pair<
    const ANGULAR_J: usize,
    const ANGULAR_I: usize,
    const CART_ROWS: usize,
    const CART_COLS: usize,
>() -> ([[usize; 3]; CART_ROWS], [[usize; 3]; CART_COLS]) {
    (
        cartesian_exponents::<ANGULAR_J, CART_ROWS>(),
        cartesian_exponents::<ANGULAR_I, CART_COLS>(),
    )
}

/// Number of one-dimensional angular values the s/p/d moment cube holds per axis.
const SPD_ONE_DIM_RANK: usize = 3;

/// The `3x3x3` cube of one-dimensional moments the s/p/d kernels rebuild for every
/// primitive pair, indexed `[cartesian direction][li][lj]`.
type SpdOneDimCube = [[[H0OneDimMoment; SPD_ONE_DIM_RANK]; SPD_ONE_DIM_RANK]; SPD_ONE_DIM_RANK];

/// Fetch the three one-dimensional moments selected by a Cartesian exponent pair.
///
/// The `min` calls are value-preserving: a Cartesian exponent component of an
/// angular-`L` shell never exceeds `L`, and these kernels are instantiated only
/// for `L <= 2` (`test_spd_cartesian_exponents_never_exceed_shell_angular` pins
/// that against [`LX`]). They are written this way so the optimizer can prove the
/// cube indices are in range and drop the bounds checks from the innermost
/// Cartesian contraction, where the exponents arrive through a stack array that
/// otherwise loses their range.
#[inline(always)]
fn spd_one_dim_moments(
    one_dim: &SpdOneDimCube,
    li: &[usize; 3],
    lj: &[usize; 3],
) -> (H0OneDimMoment, H0OneDimMoment, H0OneDimMoment) {
    const LAST: usize = SPD_ONE_DIM_RANK - 1;
    (
        one_dim[0][li[0].min(LAST)][lj[0].min(LAST)],
        one_dim[1][li[1].min(LAST)][lj[1].min(LAST)],
        one_dim[2][li[2].min(LAST)][lj[2].min(LAST)],
    )
}

#[inline(always)]
fn fill_cartesian_exponents(out: &mut [[usize; 3]], angular: usize, cart_count: usize) {
    for (cart, entry) in out.iter_mut().enumerate().take(cart_count) {
        *entry = cartesian_exponent(angular, cart);
    }
}

/// Computes multipole integral gradients between two contracted Gaussian type orbitals
///
/// Calculates gradients of overlap, dipole, and quadrupole integrals with respect to atomic positions.
/// These gradients are used in the stress tensor formula: sigma += 0.5 * (vec ⊗ dG + dG ⊗ vec)
///
/// # Arguments
/// * `cgtoj` - Contracted Gaussian type orbital on center j
/// * `cgtoi` - Contracted Gaussian type orbital on center i
/// * `r2` - Squared distance between centers
/// * `vec` - Displacement vector (center i - center j)
/// * `intcut` - Integral cutoff threshold
///
/// # Output
/// Various integral buffers as described in the function body
pub fn multipole_grad_cgto(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> (
    Array2<Real>,           // stmp: Overlap integral
    [Array2<Real>; 3],      // dtmp: Dipole integral
    [Array2<Real>; 6],      // qtmp: Quadrupole integral
    [Array2<Real>; 3],      // dstmp: Gradient of overlap (3 components)
    [[Array2<Real>; 3]; 3], // ddtmpi: Gradient of dipole (3x3 components for center i)
    [[Array2<Real>; 3]; 3], // ddtmpj: Gradient of dipole (3x3 components for center j)
    [[Array2<Real>; 6]; 3], // dqtmpi: Gradient of quadrupole (3x6 components for center i)
    [[Array2<Real>; 6]; 3], // dqtmpj: Gradient of quadrupole (3x6 components for center j)
) {
    multipole_grad_cgto_with_convention::<false>(cgtoj, cgtoi, r2, vec, intcut)
}

/// Released g-xTB variant of [`multipole_grad_cgto`].
///
/// The released binary uses a corrected degree-5 Cartesian convolution when
/// differentiating an f shell, while checked-in `ref/tblite` retains a distinct
/// source-level g-branch assignment.  Keep the binary behavior explicitly named
/// so generic tblite recurrence validation remains source exact.
pub fn multipole_grad_cgto_gxtb_ordered(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> (
    Array2<Real>,
    [Array2<Real>; 3],
    [Array2<Real>; 6],
    [Array2<Real>; 3],
    [[Array2<Real>; 3]; 3],
    [[Array2<Real>; 3]; 3],
    [[Array2<Real>; 6]; 3],
    [[Array2<Real>; 6]; 3],
) {
    multipole_grad_cgto_with_convention::<true>(cgtoj, cgtoi, r2, vec, intcut)
}

fn multipole_grad_cgto_with_convention<const GXTB_ORDERED_ACCUMULATION: bool>(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> (
    Array2<Real>,
    [Array2<Real>; 3],
    [Array2<Real>; 6],
    [Array2<Real>; 3],
    [[Array2<Real>; 3]; 3],
    [[Array2<Real>; 3]; 3],
    [[Array2<Real>; 6]; 3],
    [[Array2<Real>; 6]; 3],
) {
    let nao_i = MSAO[cgtoi.angular];
    let nao_j = MSAO[cgtoj.angular];
    let cart_rows = MLAO[cgtoj.angular];
    let cart_cols = MLAO[cgtoi.angular];

    // Initialize output buffers
    let mut stmp = Array2::zeros((nao_j, nao_i));
    let mut dtmp = zeros_array2::<3>(nao_j, nao_i);
    let mut qtmp = zeros_array2::<6>(nao_j, nao_i);
    let mut dstmp = zeros_array2::<3>(nao_j, nao_i);
    let mut ddtmpi = zeros_array2_grid::<3, 3>(nao_j, nao_i);
    let mut ddtmpj = zeros_array2_grid::<3, 3>(nao_j, nao_i);
    let mut dqtmpi = zeros_array2_grid::<3, 6>(nao_j, nao_i);
    let mut dqtmpj = zeros_array2_grid::<3, 6>(nao_j, nao_i);

    // Cartesian integral storage
    let mut s3d = Array2::zeros((cart_rows, cart_cols));
    let mut d3dj = zeros_array2::<3>(cart_rows, cart_cols);
    let mut q3dj = zeros_array2::<6>(cart_rows, cart_cols);
    let mut ds3d = zeros_array2::<3>(cart_rows, cart_cols);
    let mut dd3di = zeros_array2_grid::<3, 3>(cart_rows, cart_cols);
    let mut dd3dj = zeros_array2_grid::<3, 3>(cart_rows, cart_cols);
    let mut dq3di = zeros_array2_grid::<3, 6>(cart_rows, cart_cols);
    let mut dq3dj = zeros_array2_grid::<3, 6>(cart_rows, cart_cols);

    for ip in 0..cgtoi.nprim {
        for jp in 0..cgtoj.nprim {
            let eab = cgtoi.exponents[ip] + cgtoj.exponents[jp];
            let oab: Real = 1.0 / eab;
            let est = cgtoi.exponents[ip] * cgtoj.exponents[jp] * r2 * oab;
            if est > intcut {
                continue;
            }

            let sqrt_pi = std::f64::consts::PI.sqrt();
            let pre = (-est).exp() * sqrt_pi * sqrt_pi * sqrt_pi * oab.sqrt().powi(3);
            let rpi = [
                -vec[0] * cgtoj.exponents[jp] * oab,
                -vec[1] * cgtoj.exponents[jp] * oab,
                -vec[2] * cgtoj.exponents[jp] * oab,
            ];
            let rpj = [
                vec[0] * cgtoi.exponents[ip] * oab,
                vec[1] * cgtoi.exponents[ip] * oab,
                vec[2] * cgtoi.exponents[ip] * oab,
            ];

            let mut s1d = [0.0; MAXL2 + 4];
            for l in 0..=cgtoi.angular + cgtoj.angular + 3 {
                s1d[l] = overlap_1d(l, eab);
            }
            let cc = cgtoi.coefficients[ip] * cgtoj.coefficients[jp] * pre;

            for mli in 0..MLAO[cgtoi.angular] {
                for mlj in 0..MLAO[cgtoj.angular] {
                    let lj = [
                        LX[0][mlj + LMAP[cgtoj.angular]],
                        LX[1][mlj + LMAP[cgtoj.angular]],
                        LX[2][mlj + LMAP[cgtoj.angular]],
                    ];
                    let li = [
                        LX[0][mli + LMAP[cgtoi.angular]],
                        LX[1][mli + LMAP[cgtoi.angular]],
                        LX[2][mli + LMAP[cgtoi.angular]],
                    ];

                    let (s, d, q, ds, dd, dq) = multipole_grad_3d::<GXTB_ORDERED_ACCUMULATION>(
                        &rpj,
                        &rpi,
                        cgtoj.exponents[jp],
                        cgtoi.exponents[ip],
                        &lj,
                        &li,
                        &s1d,
                    );

                    s3d[[mlj, mli]] += cc * s;
                    for ic in 0..3 {
                        d3dj[ic][[mlj, mli]] += cc * d[ic];
                        ds3d[ic][[mlj, mli]] += cc * ds[ic];
                        for jc in 0..3 {
                            dd3dj[ic][jc][[mlj, mli]] += cc * dd[ic][jc];
                        }
                        for qc in 0..6 {
                            dq3dj[ic][qc][[mlj, mli]] += cc * dq[ic][qc];
                        }
                    }
                    for qc in 0..6 {
                        q3dj[qc][[mlj, mli]] += cc * q[qc];
                    }
                }
            }
        }
    }

    for mli in 0..cart_cols {
        for mlj in 0..cart_rows {
            let di = [
                d3dj[0][[mlj, mli]],
                d3dj[1][[mlj, mli]],
                d3dj[2][[mlj, mli]],
            ];
            let qi = [
                q3dj[0][[mlj, mli]],
                q3dj[1][[mlj, mli]],
                q3dj[2][[mlj, mli]],
                q3dj[3][[mlj, mli]],
                q3dj[4][[mlj, mli]],
                q3dj[5][[mlj, mli]],
            ];
            let ds = [
                ds3d[0][[mlj, mli]],
                ds3d[1][[mlj, mli]],
                ds3d[2][[mlj, mli]],
            ];
            let ddi = [
                [
                    dd3dj[0][0][[mlj, mli]],
                    dd3dj[0][1][[mlj, mli]],
                    dd3dj[0][2][[mlj, mli]],
                ],
                [
                    dd3dj[1][0][[mlj, mli]],
                    dd3dj[1][1][[mlj, mli]],
                    dd3dj[1][2][[mlj, mli]],
                ],
                [
                    dd3dj[2][0][[mlj, mli]],
                    dd3dj[2][1][[mlj, mli]],
                    dd3dj[2][2][[mlj, mli]],
                ],
            ];
            let dqi = [
                [
                    dq3dj[0][0][[mlj, mli]],
                    dq3dj[0][1][[mlj, mli]],
                    dq3dj[0][2][[mlj, mli]],
                    dq3dj[0][3][[mlj, mli]],
                    dq3dj[0][4][[mlj, mli]],
                    dq3dj[0][5][[mlj, mli]],
                ],
                [
                    dq3dj[1][0][[mlj, mli]],
                    dq3dj[1][1][[mlj, mli]],
                    dq3dj[1][2][[mlj, mli]],
                    dq3dj[1][3][[mlj, mli]],
                    dq3dj[1][4][[mlj, mli]],
                    dq3dj[1][5][[mlj, mli]],
                ],
                [
                    dq3dj[2][0][[mlj, mli]],
                    dq3dj[2][1][[mlj, mli]],
                    dq3dj[2][2][[mlj, mli]],
                    dq3dj[2][3][[mlj, mli]],
                    dq3dj[2][4][[mlj, mli]],
                    dq3dj[2][5][[mlj, mli]],
                ],
            ];

            let (ddj, dqj) = shift_operator(vec, s3d[[mlj, mli]], &di, &qi, &ds, &ddi, &dqi);
            for ic in 0..3 {
                for jc in 0..3 {
                    dd3di[ic][jc][[mlj, mli]] = ddj[ic][jc];
                }
                for qc in 0..6 {
                    dq3di[ic][qc][[mlj, mli]] = dqj[ic][qc];
                }
            }
        }
    }

    // Transform Cartesian integrals to spherical coordinates
    transform_cart_to_spherical(
        cgtoi.angular,
        cgtoj.angular,
        &s3d,
        &d3dj,
        &q3dj,
        &ds3d,
        &dd3di,
        &dd3dj,
        &dq3di,
        &dq3dj,
        &mut stmp,
        &mut dtmp,
        &mut qtmp,
        &mut dstmp,
        &mut ddtmpi,
        &mut ddtmpj,
        &mut dqtmpi,
        &mut dqtmpj,
    );

    apply_traceless_cartesian_projection(&mut qtmp);
    apply_traceless_cartesian_projection_gradient(&mut dqtmpi);
    apply_traceless_cartesian_projection_gradient(&mut dqtmpj);
    reorder_quadrupole_to_internal(&mut qtmp);
    reorder_quadrupole_gradient_to_internal(&mut dqtmpi);
    reorder_quadrupole_gradient_to_internal(&mut dqtmpj);

    (stmp, dtmp, qtmp, dstmp, ddtmpi, ddtmpj, dqtmpi, dqtmpj)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MultipoleGradH0WorkspaceLayout {
    Empty,
    Full,
    #[cfg(test)]
    WeightedDirect,
}

/// Reusable workspace for the H0 Hamiltonian-gradient multipole kernel.
///
/// This mirrors the Fortran strategy where large work arrays are allocated once and
/// reused across shell-pair calls in `get_hamiltonian_gradient`.
#[derive(Debug, Clone)]
pub struct MultipoleGradH0Workspace {
    layout: MultipoleGradH0WorkspaceLayout,
    nao_i: usize,
    nao_j: usize,
    n_ao_pair: usize,
    cart_rows: usize,
    cart_cols: usize,
    /// Overlap integral in spherical basis [nao_j, nao_i]
    pub stmp: Vec<Real>,
    /// Overlap gradient in spherical basis [3][nao_j, nao_i]
    pub dstmp: Vec<Real>,
    /// Dipole gradient (center i) in spherical basis `[3][3][nao_j, nao_i]`.
    pub ddtmpi: Vec<Real>,
    /// Dipole gradient (center j) in spherical basis `[3][3][nao_j, nao_i]`.
    pub ddtmpj: Vec<Real>,
    /// Quadrupole gradient (center i) in spherical basis `[3][6][nao_j, nao_i]`.
    pub dqtmpi: Vec<Real>,
    /// Quadrupole gradient (center j) in spherical basis `[3][6][nao_j, nao_i]`.
    pub dqtmpj: Vec<Real>,
    // Cartesian work arrays
    s3d: Array2<Real>,
    d3dj: [Array2<Real>; 3],
    ds3d: [Array2<Real>; 3],
    dd3di: [[Array2<Real>; 3]; 3],
    dd3dj: [[Array2<Real>; 3]; 3],
    dq3di: [[Array2<Real>; 6]; 3],
    dq3dj: [[Array2<Real>; 6]; 3],
}

impl Default for MultipoleGradH0Workspace {
    fn default() -> Self {
        Self {
            layout: MultipoleGradH0WorkspaceLayout::Empty,
            nao_i: 0,
            nao_j: 0,
            n_ao_pair: 0,
            cart_rows: 0,
            cart_cols: 0,
            stmp: Vec::new(),
            dstmp: Vec::new(),
            ddtmpi: Vec::new(),
            ddtmpj: Vec::new(),
            dqtmpi: Vec::new(),
            dqtmpj: Vec::new(),
            s3d: Array2::zeros((0, 0)),
            d3dj: zeros_array2::<3>(0, 0),
            ds3d: zeros_array2::<3>(0, 0),
            dd3di: zeros_array2_grid::<3, 3>(0, 0),
            dd3dj: zeros_array2_grid::<3, 3>(0, 0),
            dq3di: zeros_array2_grid::<3, 6>(0, 0),
            dq3dj: zeros_array2_grid::<3, 6>(0, 0),
        }
    }
}

impl MultipoleGradH0Workspace {
    #[inline]
    pub(crate) fn nao_i_stride(&self) -> usize {
        self.nao_i
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn ij(&self, jao: usize, iao: usize) -> usize {
        jao * self.nao_i + iao
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn stmp_at_ij(&self, ij: usize) -> Real {
        self.stmp[ij]
    }

    #[inline]
    pub(crate) fn dstmp_at_ij(&self, dir: usize, ij: usize) -> Real {
        self.dstmp[dir * self.n_ao_pair + ij]
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn ddtmpi_at_ij(&self, dir: usize, comp: usize, ij: usize) -> Real {
        self.ddtmpi[(dir * 3 + comp) * self.n_ao_pair + ij]
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn ddtmpj_at_ij(&self, dir: usize, comp: usize, ij: usize) -> Real {
        self.ddtmpj[(dir * 3 + comp) * self.n_ao_pair + ij]
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn dqtmpi_at_ij(&self, dir: usize, comp: usize, ij: usize) -> Real {
        self.dqtmpi[(dir * 6 + comp) * self.n_ao_pair + ij]
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn dqtmpj_at_ij(&self, dir: usize, comp: usize, ij: usize) -> Real {
        self.dqtmpj[(dir * 6 + comp) * self.n_ao_pair + ij]
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn h0_weighted_component(&self, dir: usize) -> &[Real] {
        let start = dir * self.n_ao_pair;
        &self.ddtmpi[start..start + self.n_ao_pair]
    }

    fn ensure_dims(&mut self, nao_i: usize, nao_j: usize, cart_rows: usize, cart_cols: usize) {
        let same_dims = self.layout == MultipoleGradH0WorkspaceLayout::Full
            && self.nao_i == nao_i
            && self.nao_j == nao_j
            && self.cart_rows == cart_rows
            && self.cart_cols == cart_cols;
        if same_dims {
            return;
        }

        self.layout = MultipoleGradH0WorkspaceLayout::Full;
        self.nao_i = nao_i;
        self.nao_j = nao_j;
        self.n_ao_pair = nao_i * nao_j;
        self.cart_rows = cart_rows;
        self.cart_cols = cart_cols;

        self.stmp = vec![0.0; self.n_ao_pair];
        self.dstmp = vec![0.0; 3 * self.n_ao_pair];
        self.ddtmpi = vec![0.0; 9 * self.n_ao_pair];
        self.ddtmpj = vec![0.0; 9 * self.n_ao_pair];
        self.dqtmpi = vec![0.0; 18 * self.n_ao_pair];
        self.dqtmpj = vec![0.0; 18 * self.n_ao_pair];

        self.s3d = Array2::zeros((cart_rows, cart_cols));
        self.d3dj = zeros_array2::<3>(cart_rows, cart_cols);
        self.ds3d = zeros_array2::<3>(cart_rows, cart_cols);
        self.dd3di = zeros_array2_grid::<3, 3>(cart_rows, cart_cols);
        self.dd3dj = zeros_array2_grid::<3, 3>(cart_rows, cart_cols);
        self.dq3di = zeros_array2_grid::<3, 6>(cart_rows, cart_cols);
        self.dq3dj = zeros_array2_grid::<3, 6>(cart_rows, cart_cols);
    }

    #[cfg(test)]
    fn ensure_weighted_direct_dims(
        &mut self,
        nao_i: usize,
        nao_j: usize,
        cart_rows: usize,
        cart_cols: usize,
    ) {
        let same_dims = self.layout == MultipoleGradH0WorkspaceLayout::WeightedDirect
            && self.nao_i == nao_i
            && self.nao_j == nao_j
            && self.cart_rows == cart_rows
            && self.cart_cols == cart_cols;
        if same_dims {
            return;
        }

        self.layout = MultipoleGradH0WorkspaceLayout::WeightedDirect;
        self.nao_i = nao_i;
        self.nao_j = nao_j;
        self.n_ao_pair = nao_i * nao_j;
        self.cart_rows = cart_rows;
        self.cart_cols = cart_cols;

        self.stmp = vec![0.0; self.n_ao_pair];
        self.dstmp = vec![0.0; 3 * self.n_ao_pair];
        self.ddtmpi = vec![0.0; 3 * self.n_ao_pair];
        self.ddtmpj.clear();
        self.dqtmpi.clear();
        self.dqtmpj.clear();

        self.s3d = Array2::zeros((cart_rows, cart_cols));
        self.d3dj = zeros_array2::<3>(0, 0);
        self.ds3d = zeros_array2::<3>(cart_rows, cart_cols);
        self.dd3di = from_fn(|_dir| {
            from_fn(|comp| {
                if comp == 0 {
                    Array2::zeros((cart_rows, cart_cols))
                } else {
                    Array2::zeros((0, 0))
                }
            })
        });
        self.dd3dj = zeros_array2_grid::<3, 3>(0, 0);
        self.dq3di = zeros_array2_grid::<3, 6>(0, 0);
        self.dq3dj = zeros_array2_grid::<3, 6>(0, 0);
    }

    fn reset(&mut self) {
        self.stmp.fill(0.0);
        self.dstmp.fill(0.0);
        self.ddtmpi.fill(0.0);
        self.ddtmpj.fill(0.0);
        self.dqtmpi.fill(0.0);
        self.dqtmpj.fill(0.0);

        self.s3d.fill(0.0);
        fill_array2(&mut self.d3dj, 0.0);
        fill_array2(&mut self.ds3d, 0.0);
        fill_array2_grid(&mut self.dd3di, 0.0);
        fill_array2_grid(&mut self.dd3dj, 0.0);
        fill_array2_grid(&mut self.dq3di, 0.0);
        fill_array2_grid(&mut self.dq3dj, 0.0);
    }

    #[cfg(test)]
    fn reset_weighted(&mut self) {
        // Weighted H0 derivative path: `stmp`, `dstmp`, and the first three
        // `ddtmpi` blocks are fully overwritten by transforms.  Only clear the
        // Cartesian sources required to build those transformed outputs.
        self.s3d.fill(0.0);
        fill_array2(&mut self.d3dj, 0.0);
        fill_array2(&mut self.ds3d, 0.0);
        fill_array2_grid(&mut self.dd3dj, 0.0);
        fill_array2_grid(&mut self.dq3dj, 0.0);
    }

    #[cfg(test)]
    fn reset_weighted_direct(&mut self) {
        // Direct weighted H0 path: only the overlap grid, overlap-gradient grids,
        // and three already-weighted Cartesian derivative grids are accumulated.
        self.s3d.fill(0.0);
        fill_array2(&mut self.ds3d, 0.0);
        for dir in 0..3 {
            self.dd3di[dir][0].fill(0.0);
        }
    }
}

/// Reusable workspace for direct H0 weighted-gradient contraction.
///
/// The direct path needs only two spherical AO-pair weights and their Cartesian
/// duals.  It avoids the materialized `stmp`, `dstmp`, `ddtmp`, and `dqtmp`
/// output buffers used by the full H0 workspace.
#[derive(Debug, Clone)]
pub struct MultipoleGradH0DirectWorkspace {
    nao_i: usize,
    nao_j: usize,
    n_ao_pair: usize,
    cart_rows: usize,
    cart_cols: usize,
    n_cart_pair: usize,
    sph_density: Vec<Real>,
    sph_dstmp_coeff: Vec<Real>,
    cart_density: Vec<Real>,
    cart_dstmp_coeff: Vec<Real>,
    weights_nonzero: bool,
}

impl Default for MultipoleGradH0DirectWorkspace {
    fn default() -> Self {
        Self {
            nao_i: 0,
            nao_j: 0,
            n_ao_pair: 0,
            cart_rows: 0,
            cart_cols: 0,
            n_cart_pair: 0,
            sph_density: Vec::new(),
            sph_dstmp_coeff: Vec::new(),
            cart_density: Vec::new(),
            cart_dstmp_coeff: Vec::new(),
            weights_nonzero: false,
        }
    }
}

impl MultipoleGradH0DirectWorkspace {
    #[inline]
    pub(crate) fn ensure_dims_from_angular(&mut self, angular_j: usize, angular_i: usize) {
        self.ensure_dims(
            MSAO[angular_i],
            MSAO[angular_j],
            MLAO[angular_j],
            MLAO[angular_i],
        );
    }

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
        self.n_ao_pair = nao_i * nao_j;
        self.cart_rows = cart_rows;
        self.cart_cols = cart_cols;
        self.n_cart_pair = cart_rows * cart_cols;
        self.sph_density = vec![0.0; self.n_ao_pair];
        self.sph_dstmp_coeff = vec![0.0; self.n_ao_pair];
        self.cart_density = vec![0.0; self.n_cart_pair];
        self.cart_dstmp_coeff = vec![0.0; self.n_cart_pair];
        self.weights_nonzero = false;
    }

    #[inline]
    pub(crate) fn nao_i_stride(&self) -> usize {
        self.nao_i
    }

    #[inline]
    pub(crate) fn spherical_weight_buffers_mut(&mut self) -> (&mut [Real], &mut [Real]) {
        (&mut self.sph_density, &mut self.sph_dstmp_coeff)
    }

    #[inline]
    pub(crate) fn spherical_density(&self) -> &[Real] {
        &self.sph_density
    }

    #[inline]
    pub(crate) fn spherical_dstmp_coeff(&self) -> &[Real] {
        &self.sph_dstmp_coeff
    }

    #[inline]
    pub(crate) fn cartesian_weight_buffers_mut(&mut self) -> (&mut [Real], &mut [Real]) {
        (&mut self.cart_density, &mut self.cart_dstmp_coeff)
    }

    #[inline]
    pub(crate) fn set_cart_weights_nonzero(&mut self, nonzero: bool) {
        self.weights_nonzero = nonzero;
    }

    #[inline]
    pub(crate) fn back_transform_spherical_weights(&mut self, angular_j: usize, angular_i: usize) {
        debug_assert_eq!(self.nao_j, MSAO[angular_j]);
        debug_assert_eq!(self.nao_i, MSAO[angular_i]);
        debug_assert_eq!(self.cart_rows, MLAO[angular_j]);
        debug_assert_eq!(self.cart_cols, MLAO[angular_i]);
        transform0_back_row_major_pair_into(
            angular_j,
            angular_i,
            &self.sph_density,
            &self.sph_dstmp_coeff,
            &mut self.cart_density,
            &mut self.cart_dstmp_coeff,
        );
        self.weights_nonzero = self
            .cart_density
            .iter()
            .chain(self.cart_dstmp_coeff.iter())
            .any(|&weight| weight != 0.0);
    }

    #[inline]
    pub(crate) fn mark_cart_weights_zero(&mut self) {
        self.weights_nonzero = false;
    }

    #[inline]
    pub(crate) fn cart_weights_nonzero(&self) -> bool {
        self.weights_nonzero
    }

    #[inline]
    pub(crate) fn cart_density(&self) -> &[Real] {
        &self.cart_density
    }

    #[inline]
    pub(crate) fn cart_dstmp_coeff(&self) -> &[Real] {
        &self.cart_dstmp_coeff
    }
}

/// H0-optimized multipole gradient kernel.
///
/// This computes only the data consumed by `get_hamiltonian_gradient`:
/// `stmp`, `dstmp`, `ddtmp*`, `dqtmp*`.
/// It intentionally skips building `dtmp`/`qtmp` output tensors.
pub fn multipole_grad_cgto_h0_into(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    workspace: &mut MultipoleGradH0Workspace,
) {
    multipole_grad_cgto_h0_with_convention_into::<false>(cgtoj, cgtoi, r2, vec, intcut, workspace);
}

/// H0 multipole-gradient kernel following the named released g-xTB recurrence.
pub fn multipole_grad_cgto_h0_gxtb_ordered_into(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    workspace: &mut MultipoleGradH0Workspace,
) {
    multipole_grad_cgto_h0_with_convention_into::<true>(cgtoj, cgtoi, r2, vec, intcut, workspace);
}

fn multipole_grad_cgto_h0_with_convention_into<const GXTB_ORDERED_ACCUMULATION: bool>(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    workspace: &mut MultipoleGradH0Workspace,
) {
    let nao_i = MSAO[cgtoi.angular];
    let nao_j = MSAO[cgtoj.angular];
    let cart_rows = MLAO[cgtoj.angular];
    let cart_cols = MLAO[cgtoi.angular];
    workspace.ensure_dims(nao_i, nao_j, cart_rows, cart_cols);
    workspace.reset();

    let mut li_cart = [[0usize; 3]; MLAO[MAXL]];
    let mut lj_cart = [[0usize; 3]; MLAO[MAXL]];
    fill_cartesian_exponents(&mut li_cart, cgtoi.angular, cart_cols);
    fill_cartesian_exponents(&mut lj_cart, cgtoj.angular, cart_rows);

    // Slice the primitive tables to `nprim` once so the primitive loops below
    // walk slices instead of indexing `Vec`s whose length is unrelated to
    // `nprim` as far as the optimizer can see. Traversal order is unchanged.
    let exponents_i = &cgtoi.exponents[..cgtoi.nprim];
    let coefficients_i = &cgtoi.coefficients[..cgtoi.nprim];
    let exponents_j = &cgtoj.exponents[..cgtoj.nprim];
    let coefficients_j = &cgtoj.coefficients[..cgtoj.nprim];
    let max_s1d_l = cgtoi.angular + cgtoj.angular + 3;

    for (&ai, &ci) in exponents_i.iter().zip(coefficients_i) {
        for (&aj, &cj) in exponents_j.iter().zip(coefficients_j) {
            let eab = ai + aj;
            let oab: Real = 1.0 / eab;
            let est = ai * aj * r2 * oab;
            if est > intcut {
                continue;
            }

            let sqrt_pi = std::f64::consts::PI.sqrt();
            let pre = (-est).exp() * sqrt_pi * sqrt_pi * sqrt_pi * oab.sqrt().powi(3);
            let rpi = [-vec[0] * aj * oab, -vec[1] * aj * oab, -vec[2] * aj * oab];
            let rpj = [vec[0] * ai * oab, vec[1] * ai * oab, vec[2] * ai * oab];

            let mut s1d = [0.0; MAXL2 + 4];
            for (l, value) in s1d.iter_mut().enumerate().take(max_s1d_l + 1) {
                *value = overlap_1d(l, eab);
            }
            let cc = ci * cj * pre;

            for (mli, li) in li_cart.iter().enumerate().take(cart_cols) {
                for (mlj, lj) in lj_cart.iter().enumerate().take(cart_rows) {
                    let (s, d, ds, dd, dq) = multipole_grad_3d_h0::<GXTB_ORDERED_ACCUMULATION>(
                        &rpj, &rpi, aj, ai, &lj, &li, &s1d,
                    );

                    workspace.s3d[[mlj, mli]] += cc * s;
                    for ic in 0..3 {
                        workspace.d3dj[ic][[mlj, mli]] += cc * d[ic];
                        workspace.ds3d[ic][[mlj, mli]] += cc * ds[ic];
                        for jc in 0..3 {
                            workspace.dd3dj[ic][jc][[mlj, mli]] += cc * dd[ic][jc];
                        }
                        for qc in 0..6 {
                            workspace.dq3dj[ic][qc][[mlj, mli]] += cc * dq[ic][qc];
                        }
                    }
                }
            }
        }
    }

    const ZERO_QI: [Real; 6] = [0.0; 6];
    for mli in 0..cart_cols {
        for mlj in 0..cart_rows {
            let di = [
                workspace.d3dj[0][[mlj, mli]],
                workspace.d3dj[1][[mlj, mli]],
                workspace.d3dj[2][[mlj, mli]],
            ];
            let ds = [
                workspace.ds3d[0][[mlj, mli]],
                workspace.ds3d[1][[mlj, mli]],
                workspace.ds3d[2][[mlj, mli]],
            ];
            let ddi = [
                [
                    workspace.dd3dj[0][0][[mlj, mli]],
                    workspace.dd3dj[0][1][[mlj, mli]],
                    workspace.dd3dj[0][2][[mlj, mli]],
                ],
                [
                    workspace.dd3dj[1][0][[mlj, mli]],
                    workspace.dd3dj[1][1][[mlj, mli]],
                    workspace.dd3dj[1][2][[mlj, mli]],
                ],
                [
                    workspace.dd3dj[2][0][[mlj, mli]],
                    workspace.dd3dj[2][1][[mlj, mli]],
                    workspace.dd3dj[2][2][[mlj, mli]],
                ],
            ];
            let dqi = [
                [
                    workspace.dq3dj[0][0][[mlj, mli]],
                    workspace.dq3dj[0][1][[mlj, mli]],
                    workspace.dq3dj[0][2][[mlj, mli]],
                    workspace.dq3dj[0][3][[mlj, mli]],
                    workspace.dq3dj[0][4][[mlj, mli]],
                    workspace.dq3dj[0][5][[mlj, mli]],
                ],
                [
                    workspace.dq3dj[1][0][[mlj, mli]],
                    workspace.dq3dj[1][1][[mlj, mli]],
                    workspace.dq3dj[1][2][[mlj, mli]],
                    workspace.dq3dj[1][3][[mlj, mli]],
                    workspace.dq3dj[1][4][[mlj, mli]],
                    workspace.dq3dj[1][5][[mlj, mli]],
                ],
                [
                    workspace.dq3dj[2][0][[mlj, mli]],
                    workspace.dq3dj[2][1][[mlj, mli]],
                    workspace.dq3dj[2][2][[mlj, mli]],
                    workspace.dq3dj[2][3][[mlj, mli]],
                    workspace.dq3dj[2][4][[mlj, mli]],
                    workspace.dq3dj[2][5][[mlj, mli]],
                ],
            ];

            let (ddj, dqj) = shift_operator(
                vec,
                workspace.s3d[[mlj, mli]],
                &di,
                &ZERO_QI,
                &ds,
                &ddi,
                &dqi,
            );
            for ic in 0..3 {
                for jc in 0..3 {
                    workspace.dd3di[ic][jc][[mlj, mli]] = ddj[ic][jc];
                }
                for qc in 0..6 {
                    workspace.dq3di[ic][qc][[mlj, mli]] = dqj[ic][qc];
                }
            }
        }
    }

    use crate::integral::overlap::transform0_row_major_into;
    transform0_row_major_into(
        cgtoj.angular,
        cgtoi.angular,
        &workspace.s3d,
        &mut workspace.stmp,
    );

    for k in 0..3 {
        let ds3d = &workspace.ds3d[k];
        let dstmp_start = k * workspace.n_ao_pair;
        let dstmp_end = dstmp_start + workspace.n_ao_pair;
        transform0_row_major_into(
            cgtoj.angular,
            cgtoi.angular,
            ds3d,
            &mut workspace.dstmp[dstmp_start..dstmp_end],
        );
        for l in 0..3 {
            let dd3di = &workspace.dd3di[k][l];
            let ddtmpi_start = (k * 3 + l) * workspace.n_ao_pair;
            let ddtmpi_end = ddtmpi_start + workspace.n_ao_pair;
            transform0_row_major_into(
                cgtoj.angular,
                cgtoi.angular,
                dd3di,
                &mut workspace.ddtmpi[ddtmpi_start..ddtmpi_end],
            );
            let dd3dj = &workspace.dd3dj[k][l];
            let ddtmpj_start = (k * 3 + l) * workspace.n_ao_pair;
            let ddtmpj_end = ddtmpj_start + workspace.n_ao_pair;
            transform0_row_major_into(
                cgtoj.angular,
                cgtoi.angular,
                dd3dj,
                &mut workspace.ddtmpj[ddtmpj_start..ddtmpj_end],
            );
        }
        for m in 0..6 {
            let dq3di = &workspace.dq3di[k][m];
            let dqtmpi_start = (k * 6 + m) * workspace.n_ao_pair;
            let dqtmpi_end = dqtmpi_start + workspace.n_ao_pair;
            transform0_row_major_into(
                cgtoj.angular,
                cgtoi.angular,
                dq3di,
                &mut workspace.dqtmpi[dqtmpi_start..dqtmpi_end],
            );
            let dq3dj = &workspace.dq3dj[k][m];
            let dqtmpj_start = (k * 6 + m) * workspace.n_ao_pair;
            let dqtmpj_end = dqtmpj_start + workspace.n_ao_pair;
            transform0_row_major_into(
                cgtoj.angular,
                cgtoi.angular,
                dq3dj,
                &mut workspace.dqtmpj[dqtmpj_start..dqtmpj_end],
            );
        }
    }

    apply_traceless_cartesian_projection_gradient_flat(&mut workspace.dqtmpi, workspace.n_ao_pair);
    apply_traceless_cartesian_projection_gradient_flat(&mut workspace.dqtmpj, workspace.n_ao_pair);
    reorder_quadrupole_gradient_to_internal_flat(&mut workspace.dqtmpi, workspace.n_ao_pair);
    reorder_quadrupole_gradient_to_internal_flat(&mut workspace.dqtmpj, workspace.n_ao_pair);
}

#[inline]
fn h0_raw_quadrupole_weights(v: &[Real; 6]) -> [Real; 6] {
    // Current H0 code projects raw Cartesian quadrupoles to traceless form and
    // then swaps components 2 and 3 before dotting with `v`.
    // Return P^T R^T v in the raw `(xx, xy, yy, xz, yz, zz)` order, so the
    // weighted kernel can contract before transform/projection/reorder.
    [
        v[0] - 0.5 * v[3] - 0.5 * v[5],
        1.5 * v[1],
        -0.5 * v[0] + v[3] - 0.5 * v[5],
        1.5 * v[2],
        1.5 * v[4],
        -0.5 * v[0] - 0.5 * v[3] + v[5],
    ]
}

#[derive(Clone, Copy, Debug, Default)]
struct H0OneDimMoment {
    v: [Real; 3],
    g: [Real; 3],
}

#[cfg(test)]
#[inline(always)]
fn multipole_grad_1d_h0_values(
    rpc: Real,
    rpi: Real,
    ai: Real,
    li: usize,
    lj: usize,
    s1d: &[Real],
) -> H0OneDimMoment {
    let mut vi = [0.0; MAXL + 2];
    let mut vj = [0.0; MAXL + 2];
    let mut gi = [0.0; MAXL + 2];
    let mut vv = [0.0; MAXL2 + 4];
    let mut gg = [0.0; MAXL2 + 4];

    vi[li] = 1.0;
    vj[lj] = 1.0;
    gi[li + 1] = 2.0 * ai;
    if li > 0 {
        gi[li - 1] = -(li as Real);
    }

    horizontal_shift(rpi, li.saturating_sub(1), &mut gi);
    horizontal_shift(rpi, li + 1, &mut gi);
    horizontal_shift(rpi, li, &mut vi);
    horizontal_shift(rpc, lj, &mut vj);
    form_product(&vi, &vj, li, lj, &mut vv);
    form_product(&gi, &vj, li + 1, lj, &mut gg);

    let mut out = H0OneDimMoment::default();
    for l in 0..=li + lj + 1 {
        let first = s1d[l + 1] + rpc * s1d[l];
        let second = s1d[l + 2] + 2.0 * rpc * s1d[l + 1] + rpc * rpc * s1d[l];
        out.v[0] += s1d[l] * vv[l];
        out.v[1] += first * vv[l];
        out.v[2] += second * vv[l];
        out.g[0] += s1d[l] * gg[l];
        out.g[1] += first * gg[l];
        out.g[2] += second * gg[l];
    }
    out
}

#[inline(always)]
fn h0_add_1d_moment(
    out: &mut [Real; 3],
    coeff: Real,
    l: usize,
    rpc: Real,
    s1d: &[Real; MAXL2 + 4],
) {
    if coeff == 0.0 {
        return;
    }
    let rpc2 = rpc * rpc;
    out[0] += coeff * s1d[l];
    out[1] += coeff * (s1d[l + 1] + rpc * s1d[l]);
    out[2] += coeff * (s1d[l + 2] + 2.0 * rpc * s1d[l + 1] + rpc2 * s1d[l]);
}

#[inline(always)]
fn multipole_grad_1d_h0_values_spd(
    rpc: Real,
    rpi: Real,
    ai: Real,
    li: usize,
    lj: usize,
    s1d: &[Real; MAXL2 + 4],
) -> H0OneDimMoment {
    debug_assert!(li <= 2);
    debug_assert!(lj <= 2);

    // Closed-form s/p/d one-dimensional products.  The previous path built
    // shifted monomial arrays and multiplied them with a small dynamic
    // convolution for every primitive, Cartesian direction, and 1D angular
    // pair.  GFN2 uses only s/p/d shells, so the nine possible 1D pairs can be
    // expanded explicitly and accumulated directly into the three required
    // moments.  This removes the per-pair temporary arrays, zero scans, and
    // nested convolution loop from the H0 derivative hot path.
    let a = rpi;
    let b = rpc;
    let a2 = a * a;
    let b2 = b * b;
    let a3 = a2 * a;
    let two_ai = 2.0 * ai;
    let mut out = H0OneDimMoment::default();

    macro_rules! add_v {
        ($coeff:expr, $l:expr) => {
            h0_add_1d_moment(&mut out.v, $coeff, $l, b, s1d)
        };
    }
    macro_rules! add_g {
        ($coeff:expr, $l:expr) => {
            h0_add_1d_moment(&mut out.g, $coeff, $l, b, s1d)
        };
    }

    match (li, lj) {
        (0, 0) => {
            add_v!(1.0, 0);
            add_g!(two_ai * a, 0);
            add_g!(two_ai, 1);
        }
        (0, 1) => {
            add_v!(b, 0);
            add_v!(1.0, 1);
            add_g!(two_ai * a * b, 0);
            add_g!(two_ai * (a + b), 1);
            add_g!(two_ai, 2);
        }
        (1, 0) => {
            add_v!(a, 0);
            add_v!(1.0, 1);
            add_g!(two_ai * a2 - 1.0, 0);
            add_g!(4.0 * ai * a, 1);
            add_g!(two_ai, 2);
        }
        (0, 2) => {
            add_v!(b2, 0);
            add_v!(2.0 * b, 1);
            add_v!(1.0, 2);
            add_g!(two_ai * a * b2, 0);
            add_g!(4.0 * ai * a * b + two_ai * b2, 1);
            add_g!(two_ai * a + 4.0 * ai * b, 2);
            add_g!(two_ai, 3);
        }
        (2, 0) => {
            add_v!(a2, 0);
            add_v!(2.0 * a, 1);
            add_v!(1.0, 2);
            add_g!(two_ai * a3 - 2.0 * a, 0);
            add_g!(6.0 * ai * a2 - 2.0, 1);
            add_g!(6.0 * ai * a, 2);
            add_g!(two_ai, 3);
        }
        (1, 1) => {
            add_v!(a * b, 0);
            add_v!(a + b, 1);
            add_v!(1.0, 2);
            add_g!((two_ai * a2 - 1.0) * b, 0);
            add_g!(two_ai * a2 + 4.0 * ai * a * b - 1.0, 1);
            add_g!(4.0 * ai * a + two_ai * b, 2);
            add_g!(two_ai, 3);
        }
        (1, 2) => {
            add_v!(a * b2, 0);
            add_v!(2.0 * a * b + b2, 1);
            add_v!(a + 2.0 * b, 2);
            add_v!(1.0, 3);
            add_g!((two_ai * a2 - 1.0) * b2, 0);
            add_g!(4.0 * ai * a2 * b + 4.0 * ai * a * b2 - 2.0 * b, 1);
            add_g!(two_ai * a2 + 8.0 * ai * a * b + two_ai * b2 - 1.0, 2);
            add_g!(4.0 * ai * (a + b), 3);
            add_g!(two_ai, 4);
        }
        (2, 1) => {
            add_v!(a2 * b, 0);
            add_v!(a2 + 2.0 * a * b, 1);
            add_v!(2.0 * a + b, 2);
            add_v!(1.0, 3);
            add_g!((two_ai * a3 - 2.0 * a) * b, 0);
            add_g!(two_ai * a3 + 6.0 * ai * a2 * b - 2.0 * a - 2.0 * b, 1);
            add_g!(6.0 * ai * a2 + 6.0 * ai * a * b - 2.0, 2);
            add_g!(6.0 * ai * a + two_ai * b, 3);
            add_g!(two_ai, 4);
        }
        (2, 2) => {
            add_v!(a2 * b2, 0);
            add_v!(2.0 * a2 * b + 2.0 * a * b2, 1);
            add_v!(a2 + 4.0 * a * b + b2, 2);
            add_v!(2.0 * a + 2.0 * b, 3);
            add_v!(1.0, 4);
            add_g!((two_ai * a3 - 2.0 * a) * b2, 0);
            add_g!(
                4.0 * ai * a3 * b + 6.0 * ai * a2 * b2 - 4.0 * a * b - 2.0 * b2,
                1
            );
            add_g!(
                two_ai * a3 + 12.0 * ai * a2 * b + 6.0 * ai * a * b2 - 2.0 * a - 4.0 * b,
                2
            );
            add_g!(6.0 * ai * a2 + 12.0 * ai * a * b + two_ai * b2 - 2.0, 3);
            add_g!(6.0 * ai * a + 4.0 * ai * b, 4);
            add_g!(two_ai, 5);
        }
        _ => unreachable!("SPD H0 derivative uses one-dimensional angular pairs <= d"),
    }

    out
}

#[derive(Debug, Clone, Copy)]
struct H0WeightedCoefficients {
    dq_weight: [Real; 6],
    dd_weight: [Real; 3],
    ds_weight: Real,
    s_weight: [Real; 3],
    d_weight: [[Real; 3]; 3],
}

#[inline(always)]
fn h0_weighted_coefficients(
    vec: &[Real; 3],
    vdp_i: &[Real; 3],
    vdp_j: &[Real; 3],
    vqp_i_raw: &[Real; 6],
    vqp_j_raw: &[Real; 6],
) -> H0WeightedCoefficients {
    let x = vec[0];
    let y = vec[1];
    let z = vec[2];
    let qi = vqp_i_raw;
    let dq_weight = [
        qi[0] + vqp_j_raw[0],
        qi[1] + vqp_j_raw[1],
        qi[2] + vqp_j_raw[2],
        qi[3] + vqp_j_raw[3],
        qi[4] + vqp_j_raw[4],
        qi[5] + vqp_j_raw[5],
    ];
    let dd_weight = [
        vdp_i[0] + vdp_j[0] - 2.0 * x * qi[0] - y * qi[1] - z * qi[3],
        vdp_i[1] + vdp_j[1] - x * qi[1] - 2.0 * y * qi[2] - z * qi[4],
        vdp_i[2] + vdp_j[2] - x * qi[3] - y * qi[4] - 2.0 * z * qi[5],
    ];
    let ds_weight = -(x * vdp_i[0] + y * vdp_i[1] + z * vdp_i[2])
        + x * x * qi[0]
        + x * y * qi[1]
        + y * y * qi[2]
        + x * z * qi[3]
        + y * z * qi[4]
        + z * z * qi[5];
    let s_weight = [
        -vdp_i[0] + 2.0 * x * qi[0] + y * qi[1] + z * qi[3],
        -vdp_i[1] + x * qi[1] + 2.0 * y * qi[2] + z * qi[4],
        -vdp_i[2] + x * qi[3] + y * qi[4] + 2.0 * z * qi[5],
    ];
    let d_weight = [
        [-2.0 * qi[0], -qi[1], -qi[3]],
        [-qi[1], -2.0 * qi[2], -qi[4]],
        [-qi[3], -qi[4], -2.0 * qi[5]],
    ];
    H0WeightedCoefficients {
        dq_weight,
        dd_weight,
        ds_weight,
        s_weight,
        d_weight,
    }
}

#[inline(always)]
fn h0_weighted_multipole_value_from_1d(
    x: H0OneDimMoment,
    y: H0OneDimMoment,
    z: H0OneDimMoment,
    coeff: &H0WeightedCoefficients,
) -> (Real, Real) {
    let [x0, x1, x2] = x.v;
    let [y0, y1, y2] = y.v;
    let [z0, z1, z2] = z.v;
    let overlap = x0 * y0 * z0;
    let weighted_multipole = x2 * y0 * z0 * coeff.dq_weight[0]
        + x1 * y1 * z0 * coeff.dq_weight[1]
        + x0 * y2 * z0 * coeff.dq_weight[2]
        + x1 * y0 * z1 * coeff.dq_weight[3]
        + x0 * y1 * z1 * coeff.dq_weight[4]
        + x0 * y0 * z2 * coeff.dq_weight[5]
        + x1 * y0 * z0 * coeff.dd_weight[0]
        + x0 * y1 * z0 * coeff.dd_weight[1]
        + x0 * y0 * z1 * coeff.dd_weight[2]
        + overlap * coeff.ds_weight;
    (overlap, weighted_multipole)
}

#[allow(clippy::many_single_char_names)]
#[cfg(test)]
#[inline(always)]
fn h0_weighted_products_from_1d(
    x: H0OneDimMoment,
    y: H0OneDimMoment,
    z: H0OneDimMoment,
    coeff: &H0WeightedCoefficients,
) -> (Real, [Real; 3], [Real; 3]) {
    let [x0, x1, x2] = x.v;
    let [y0, y1, y2] = y.v;
    let [z0, z1, z2] = z.v;
    let [gx0, gx1, gx2] = x.g;
    let [gy0, gy1, gy2] = y.g;
    let [gz0, gz1, gz2] = z.g;

    let s = x0 * y0 * z0;
    let d0 = x1 * y0 * z0;
    let d1 = x0 * y1 * z0;
    let d2 = x0 * y0 * z1;
    let ds0 = gx0 * y0 * z0;
    let ds1 = x0 * gy0 * z0;
    let ds2 = x0 * y0 * gz0;

    let dq = &coeff.dq_weight;
    let dd = &coeff.dd_weight;
    let dw = &coeff.d_weight;

    let weighted0 = gx2 * y0 * z0 * dq[0]
        + gx1 * y1 * z0 * dq[1]
        + gx0 * y2 * z0 * dq[2]
        + gx1 * y0 * z1 * dq[3]
        + gx0 * y1 * z1 * dq[4]
        + gx0 * y0 * z2 * dq[5]
        + gx1 * y0 * z0 * dd[0]
        + gx0 * y1 * z0 * dd[1]
        + gx0 * y0 * z1 * dd[2]
        + ds0 * coeff.ds_weight
        + s * coeff.s_weight[0]
        + d0 * dw[0][0]
        + d1 * dw[0][1]
        + d2 * dw[0][2];

    let weighted1 = x2 * gy0 * z0 * dq[0]
        + x1 * gy1 * z0 * dq[1]
        + x0 * gy2 * z0 * dq[2]
        + x1 * gy0 * z1 * dq[3]
        + x0 * gy1 * z1 * dq[4]
        + x0 * gy0 * z2 * dq[5]
        + x1 * gy0 * z0 * dd[0]
        + x0 * gy1 * z0 * dd[1]
        + x0 * gy0 * z1 * dd[2]
        + ds1 * coeff.ds_weight
        + s * coeff.s_weight[1]
        + d0 * dw[1][0]
        + d1 * dw[1][1]
        + d2 * dw[1][2];

    let weighted2 = x2 * y0 * gz0 * dq[0]
        + x1 * y1 * gz0 * dq[1]
        + x0 * y2 * gz0 * dq[2]
        + x1 * y0 * gz1 * dq[3]
        + x0 * y1 * gz1 * dq[4]
        + x0 * y0 * gz2 * dq[5]
        + x1 * y0 * gz0 * dd[0]
        + x0 * y1 * gz0 * dd[1]
        + x0 * y0 * gz1 * dd[2]
        + ds2 * coeff.ds_weight
        + s * coeff.s_weight[2]
        + d0 * dw[2][0]
        + d1 * dw[2][1]
        + d2 * dw[2][2];

    (s, [ds0, ds1, ds2], [weighted0, weighted1, weighted2])
}

#[allow(clippy::many_single_char_names)]
#[inline(always)]
fn accumulate_h0_weighted_products_from_1d(
    x: H0OneDimMoment,
    y: H0OneDimMoment,
    z: H0OneDimMoment,
    coeff: &H0WeightedCoefficients,
    cc: Real,
    a_weight: Real,
    p_weight: Real,
    hij_dsv: &[Real; 3],
    d_g: &mut [Real; 3],
) -> Real {
    let [x0, x1, x2] = x.v;
    let [y0, y1, y2] = y.v;
    let [z0, z1, z2] = z.v;
    let [gx0, gx1, gx2] = x.g;
    let [gy0, gy1, gy2] = y.g;
    let [gz0, gz1, gz2] = z.g;

    let s = x0 * y0 * z0;
    let scaled_s = cc * s;

    if p_weight == 0.0 {
        if a_weight != 0.0 {
            let acc = a_weight * cc;
            d_g[0] += acc * gx0 * y0 * z0;
            d_g[1] += acc * x0 * gy0 * z0;
            d_g[2] += acc * x0 * y0 * gz0;
        }
        return scaled_s;
    }

    let d0 = x1 * y0 * z0;
    let d1 = x0 * y1 * z0;
    let d2 = x0 * y0 * z1;
    let ds0 = gx0 * y0 * z0;
    let ds1 = x0 * gy0 * z0;
    let ds2 = x0 * y0 * gz0;

    if a_weight != 0.0 {
        let acc = a_weight * cc;
        d_g[0] += acc * ds0;
        d_g[1] += acc * ds1;
        d_g[2] += acc * ds2;
    }

    let dq = &coeff.dq_weight;
    let dd = &coeff.dd_weight;
    let dw = &coeff.d_weight;

    let weighted0 = gx2 * y0 * z0 * dq[0]
        + gx1 * y1 * z0 * dq[1]
        + gx0 * y2 * z0 * dq[2]
        + gx1 * y0 * z1 * dq[3]
        + gx0 * y1 * z1 * dq[4]
        + gx0 * y0 * z2 * dq[5]
        + gx1 * y0 * z0 * dd[0]
        + gx0 * y1 * z0 * dd[1]
        + gx0 * y0 * z1 * dd[2]
        + ds0 * coeff.ds_weight
        + s * coeff.s_weight[0]
        + d0 * dw[0][0]
        + d1 * dw[0][1]
        + d2 * dw[0][2];

    let weighted1 = x2 * gy0 * z0 * dq[0]
        + x1 * gy1 * z0 * dq[1]
        + x0 * gy2 * z0 * dq[2]
        + x1 * gy0 * z1 * dq[3]
        + x0 * gy1 * z1 * dq[4]
        + x0 * gy0 * z2 * dq[5]
        + x1 * gy0 * z0 * dd[0]
        + x0 * gy1 * z0 * dd[1]
        + x0 * gy0 * z1 * dd[2]
        + ds1 * coeff.ds_weight
        + s * coeff.s_weight[1]
        + d0 * dw[1][0]
        + d1 * dw[1][1]
        + d2 * dw[1][2];

    let weighted2 = x2 * y0 * gz0 * dq[0]
        + x1 * y1 * gz0 * dq[1]
        + x0 * y2 * gz0 * dq[2]
        + x1 * y0 * gz1 * dq[3]
        + x0 * y1 * gz1 * dq[4]
        + x0 * y0 * gz2 * dq[5]
        + x1 * y0 * gz0 * dd[0]
        + x0 * y1 * gz0 * dd[1]
        + x0 * y0 * gz1 * dd[2]
        + ds2 * coeff.ds_weight
        + s * coeff.s_weight[2]
        + d0 * dw[2][0]
        + d1 * dw[2][1]
        + d2 * dw[2][2];

    let pcc = p_weight * cc;
    let p_scaled_s = p_weight * scaled_s;
    d_g[0] += p_scaled_s * hij_dsv[0] - pcc * weighted0;
    d_g[1] += p_scaled_s * hij_dsv[1] - pcc * weighted1;
    d_g[2] += p_scaled_s * hij_dsv[2] - pcc * weighted2;

    scaled_s
}

#[allow(clippy::too_many_arguments)]
pub fn multipole_grad_cgto_h0_weighted_contract_spd_into(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    vdp_i: &[Real; 3],
    vdp_j: &[Real; 3],
    vqp_i: &[Real; 6],
    vqp_j: &[Real; 6],
    cart_dstmp_coeff: &[Real],
    cart_density: &[Real],
    hij: Real,
    dhdcni: Real,
    dhdcnj: Real,
    dsv: &[Real; 3],
    d_g: &mut [Real; 3],
    dcni: &mut Real,
    dcnj: &mut Real,
) {
    match (cgtoj.angular, cgtoi.angular) {
        (0, 0) => multipole_grad_cgto_h0_weighted_contract_spd_pair_into::<0, 0, 1, 1>(
            cgtoj,
            cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_dstmp_coeff,
            cart_density,
            hij,
            dhdcni,
            dhdcnj,
            dsv,
            d_g,
            dcni,
            dcnj,
        ),
        (0, 1) => multipole_grad_cgto_h0_weighted_contract_spd_pair_into::<0, 1, 1, 3>(
            cgtoj,
            cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_dstmp_coeff,
            cart_density,
            hij,
            dhdcni,
            dhdcnj,
            dsv,
            d_g,
            dcni,
            dcnj,
        ),
        (0, 2) => multipole_grad_cgto_h0_weighted_contract_spd_pair_into::<0, 2, 1, 6>(
            cgtoj,
            cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_dstmp_coeff,
            cart_density,
            hij,
            dhdcni,
            dhdcnj,
            dsv,
            d_g,
            dcni,
            dcnj,
        ),
        (1, 0) => multipole_grad_cgto_h0_weighted_contract_spd_pair_into::<1, 0, 3, 1>(
            cgtoj,
            cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_dstmp_coeff,
            cart_density,
            hij,
            dhdcni,
            dhdcnj,
            dsv,
            d_g,
            dcni,
            dcnj,
        ),
        (1, 1) => multipole_grad_cgto_h0_weighted_contract_spd_pair_into::<1, 1, 3, 3>(
            cgtoj,
            cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_dstmp_coeff,
            cart_density,
            hij,
            dhdcni,
            dhdcnj,
            dsv,
            d_g,
            dcni,
            dcnj,
        ),
        (1, 2) => multipole_grad_cgto_h0_weighted_contract_spd_pair_into::<1, 2, 3, 6>(
            cgtoj,
            cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_dstmp_coeff,
            cart_density,
            hij,
            dhdcni,
            dhdcnj,
            dsv,
            d_g,
            dcni,
            dcnj,
        ),
        (2, 0) => multipole_grad_cgto_h0_weighted_contract_spd_pair_into::<2, 0, 6, 1>(
            cgtoj,
            cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_dstmp_coeff,
            cart_density,
            hij,
            dhdcni,
            dhdcnj,
            dsv,
            d_g,
            dcni,
            dcnj,
        ),
        (2, 1) => multipole_grad_cgto_h0_weighted_contract_spd_pair_into::<2, 1, 6, 3>(
            cgtoj,
            cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_dstmp_coeff,
            cart_density,
            hij,
            dhdcni,
            dhdcnj,
            dsv,
            d_g,
            dcni,
            dcnj,
        ),
        (2, 2) => multipole_grad_cgto_h0_weighted_contract_spd_pair_into::<2, 2, 6, 6>(
            cgtoj,
            cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_dstmp_coeff,
            cart_density,
            hij,
            dhdcni,
            dhdcnj,
            dsv,
            d_g,
            dcni,
            dcnj,
        ),
        _ => unreachable!("direct H0 weighted contraction is specialized for s/p/d shells"),
    }
}

/// Contract derivatives of both CGTO contraction-coefficient vectors without
/// materializing overlap, dipole, or quadrupole matrices.
///
/// The primitive recurrence and local-center shift are the same checked-in
/// tblite multipole formulas used by the Cartesian H0 response.  Only the
/// coefficient prefactor differs for the two returned adjoints.  This lets the
/// g-xTB q-vSZP callback share one primitive-pair traversal for its row and
/// column coefficient derivatives.
#[allow(clippy::too_many_arguments)]
pub(crate) fn multipole_coefficient_derivative_h0_weighted_contract_spd(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    derivative_cgtoj: &Cgto,
    derivative_cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    vdp_i: &[Real; 3],
    vdp_j: &[Real; 3],
    vqp_i: &[Real; 6],
    vqp_j: &[Real; 6],
    cart_overlap_weights: &[Real],
    cart_density: &[Real],
) -> (Real, Real) {
    debug_assert_eq!(derivative_cgtoj.angular, cgtoj.angular);
    debug_assert_eq!(derivative_cgtoi.angular, cgtoi.angular);
    debug_assert_eq!(derivative_cgtoj.exponents, cgtoj.exponents);
    debug_assert_eq!(derivative_cgtoi.exponents, cgtoi.exponents);
    match (cgtoj.angular, cgtoi.angular) {
        (0, 0) => multipole_coefficient_derivative_h0_weighted_contract_spd_pair::<0, 0, 1, 1>(
            cgtoj,
            cgtoi,
            derivative_cgtoj,
            derivative_cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_overlap_weights,
            cart_density,
        ),
        (0, 1) => multipole_coefficient_derivative_h0_weighted_contract_spd_pair::<0, 1, 1, 3>(
            cgtoj,
            cgtoi,
            derivative_cgtoj,
            derivative_cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_overlap_weights,
            cart_density,
        ),
        (0, 2) => multipole_coefficient_derivative_h0_weighted_contract_spd_pair::<0, 2, 1, 6>(
            cgtoj,
            cgtoi,
            derivative_cgtoj,
            derivative_cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_overlap_weights,
            cart_density,
        ),
        (1, 0) => multipole_coefficient_derivative_h0_weighted_contract_spd_pair::<1, 0, 3, 1>(
            cgtoj,
            cgtoi,
            derivative_cgtoj,
            derivative_cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_overlap_weights,
            cart_density,
        ),
        (1, 1) => multipole_coefficient_derivative_h0_weighted_contract_spd_pair::<1, 1, 3, 3>(
            cgtoj,
            cgtoi,
            derivative_cgtoj,
            derivative_cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_overlap_weights,
            cart_density,
        ),
        (1, 2) => multipole_coefficient_derivative_h0_weighted_contract_spd_pair::<1, 2, 3, 6>(
            cgtoj,
            cgtoi,
            derivative_cgtoj,
            derivative_cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_overlap_weights,
            cart_density,
        ),
        (2, 0) => multipole_coefficient_derivative_h0_weighted_contract_spd_pair::<2, 0, 6, 1>(
            cgtoj,
            cgtoi,
            derivative_cgtoj,
            derivative_cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_overlap_weights,
            cart_density,
        ),
        (2, 1) => multipole_coefficient_derivative_h0_weighted_contract_spd_pair::<2, 1, 6, 3>(
            cgtoj,
            cgtoi,
            derivative_cgtoj,
            derivative_cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_overlap_weights,
            cart_density,
        ),
        (2, 2) => multipole_coefficient_derivative_h0_weighted_contract_spd_pair::<2, 2, 6, 6>(
            cgtoj,
            cgtoi,
            derivative_cgtoj,
            derivative_cgtoi,
            r2,
            vec,
            intcut,
            vdp_i,
            vdp_j,
            vqp_i,
            vqp_j,
            cart_overlap_weights,
            cart_density,
        ),
        _ => unreachable!("direct coefficient derivative is specialized for s/p/d shells"),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn multipole_coefficient_derivative_h0_weighted_contract_spd_pair<
    const ANGULAR_J: usize,
    const ANGULAR_I: usize,
    const CART_ROWS: usize,
    const CART_COLS: usize,
>(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    derivative_cgtoj: &Cgto,
    derivative_cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    vdp_i: &[Real; 3],
    vdp_j: &[Real; 3],
    vqp_i: &[Real; 6],
    vqp_j: &[Real; 6],
    cart_overlap_weights: &[Real],
    cart_density: &[Real],
) -> (Real, Real) {
    debug_assert_eq!(cart_overlap_weights.len(), CART_ROWS * CART_COLS);
    debug_assert_eq!(cart_density.len(), CART_ROWS * CART_COLS);
    let vqp_i_raw = h0_raw_quadrupole_weights(vqp_i);
    let vqp_j_raw = h0_raw_quadrupole_weights(vqp_j);
    let weighted_coeff = h0_weighted_coefficients(vec, vdp_i, vdp_j, &vqp_i_raw, &vqp_j_raw);
    let (lj_cart, li_cart) =
        cartesian_exponent_pair::<ANGULAR_J, ANGULAR_I, CART_ROWS, CART_COLS>();
    const PI_3_OVER_2: Real = 5.56832799683170784528481798212;
    let max_s1d_l = ANGULAR_I + ANGULAR_J + 3;
    let mut derivative_j_adjoint = 0.0;
    let mut derivative_i_adjoint = 0.0;

    // Slice the primitive tables to `nprim` once, and the Cartesian weight
    // buffers to the block size once, so the primitive and Cartesian loops below
    // iterate over slices of statically related length. Traversal order is
    // unchanged: `i` primitive outer, `j` primitive inner, row-major over the
    // Cartesian block.
    let cart_len = CART_ROWS * CART_COLS;
    let cart_overlap_weights = &cart_overlap_weights[..cart_len];
    let cart_density = &cart_density[..cart_len];
    let exponents_i = &cgtoi.exponents[..cgtoi.nprim];
    let coefficients_i = &cgtoi.coefficients[..cgtoi.nprim];
    let derivative_coefficients_i = &derivative_cgtoi.coefficients[..cgtoi.nprim];
    let exponents_j = &cgtoj.exponents[..cgtoj.nprim];
    let coefficients_j = &cgtoj.coefficients[..cgtoj.nprim];
    let derivative_coefficients_j = &derivative_cgtoj.coefficients[..cgtoj.nprim];

    for ((&ai, &ci), &dci) in exponents_i
        .iter()
        .zip(coefficients_i)
        .zip(derivative_coefficients_i)
    {
        for ((&aj, &cj), &dcj) in exponents_j
            .iter()
            .zip(coefficients_j)
            .zip(derivative_coefficients_j)
        {
            let eab = ai + aj;
            let oab = 1.0 / eab;
            let est = ai * aj * r2 * oab;
            if est > intcut {
                continue;
            }
            let pre = (-est).exp() * PI_3_OVER_2 * oab * oab.sqrt();
            let rpi = [-vec[0] * aj * oab, -vec[1] * aj * oab, -vec[2] * aj * oab];
            let rpj = [vec[0] * ai * oab, vec[1] * ai * oab, vec[2] * ai * oab];
            let mut s1d = [0.0; MAXL2 + 4];
            for (l, value) in s1d.iter_mut().enumerate().take(max_s1d_l + 1) {
                *value = overlap_1d(l, eab);
            }
            let coefficient_j = ci * dcj * pre;
            let coefficient_i = dci * cj * pre;
            let mut one_dim = [[[H0OneDimMoment::default(); 3]; 3]; 3];
            for dim in 0..3 {
                for li in 0..=ANGULAR_I {
                    for lj in 0..=ANGULAR_J {
                        one_dim[dim][li][lj] =
                            multipole_grad_1d_h0_values_spd(rpj[dim], rpi[dim], ai, li, lj, &s1d);
                    }
                }
            }
            for ((lj, overlap_row), density_row) in lj_cart
                .iter()
                .zip(cart_overlap_weights.chunks_exact(CART_COLS))
                .zip(cart_density.chunks_exact(CART_COLS))
            {
                for ((li, &overlap_weight), &density_weight) in
                    li_cart.iter().zip(overlap_row).zip(density_row)
                {
                    if overlap_weight == 0.0 && density_weight == 0.0 {
                        continue;
                    }
                    let (x, y, z) = spd_one_dim_moments(&one_dim, li, lj);
                    let (overlap, weighted_multipole) =
                        h0_weighted_multipole_value_from_1d(x, y, z, &weighted_coeff);
                    let contracted = overlap_weight * overlap - density_weight * weighted_multipole;
                    derivative_j_adjoint += coefficient_j * contracted;
                    derivative_i_adjoint += coefficient_i * contracted;
                }
            }
        }
    }
    (derivative_j_adjoint, derivative_i_adjoint)
}

/// Contract the materialized generic H0 multipole-gradient recurrence with
/// spherical AO-pair weights.
///
/// The optimized direct kernel above is deliberately specialized for s/p/d
/// shells.  Higher-angular-momentum shells use the same generic recurrence as
/// [`multipole_grad_cgto_h0_into`] and perform only the final H0 contraction
/// here.  This keeps a single evidence-backed recurrence for translated f/g
/// support instead of extending the specialized kernel with a second formula.
#[allow(clippy::too_many_arguments)]
pub fn multipole_grad_cgto_h0_weighted_contract_generic_into(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    vdp_i: &[Real; 3],
    vdp_j: &[Real; 3],
    vqp_i: &[Real; 6],
    vqp_j: &[Real; 6],
    sph_dstmp_coeff: &[Real],
    sph_density: &[Real],
    hij: Real,
    dhdcni: Real,
    dhdcnj: Real,
    dsv: &[Real; 3],
    d_g: &mut [Real; 3],
    dcni: &mut Real,
    dcnj: &mut Real,
    workspace: &mut MultipoleGradH0Workspace,
) {
    let nao_i = MSAO[cgtoi.angular];
    let nao_j = MSAO[cgtoj.angular];
    let n_ao_pair = nao_i * nao_j;
    assert_eq!(sph_dstmp_coeff.len(), n_ao_pair);
    assert_eq!(sph_density.len(), n_ao_pair);

    multipole_grad_cgto_h0_gxtb_ordered_into(cgtoj, cgtoi, r2, vec, intcut, workspace);

    if n_ao_pair == 0 {
        return;
    }

    // Slice the workspace tensors down to the block they describe once, so the
    // AO-pair loop below indexes only slices whose length the optimizer relates
    // to `n_ao_pair`. Traversal order is unchanged.
    let stmp = &workspace.stmp[..n_ao_pair];
    let dstmp = &workspace.dstmp[..3 * n_ao_pair];
    let ddtmpi = &workspace.ddtmpi[..9 * n_ao_pair];
    let ddtmpj = &workspace.ddtmpj[..9 * n_ao_pair];
    let dqtmpi = &workspace.dqtmpi[..18 * n_ao_pair];
    let dqtmpj = &workspace.dqtmpj[..18 * n_ao_pair];

    for (ij, ((&a_weight, &p_weight), &scaled_s)) in sph_dstmp_coeff
        .iter()
        .zip(sph_density.iter())
        .zip(stmp.iter())
        .enumerate()
    {
        if a_weight == 0.0 && p_weight == 0.0 {
            continue;
        }

        for (((((ds_dir, ddi_dir), ddj_dir), dqi_dir), dqj_dir), (d_g_dir, &dsv_dir)) in dstmp
            .chunks_exact(n_ao_pair)
            .zip(ddtmpi.chunks_exact(3 * n_ao_pair))
            .zip(ddtmpj.chunks_exact(3 * n_ao_pair))
            .zip(dqtmpi.chunks_exact(6 * n_ao_pair))
            .zip(dqtmpj.chunks_exact(6 * n_ao_pair))
            .zip(d_g.iter_mut().zip(dsv.iter()))
        {
            let mut weighted_multipole_response = 0.0;
            for ((comp_i, comp_j), (&wi, &wj)) in ddi_dir
                .chunks_exact(n_ao_pair)
                .zip(ddj_dir.chunks_exact(n_ao_pair))
                .zip(vdp_i.iter().zip(vdp_j.iter()))
            {
                weighted_multipole_response += comp_i[ij] * wi;
                weighted_multipole_response += comp_j[ij] * wj;
            }
            for ((comp_i, comp_j), (&wi, &wj)) in dqi_dir
                .chunks_exact(n_ao_pair)
                .zip(dqj_dir.chunks_exact(n_ao_pair))
                .zip(vqp_i.iter().zip(vqp_j.iter()))
            {
                weighted_multipole_response += comp_i[ij] * wi;
                weighted_multipole_response += comp_j[ij] * wj;
            }

            *d_g_dir += a_weight * ds_dir[ij]
                + p_weight * (2.0 * hij * dsv_dir * scaled_s - weighted_multipole_response);
        }
        *dcni += dhdcni * p_weight * scaled_s;
        *dcnj += dhdcnj * p_weight * scaled_s;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn multipole_grad_cgto_h0_weighted_contract_spd_pair_into<
    const ANGULAR_J: usize,
    const ANGULAR_I: usize,
    const CART_ROWS: usize,
    const CART_COLS: usize,
>(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    vdp_i: &[Real; 3],
    vdp_j: &[Real; 3],
    vqp_i: &[Real; 6],
    vqp_j: &[Real; 6],
    cart_dstmp_coeff: &[Real],
    cart_density: &[Real],
    hij: Real,
    dhdcni: Real,
    dhdcnj: Real,
    dsv: &[Real; 3],
    d_g: &mut [Real; 3],
    dcni: &mut Real,
    dcnj: &mut Real,
) {
    debug_assert_eq!(cgtoj.angular, ANGULAR_J);
    debug_assert_eq!(cgtoi.angular, ANGULAR_I);
    debug_assert_eq!(cart_dstmp_coeff.len(), CART_ROWS * CART_COLS);
    debug_assert_eq!(cart_density.len(), CART_ROWS * CART_COLS);

    let vqp_i_raw = h0_raw_quadrupole_weights(vqp_i);
    let vqp_j_raw = h0_raw_quadrupole_weights(vqp_j);
    let weighted_coeff = h0_weighted_coefficients(vec, vdp_i, vdp_j, &vqp_i_raw, &vqp_j_raw);
    let hij_dsv = [2.0 * hij * dsv[0], 2.0 * hij * dsv[1], 2.0 * hij * dsv[2]];

    let (lj_cart, li_cart) =
        cartesian_exponent_pair::<ANGULAR_J, ANGULAR_I, CART_ROWS, CART_COLS>();

    const PI_3_OVER_2: Real = 5.56832799683170784528481798212;
    let max_s1d_l = ANGULAR_I + ANGULAR_J + 3;

    // Slice the primitive tables to `nprim` once, and the Cartesian weight
    // buffers to the block size once, so the primitive and Cartesian loops below
    // iterate over slices of statically related length. Traversal order is
    // unchanged: `i` primitive outer, `j` primitive inner, row-major over the
    // Cartesian block.
    let cart_len = CART_ROWS * CART_COLS;
    let cart_dstmp_coeff = &cart_dstmp_coeff[..cart_len];
    let cart_density = &cart_density[..cart_len];
    let exponents_i = &cgtoi.exponents[..cgtoi.nprim];
    let coefficients_i = &cgtoi.coefficients[..cgtoi.nprim];
    let exponents_j = &cgtoj.exponents[..cgtoj.nprim];
    let coefficients_j = &cgtoj.coefficients[..cgtoj.nprim];

    for (&ai, &ci) in exponents_i.iter().zip(coefficients_i) {
        for (&aj, &cj) in exponents_j.iter().zip(coefficients_j) {
            let eab = ai + aj;
            let oab: Real = 1.0 / eab;
            let est = ai * aj * r2 * oab;
            if est > intcut {
                continue;
            }

            let pre = (-est).exp() * PI_3_OVER_2 * oab * oab.sqrt();
            let rpi = [-vec[0] * aj * oab, -vec[1] * aj * oab, -vec[2] * aj * oab];
            let rpj = [vec[0] * ai * oab, vec[1] * ai * oab, vec[2] * ai * oab];

            let mut s1d = [0.0; MAXL2 + 4];
            for (l, value) in s1d.iter_mut().enumerate().take(max_s1d_l + 1) {
                *value = overlap_1d(l, eab);
            }
            let cc = ci * cj * pre;

            let mut one_dim = [[[H0OneDimMoment::default(); 3]; 3]; 3];
            for dim in 0..3 {
                for li in 0..=ANGULAR_I {
                    for lj in 0..=ANGULAR_J {
                        one_dim[dim][li][lj] =
                            multipole_grad_1d_h0_values_spd(rpj[dim], rpi[dim], ai, li, lj, &s1d);
                    }
                }
            }

            for ((lj, dstmp_row), density_row) in lj_cart
                .iter()
                .zip(cart_dstmp_coeff.chunks_exact(CART_COLS))
                .zip(cart_density.chunks_exact(CART_COLS))
            {
                for ((li, &a_weight), &p_weight) in li_cart.iter().zip(dstmp_row).zip(density_row) {
                    if a_weight == 0.0 && p_weight == 0.0 {
                        continue;
                    }

                    let (x, y, z) = spd_one_dim_moments(&one_dim, li, lj);

                    let scaled_s = accumulate_h0_weighted_products_from_1d(
                        x,
                        y,
                        z,
                        &weighted_coeff,
                        cc,
                        a_weight,
                        p_weight,
                        &hij_dsv,
                        d_g,
                    );
                    let cn_contribution = p_weight * scaled_s;
                    *dcni += dhdcni * cn_contribution;
                    *dcnj += dhdcnj * cn_contribution;
                }
            }
        }
    }
}

/// Test oracle for the H0 derivative kernel with potential weights materialized.
///
/// The final Hamiltonian derivative never consumes the individual dipole- and
/// quadrupole-gradient tensors; it consumes only their dot product with the atom
/// dipole/quadrupole potentials.  Because the Cartesian-to-spherical transform is
/// linear, we form the weighted Cartesian tensor first and transform just three
/// direction blocks instead of materializing all 54 dipole/quadrupole blocks.
#[cfg(test)]
fn multipole_grad_cgto_h0_weighted_into(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    vdp_i: &[Real; 3],
    vdp_j: &[Real; 3],
    vqp_i: &[Real; 6],
    vqp_j: &[Real; 6],
    workspace: &mut MultipoleGradH0Workspace,
) {
    match (cgtoj.angular, cgtoi.angular) {
        (0, 0) => multipole_grad_cgto_h0_weighted_spd_pair_into::<0, 0, 1, 1, 1, 1>(
            cgtoj, cgtoi, r2, vec, intcut, vdp_i, vdp_j, vqp_i, vqp_j, workspace,
        ),
        (0, 1) => multipole_grad_cgto_h0_weighted_spd_pair_into::<0, 1, 1, 3, 1, 3>(
            cgtoj, cgtoi, r2, vec, intcut, vdp_i, vdp_j, vqp_i, vqp_j, workspace,
        ),
        (0, 2) => multipole_grad_cgto_h0_weighted_spd_pair_into::<0, 2, 1, 6, 1, 5>(
            cgtoj, cgtoi, r2, vec, intcut, vdp_i, vdp_j, vqp_i, vqp_j, workspace,
        ),
        (1, 0) => multipole_grad_cgto_h0_weighted_spd_pair_into::<1, 0, 3, 1, 3, 1>(
            cgtoj, cgtoi, r2, vec, intcut, vdp_i, vdp_j, vqp_i, vqp_j, workspace,
        ),
        (1, 1) => multipole_grad_cgto_h0_weighted_spd_pair_into::<1, 1, 3, 3, 3, 3>(
            cgtoj, cgtoi, r2, vec, intcut, vdp_i, vdp_j, vqp_i, vqp_j, workspace,
        ),
        (1, 2) => multipole_grad_cgto_h0_weighted_spd_pair_into::<1, 2, 3, 6, 3, 5>(
            cgtoj, cgtoi, r2, vec, intcut, vdp_i, vdp_j, vqp_i, vqp_j, workspace,
        ),
        (2, 0) => multipole_grad_cgto_h0_weighted_spd_pair_into::<2, 0, 6, 1, 5, 1>(
            cgtoj, cgtoi, r2, vec, intcut, vdp_i, vdp_j, vqp_i, vqp_j, workspace,
        ),
        (2, 1) => multipole_grad_cgto_h0_weighted_spd_pair_into::<2, 1, 6, 3, 5, 3>(
            cgtoj, cgtoi, r2, vec, intcut, vdp_i, vdp_j, vqp_i, vqp_j, workspace,
        ),
        (2, 2) => multipole_grad_cgto_h0_weighted_spd_pair_into::<2, 2, 6, 6, 5, 5>(
            cgtoj, cgtoi, r2, vec, intcut, vdp_i, vdp_j, vqp_i, vqp_j, workspace,
        ),
        _ => multipole_grad_cgto_h0_weighted_generic_into(
            cgtoj, cgtoi, r2, vec, intcut, vdp_i, vdp_j, vqp_i, vqp_j, workspace,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn multipole_grad_cgto_h0_weighted_generic_into(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    vdp_i: &[Real; 3],
    vdp_j: &[Real; 3],
    vqp_i: &[Real; 6],
    vqp_j: &[Real; 6],
    workspace: &mut MultipoleGradH0Workspace,
) {
    let angular_i = cgtoi.angular;
    let angular_j = cgtoj.angular;
    let nao_i = MSAO[angular_i];
    let nao_j = MSAO[angular_j];
    let cart_rows = MLAO[angular_j];
    let cart_cols = MLAO[angular_i];
    workspace.ensure_dims(nao_i, nao_j, cart_rows, cart_cols);
    workspace.reset_weighted();
    let vqp_i_raw = h0_raw_quadrupole_weights(vqp_i);
    let vqp_j_raw = h0_raw_quadrupole_weights(vqp_j);

    let mut li_cart = [[0usize; 3]; MLAO[MAXL]];
    let mut lj_cart = [[0usize; 3]; MLAO[MAXL]];
    fill_cartesian_exponents(&mut li_cart, angular_i, cart_cols);
    fill_cartesian_exponents(&mut lj_cart, angular_j, cart_rows);

    const PI_3_OVER_2: Real = 5.56832799683170784528481798212;
    let max_s1d_l = angular_i + angular_j + 3;

    for ip in 0..cgtoi.nprim {
        let ai = cgtoi.exponents[ip];
        let ci = cgtoi.coefficients[ip];
        for jp in 0..cgtoj.nprim {
            let aj = cgtoj.exponents[jp];
            let eab = ai + aj;
            let oab: Real = 1.0 / eab;
            let est = ai * aj * r2 * oab;
            if est > intcut {
                continue;
            }

            let pre = (-est).exp() * PI_3_OVER_2 * oab * oab.sqrt();
            let rpi = [-vec[0] * aj * oab, -vec[1] * aj * oab, -vec[2] * aj * oab];
            let rpj = [vec[0] * ai * oab, vec[1] * ai * oab, vec[2] * ai * oab];

            let mut s1d = [0.0; MAXL2 + 4];
            for l in 0..=max_s1d_l {
                s1d[l] = overlap_1d(l, eab);
            }
            let cc = ci * cgtoj.coefficients[jp] * pre;

            for (mli, li) in li_cart.iter().enumerate().take(cart_cols) {
                for (mlj, lj) in lj_cart.iter().enumerate().take(cart_rows) {
                    let (s, d, ds, dd, dq) =
                        multipole_grad_3d_h0::<false>(&rpj, &rpi, aj, ai, lj, li, &s1d);

                    workspace.s3d[[mlj, mli]] += cc * s;
                    for ic in 0..3 {
                        workspace.d3dj[ic][[mlj, mli]] += cc * d[ic];
                        workspace.ds3d[ic][[mlj, mli]] += cc * ds[ic];
                        for jc in 0..3 {
                            workspace.dd3dj[ic][jc][[mlj, mli]] += cc * dd[ic][jc];
                        }
                        for qc in 0..6 {
                            workspace.dq3dj[ic][qc][[mlj, mli]] += cc * dq[ic][qc];
                        }
                    }
                }
            }
        }
    }

    const ZERO_QI: [Real; 6] = [0.0; 6];
    for mli in 0..cart_cols {
        for mlj in 0..cart_rows {
            let di = [
                workspace.d3dj[0][[mlj, mli]],
                workspace.d3dj[1][[mlj, mli]],
                workspace.d3dj[2][[mlj, mli]],
            ];
            let ds = [
                workspace.ds3d[0][[mlj, mli]],
                workspace.ds3d[1][[mlj, mli]],
                workspace.ds3d[2][[mlj, mli]],
            ];
            let ddi = [
                [
                    workspace.dd3dj[0][0][[mlj, mli]],
                    workspace.dd3dj[0][1][[mlj, mli]],
                    workspace.dd3dj[0][2][[mlj, mli]],
                ],
                [
                    workspace.dd3dj[1][0][[mlj, mli]],
                    workspace.dd3dj[1][1][[mlj, mli]],
                    workspace.dd3dj[1][2][[mlj, mli]],
                ],
                [
                    workspace.dd3dj[2][0][[mlj, mli]],
                    workspace.dd3dj[2][1][[mlj, mli]],
                    workspace.dd3dj[2][2][[mlj, mli]],
                ],
            ];
            let dqi = [
                [
                    workspace.dq3dj[0][0][[mlj, mli]],
                    workspace.dq3dj[0][1][[mlj, mli]],
                    workspace.dq3dj[0][2][[mlj, mli]],
                    workspace.dq3dj[0][3][[mlj, mli]],
                    workspace.dq3dj[0][4][[mlj, mli]],
                    workspace.dq3dj[0][5][[mlj, mli]],
                ],
                [
                    workspace.dq3dj[1][0][[mlj, mli]],
                    workspace.dq3dj[1][1][[mlj, mli]],
                    workspace.dq3dj[1][2][[mlj, mli]],
                    workspace.dq3dj[1][3][[mlj, mli]],
                    workspace.dq3dj[1][4][[mlj, mli]],
                    workspace.dq3dj[1][5][[mlj, mli]],
                ],
                [
                    workspace.dq3dj[2][0][[mlj, mli]],
                    workspace.dq3dj[2][1][[mlj, mli]],
                    workspace.dq3dj[2][2][[mlj, mli]],
                    workspace.dq3dj[2][3][[mlj, mli]],
                    workspace.dq3dj[2][4][[mlj, mli]],
                    workspace.dq3dj[2][5][[mlj, mli]],
                ],
            ];

            let (ddi_shifted, dqi_shifted) = shift_operator(
                vec,
                workspace.s3d[[mlj, mli]],
                &di,
                &ZERO_QI,
                &ds,
                &ddi,
                &dqi,
            );

            for dir in 0..3 {
                let weighted_i = ddi_shifted[dir][0] * vdp_i[0]
                    + ddi_shifted[dir][1] * vdp_i[1]
                    + ddi_shifted[dir][2] * vdp_i[2]
                    + dqi_shifted[dir][0] * vqp_i_raw[0]
                    + dqi_shifted[dir][1] * vqp_i_raw[1]
                    + dqi_shifted[dir][2] * vqp_i_raw[2]
                    + dqi_shifted[dir][3] * vqp_i_raw[3]
                    + dqi_shifted[dir][4] * vqp_i_raw[4]
                    + dqi_shifted[dir][5] * vqp_i_raw[5];
                let weighted_j = workspace.dd3dj[dir][0][[mlj, mli]] * vdp_j[0]
                    + workspace.dd3dj[dir][1][[mlj, mli]] * vdp_j[1]
                    + workspace.dd3dj[dir][2][[mlj, mli]] * vdp_j[2]
                    + workspace.dq3dj[dir][0][[mlj, mli]] * vqp_j_raw[0]
                    + workspace.dq3dj[dir][1][[mlj, mli]] * vqp_j_raw[1]
                    + workspace.dq3dj[dir][2][[mlj, mli]] * vqp_j_raw[2]
                    + workspace.dq3dj[dir][3][[mlj, mli]] * vqp_j_raw[3]
                    + workspace.dq3dj[dir][4][[mlj, mli]] * vqp_j_raw[4]
                    + workspace.dq3dj[dir][5][[mlj, mli]] * vqp_j_raw[5];
                workspace.dd3di[dir][0][[mlj, mli]] = weighted_i + weighted_j;
            }
        }
    }

    use crate::integral::overlap::transform0_row_major_into;
    transform0_row_major_into(angular_j, angular_i, &workspace.s3d, &mut workspace.stmp);

    for k in 0..3 {
        let ds3d = &workspace.ds3d[k];
        let dstmp_start = k * workspace.n_ao_pair;
        let dstmp_end = dstmp_start + workspace.n_ao_pair;
        transform0_row_major_into(
            angular_j,
            angular_i,
            ds3d,
            &mut workspace.dstmp[dstmp_start..dstmp_end],
        );

        let weighted3d = &workspace.dd3di[k][0];
        let weighted_start = k * workspace.n_ao_pair;
        let weighted_end = weighted_start + workspace.n_ao_pair;
        transform0_row_major_into(
            angular_j,
            angular_i,
            weighted3d,
            &mut workspace.ddtmpi[weighted_start..weighted_end],
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
#[inline(always)]
fn multipole_grad_cgto_h0_weighted_spd_pair_into<
    const ANGULAR_J: usize,
    const ANGULAR_I: usize,
    const CART_ROWS: usize,
    const CART_COLS: usize,
    const NAO_J: usize,
    const NAO_I: usize,
>(
    cgtoj: &Cgto,
    cgtoi: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    vdp_i: &[Real; 3],
    vdp_j: &[Real; 3],
    vqp_i: &[Real; 6],
    vqp_j: &[Real; 6],
    workspace: &mut MultipoleGradH0Workspace,
) {
    debug_assert_eq!(cgtoj.angular, ANGULAR_J);
    debug_assert_eq!(cgtoi.angular, ANGULAR_I);
    workspace.ensure_weighted_direct_dims(NAO_I, NAO_J, CART_ROWS, CART_COLS);
    workspace.reset_weighted_direct();

    let vqp_i_raw = h0_raw_quadrupole_weights(vqp_i);
    let vqp_j_raw = h0_raw_quadrupole_weights(vqp_j);
    let weighted_coeff = h0_weighted_coefficients(vec, vdp_i, vdp_j, &vqp_i_raw, &vqp_j_raw);

    let (lj_cart, li_cart) =
        cartesian_exponent_pair::<ANGULAR_J, ANGULAR_I, CART_ROWS, CART_COLS>();

    const PI_3_OVER_2: Real = 5.56832799683170784528481798212;
    let max_s1d_l = ANGULAR_I + ANGULAR_J + 3;

    for ip in 0..cgtoi.nprim {
        let ai = cgtoi.exponents[ip];
        let ci = cgtoi.coefficients[ip];
        for jp in 0..cgtoj.nprim {
            let aj = cgtoj.exponents[jp];
            let eab = ai + aj;
            let oab: Real = 1.0 / eab;
            let est = ai * aj * r2 * oab;
            if est > intcut {
                continue;
            }

            let pre = (-est).exp() * PI_3_OVER_2 * oab * oab.sqrt();
            let rpi = [-vec[0] * aj * oab, -vec[1] * aj * oab, -vec[2] * aj * oab];
            let rpj = [vec[0] * ai * oab, vec[1] * ai * oab, vec[2] * ai * oab];

            let mut s1d = [0.0; MAXL2 + 4];
            for l in 0..=max_s1d_l {
                s1d[l] = overlap_1d(l, eab);
            }
            let cc = ci * cgtoj.coefficients[jp] * pre;

            let mut one_dim = [[[H0OneDimMoment::default(); 3]; 3]; 3];
            for dim in 0..3 {
                for li in 0..=ANGULAR_I {
                    for lj in 0..=ANGULAR_J {
                        one_dim[dim][li][lj] =
                            multipole_grad_1d_h0_values_spd(rpj[dim], rpi[dim], ai, li, lj, &s1d);
                    }
                }
            }

            for (mlj, lj) in lj_cart.iter().enumerate() {
                for (mli, li) in li_cart.iter().enumerate() {
                    let (x, y, z) = spd_one_dim_moments(&one_dim, li, lj);
                    let (s, ds, weighted) = h0_weighted_products_from_1d(x, y, z, &weighted_coeff);

                    workspace.s3d[[mlj, mli]] += cc * s;
                    for dir in 0..3 {
                        workspace.ds3d[dir][[mlj, mli]] += cc * ds[dir];
                        workspace.dd3di[dir][0][[mlj, mli]] += cc * weighted[dir];
                    }
                }
            }
        }
    }

    use crate::integral::overlap::transform0_row_major_into;
    transform0_row_major_into(ANGULAR_J, ANGULAR_I, &workspace.s3d, &mut workspace.stmp);

    for dir in 0..3 {
        let dstmp_start = dir * workspace.n_ao_pair;
        let dstmp_end = dstmp_start + workspace.n_ao_pair;
        transform0_row_major_into(
            ANGULAR_J,
            ANGULAR_I,
            &workspace.ds3d[dir],
            &mut workspace.dstmp[dstmp_start..dstmp_end],
        );

        let weighted_start = dir * workspace.n_ao_pair;
        let weighted_end = weighted_start + workspace.n_ao_pair;
        transform0_row_major_into(
            ANGULAR_J,
            ANGULAR_I,
            &workspace.dd3di[dir][0],
            &mut workspace.ddtmpi[weighted_start..weighted_end],
        );
    }
}

fn zeros_array2<const N: usize>(rows: usize, cols: usize) -> [Array2<Real>; N] {
    from_fn(|_| Array2::zeros((rows, cols)))
}

fn zeros_array2_grid<const M: usize, const N: usize>(
    rows: usize,
    cols: usize,
) -> [[Array2<Real>; N]; M] {
    from_fn(|_| from_fn(|_| Array2::zeros((rows, cols))))
}

fn fill_array2<const N: usize>(data: &mut [Array2<Real>; N], value: Real) {
    for entry in data.iter_mut() {
        entry.fill(value);
    }
}

fn fill_array2_grid<const M: usize, const N: usize>(
    data: &mut [[Array2<Real>; N]; M],
    value: Real,
) {
    for row in data.iter_mut() {
        fill_array2(row, value);
    }
}

/// Computes 3D multipole gradients for a single primitive Gaussian pair.
///
/// This is a direct translation of `tblite/src/tblite/integral/multipole.f90::multipole_grad_3d`
/// and returns quadrupole components in tblite/Fortran order `(xx, xy, yy, xz, yz, zz)`.
#[inline(always)]
fn form_product_for_multipole<const GXTB_ORDERED_ACCUMULATION: bool>(
    a: &[Real],
    b: &[Real],
    la: usize,
    lb: usize,
    out: &mut [Real],
) {
    if GXTB_ORDERED_ACCUMULATION {
        form_product_gxtb_ordered(a, b, la, lb, out);
    } else {
        form_product(a, b, la, lb, out);
    }
}

fn multipole_grad_3d<const GXTB_ORDERED_ACCUMULATION: bool>(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    _aj: Real,
    ai: Real,
    lj: &[usize; 3],
    li: &[usize; 3],
    s1d: &[Real; MAXL2 + 4],
) -> (
    Real,
    [Real; 3],
    [Real; 6],
    [Real; 3],
    [[Real; 3]; 3],
    [[Real; 6]; 3],
) {
    let mut v1d = [[0.0; 3]; 3];
    let mut g1d = [[0.0; 3]; 3];

    for k in 0..3 {
        let rpc = rpj[k];
        let mut vi = [0.0; MAXL + 2];
        let mut vj = [0.0; MAXL + 2];
        let mut gi = [0.0; MAXL + 2];
        let mut vv = [0.0; MAXL2 + 4];
        let mut gg = [0.0; MAXL2 + 4];

        vi[li[k]] = 1.0;
        vj[lj[k]] = 1.0;
        gi[li[k] + 1] = 2.0 * ai;
        if li[k] > 0 {
            gi[li[k] - 1] = -(li[k] as Real);
        }

        horizontal_shift(rpi[k], li[k].saturating_sub(1), &mut gi);
        horizontal_shift(rpi[k], li[k] + 1, &mut gi);
        horizontal_shift(rpi[k], li[k], &mut vi);
        horizontal_shift(rpj[k], lj[k], &mut vj);
        form_product_for_multipole::<GXTB_ORDERED_ACCUMULATION>(&vi, &vj, li[k], lj[k], &mut vv);
        form_product_for_multipole::<GXTB_ORDERED_ACCUMULATION>(
            &gi,
            &vj,
            li[k] + 1,
            lj[k],
            &mut gg,
        );

        for l in 0..=li[k] + lj[k] + 1 {
            v1d[k][0] += s1d[l] * vv[l];
            v1d[k][1] += (s1d[l + 1] + rpc * s1d[l]) * vv[l];
            v1d[k][2] += (s1d[l + 2] + 2.0 * rpc * s1d[l + 1] + rpc * rpc * s1d[l]) * vv[l];
            g1d[k][0] += s1d[l] * gg[l];
            g1d[k][1] += (s1d[l + 1] + rpc * s1d[l]) * gg[l];
            g1d[k][2] += (s1d[l + 2] + 2.0 * rpc * s1d[l + 1] + rpc * rpc * s1d[l]) * gg[l];
        }
    }

    let s3d = v1d[0][0] * v1d[1][0] * v1d[2][0];
    let d3d = [
        v1d[0][1] * v1d[1][0] * v1d[2][0],
        v1d[0][0] * v1d[1][1] * v1d[2][0],
        v1d[0][0] * v1d[1][0] * v1d[2][1],
    ];
    let q3d = [
        v1d[0][2] * v1d[1][0] * v1d[2][0],
        v1d[0][1] * v1d[1][1] * v1d[2][0],
        v1d[0][0] * v1d[1][2] * v1d[2][0],
        v1d[0][1] * v1d[1][0] * v1d[2][1],
        v1d[0][0] * v1d[1][1] * v1d[2][1],
        v1d[0][0] * v1d[1][0] * v1d[2][2],
    ];
    let ds3d = [
        g1d[0][0] * v1d[1][0] * v1d[2][0],
        v1d[0][0] * g1d[1][0] * v1d[2][0],
        v1d[0][0] * v1d[1][0] * g1d[2][0],
    ];
    let dd3d = [
        [
            g1d[0][1] * v1d[1][0] * v1d[2][0],
            g1d[0][0] * v1d[1][1] * v1d[2][0],
            g1d[0][0] * v1d[1][0] * v1d[2][1],
        ],
        [
            v1d[0][1] * g1d[1][0] * v1d[2][0],
            v1d[0][0] * g1d[1][1] * v1d[2][0],
            v1d[0][0] * g1d[1][0] * v1d[2][1],
        ],
        [
            v1d[0][1] * v1d[1][0] * g1d[2][0],
            v1d[0][0] * v1d[1][1] * g1d[2][0],
            v1d[0][0] * v1d[1][0] * g1d[2][1],
        ],
    ];
    let dq3d = [
        [
            g1d[0][2] * v1d[1][0] * v1d[2][0],
            g1d[0][1] * v1d[1][1] * v1d[2][0],
            g1d[0][0] * v1d[1][2] * v1d[2][0],
            g1d[0][1] * v1d[1][0] * v1d[2][1],
            g1d[0][0] * v1d[1][1] * v1d[2][1],
            g1d[0][0] * v1d[1][0] * v1d[2][2],
        ],
        [
            v1d[0][2] * g1d[1][0] * v1d[2][0],
            v1d[0][1] * g1d[1][1] * v1d[2][0],
            v1d[0][0] * g1d[1][2] * v1d[2][0],
            v1d[0][1] * g1d[1][0] * v1d[2][1],
            v1d[0][0] * g1d[1][1] * v1d[2][1],
            v1d[0][0] * g1d[1][0] * v1d[2][2],
        ],
        [
            v1d[0][2] * v1d[1][0] * g1d[2][0],
            v1d[0][1] * v1d[1][1] * g1d[2][0],
            v1d[0][0] * v1d[1][2] * g1d[2][0],
            v1d[0][1] * v1d[1][0] * g1d[2][1],
            v1d[0][0] * v1d[1][1] * g1d[2][1],
            v1d[0][0] * v1d[1][0] * g1d[2][2],
        ],
    ];

    (s3d, d3d, q3d, ds3d, dd3d, dq3d)
}

/// H0 derivative variant of `multipole_grad_3d`.
///
/// The H0 derivative contraction consumes overlap, dipole gradients, and quadrupole
/// gradients, but not the undifferentiated quadrupole integral. Avoiding that return
/// removes six Cartesian products per primitive/cartesian pair without changing any
/// consumed value.
fn multipole_grad_3d_h0<const GXTB_ORDERED_ACCUMULATION: bool>(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    _aj: Real,
    ai: Real,
    lj: &[usize; 3],
    li: &[usize; 3],
    s1d: &[Real; MAXL2 + 4],
) -> (Real, [Real; 3], [Real; 3], [[Real; 3]; 3], [[Real; 6]; 3]) {
    let mut v1d = [[0.0; 3]; 3];
    let mut g1d = [[0.0; 3]; 3];

    for k in 0..3 {
        let rpc = rpj[k];
        let mut vi = [0.0; MAXL + 2];
        let mut vj = [0.0; MAXL + 2];
        let mut gi = [0.0; MAXL + 2];
        let mut vv = [0.0; MAXL2 + 4];
        let mut gg = [0.0; MAXL2 + 4];

        vi[li[k]] = 1.0;
        vj[lj[k]] = 1.0;
        gi[li[k] + 1] = 2.0 * ai;
        if li[k] > 0 {
            gi[li[k] - 1] = -(li[k] as Real);
        }

        horizontal_shift(rpi[k], li[k].saturating_sub(1), &mut gi);
        horizontal_shift(rpi[k], li[k] + 1, &mut gi);
        horizontal_shift(rpi[k], li[k], &mut vi);
        horizontal_shift(rpj[k], lj[k], &mut vj);
        form_product_for_multipole::<GXTB_ORDERED_ACCUMULATION>(&vi, &vj, li[k], lj[k], &mut vv);
        form_product_for_multipole::<GXTB_ORDERED_ACCUMULATION>(
            &gi,
            &vj,
            li[k] + 1,
            lj[k],
            &mut gg,
        );

        for l in 0..=li[k] + lj[k] + 1 {
            v1d[k][0] += s1d[l] * vv[l];
            v1d[k][1] += (s1d[l + 1] + rpc * s1d[l]) * vv[l];
            v1d[k][2] += (s1d[l + 2] + 2.0 * rpc * s1d[l + 1] + rpc * rpc * s1d[l]) * vv[l];
            g1d[k][0] += s1d[l] * gg[l];
            g1d[k][1] += (s1d[l + 1] + rpc * s1d[l]) * gg[l];
            g1d[k][2] += (s1d[l + 2] + 2.0 * rpc * s1d[l + 1] + rpc * rpc * s1d[l]) * gg[l];
        }
    }

    let s3d = v1d[0][0] * v1d[1][0] * v1d[2][0];
    let d3d = [
        v1d[0][1] * v1d[1][0] * v1d[2][0],
        v1d[0][0] * v1d[1][1] * v1d[2][0],
        v1d[0][0] * v1d[1][0] * v1d[2][1],
    ];
    let ds3d = [
        g1d[0][0] * v1d[1][0] * v1d[2][0],
        v1d[0][0] * g1d[1][0] * v1d[2][0],
        v1d[0][0] * v1d[1][0] * g1d[2][0],
    ];
    let dd3d = [
        [
            g1d[0][1] * v1d[1][0] * v1d[2][0],
            g1d[0][0] * v1d[1][1] * v1d[2][0],
            g1d[0][0] * v1d[1][0] * v1d[2][1],
        ],
        [
            v1d[0][1] * g1d[1][0] * v1d[2][0],
            v1d[0][0] * g1d[1][1] * v1d[2][0],
            v1d[0][0] * g1d[1][0] * v1d[2][1],
        ],
        [
            v1d[0][1] * v1d[1][0] * g1d[2][0],
            v1d[0][0] * v1d[1][1] * g1d[2][0],
            v1d[0][0] * v1d[1][0] * g1d[2][1],
        ],
    ];
    let dq3d = [
        [
            g1d[0][2] * v1d[1][0] * v1d[2][0],
            g1d[0][1] * v1d[1][1] * v1d[2][0],
            g1d[0][0] * v1d[1][2] * v1d[2][0],
            g1d[0][1] * v1d[1][0] * v1d[2][1],
            g1d[0][0] * v1d[1][1] * v1d[2][1],
            g1d[0][0] * v1d[1][0] * v1d[2][2],
        ],
        [
            v1d[0][2] * g1d[1][0] * v1d[2][0],
            v1d[0][1] * g1d[1][1] * v1d[2][0],
            v1d[0][0] * g1d[1][2] * v1d[2][0],
            v1d[0][1] * g1d[1][0] * v1d[2][1],
            v1d[0][0] * g1d[1][1] * v1d[2][1],
            v1d[0][0] * g1d[1][0] * v1d[2][2],
        ],
        [
            v1d[0][2] * v1d[1][0] * g1d[2][0],
            v1d[0][1] * v1d[1][1] * g1d[2][0],
            v1d[0][0] * v1d[1][2] * g1d[2][0],
            v1d[0][1] * v1d[1][0] * g1d[2][1],
            v1d[0][0] * v1d[1][1] * g1d[2][1],
            v1d[0][0] * v1d[1][0] * g1d[2][2],
        ],
    ];

    (s3d, d3d, ds3d, dd3d, dq3d)
}

fn shift_operator(
    vec: &[Real; 3],
    s: Real,
    di: &[Real; 3],
    _qi: &[Real; 6],
    ds: &[Real; 3],
    ddi: &[[Real; 3]; 3],
    dqi: &[[Real; 6]; 3],
) -> ([[Real; 3]; 3], [[Real; 6]; 3]) {
    let mut ddj = [[0.0; 3]; 3];
    let mut dqj = [[0.0; 6]; 3];

    for idir in 0..3 {
        ddj[idir][0] = ddi[idir][0] - vec[0] * ds[idir];
        ddj[idir][1] = ddi[idir][1] - vec[1] * ds[idir];
        ddj[idir][2] = ddi[idir][2] - vec[2] * ds[idir];
    }
    ddj[0][0] -= s;
    ddj[1][1] -= s;
    ddj[2][2] -= s;

    for idir in 0..3 {
        dqj[idir][0] = dqi[idir][0] - 2.0 * vec[0] * ddi[idir][0] + vec[0] * vec[0] * ds[idir];
        dqj[idir][2] = dqi[idir][2] - 2.0 * vec[1] * ddi[idir][1] + vec[1] * vec[1] * ds[idir];
        dqj[idir][5] = dqi[idir][5] - 2.0 * vec[2] * ddi[idir][2] + vec[2] * vec[2] * ds[idir];
        dqj[idir][1] = dqi[idir][1] - vec[0] * ddi[idir][1] - vec[1] * ddi[idir][0]
            + vec[0] * vec[1] * ds[idir];
        dqj[idir][3] = dqi[idir][3] - vec[0] * ddi[idir][2] - vec[2] * ddi[idir][0]
            + vec[0] * vec[2] * ds[idir];
        dqj[idir][4] = dqi[idir][4] - vec[1] * ddi[idir][2] - vec[2] * ddi[idir][1]
            + vec[1] * vec[2] * ds[idir];
    }

    dqj[0][0] -= 2.0 * di[0] - 2.0 * vec[0] * s;
    dqj[1][2] -= 2.0 * di[1] - 2.0 * vec[1] * s;
    dqj[2][5] -= 2.0 * di[2] - 2.0 * vec[2] * s;
    dqj[0][1] -= di[1] - vec[1] * s;
    dqj[1][1] -= di[0] - vec[0] * s;
    dqj[0][3] -= di[2] - vec[2] * s;
    dqj[2][3] -= di[0] - vec[0] * s;
    dqj[1][4] -= di[2] - vec[2] * s;
    dqj[2][4] -= di[1] - vec[1] * s;

    (ddj, dqj)
}

fn apply_traceless_cartesian_projection(qtmp: &mut [Array2<Real>; 6]) {
    let (rows, cols) = qtmp[0].dim();
    for row in 0..rows {
        for col in 0..cols {
            let tr = 0.5 * (qtmp[0][[row, col]] + qtmp[2][[row, col]] + qtmp[5][[row, col]]);
            qtmp[0][[row, col]] = 1.5 * qtmp[0][[row, col]] - tr;
            qtmp[1][[row, col]] *= 1.5;
            qtmp[2][[row, col]] = 1.5 * qtmp[2][[row, col]] - tr;
            qtmp[3][[row, col]] *= 1.5;
            qtmp[4][[row, col]] *= 1.5;
            qtmp[5][[row, col]] = 1.5 * qtmp[5][[row, col]] - tr;
        }
    }
}

fn apply_traceless_cartesian_projection_gradient(dqtmp: &mut [[Array2<Real>; 6]; 3]) {
    let (rows, cols) = dqtmp[0][0].dim();
    for direction in dqtmp.iter_mut() {
        for row in 0..rows {
            for col in 0..cols {
                let dtr =
                    direction[0][[row, col]] + direction[2][[row, col]] + direction[5][[row, col]];
                direction[0][[row, col]] = 1.5 * direction[0][[row, col]] - 0.5 * dtr;
                direction[1][[row, col]] *= 1.5;
                direction[2][[row, col]] = 1.5 * direction[2][[row, col]] - 0.5 * dtr;
                direction[3][[row, col]] *= 1.5;
                direction[4][[row, col]] *= 1.5;
                direction[5][[row, col]] = 1.5 * direction[5][[row, col]] - 0.5 * dtr;
            }
        }
    }
}

fn apply_traceless_cartesian_projection_gradient_flat(dqtmp: &mut [Real], n_ao_pair: usize) {
    if n_ao_pair == 0 {
        return;
    }
    // Split the flat `[direction][component][ao pair]` buffer into six disjoint
    // component slices per direction, so the element loop below zips slices of
    // equal length instead of recomputing six strided offsets per AO pair.
    // Traversal order is unchanged: direction outer, AO pair inner.
    let dqtmp = &mut dqtmp[..3 * 6 * n_ao_pair];
    for direction in dqtmp.chunks_exact_mut(6 * n_ao_pair) {
        let (xx, rest) = direction.split_at_mut(n_ao_pair);
        let (xy, rest) = rest.split_at_mut(n_ao_pair);
        let (yy, rest) = rest.split_at_mut(n_ao_pair);
        let (xz, rest) = rest.split_at_mut(n_ao_pair);
        let (yz, zz) = rest.split_at_mut(n_ao_pair);
        for (((((xx, xy), yy), xz), yz), zz) in xx
            .iter_mut()
            .zip(xy.iter_mut())
            .zip(yy.iter_mut())
            .zip(xz.iter_mut())
            .zip(yz.iter_mut())
            .zip(zz.iter_mut())
        {
            let dtr = *xx + *yy + *zz;
            *xx = 1.5 * *xx - 0.5 * dtr;
            *xy *= 1.5;
            *yy = 1.5 * *yy - 0.5 * dtr;
            *xz *= 1.5;
            *yz *= 1.5;
            *zz = 1.5 * *zz - 0.5 * dtr;
        }
    }
}

fn reorder_quadrupole_to_internal(qtmp: &mut [Array2<Real>; 6]) {
    qtmp.as_mut_slice().swap(2, 3);
}

fn reorder_quadrupole_gradient_to_internal(dqtmp: &mut [[Array2<Real>; 6]; 3]) {
    for direction in dqtmp.iter_mut() {
        direction.as_mut_slice().swap(2, 3);
    }
}

fn reorder_quadrupole_gradient_to_internal_flat(dqtmp: &mut [Real], n_ao_pair: usize) {
    if n_ao_pair == 0 {
        return;
    }
    // The per-element swap of components 2 and 3 is a swap of two disjoint,
    // equally sized contiguous component blocks within each direction block.
    let dqtmp = &mut dqtmp[..3 * 6 * n_ao_pair];
    for direction in dqtmp.chunks_exact_mut(6 * n_ao_pair) {
        let (head, tail) = direction.split_at_mut(3 * n_ao_pair);
        head[2 * n_ao_pair..].swap_with_slice(&mut tail[..n_ao_pair]);
    }
}

/// Transforms Cartesian integrals to spherical coordinates
fn transform_cart_to_spherical(
    li: usize,
    lj: usize,
    s3d: &Array2<Real>,
    d3d: &[Array2<Real>; 3],
    q3d: &[Array2<Real>; 6],
    ds3d: &[Array2<Real>; 3],
    dds3di: &[[Array2<Real>; 3]; 3],
    dds3dj: &[[Array2<Real>; 3]; 3],
    dq3di: &[[Array2<Real>; 6]; 3],
    dq3dj: &[[Array2<Real>; 6]; 3],
    stmp: &mut Array2<Real>,
    dtmp: &mut [Array2<Real>; 3],
    qtmp: &mut [Array2<Real>; 6],
    dstmp: &mut [Array2<Real>; 3],
    ddtmpi: &mut [[Array2<Real>; 3]; 3],
    ddtmpj: &mut [[Array2<Real>; 3]; 3],
    dqtmpi: &mut [[Array2<Real>; 6]; 3],
    dqtmpj: &mut [[Array2<Real>; 6]; 3],
) {
    use crate::integral::overlap::transform0;

    transform0(lj, li, s3d, stmp);

    for k in 0..3 {
        transform0(lj, li, &d3d[k], &mut dtmp[k]);
        transform0(lj, li, &ds3d[k], &mut dstmp[k]);
        for l in 0..3 {
            transform0(lj, li, &dds3di[k][l], &mut ddtmpi[k][l]);
            transform0(lj, li, &dds3dj[k][l], &mut ddtmpj[k][l]);
        }
        for m in 0..6 {
            transform0(lj, li, &dq3di[k][m], &mut dqtmpi[k][m]);
            transform0(lj, li, &dq3dj[k][m], &mut dqtmpj[k][m]);
        }
    }

    for k in 0..6 {
        transform0(lj, li, &q3d[k], &mut qtmp[k]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::r#type::Cgto;
    use crate::integral::overlap::overlap_cgto;

    /// Pins the invariant the s/p/d moment-cube lookup relies on.
    ///
    /// [`spd_one_dim_moments`] and the H0 forward kernel narrow the Cartesian
    /// exponent components with `min` so the optimizer can prove the cube index is
    /// in range. That is only value-preserving because no Cartesian component of an
    /// angular-`L` shell exceeds `L`. This checks that directly against [`LX`] for
    /// every shell the recurrence supports, and that the s/p/d shells stay inside
    /// the cube.
    #[test]
    fn test_spd_cartesian_exponents_never_exceed_shell_angular() {
        for (angular, &cart_count) in MLAO.iter().enumerate().take(MAXL + 1) {
            for cart in 0..cart_count {
                let exponents = cartesian_exponent(angular, cart);
                assert_eq!(
                    exponents[0] + exponents[1] + exponents[2],
                    angular,
                    "angular={angular} cart={cart} exponents={exponents:?}"
                );
                for &component in &exponents {
                    assert!(
                        component <= angular,
                        "angular={angular} cart={cart} component={component}"
                    );
                    if angular <= 2 {
                        assert!(
                            component < SPD_ONE_DIM_RANK,
                            "angular={angular} cart={cart} component={component}"
                        );
                    }
                }
            }
        }
    }

    /// The `min` in [`spd_one_dim_moments`] must never actually clamp: it has to
    /// return exactly what direct cube indexing returns.
    #[test]
    fn test_spd_one_dim_moments_match_direct_indexing() {
        let mut cube: SpdOneDimCube = Default::default();
        let mut counter = 0.0;
        for dim in cube.iter_mut() {
            for li in dim.iter_mut() {
                for entry in li.iter_mut() {
                    counter += 1.0;
                    entry.v = [counter, counter + 0.5, counter + 0.25];
                    entry.g = [-counter, -counter - 0.5, -counter - 0.25];
                }
            }
        }

        for (angular_j, &cart_rows) in MLAO.iter().enumerate().take(3) {
            for (angular_i, &cart_cols) in MLAO.iter().enumerate().take(3) {
                for cart_j in 0..cart_rows {
                    let lj = cartesian_exponent(angular_j, cart_j);
                    for cart_i in 0..cart_cols {
                        let li = cartesian_exponent(angular_i, cart_i);
                        let (x, y, z) = spd_one_dim_moments(&cube, &li, &lj);
                        assert_eq!(x.v, cube[0][li[0]][lj[0]].v);
                        assert_eq!(y.v, cube[1][li[1]][lj[1]].v);
                        assert_eq!(z.v, cube[2][li[2]][lj[2]].v);
                        assert_eq!(x.g, cube[0][li[0]][lj[0]].g);
                        assert_eq!(y.g, cube[1][li[1]][lj[1]].g);
                        assert_eq!(z.g, cube[2][li[2]][lj[2]].g);
                    }
                }
            }
        }
    }
    /// Creates a minimal basis set for testing
    fn create_test_basis() -> (Cgto, Cgto) {
        // s orbital
        let cgto_s = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![1.0],
            coefficients: vec![1.0],
            gamma: 0.0,
        };

        // p orbital
        let cgto_p = Cgto {
            angular: 1,
            nprim: 1,
            exponents: vec![1.0],
            coefficients: vec![1.0],
            gamma: 0.0,
        };

        (cgto_s, cgto_p)
    }

    fn create_test_d_cgto() -> Cgto {
        Cgto {
            angular: 2,
            nprim: 1,
            exponents: vec![0.8],
            coefficients: vec![1.0],
            gamma: 0.0,
        }
    }

    #[test]
    fn test_s_s_overlap_gradient() {
        let (cgto_s, _) = create_test_basis();
        let r2 = 0.0;
        let vec = [0.0, 0.0, 0.0];
        let intcut = 1e12;

        let (stmp, _, _, dstmp, _, _, _, _) =
            multipole_grad_cgto(&cgto_s, &cgto_s, r2, &vec, intcut);
        let overlap = overlap_cgto(&cgto_s, &cgto_s, r2, &vec, intcut);

        // Match the overlap kernel on the same raw CGTO data.
        assert!((stmp[[0, 0]] - overlap[[0, 0]]).abs() < 1e-10);

        // s-s gradient should be zero (symmetric)
        for k in 0..3 {
            assert!(dstmp[k][[0, 0]].abs() < 1e-8);
        }
    }

    #[test]
    fn test_s_p_overlap_gradient() {
        let (cgto_s, cgto_p) = create_test_basis();
        let r2 = 1.0;
        let vec = [1.0, 0.0, 0.0];
        let intcut = 1e12;

        let (stmp, dtmp, _, dstmp, _, _, _, _) =
            multipole_grad_cgto(&cgto_p, &cgto_s, r2, &vec, intcut);

        // Check overlap/dipole/gradient carry a nontrivial signal for this displaced pair.
        assert!(stmp.iter().any(|&x| x.abs() > 1e-8));

        // Check dipole integral
        assert!(dtmp.iter().any(|d| d.iter().any(|&x| x.abs() > 1e-8)));

        // Check overlap gradient
        assert!(dstmp.iter().any(|d| d.iter().any(|&x| x.abs() > 1e-8)));
    }

    #[test]
    fn test_p_p_overlap_gradient() {
        let (_, cgto_p) = create_test_basis();
        let r2 = 1.0;
        let vec = [1.0, 0.0, 0.0];
        let intcut = 1e12;

        let (stmp, dtmp, qtmp, _, _, _, _, _) =
            multipole_grad_cgto(&cgto_p, &cgto_p, r2, &vec, intcut);

        // Check all integrals are computed
        assert!(stmp.iter().any(|&x| x.abs() > 1e-8));
        assert!(dtmp.iter().any(|d| d.iter().any(|&x| x.abs() > 1e-8)));
        assert!(qtmp.iter().any(|q| q.iter().any(|&x| x.abs() > 1e-8)));
    }

    #[test]
    fn test_finite_difference_gradient() {
        let (cgto_s, _) = create_test_basis();
        let r = 1.0;
        let vec = [r, 0.0, 0.0];
        let intcut = 1e12;

        // Compute analytical gradient
        let (_stmp, _, _, dstmp, _, _, _, _) =
            multipole_grad_cgto(&cgto_s, &cgto_s, r * r, &vec, intcut);
        let analytical = dstmp[0][[0, 0]];

        // Compute finite difference gradient
        let h = 1e-5;
        let vec_plus = [r + h, 0.0, 0.0];
        let vec_minus = [r - h, 0.0, 0.0];

        let (s_plus, _, _, _, _, _, _, _) =
            multipole_grad_cgto(&cgto_s, &cgto_s, (r + h) * (r + h), &vec_plus, intcut);
        let (s_minus, _, _, _, _, _, _, _) =
            multipole_grad_cgto(&cgto_s, &cgto_s, (r - h) * (r - h), &vec_minus, intcut);

        let finite_diff = (s_plus[[0, 0]] - s_minus[[0, 0]]) / (2.0 * h);

        // Check if analytical and finite difference gradients agree
        assert!((analytical - finite_diff).abs() < 1e-3);
    }

    #[test]
    fn test_d_shell_finite_difference_derivative_buffers() {
        let (cgto_s, _) = create_test_basis();
        let cgto_d = create_test_d_cgto();
        let vec: [Real; 3] = [0.73, -0.41, 0.29];
        let r2: Real = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
        let intcut = 1e12;

        let (stmp, dtmp, qtmp, dstmp, _ddtmpi, ddtmpj, _dqtmpi, dqtmpj) =
            multipole_grad_cgto(&cgto_s, &cgto_d, r2, &vec, intcut);

        let h = 1e-5;
        let vec_plus = [vec[0] + h, vec[1], vec[2]];
        let vec_minus = [vec[0] - h, vec[1], vec[2]];
        let (s_plus, d_plus, q_plus, _, _, _, _, _) = multipole_grad_cgto(
            &cgto_s,
            &cgto_d,
            vec_plus[0] * vec_plus[0] + vec_plus[1] * vec_plus[1] + vec_plus[2] * vec_plus[2],
            &vec_plus,
            intcut,
        );
        let (s_minus, d_minus, q_minus, _, _, _, _, _) = multipole_grad_cgto(
            &cgto_s,
            &cgto_d,
            vec_minus[0] * vec_minus[0] + vec_minus[1] * vec_minus[1] + vec_minus[2] * vec_minus[2],
            &vec_minus,
            intcut,
        );

        let fd_s = (s_plus[[0, 0]] - s_minus[[0, 0]]) / (2.0 * h);
        let fd_d = (d_plus[0][[0, 0]] - d_minus[0][[0, 0]]) / (2.0 * h);
        let fd_q = (q_plus[0][[0, 0]] - q_minus[0][[0, 0]]) / (2.0 * h);

        assert!(stmp[[0, 0]].is_finite());
        assert!(dtmp[0][[0, 0]].is_finite());
        assert!(qtmp[0][[0, 0]].is_finite());
        assert!((dstmp[0][[0, 0]] - fd_s).abs() < 1.0e-5);
        assert!((ddtmpj[0][0][[0, 0]] - fd_d).abs() < 1.0e-5);
        assert!((dqtmpj[0][0][[0, 0]] - fd_q).abs() < 1.0e-5);
    }

    #[test]
    fn test_h0_workspace_kernel_matches_reference_outputs() {
        let (cgto_s, _) = create_test_basis();
        let cgto_d = create_test_d_cgto();
        let vec: [Real; 3] = [0.73, -0.41, 0.29];
        let r2: Real = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
        let intcut = 1e12;

        let (stmp, _dtmp, _qtmp, dstmp, ddtmpi, ddtmpj, dqtmpi, dqtmpj) =
            multipole_grad_cgto(&cgto_s, &cgto_d, r2, &vec, intcut);

        let mut workspace = MultipoleGradH0Workspace::default();
        multipole_grad_cgto_h0_into(&cgto_s, &cgto_d, r2, &vec, intcut, &mut workspace);

        for row in 0..stmp.nrows() {
            for col in 0..stmp.ncols() {
                let ij = workspace.ij(row, col);
                assert!((workspace.stmp_at_ij(ij) - stmp[[row, col]]).abs() < 1.0e-12);
                for idir in 0..3 {
                    assert!(
                        (workspace.dstmp_at_ij(idir, ij) - dstmp[idir][[row, col]]).abs() < 1.0e-12
                    );
                    for jdir in 0..3 {
                        assert!(
                            (workspace.ddtmpi_at_ij(idir, jdir, ij)
                                - ddtmpi[idir][jdir][[row, col]])
                            .abs()
                                < 1.0e-12
                        );
                        assert!(
                            (workspace.ddtmpj_at_ij(idir, jdir, ij)
                                - ddtmpj[idir][jdir][[row, col]])
                            .abs()
                                < 1.0e-12
                        );
                    }
                    for qdir in 0..6 {
                        assert!(
                            (workspace.dqtmpi_at_ij(idir, qdir, ij)
                                - dqtmpi[idir][qdir][[row, col]])
                            .abs()
                                < 1.0e-12
                        );
                        assert!(
                            (workspace.dqtmpj_at_ij(idir, qdir, ij)
                                - dqtmpj[idir][qdir][[row, col]])
                            .abs()
                                < 1.0e-12
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_h0_workspace_flat_index_views_match_nested_values() {
        let (_, cgto_p) = create_test_basis();
        let cgto_d = create_test_d_cgto();
        let vec: [Real; 3] = [0.73, -0.41, 0.29];
        let r2: Real = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
        let intcut = 1e12;

        let mut workspace = MultipoleGradH0Workspace::default();
        multipole_grad_cgto_h0_into(&cgto_p, &cgto_d, r2, &vec, intcut, &mut workspace);

        for iao in 0..workspace.nao_i {
            for jao in 0..workspace.nao_j {
                let ij = workspace.ij(jao, iao);
                assert!((workspace.stmp_at_ij(ij) - workspace.stmp[ij]).abs() < 1.0e-12);
                for dir in 0..3 {
                    assert!(
                        (workspace.dstmp_at_ij(dir, ij)
                            - workspace.dstmp[dir * workspace.n_ao_pair + ij])
                            .abs()
                            < 1.0e-12
                    );
                    for comp in 0..3 {
                        assert!(
                            (workspace.ddtmpi_at_ij(dir, comp, ij)
                                - workspace.ddtmpi[(dir * 3 + comp) * workspace.n_ao_pair + ij])
                                .abs()
                                < 1.0e-12
                        );
                        assert!(
                            (workspace.ddtmpj_at_ij(dir, comp, ij)
                                - workspace.ddtmpj[(dir * 3 + comp) * workspace.n_ao_pair + ij])
                                .abs()
                                < 1.0e-12
                        );
                    }
                    for comp in 0..6 {
                        assert!(
                            (workspace.dqtmpi_at_ij(dir, comp, ij)
                                - workspace.dqtmpi[(dir * 6 + comp) * workspace.n_ao_pair + ij])
                                .abs()
                                < 1.0e-12
                        );
                        assert!(
                            (workspace.dqtmpj_at_ij(dir, comp, ij)
                                - workspace.dqtmpj[(dir * 6 + comp) * workspace.n_ao_pair + ij])
                                .abs()
                                < 1.0e-12
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_h0_workspace_uses_flat_output_buffers() {
        let (_, cgto_p) = create_test_basis();
        let cgto_d = create_test_d_cgto();
        let vec: [Real; 3] = [0.73, -0.41, 0.29];
        let r2: Real = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
        let intcut = 1e12;

        let mut workspace = MultipoleGradH0Workspace::default();
        multipole_grad_cgto_h0_into(&cgto_p, &cgto_d, r2, &vec, intcut, &mut workspace);

        let n_ao_pair = workspace.nao_i * workspace.nao_j;
        assert_eq!(workspace.stmp.len(), n_ao_pair);
        assert_eq!(workspace.dstmp.len(), 3 * n_ao_pair);
        assert_eq!(workspace.ddtmpi.len(), 9 * n_ao_pair);
        assert_eq!(workspace.ddtmpj.len(), 9 * n_ao_pair);
        assert_eq!(workspace.dqtmpi.len(), 18 * n_ao_pair);
        assert_eq!(workspace.dqtmpj.len(), 18 * n_ao_pair);
    }

    #[test]
    fn test_spd_one_dim_h0_values_match_generic_recurrence() {
        let eab: Real = 1.7;
        let mut s1d = [0.0; MAXL2 + 4];
        for (l, value) in s1d.iter_mut().enumerate() {
            *value = overlap_1d(l, eab);
        }

        let cases = [(-0.23, 0.41, 0.7), (0.0, -0.33, 1.2), (0.8, 0.15, 2.0)];
        for li in 0..=2 {
            for lj in 0..=2 {
                for &(rpc, rpi, ai) in &cases {
                    let generic = multipole_grad_1d_h0_values(rpc, rpi, ai, li, lj, &s1d);
                    let spd = multipole_grad_1d_h0_values_spd(rpc, rpi, ai, li, lj, &s1d);
                    for k in 0..3 {
                        assert!(
                            (spd.v[k] - generic.v[k]).abs() < 1.0e-12,
                            "li={li} lj={lj} k={k} v_spd={} v_generic={}",
                            spd.v[k],
                            generic.v[k]
                        );
                        assert!(
                            (spd.g[k] - generic.g[k]).abs() < 1.0e-12,
                            "li={li} lj={lj} k={k} g_spd={} g_generic={}",
                            spd.g[k],
                            generic.g[k]
                        );
                    }
                }
            }
        }
    }

    fn test_cgto_for_angular(angular: usize) -> Cgto {
        match angular {
            0 => Cgto {
                angular: 0,
                nprim: 2,
                exponents: vec![1.1, 0.55],
                coefficients: vec![0.8, 0.35],
                gamma: 0.0,
            },
            1 => Cgto {
                angular: 1,
                nprim: 2,
                exponents: vec![0.9, 0.42],
                coefficients: vec![0.7, 0.45],
                gamma: 0.0,
            },
            2 => Cgto {
                angular: 2,
                nprim: 2,
                exponents: vec![0.8, 0.31],
                coefficients: vec![0.6, 0.25],
                gamma: 0.0,
            },
            3 => Cgto {
                angular: 3,
                nprim: 2,
                exponents: vec![0.72, 0.27],
                coefficients: vec![0.55, 0.21],
                gamma: 0.0,
            },
            _ => unreachable!(),
        }
    }

    #[test]
    fn test_h0_generic_weighted_contract_matches_released_gxtb_f_shell_contraction() {
        let vec: [Real; 3] = [0.73, -0.41, 0.29];
        let r2: Real = vec.iter().map(|value| value * value).sum();
        let intcut = 1e12;
        let vdp_i: [Real; 3] = [0.17, -0.23, 0.31];
        let vdp_j: [Real; 3] = [-0.19, 0.29, -0.37];
        let vqp_i: [Real; 6] = [0.11, -0.07, 0.05, -0.13, 0.17, -0.19];
        let vqp_j: [Real; 6] = [-0.03, 0.09, -0.15, 0.21, -0.27, 0.33];
        let hij = -0.42;
        let dhdcni = 0.19;
        let dhdcnj = -0.27;
        let dsv: [Real; 3] = [0.03, -0.05, 0.07];

        for &(angular_j, angular_i) in &[(0, 3), (3, 0), (3, 3)] {
            let cgtoj = test_cgto_for_angular(angular_j);
            let cgtoi = test_cgto_for_angular(angular_i);
            let nao_j = MSAO[angular_j];
            let nao_i = MSAO[angular_i];
            let n_ao_pair = nao_j * nao_i;
            let sph_density = (0..n_ao_pair)
                .map(|ij| 0.11 + 0.013 * ij as Real)
                .collect::<Vec<_>>();
            let sph_dstmp_coeff = (0..n_ao_pair)
                .map(|ij| -0.17 + 0.009 * ij as Real)
                .collect::<Vec<_>>();

            let mut full = MultipoleGradH0Workspace::default();
            multipole_grad_cgto_h0_gxtb_ordered_into(&cgtoj, &cgtoi, r2, &vec, intcut, &mut full);
            let mut expected_d_g = [0.0; 3];
            let mut expected_dcni = 0.0;
            let mut expected_dcnj = 0.0;
            for ij in 0..n_ao_pair {
                let p_weight = sph_density[ij];
                let a_weight = sph_dstmp_coeff[ij];
                let scaled_s = full.stmp[ij];
                for dir in 0..3 {
                    let mut weighted = 0.0;
                    for comp in 0..3 {
                        weighted += full.ddtmpi_at_ij(dir, comp, ij) * vdp_i[comp];
                        weighted += full.ddtmpj_at_ij(dir, comp, ij) * vdp_j[comp];
                    }
                    for comp in 0..6 {
                        weighted += full.dqtmpi_at_ij(dir, comp, ij) * vqp_i[comp];
                        weighted += full.dqtmpj_at_ij(dir, comp, ij) * vqp_j[comp];
                    }
                    expected_d_g[dir] += a_weight * full.dstmp_at_ij(dir, ij)
                        + p_weight * (2.0 * hij * dsv[dir] * scaled_s - weighted);
                }
                expected_dcni += dhdcni * p_weight * scaled_s;
                expected_dcnj += dhdcnj * p_weight * scaled_s;
            }

            let mut actual = MultipoleGradH0Workspace::default();
            let mut actual_d_g = [0.0; 3];
            let mut actual_dcni = 0.0;
            let mut actual_dcnj = 0.0;
            multipole_grad_cgto_h0_weighted_contract_generic_into(
                &cgtoj,
                &cgtoi,
                r2,
                &vec,
                intcut,
                &vdp_i,
                &vdp_j,
                &vqp_i,
                &vqp_j,
                &sph_dstmp_coeff,
                &sph_density,
                hij,
                dhdcni,
                dhdcnj,
                &dsv,
                &mut actual_d_g,
                &mut actual_dcni,
                &mut actual_dcnj,
                &mut actual,
            );

            for dir in 0..3 {
                assert_eq!(actual_d_g[dir], expected_d_g[dir]);
            }
            assert_eq!(actual_dcni, expected_dcni);
            assert_eq!(actual_dcnj, expected_dcnj);
        }
    }

    #[test]
    fn test_h0_weighted_spd_kernel_matches_full_h0_contraction() {
        let vec: [Real; 3] = [0.73, -0.41, 0.29];
        let r2: Real = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
        let intcut = 1e12;
        let vdp_i: [Real; 3] = [0.17, -0.23, 0.31];
        let vdp_j: [Real; 3] = [-0.19, 0.29, -0.37];
        let vqp_i: [Real; 6] = [0.11, -0.07, 0.05, -0.13, 0.17, -0.19];
        let vqp_j: [Real; 6] = [-0.03, 0.09, -0.15, 0.21, -0.27, 0.33];

        for angular_j in 0..=2 {
            for angular_i in 0..=2 {
                let cgtoj = test_cgto_for_angular(angular_j);
                let cgtoi = test_cgto_for_angular(angular_i);

                let mut full = MultipoleGradH0Workspace::default();
                multipole_grad_cgto_h0_into(&cgtoj, &cgtoi, r2, &vec, intcut, &mut full);

                let mut weighted = MultipoleGradH0Workspace::default();
                multipole_grad_cgto_h0_weighted_into(
                    &cgtoj,
                    &cgtoi,
                    r2,
                    &vec,
                    intcut,
                    &vdp_i,
                    &vdp_j,
                    &vqp_i,
                    &vqp_j,
                    &mut weighted,
                );

                for ij in 0..full.n_ao_pair {
                    assert!((weighted.stmp_at_ij(ij) - full.stmp_at_ij(ij)).abs() < 1.0e-12);
                    for dir in 0..3 {
                        assert!(
                            (weighted.dstmp_at_ij(dir, ij) - full.dstmp_at_ij(dir, ij)).abs()
                                < 1.0e-12
                        );

                        let mut expected = 0.0;
                        for comp in 0..3 {
                            expected += full.ddtmpi_at_ij(dir, comp, ij) * vdp_i[comp];
                            expected += full.ddtmpj_at_ij(dir, comp, ij) * vdp_j[comp];
                        }
                        for comp in 0..6 {
                            expected += full.dqtmpi_at_ij(dir, comp, ij) * vqp_i[comp];
                            expected += full.dqtmpj_at_ij(dir, comp, ij) * vqp_j[comp];
                        }
                        assert!(
                            (weighted.h0_weighted_component(dir)[ij] - expected).abs() < 2.0e-11,
                            "angular_j={angular_j} angular_i={angular_i} dir={dir} ij={ij} weighted={} expected={}",
                            weighted.h0_weighted_component(dir)[ij],
                            expected
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_h0_direct_weighted_contract_matches_reference_spd_contraction() {
        let vec: [Real; 3] = [0.73, -0.41, 0.29];
        let r2: Real = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
        let intcut = 1e12;
        let vdp_i: [Real; 3] = [0.17, -0.23, 0.31];
        let vdp_j: [Real; 3] = [-0.19, 0.29, -0.37];
        let vqp_i: [Real; 6] = [0.11, -0.07, 0.05, -0.13, 0.17, -0.19];
        let vqp_j: [Real; 6] = [-0.03, 0.09, -0.15, 0.21, -0.27, 0.33];
        let hij = -0.42;
        let dhdcni = 0.19;
        let dhdcnj = -0.27;
        let dsv: [Real; 3] = [0.03, -0.05, 0.07];

        for angular_j in 0..=2 {
            for angular_i in 0..=2 {
                let cgtoj = test_cgto_for_angular(angular_j);
                let cgtoi = test_cgto_for_angular(angular_i);
                let nao_j = MSAO[angular_j];
                let nao_i = MSAO[angular_i];
                let n_ao_pair = nao_j * nao_i;
                let mut sph_density = vec![0.0; n_ao_pair];
                let mut sph_dstmp_coeff = vec![0.0; n_ao_pair];
                for jao in 0..nao_j {
                    for iao in 0..nao_i {
                        let ij = jao * nao_i + iao;
                        sph_density[ij] = 0.11 + 0.07 * (jao as Real) - 0.03 * (iao as Real);
                        sph_dstmp_coeff[ij] = -0.17 + 0.05 * (jao as Real) + 0.02 * (iao as Real);
                    }
                }

                let mut legacy = MultipoleGradH0Workspace::default();
                multipole_grad_cgto_h0_weighted_into(
                    &cgtoj,
                    &cgtoi,
                    r2,
                    &vec,
                    intcut,
                    &vdp_i,
                    &vdp_j,
                    &vqp_i,
                    &vqp_j,
                    &mut legacy,
                );

                let mut legacy_d_g = [0.0; 3];
                let mut legacy_dcni = 0.0;
                let mut legacy_dcnj = 0.0;
                for jao in 0..nao_j {
                    for iao in 0..nao_i {
                        let ij = jao * nao_i + iao;
                        let a_weight = sph_dstmp_coeff[ij];
                        let p_weight = sph_density[ij];
                        let scaled_s = legacy.stmp_at_ij(ij);
                        for dir in 0..3 {
                            legacy_d_g[dir] += a_weight * legacy.dstmp_at_ij(dir, ij)
                                + p_weight
                                    * (2.0 * hij * dsv[dir] * scaled_s
                                        - legacy.h0_weighted_component(dir)[ij]);
                        }
                        let cn_contribution = p_weight * scaled_s;
                        legacy_dcni += dhdcni * cn_contribution;
                        legacy_dcnj += dhdcnj * cn_contribution;
                    }
                }

                let mut direct_workspace = MultipoleGradH0DirectWorkspace::default();
                direct_workspace.ensure_dims_from_angular(angular_j, angular_i);
                {
                    let (density, dstmp_coeff) = direct_workspace.spherical_weight_buffers_mut();
                    density.copy_from_slice(&sph_density);
                    dstmp_coeff.copy_from_slice(&sph_dstmp_coeff);
                }
                direct_workspace.back_transform_spherical_weights(angular_j, angular_i);

                let mut direct_d_g = [0.0; 3];
                let mut direct_dcni = 0.0;
                let mut direct_dcnj = 0.0;
                multipole_grad_cgto_h0_weighted_contract_spd_into(
                    &cgtoj,
                    &cgtoi,
                    r2,
                    &vec,
                    intcut,
                    &vdp_i,
                    &vdp_j,
                    &vqp_i,
                    &vqp_j,
                    direct_workspace.cart_dstmp_coeff(),
                    direct_workspace.cart_density(),
                    hij,
                    dhdcni,
                    dhdcnj,
                    &dsv,
                    &mut direct_d_g,
                    &mut direct_dcni,
                    &mut direct_dcnj,
                );

                for dir in 0..3 {
                    assert!(
                        (direct_d_g[dir] - legacy_d_g[dir]).abs() < 3.0e-11,
                        "angular_j={angular_j} angular_i={angular_i} dir={dir} direct={} legacy={}",
                        direct_d_g[dir],
                        legacy_d_g[dir]
                    );
                }
                assert!((direct_dcni - legacy_dcni).abs() < 3.0e-11);
                assert!((direct_dcnj - legacy_dcnj).abs() < 3.0e-11);
            }
        }
    }

    #[test]
    fn coefficient_derivative_direct_contraction_matches_materialized_multipoles() {
        use crate::integral::multipole::{
            multipole_cgto_into, shift_operator_values, MultipoleCgtoWorkspace,
        };

        let vec: [Real; 3] = [0.73, -0.41, 0.29];
        let r2: Real = vec.iter().map(|value| value * value).sum();
        let intcut = 1.0e12;
        let vdp_i: [Real; 3] = [0.17, -0.23, 0.31];
        let vdp_j: [Real; 3] = [-0.19, 0.29, -0.37];
        let vqp_i: [Real; 6] = [0.11, -0.07, 0.05, -0.13, 0.17, -0.19];
        let vqp_j: [Real; 6] = [-0.03, 0.09, -0.15, 0.21, -0.27, 0.33];

        for angular_j in 0..=2 {
            for angular_i in 0..=2 {
                let cgtoj = test_cgto_for_angular(angular_j);
                let cgtoi = test_cgto_for_angular(angular_i);
                let mut derivative_cgtoj = cgtoj.clone();
                let mut derivative_cgtoi = cgtoi.clone();
                for (primitive, coefficient) in derivative_cgtoj.coefficients.iter_mut().enumerate()
                {
                    *coefficient *= -0.31 + 0.17 * primitive as Real;
                }
                for (primitive, coefficient) in derivative_cgtoi.coefficients.iter_mut().enumerate()
                {
                    *coefficient *= 0.43 - 0.11 * primitive as Real;
                }

                let nao_j = MSAO[angular_j];
                let nao_i = MSAO[angular_i];
                let n_ao_pair = nao_j * nao_i;
                let sph_density = (0..n_ao_pair)
                    .map(|ij| 0.11 + 0.013 * ij as Real)
                    .collect::<Vec<_>>();
                let sph_overlap_weight = (0..n_ao_pair)
                    .map(|ij| -0.17 + 0.009 * ij as Real)
                    .collect::<Vec<_>>();

                let reference = |row: &Cgto, col: &Cgto| {
                    let mut workspace = MultipoleCgtoWorkspace::default();
                    multipole_cgto_into(row, col, r2, &vec, intcut, &mut workspace);
                    let mut value = 0.0;
                    for jao in 0..nao_j {
                        for iao in 0..nao_i {
                            let ij = jao * nao_i + iao;
                            let overlap = workspace.overlap[[jao, iao]];
                            let dip_i = std::array::from_fn::<_, 3, _>(|component| {
                                workspace.dipole[component][[jao, iao]]
                            });
                            let quad_i = std::array::from_fn::<_, 6, _>(|component| {
                                workspace.quadrupole[component][[jao, iao]]
                            });
                            let (dip_j, quad_j) =
                                shift_operator_values(&vec, overlap, &dip_i, &quad_i);
                            let multipole = (0..3)
                                .map(|component| {
                                    dip_i[component] * vdp_i[component]
                                        + dip_j[component] * vdp_j[component]
                                })
                                .sum::<Real>()
                                + (0..6)
                                    .map(|component| {
                                        quad_i[component] * vqp_i[component]
                                            + quad_j[component] * vqp_j[component]
                                    })
                                    .sum::<Real>();
                            value += sph_overlap_weight[ij] * overlap - sph_density[ij] * multipole;
                        }
                    }
                    value
                };
                let expected_j = reference(&derivative_cgtoj, &cgtoi);
                let expected_i = reference(&cgtoj, &derivative_cgtoi);

                let mut direct_workspace = MultipoleGradH0DirectWorkspace::default();
                direct_workspace.ensure_dims_from_angular(angular_j, angular_i);
                {
                    let (density, overlap_weight) = direct_workspace.spherical_weight_buffers_mut();
                    density.copy_from_slice(&sph_density);
                    overlap_weight.copy_from_slice(&sph_overlap_weight);
                }
                direct_workspace.back_transform_spherical_weights(angular_j, angular_i);
                let (actual_j, actual_i) =
                    multipole_coefficient_derivative_h0_weighted_contract_spd(
                        &cgtoj,
                        &cgtoi,
                        &derivative_cgtoj,
                        &derivative_cgtoi,
                        r2,
                        &vec,
                        intcut,
                        &vdp_i,
                        &vdp_j,
                        &vqp_i,
                        &vqp_j,
                        direct_workspace.cart_dstmp_coeff(),
                        direct_workspace.cart_density(),
                    );
                assert!(
                    (actual_j - expected_j).abs() < 3.0e-12,
                    "angular_j={angular_j} angular_i={angular_i} row derivative direct={actual_j:.16e} materialized={expected_j:.16e}"
                );
                assert!(
                    (actual_i - expected_i).abs() < 3.0e-12,
                    "angular_j={angular_j} angular_i={angular_i} column derivative direct={actual_i:.16e} materialized={expected_i:.16e}"
                );
            }
        }
    }

    #[test]
    fn test_integral_cutoff() {
        let (cgto_s, _) = create_test_basis();
        let r2 = 1000.0; // Very large distance
        let vec = [31.6, 0.0, 0.0]; // sqrt(1000) ≈ 31.6
        let intcut = 10.0; // Tight cutoff

        let (stmp, _, _, _, _, _, _, _) = multipole_grad_cgto(&cgto_s, &cgto_s, r2, &vec, intcut);

        // Integral should be effectively zero due to cutoff
        assert!(stmp[[0, 0]].abs() < 1e-10);
    }
}
