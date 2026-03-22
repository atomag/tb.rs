//! Multipole integral gradients
//!
//! Reference: tblite/src/tblite/integral/multipole.f90::multipole_grad_cgto
//!
//! Calculates gradients of overlap, dipole, and quadrupole integrals with respect to atomic positions
//! using Gaussian type orbitals. These gradients are essential for stress tensor calculations.

use crate::basis::r#type::Cgto;
use crate::integral::overlap::{
    form_product, horizontal_shift, overlap_1d, LMAP, LX, MAXL, MAXL2, MLAO, MSAO,
};
use mctc::env::Real;
use ndarray::Array2;
use std::array::from_fn;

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

                    let (s, d, q, ds, dd, dq) = multipole_grad_3d(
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

/// Reusable workspace for the H0 Hamiltonian-gradient multipole kernel.
///
/// This mirrors the Fortran strategy where large work arrays are allocated once and
/// reused across shell-pair calls in `get_hamiltonian_gradient`.
#[derive(Debug, Clone)]
pub struct MultipoleGradH0Workspace {
    nao_i: usize,
    nao_j: usize,
    cart_rows: usize,
    cart_cols: usize,
    /// Overlap integral in spherical basis [nao_j, nao_i]
    pub stmp: Array2<Real>,
    /// Overlap gradient in spherical basis [3][nao_j, nao_i]
    pub dstmp: [Array2<Real>; 3],
    /// Dipole gradient (center i) in spherical basis [3][3][nao_j, nao_i]
    pub ddtmpi: [[Array2<Real>; 3]; 3],
    /// Dipole gradient (center j) in spherical basis [3][3][nao_j, nao_i]
    pub ddtmpj: [[Array2<Real>; 3]; 3],
    /// Quadrupole gradient (center i) in spherical basis [3][6][nao_j, nao_i]
    pub dqtmpi: [[Array2<Real>; 6]; 3],
    /// Quadrupole gradient (center j) in spherical basis [3][6][nao_j, nao_i]
    pub dqtmpj: [[Array2<Real>; 6]; 3],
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
            nao_i: 0,
            nao_j: 0,
            cart_rows: 0,
            cart_cols: 0,
            stmp: Array2::zeros((0, 0)),
            dstmp: zeros_array2::<3>(0, 0),
            ddtmpi: zeros_array2_grid::<3, 3>(0, 0),
            ddtmpj: zeros_array2_grid::<3, 3>(0, 0),
            dqtmpi: zeros_array2_grid::<3, 6>(0, 0),
            dqtmpj: zeros_array2_grid::<3, 6>(0, 0),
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
    pub(crate) fn ij(&self, jao: usize, iao: usize) -> usize {
        jao * self.nao_i + iao
    }

    #[inline]
    pub(crate) fn stmp_at_ij(&self, ij: usize) -> Real {
        self.stmp
            .as_slice_memory_order()
            .expect("H0 overlap workspace is contiguous")[ij]
    }

    #[inline]
    pub(crate) fn dstmp_at_ij(&self, dir: usize, ij: usize) -> Real {
        self.dstmp[dir]
            .as_slice_memory_order()
            .expect("H0 overlap-gradient workspace is contiguous")[ij]
    }

    #[inline]
    pub(crate) fn ddtmpi_at_ij(&self, dir: usize, comp: usize, ij: usize) -> Real {
        self.ddtmpi[dir][comp]
            .as_slice_memory_order()
            .expect("H0 dipole-gradient workspace (center i) is contiguous")[ij]
    }

    #[inline]
    pub(crate) fn ddtmpj_at_ij(&self, dir: usize, comp: usize, ij: usize) -> Real {
        self.ddtmpj[dir][comp]
            .as_slice_memory_order()
            .expect("H0 dipole-gradient workspace (center j) is contiguous")[ij]
    }

    #[inline]
    pub(crate) fn dqtmpi_at_ij(&self, dir: usize, comp: usize, ij: usize) -> Real {
        self.dqtmpi[dir][comp]
            .as_slice_memory_order()
            .expect("H0 quadrupole-gradient workspace (center i) is contiguous")[ij]
    }

    #[inline]
    pub(crate) fn dqtmpj_at_ij(&self, dir: usize, comp: usize, ij: usize) -> Real {
        self.dqtmpj[dir][comp]
            .as_slice_memory_order()
            .expect("H0 quadrupole-gradient workspace (center j) is contiguous")[ij]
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
        self.cart_rows = cart_rows;
        self.cart_cols = cart_cols;

        self.stmp = Array2::zeros((nao_j, nao_i));
        self.dstmp = zeros_array2::<3>(nao_j, nao_i);
        self.ddtmpi = zeros_array2_grid::<3, 3>(nao_j, nao_i);
        self.ddtmpj = zeros_array2_grid::<3, 3>(nao_j, nao_i);
        self.dqtmpi = zeros_array2_grid::<3, 6>(nao_j, nao_i);
        self.dqtmpj = zeros_array2_grid::<3, 6>(nao_j, nao_i);

        self.s3d = Array2::zeros((cart_rows, cart_cols));
        self.d3dj = zeros_array2::<3>(cart_rows, cart_cols);
        self.ds3d = zeros_array2::<3>(cart_rows, cart_cols);
        self.dd3di = zeros_array2_grid::<3, 3>(cart_rows, cart_cols);
        self.dd3dj = zeros_array2_grid::<3, 3>(cart_rows, cart_cols);
        self.dq3di = zeros_array2_grid::<3, 6>(cart_rows, cart_cols);
        self.dq3dj = zeros_array2_grid::<3, 6>(cart_rows, cart_cols);
    }

    fn reset(&mut self) {
        self.stmp.fill(0.0);
        fill_array2(&mut self.dstmp, 0.0);
        fill_array2_grid(&mut self.ddtmpi, 0.0);
        fill_array2_grid(&mut self.ddtmpj, 0.0);
        fill_array2_grid(&mut self.dqtmpi, 0.0);
        fill_array2_grid(&mut self.dqtmpj, 0.0);

        self.s3d.fill(0.0);
        fill_array2(&mut self.d3dj, 0.0);
        fill_array2(&mut self.ds3d, 0.0);
        fill_array2_grid(&mut self.dd3di, 0.0);
        fill_array2_grid(&mut self.dd3dj, 0.0);
        fill_array2_grid(&mut self.dq3di, 0.0);
        fill_array2_grid(&mut self.dq3dj, 0.0);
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
    let nao_i = MSAO[cgtoi.angular];
    let nao_j = MSAO[cgtoj.angular];
    let cart_rows = MLAO[cgtoj.angular];
    let cart_cols = MLAO[cgtoi.angular];
    workspace.ensure_dims(nao_i, nao_j, cart_rows, cart_cols);
    workspace.reset();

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

                    let (s, d, _q, ds, dd, dq) = multipole_grad_3d(
                        &rpj,
                        &rpi,
                        cgtoj.exponents[jp],
                        cgtoi.exponents[ip],
                        &lj,
                        &li,
                        &s1d,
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

    use crate::integral::overlap::transform0;
    transform0(
        cgtoj.angular,
        cgtoi.angular,
        &workspace.s3d,
        &mut workspace.stmp,
    );

    for k in 0..3 {
        transform0(
            cgtoj.angular,
            cgtoi.angular,
            &workspace.ds3d[k],
            &mut workspace.dstmp[k],
        );
        for l in 0..3 {
            transform0(
                cgtoj.angular,
                cgtoi.angular,
                &workspace.dd3di[k][l],
                &mut workspace.ddtmpi[k][l],
            );
            transform0(
                cgtoj.angular,
                cgtoi.angular,
                &workspace.dd3dj[k][l],
                &mut workspace.ddtmpj[k][l],
            );
        }
        for m in 0..6 {
            transform0(
                cgtoj.angular,
                cgtoi.angular,
                &workspace.dq3di[k][m],
                &mut workspace.dqtmpi[k][m],
            );
            transform0(
                cgtoj.angular,
                cgtoi.angular,
                &workspace.dq3dj[k][m],
                &mut workspace.dqtmpj[k][m],
            );
        }
    }

    apply_traceless_cartesian_projection_gradient(&mut workspace.dqtmpi);
    apply_traceless_cartesian_projection_gradient(&mut workspace.dqtmpj);
    reorder_quadrupole_gradient_to_internal(&mut workspace.dqtmpi);
    reorder_quadrupole_gradient_to_internal(&mut workspace.dqtmpj);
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
fn multipole_grad_3d(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    _aj: Real,
    ai: Real,
    lj: &[usize; 3],
    li: &[usize; 3],
    s1d: &[Real],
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
        form_product(&vi, &vj, li[k], lj[k], &mut vv);
        form_product(&gi, &vj, li[k] + 1, lj[k], &mut gg);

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
    for idir in 0..3 {
        for row in 0..rows {
            for col in 0..cols {
                let dtr = dqtmp[idir][0][[row, col]]
                    + dqtmp[idir][2][[row, col]]
                    + dqtmp[idir][5][[row, col]];
                dqtmp[idir][0][[row, col]] = 1.5 * dqtmp[idir][0][[row, col]] - 0.5 * dtr;
                dqtmp[idir][1][[row, col]] *= 1.5;
                dqtmp[idir][2][[row, col]] = 1.5 * dqtmp[idir][2][[row, col]] - 0.5 * dtr;
                dqtmp[idir][3][[row, col]] *= 1.5;
                dqtmp[idir][4][[row, col]] *= 1.5;
                dqtmp[idir][5][[row, col]] = 1.5 * dqtmp[idir][5][[row, col]] - 0.5 * dtr;
            }
        }
    }
}

fn reorder_quadrupole_to_internal(qtmp: &mut [Array2<Real>; 6]) {
    qtmp.as_mut_slice().swap(2, 3);
}

fn reorder_quadrupole_gradient_to_internal(dqtmp: &mut [[Array2<Real>; 6]; 3]) {
    for idir in 0..3 {
        dqtmp[idir].as_mut_slice().swap(2, 3);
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
    /// Creates a minimal basis set for testing
    fn create_test_basis() -> (Cgto, Cgto) {
        // s orbital
        let cgto_s = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![1.0],
            coefficients: vec![1.0],
        };

        // p orbital
        let cgto_p = Cgto {
            angular: 1,
            nprim: 1,
            exponents: vec![1.0],
            coefficients: vec![1.0],
        };

        (cgto_s, cgto_p)
    }

    fn create_test_d_cgto() -> Cgto {
        Cgto {
            angular: 2,
            nprim: 1,
            exponents: vec![0.8],
            coefficients: vec![1.0],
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
    fn test_h0_workspace_kernel_matches_legacy_outputs() {
        let (cgto_s, _) = create_test_basis();
        let cgto_d = create_test_d_cgto();
        let vec: [Real; 3] = [0.73, -0.41, 0.29];
        let r2: Real = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
        let intcut = 1e12;

        let (stmp, _dtmp, _qtmp, dstmp, ddtmpi, ddtmpj, dqtmpi, dqtmpj) =
            multipole_grad_cgto(&cgto_s, &cgto_d, r2, &vec, intcut);

        let mut workspace = MultipoleGradH0Workspace::default();
        multipole_grad_cgto_h0_into(&cgto_s, &cgto_d, r2, &vec, intcut, &mut workspace);

        assert_eq!(workspace.stmp.dim(), stmp.dim());
        for row in 0..stmp.nrows() {
            for col in 0..stmp.ncols() {
                assert!((workspace.stmp[[row, col]] - stmp[[row, col]]).abs() < 1.0e-12);
                for idir in 0..3 {
                    assert!(
                        (workspace.dstmp[idir][[row, col]] - dstmp[idir][[row, col]]).abs()
                            < 1.0e-12
                    );
                    for jdir in 0..3 {
                        assert!(
                            (workspace.ddtmpi[idir][jdir][[row, col]]
                                - ddtmpi[idir][jdir][[row, col]])
                            .abs()
                                < 1.0e-12
                        );
                        assert!(
                            (workspace.ddtmpj[idir][jdir][[row, col]]
                                - ddtmpj[idir][jdir][[row, col]])
                            .abs()
                                < 1.0e-12
                        );
                    }
                    for qdir in 0..6 {
                        assert!(
                            (workspace.dqtmpi[idir][qdir][[row, col]]
                                - dqtmpi[idir][qdir][[row, col]])
                            .abs()
                                < 1.0e-12
                        );
                        assert!(
                            (workspace.dqtmpj[idir][qdir][[row, col]]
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
                assert!((workspace.stmp_at_ij(ij) - workspace.stmp[[jao, iao]]).abs() < 1.0e-12);
                for dir in 0..3 {
                    assert!(
                        (workspace.dstmp_at_ij(dir, ij) - workspace.dstmp[dir][[jao, iao]]).abs()
                            < 1.0e-12
                    );
                    for comp in 0..3 {
                        assert!(
                            (workspace.ddtmpi_at_ij(dir, comp, ij)
                                - workspace.ddtmpi[dir][comp][[jao, iao]])
                            .abs()
                                < 1.0e-12
                        );
                        assert!(
                            (workspace.ddtmpj_at_ij(dir, comp, ij)
                                - workspace.ddtmpj[dir][comp][[jao, iao]])
                            .abs()
                                < 1.0e-12
                        );
                    }
                    for comp in 0..6 {
                        assert!(
                            (workspace.dqtmpi_at_ij(dir, comp, ij)
                                - workspace.dqtmpi[dir][comp][[jao, iao]])
                            .abs()
                                < 1.0e-12
                        );
                        assert!(
                            (workspace.dqtmpj_at_ij(dir, comp, ij)
                                - workspace.dqtmpj[dir][comp][[jao, iao]])
                            .abs()
                                < 1.0e-12
                        );
                    }
                }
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
