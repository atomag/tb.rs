//! Diatomic frame transformation for CEH
//!
//! Reference: tblite/src/tblite/integral/diat_trafo.f90
//!
//! This module implements the transformation of overlap integrals from Cartesian
//! to diatomic frame, where the z-axis is aligned with the internuclear axis.
//! This allows angular-momentum dependent scaling of the interactions.

use std::cmp::max;

use crate::blas::level3::gemm2;
use mctc::env::Real;
use ndarray::{Array1, Array2, Array3};

/// Dimension of transformation matrix for each angular momentum
const SDIM: [usize; 7] = [1, 4, 9, 16, 25, 36, 49];

/// Diatomic frame transformation for overlap matrix
///
/// Transforms shell block overlap from Cartesian to diatomic frame,
/// applies angular-momentum dependent scaling, and transforms back.
///
/// Reference: tblite/src/tblite/integral/diat_trafo.f90
///
/// # Arguments
/// * `block_overlap` - Shell block overlap matrix (n x m) - modified in place
/// * `vec` - Displacement vector between atoms (j - i) in Cartesian coordinates
/// * `ksig` - Scaling factor for sigma interactions
/// * `kpi` - Scaling factor for pi interactions
/// * `kdel` - Scaling factor for delta interactions
/// * `nsh_j` - Number of shells on atom j (highest angular momentum + 1)
/// * `nsh_i` - Number of shells on atom i (highest angular momentum + 1)
pub fn diat_trafo(
    block_overlap: &mut Array2<Real>,
    vec: &[Real; 3],
    ksig: Real,
    kpi: Real,
    kdel: Real,
    nsh_j: usize,
    nsh_i: usize,
) {
    // nsh_j and nsh_i represent maxl+1, so maxl = nsh - 1
    let maxlj = nsh_j.saturating_sub(1);
    let maxli = nsh_i.saturating_sub(1);
    let maxl = maxlj.max(maxli);

    let dimj = SDIM[maxlj];
    let dimi = SDIM[maxli];

    // Build transformation matrix
    let trafomat = harmtr(maxl, vec);

    // Transform to diatomic frame: S' = O^T * S * O
    let mut transformed_s = Array2::<Real>::zeros((dimj, dimi));

    if maxl > 0 {
        // tmp = O^T * S
        let mut tmp = Array2::<Real>::zeros((dimj, dimi));
        for i in 0..dimj {
            for j in 0..dimi {
                let mut sum = 0.0;
                for k in 0..dimj {
                    sum += trafomat[[k, i]] * block_overlap[[k, j]];
                }
                tmp[[i, j]] = sum;
            }
        }

        // transformed_s = tmp * O
        for i in 0..dimj {
            for j in 0..dimi {
                let mut sum = 0.0;
                for k in 0..dimi {
                    sum += tmp[[i, k]] * trafomat[[k, j]];
                }
                transformed_s[[i, j]] = sum;
            }
        }
    } else {
        transformed_s[[0, 0]] = block_overlap[[0, 0]];
    }

    // Scale elements in the diatomic frame
    scale_diatomic_frame(&mut transformed_s, ksig, kpi, kdel, maxlj, maxli);

    // Transform back to original frame: S_sc = O * S_sc' * O^T
    block_overlap.fill(0.0);

    if maxl > 0 {
        // tmp = O * transformed_s
        let mut tmp = Array2::<Real>::zeros((dimj, dimi));
        for i in 0..dimj {
            for j in 0..dimi {
                let mut sum = 0.0;
                for k in 0..dimj {
                    sum += trafomat[[i, k]] * transformed_s[[k, j]];
                }
                tmp[[i, j]] = sum;
            }
        }

        // block_overlap = tmp * O^T
        for i in 0..dimj {
            for j in 0..dimi {
                let mut sum = 0.0;
                for k in 0..dimi {
                    sum += tmp[[i, k]] * trafomat[[j, k]];
                }
                block_overlap[[i, j]] = sum;
            }
        }
    } else {
        block_overlap[[0, 0]] = transformed_s[[0, 0]];
    }
}

/// Build spherical harmonics transformation matrix
///
/// The transformation matrix rotates spherical harmonics from the Cartesian
/// frame to the diatomic frame where the z-axis is aligned with vec.
///
/// # Arguments
/// * `maxl` - Maximum angular momentum
/// * `vec` - Displacement vector (j - i)
///
/// # Returns
/// Transformation matrix of size SDIM[maxl] x SDIM[maxl]
fn harmtr(maxl: usize, vec: &[Real; 3]) -> Array2<Real> {
    let dim = SDIM[maxl];
    let mut trafomat = Array2::<Real>::zeros((dim, dim));

    // s functions (1x1): identity
    trafomat[[0, 0]] = 1.0;

    if maxl == 0 {
        return trafomat;
    }

    // Normalize the vector
    let len = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
    let norm_vec = [vec[0] / len, vec[1] / len, vec[2] / len];

    // Prepare spherical coordinates
    let cost = norm_vec[2];
    let (sint, cosp, sinp) = if (cost.abs() - 1.0).abs() < 1e-10 {
        // Vector parallel to z-axis, phi is arbitrary
        (0.0, 1.0, 0.0)
    } else if cost.abs() < 1e-10 {
        // Vector perpendicular to z-axis
        (1.0, norm_vec[0], norm_vec[1])
    } else {
        let sint = (norm_vec[0] * norm_vec[0] + norm_vec[1] * norm_vec[1]).sqrt();
        (sint, norm_vec[0] / sint, norm_vec[1] / sint)
    };

    // p functions (4x4 including s)
    // Adapted to tblite ordering from MSINDO
    // MSINDO: (s, px, py, pz) -> tblite: (s, py, pz, px)
    // Indices: 0=s, 1=py, 2=pz, 3=px in tblite
    //
    // MSINDO indices (2,3,4) -> tblite indices (4,2,3)
    // (2,:)_MSINDO -> (px,:) -> (4,:)_tblite
    // (3,:)_MSINDO -> (py,:) -> (2,:)_tblite
    // (4,:)_MSINDO -> (pz,:) -> (3,:)_tblite
    trafomat[[3, 2]] = sint * cosp; // (px, pz)
    trafomat[[1, 2]] = sint * sinp; // (py, pz)
    trafomat[[2, 2]] = cost; // (pz, pz)
    trafomat[[3, 3]] = cost * cosp; // (px, px)
    trafomat[[1, 3]] = cost * sinp; // (py, px)
    trafomat[[2, 3]] = -sint; // (pz, px)
    trafomat[[3, 1]] = -sinp; // (px, py)
    trafomat[[1, 1]] = cosp; // (py, py)
    trafomat[[2, 1]] = 0.0; // (pz, py)

    if maxl <= 1 {
        return trafomat;
    }

    // d functions (9x9)
    let cos2t = cost * cost - sint * sint;
    let sin2t = 2.0 * sint * cost;
    let cos2p = cosp * cosp - sinp * sinp;
    let sin2p = 2.0 * sinp * cosp;
    let sqrt3 = 3.0_f64.sqrt();

    // Changed from MSINDO ordering (0,-1,1,-2,2) to tblite ordering (-2,-1,0,1,2)
    // d-function indices in tblite (0-based from 4):
    // 4 = dxy (-2), 5 = dyz (-1), 6 = dz2 (0), 7 = dxz (1), 8 = dx2-y2 (2)
    //
    // MSINDO -> tblite mapping:
    // (5,:)_MSINDO -> (dz2,:) -> (7,:)_tblite (index 6 in 0-based from 4 -> actually 6+4=10?)
    // Wait, SDIM[2]=9 means indices 0..8, with s(1), p(3), d(5) = 9 total
    // s: 0, p: 1,2,3, d: 4,5,6,7,8
    //
    // tblite d-ordering: (-2,-1,0,1,2) = (dxy, dyz, dz2, dxz, dx2-y2)
    // Indices: 4=dxy, 5=dyz, 6=dz2, 7=dxz, 8=dx2-y2
    //
    // MSINDO d-ordering: (0,-1,1,-2,2) = (dz2, dyz, dxz, dxy, dx2-y2)
    // MSINDO indices (5,6,7,8,9) in 1-based -> (4,5,6,7,8) in 0-based for d
    //
    // Mapping MSINDO -> tblite:
    // MSINDO(5)=dz2 -> tblite(7)=dz2 (index 6)
    // MSINDO(6)=dxz -> tblite(8)=dxz (index 7)
    // MSINDO(7)=dyz -> tblite(6)=dyz (index 5)
    // MSINDO(8)=dx2-y2 -> tblite(5)=dxy? No wait...
    //
    // Let me re-read the Fortran comments:
    // (5,:)_MSINDO -> (dz2,:) -> (7,:)_tblite
    // (6,:)_MSINDO -> (dxz,:) -> (8,:)_tblite
    // (7,:)_MSINDO -> (dyz,:) -> (6,:)_tblite
    // (8,:)_MSINDO -> (dx2-y2,:) -> (5,:)_tblite
    // (9,:)_MSINDO -> (dxy,:) -> (9,:)_tblite
    //
    // So in 0-based indices (offset by 4 for s+p):
    // MSINDO(4) = dz2 -> tblite index 6 (dz2)
    // MSINDO(5) = dxz -> tblite index 7 (dxz)
    // MSINDO(6) = dyz -> tblite index 5 (dyz)
    // MSINDO(7) = dx2-y2 -> tblite index 4 (dxy)? No, that doesn't match...
    //
    // Wait, the Fortran says (8,:)_MSINDO -> (5,:)_tblite
    // In 1-based: MSINDO(8) -> tblite(5)
    // In 0-based from start: MSINDO(7) -> tblite(4)
    // But tblite(5) in 1-based is dxy (-2), which is index 4 in 0-based
    //
    // Actually reading more carefully:
    // tblite ordering (-2,-1,0,1,2) corresponds to (dxy, dyz, dz2, dxz, dx2-y2)
    // So: 5=dxy, 6=dyz, 7=dz2, 8=dxz, 9=dx2-y2 in 1-based
    //
    // MSINDO ordering (0,-1,1,-2,2) corresponds to (dz2, dyz, dxz, dxy, dx2-y2)
    // So: 5=dz2, 6=dyz, 7=dxz, 8=dxy, 9=dx2-y2 in 1-based
    //
    // Mapping:
    // MSINDO(5)=dz2 -> tblite(7)=dz2
    // MSINDO(6)=dyz -> tblite(6)=dyz
    // MSINDO(7)=dxz -> tblite(8)=dxz
    // MSINDO(8)=dxy -> tblite(5)=dxy
    // MSINDO(9)=dx2-y2 -> tblite(9)=dx2-y2

    // In 0-based indices (offset 4):
    // MSINDO ordering (0,-1,1,-2,2) = (dz2, dyz, dxz, dxy, dx2-y2)
    // tblite ordering (-2,-1,0,1,2) = (dxy, dyz, dz2, dxz, dx2-y2)
    let _msindo_dz2 = 4; // MSINDO dz2 at index 4 (0-based from d start)
    let _msindo_dxz = 5; // MSINDO dxz at index 5
    let _msindo_dyz = 6; // MSINDO dyz at index 6
    let _msindo_dxy = 7; // MSINDO dxy at index 7
    let _msindo_dx2y2 = 8; // MSINDO dx2-y2 at index 8

    let tblite_dxy = 4; // tblite dxy at index 4
    let tblite_dyz = 5; // tblite dyz at index 5
    let tblite_dz2 = 6; // tblite dz2 at index 6
    let tblite_dxz = 7; // tblite dxz at index 7
    let tblite_dx2y2 = 8; // tblite dx2-y2 at index 8

    // Row msindo_dz2 (dz2) -> maps to tblite_dz2
    trafomat[[tblite_dz2, tblite_dz2]] = (3.0 * cost * cost - 1.0) * 0.5;
    trafomat[[tblite_dxz, tblite_dz2]] = sqrt3 * sin2t * cosp * 0.5;
    trafomat[[tblite_dyz, tblite_dz2]] = sqrt3 * sin2t * sinp * 0.5;
    trafomat[[tblite_dx2y2, tblite_dz2]] = sqrt3 * sint * sint * cos2p * 0.5;
    trafomat[[tblite_dxy, tblite_dz2]] = sqrt3 * sint * sint * sin2p * 0.5;

    // Row msindo_dxz (dxz) -> maps to tblite_dxz
    trafomat[[tblite_dz2, tblite_dxz]] = -sqrt3 * sin2t * 0.5;
    trafomat[[tblite_dxz, tblite_dxz]] = cos2t * cosp;
    trafomat[[tblite_dyz, tblite_dxz]] = cos2t * sinp;
    trafomat[[tblite_dx2y2, tblite_dxz]] = sin2t * cos2p * 0.5;
    trafomat[[tblite_dxy, tblite_dxz]] = sin2t * sin2p * 0.5;

    // Row msindo_dyz (dyz) -> maps to tblite_dyz
    trafomat[[tblite_dz2, tblite_dyz]] = 0.0;
    trafomat[[tblite_dxz, tblite_dyz]] = -cost * sinp;
    trafomat[[tblite_dyz, tblite_dyz]] = cost * cosp;
    trafomat[[tblite_dx2y2, tblite_dyz]] = -sint * sin2p;
    trafomat[[tblite_dxy, tblite_dyz]] = sint * cos2p;

    // Row msindo_dxy (dxy) -> maps to tblite_dxy
    trafomat[[tblite_dz2, tblite_dxy]] = sqrt3 * sint * sint * 0.5;
    trafomat[[tblite_dxz, tblite_dxy]] = -sin2t * cosp * 0.5;
    trafomat[[tblite_dyz, tblite_dxy]] = -sin2t * sinp * 0.5;
    trafomat[[tblite_dx2y2, tblite_dxy]] = (1.0 + cost * cost) * cos2p * 0.5;
    trafomat[[tblite_dxy, tblite_dxy]] = (1.0 + cost * cost) * sin2p * 0.5;

    // Row msindo_dx2y2 (dx2-y2) -> maps to tblite_dx2y2
    trafomat[[tblite_dz2, tblite_dx2y2]] = 0.0;
    trafomat[[tblite_dxz, tblite_dx2y2]] = sint * sinp;
    trafomat[[tblite_dyz, tblite_dx2y2]] = -sint * cosp;
    trafomat[[tblite_dx2y2, tblite_dx2y2]] = -cost * sin2p;
    trafomat[[tblite_dxy, tblite_dx2y2]] = cost * cos2p;

    if maxl <= 2 {
        return trafomat;
    }

    // f functions (16x16): identity (no transformation)
    for i in 10..16 {
        trafomat[[i, i]] = 1.0;
    }

    if maxl <= 3 {
        return trafomat;
    }

    // g functions (25x25): identity (no transformation)
    for i in 17..25 {
        trafomat[[i, i]] = 1.0;
    }

    trafomat
}

/// Scale elements in the diatomic frame
///
/// Applies angular-momentum dependent scaling to the overlap matrix
/// in the diatomic frame where the z-axis is along the bond.
///
/// # Arguments
/// * `diat_mat` - Matrix in diatomic frame (modified in place)
/// * `ksig` - Scaling factor for sigma interactions
/// * `kpi` - Scaling factor for pi interactions
/// * `kdel` - Scaling factor for delta interactions
/// * `maxlj` - Maximum angular momentum of atom j
/// * `maxli` - Maximum angular momentum of atom i
fn scale_diatomic_frame(
    diat_mat: &mut Array2<Real>,
    ksig: Real,
    kpi: Real,
    kdel: Real,
    maxlj: usize,
    maxli: usize,
) {
    // Sigma bond s <-> s (index 0,0)
    diat_mat[[0, 0]] *= ksig;

    // Sigma bond pz <-> s (index 2,0)
    if maxlj > 0 {
        diat_mat[[2, 0]] *= ksig;
    }

    // Sigma bond s <-> pz (index 0,2)
    if maxli > 0 {
        diat_mat[[0, 2]] *= ksig;
    }

    // p-p interactions
    if maxlj > 0 && maxli > 0 {
        // Sigma bond pz <-> pz (index 2,2)
        diat_mat[[2, 2]] *= ksig;
        // Pi bond px <-> px (index 3,3)
        diat_mat[[3, 3]] *= kpi;
        // Pi bond py <-> py (index 1,1)
        diat_mat[[1, 1]] *= kpi;

        // d-p interactions
        if maxlj > 1 {
            // Sigma bond dz2 <-> pz (index 6,2)
            diat_mat[[6, 2]] *= ksig;
            // Pi bond dxz <-> px (index 7,3)
            diat_mat[[7, 3]] *= kpi;
            // Pi bond dyz <-> py (index 5,1)
            diat_mat[[5, 1]] *= kpi;
        }

        if maxli > 1 {
            // Sigma bond pz <-> dz2 (index 2,6)
            diat_mat[[2, 6]] *= ksig;
            // Pi bond px <-> dxz (index 3,7)
            diat_mat[[3, 7]] *= kpi;
            // Pi bond py <-> dyz (index 1,5)
            diat_mat[[1, 5]] *= kpi;
        }
    }

    // d-s interactions
    if maxlj > 1 {
        // Sigma bond dz2 <-> s (index 6,0)
        diat_mat[[6, 0]] *= ksig;
    }
    if maxli > 1 {
        // Sigma bond s <-> dz2 (index 0,6)
        diat_mat[[0, 6]] *= ksig;
    }

    // d-d interactions
    if maxlj > 1 && maxli > 1 {
        // Sigma bond dz2 <-> dz2 (index 6,6)
        diat_mat[[6, 6]] *= ksig;
        // Pi bond dxz <-> dxz (index 7,7)
        diat_mat[[7, 7]] *= kpi;
        // Pi bond dyz <-> dyz (index 5,5)
        diat_mat[[5, 5]] *= kpi;
        // Delta bond dx2-y2 <-> dx2-y2 (index 8,8)
        diat_mat[[8, 8]] *= kdel;
        // Delta bond dxy <-> dxy (index 4,4)
        diat_mat[[4, 4]] *= kdel;
    }

    // f- and g-functions remain unscaled
}

/// Derivative of the harmonic transformation matrix w.r.t. Cartesian directions
///
/// Computes both the transformation matrix and its analytical derivative
/// for each of the 3 Cartesian directions.
///
/// # Arguments
/// * `maxl` - Maximum angular momentum
/// * `vec` - Displacement vector (j - i) in Cartesian coordinates
/// * `trafomat` - Output: transformation matrix of shape [3, dim, dim]
/// * `dtrafomat` - Output: derivative of transformation matrix w.r.t. each Cartesian direction [3, dim, dim]
fn d_harmtr(
    maxl: usize,
    vec: &[Real; 3],
    trafomat: &mut Array1<Real>,
    dtrafomat: &mut Array1<Real>,
) {
    // Both arrays are pre-allocated with shape [3, SDIM[maxl], SDIM[maxl]]
    // We use 2D arrays with flat index: [ic * dim * dim + i * dim + j]
    let dim = SDIM[maxl];
    let eps = 1e-10_f64;

    // Helper to zero a 3D-slice [ic, i, j] -> flat [ic*dim*dim + i*dim + j]
    let zero_slice = |t: &mut Array1<Real>| {
        t.fill(0.0);
    };
    zero_slice(trafomat);
    zero_slice(dtrafomat);

    // s functions (1x1): constant = 1
    for ic in 0..3 {
        trafomat[[ic * dim * dim + 0 * dim + 0]] = 1.0;
        dtrafomat[[ic * dim * dim + 0 * dim + 0]] = 0.0;
    }

    if maxl == 0 {
        return;
    }

    // Normalize the vector
    let len = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
    let norm_vec = [vec[0] / len, vec[1] / len, vec[2] / len];

    // Prepare spherical coordinates
    let cost = norm_vec[2];
    let (sint, cosp, sinp, cospy, sinpy) = if (cost - 1.0).abs() < eps {
        // vec parallel to z-axis: phi is arbitrary
        let cospy = if maxl <= 1 { 0.0 } else { 1.0_f64 };
        let sinpy = if maxl <= 1 { -1.0 } else { 0.0_f64 };
        (0.0, 1.0, 0.0, cospy, sinpy)
    } else if cost.abs() < eps {
        // vec perpendicular to z-axis
        (1.0, norm_vec[0], norm_vec[1], norm_vec[0], norm_vec[1])
    } else {
        let sint = (norm_vec[0] * norm_vec[0] + norm_vec[1] * norm_vec[1]).sqrt();
        (
            sint,
            norm_vec[0] / sint,
            norm_vec[1] / sint,
            norm_vec[0] / sint,
            norm_vec[1] / sint,
        )
    };

    // Derivatives of spherical coordinates w.r.t. Cartesian components
    let sqv = (vec[0] * vec[0] + vec[2] * vec[2]).sqrt();
    let dpdx = if sqv > eps { -sinp / sqv } else { 0.0 };
    let dpdy = if sqv > eps { cospy / sqv } else { 0.0 };
    let dtdx = cost * cosp / len;
    let dtdy = cost * sinpy / len;
    let dtdz = -sint / len;

    // p functions (4x4): ic=0 (x-dir), ic=1 (y-dir), ic=2 (z-dir same as x)
    // tblite ordering: 0=s, 1=py, 2=pz, 3=px
    // MSINDO: (2,:)=px -> (4,:)=tblite, (3,:)=py -> (2,:)=tblite, (4,:)=pz -> (3,:)=tblite
    // x-direction (ic=0): uses cosp, sinp
    {
        let base = 0 * dim * dim;
        trafomat[[base + 3 * dim + 2]] = sint * cosp; // (px, pz)
        trafomat[[base + 1 * dim + 2]] = sint * sinp; // (py, pz)
        trafomat[[base + 2 * dim + 2]] = cost; // (pz, pz)
        trafomat[[base + 3 * dim + 3]] = cost * cosp; // (px, px)
        trafomat[[base + 1 * dim + 3]] = cost * sinp; // (py, px)
        trafomat[[base + 2 * dim + 3]] = -sint; // (pz, px)
        trafomat[[base + 3 * dim + 1]] = -sinp; // (px, py)
        trafomat[[base + 1 * dim + 1]] = cosp; // (py, py)
        trafomat[[base + 2 * dim + 1]] = 0.0; // (pz, py)
    }
    // y-direction (ic=1): uses cospy, sinpy
    {
        let base = 1 * dim * dim;
        trafomat[[base + 3 * dim + 2]] = sint * cospy; // (px, pz)
        trafomat[[base + 1 * dim + 2]] = sint * sinpy; // (py, pz)
        trafomat[[base + 2 * dim + 2]] = cost; // (pz, pz)
        trafomat[[base + 3 * dim + 3]] = cost * cospy; // (px, px)
        trafomat[[base + 1 * dim + 3]] = cost * sinpy; // (py, px)
        trafomat[[base + 2 * dim + 3]] = -sint; // (pz, px)
        trafomat[[base + 3 * dim + 1]] = -sinpy; // (px, py)
        trafomat[[base + 1 * dim + 1]] = cospy; // (py, py)
        trafomat[[base + 2 * dim + 1]] = 0.0; // (pz, py)
    }
    // z-direction (ic=2): same as x
    {
        let base = 2 * dim * dim;
        for i in 0..4 {
            for j in 0..4 {
                trafomat[[base + i * dim + j]] = trafomat[[0 * dim * dim + i * dim + j]];
            }
        }
    }

    // Derivatives of trafomat w.r.t. theta (ic=0,2 use cosp/sinp; ic=1 uses cospy/sinpy)
    let mut trafomat_dt = Array2::<Real>::zeros((dim, dim));
    let mut trafomat_dty = Array2::<Real>::zeros((dim, dim));
    let mut trafomat_dp = Array2::<Real>::zeros((dim, dim));
    let mut trafomat_dpy = Array2::<Real>::zeros((dim, dim));

    // theta derivatives (x- or z-direction): d/dtheta
    {
        // x-direction (uses cosp, sinp)
        trafomat_dt[[3, 2]] = cost * cosp;
        trafomat_dt[[1, 2]] = cost * sinp;
        trafomat_dt[[2, 2]] = -sint;
        trafomat_dt[[3, 3]] = -sint * cosp;
        trafomat_dt[[1, 3]] = -sint * sinp;
        trafomat_dt[[2, 3]] = -cost;
        trafomat_dt[[3, 1]] = 0.0;
        trafomat_dt[[1, 1]] = 0.0;
        trafomat_dt[[2, 1]] = 0.0;
    }
    {
        // y-direction (uses cospy, sinpy)
        trafomat_dty[[3, 2]] = cost * cospy;
        trafomat_dty[[1, 2]] = cost * sinpy;
        trafomat_dty[[2, 2]] = -sint;
        trafomat_dty[[3, 3]] = -sint * cospy;
        trafomat_dty[[1, 3]] = -sint * sinpy;
        trafomat_dty[[2, 3]] = -cost;
        trafomat_dty[[3, 1]] = 0.0;
        trafomat_dty[[1, 1]] = 0.0;
        trafomat_dty[[2, 1]] = 0.0;
    }

    // phi derivatives (x- or z-direction): d/dphi
    {
        // x-direction (uses cosp, sinp)
        trafomat_dp[[3, 2]] = -sint * sinp;
        trafomat_dp[[1, 2]] = sint * cosp;
        trafomat_dp[[2, 2]] = 0.0;
        trafomat_dp[[3, 3]] = -cost * sinp;
        trafomat_dp[[1, 3]] = cost * cosp;
        trafomat_dp[[2, 3]] = 0.0;
        trafomat_dp[[3, 1]] = -cosp;
        trafomat_dp[[1, 1]] = -sinp;
        trafomat_dp[[2, 1]] = 0.0;
    }
    {
        // y-direction (uses cospy, sinpy)
        trafomat_dpy[[3, 2]] = -sint * sinpy;
        trafomat_dpy[[1, 2]] = sint * cospy;
        trafomat_dpy[[2, 2]] = 0.0;
        trafomat_dpy[[3, 3]] = -cost * sinpy;
        trafomat_dpy[[1, 3]] = cost * cospy;
        trafomat_dpy[[2, 3]] = 0.0;
        trafomat_dpy[[3, 1]] = -cospy;
        trafomat_dpy[[1, 1]] = -sinpy;
        trafomat_dpy[[2, 1]] = 0.0;
    }

    if maxl <= 1 {
        // dtrafomat[ic, 0:4, 0:4] = dpdx * trafomat_dp + dtdx * trafomat_dt (ic=0, x)
        // dtrafomat[ic, 0:4, 0:4] = dpdy * trafomat_dpy + dtdy * trafomat_dty (ic=1, y)
        // dtrafomat[ic, 0:4, 0:4] = dtdz * trafomat_dt (ic=2, z)
        for i in 0..4 {
            for j in 0..4 {
                let base0 = 0 * dim * dim + i * dim + j;
                let base1 = 1 * dim * dim + i * dim + j;
                let base2 = 2 * dim * dim + i * dim + j;
                dtrafomat[[base0]] = dpdx * trafomat_dp[[i, j]] + dtdx * trafomat_dt[[i, j]];
                dtrafomat[[base1]] = dpdy * trafomat_dpy[[i, j]] + dtdy * trafomat_dty[[i, j]];
                dtrafomat[[base2]] = dtdz * trafomat_dt[[i, j]];
            }
        }
        return;
    }

    // d functions (9x9): add d-function blocks and derivatives
    let sqrt3 = 3.0_f64.sqrt();
    let cos2t = cost * cost - sint * sint;
    let sin2t = 2.0 * sint * cost;
    let cos2p = cosp * cosp - sinp * sinp;
    let sin2p = 2.0 * sinp * cosp;
    let cos2py = cospy * cospy - sinpy * sinpy;
    let sin2py = 2.0 * sinpy * cospy;

    let dcos2t = -2.0 * sin2t;
    let dsin2t = 2.0 * cos2t;
    let dcos2p = -2.0 * sin2p;
    let dsin2p = 2.0 * cos2p;
    let dcos2py = -2.0 * sin2py;
    let dsin2py = 2.0 * cos2py;

    // tblite d-ordering: (-2,-1,0,1,2) = (dxy, dyz, dz2, dxz, dx2-y2)
    // indices 4,5,6,7,8 in 0-based
    // tblite_dxy=4, tblite_dyz=5, tblite_dz2=6, tblite_dxz=7, tblite_dx2y2=8
    let tblite_dz2 = 6;
    let tblite_dxz = 7;
    let tblite_dyz = 5;
    let tblite_dxy = 4;
    let tblite_dx2y2 = 8;

    // x-direction (ic=0): uses cosp, sinp
    {
        let base = 0 * dim * dim;
        // MSINDO dz2 -> tblite dz2
        trafomat[[base + tblite_dz2 * dim + tblite_dz2]] = (3.0 * cost * cost - 1.0) * 0.5;
        trafomat[[base + tblite_dxz * dim + tblite_dz2]] = sqrt3 * sin2t * cosp * 0.5;
        trafomat[[base + tblite_dyz * dim + tblite_dz2]] = sqrt3 * sin2t * sinp * 0.5;
        trafomat[[base + tblite_dx2y2 * dim + tblite_dz2]] = sqrt3 * sint * sint * cos2p * 0.5;
        trafomat[[base + tblite_dxy * dim + tblite_dz2]] = sqrt3 * sint * sint * sin2p * 0.5;
        trafomat[[base + tblite_dz2 * dim + tblite_dxz]] = -sqrt3 * sin2t * 0.5;
        trafomat[[base + tblite_dxz * dim + tblite_dxz]] = cos2t * cosp;
        trafomat[[base + tblite_dyz * dim + tblite_dxz]] = cos2t * sinp;
        trafomat[[base + tblite_dx2y2 * dim + tblite_dxz]] = sin2t * cos2p * 0.5;
        trafomat[[base + tblite_dxy * dim + tblite_dxz]] = sin2t * sin2p * 0.5;
        trafomat[[base + tblite_dz2 * dim + tblite_dyz]] = 0.0;
        trafomat[[base + tblite_dxz * dim + tblite_dyz]] = -cost * sinp;
        trafomat[[base + tblite_dyz * dim + tblite_dyz]] = cost * cosp;
        trafomat[[base + tblite_dx2y2 * dim + tblite_dyz]] = -sint * sin2p;
        trafomat[[base + tblite_dxy * dim + tblite_dyz]] = sint * cos2p;
        trafomat[[base + tblite_dz2 * dim + tblite_dx2y2]] = sqrt3 * sint * sint * 0.5;
        trafomat[[base + tblite_dxz * dim + tblite_dx2y2]] = -sin2t * cosp * 0.5;
        trafomat[[base + tblite_dyz * dim + tblite_dx2y2]] = -sin2t * sinp * 0.5;
        trafomat[[base + tblite_dx2y2 * dim + tblite_dx2y2]] = (1.0 + cost * cost) * cos2p * 0.5;
        trafomat[[base + tblite_dxy * dim + tblite_dx2y2]] = (1.0 + cost * cost) * sin2p * 0.5;
        trafomat[[base + tblite_dz2 * dim + tblite_dxy]] = 0.0;
        trafomat[[base + tblite_dxz * dim + tblite_dxy]] = sint * sinp;
        trafomat[[base + tblite_dyz * dim + tblite_dxy]] = -sint * cosp;
        trafomat[[base + tblite_dx2y2 * dim + tblite_dxy]] = -cost * sin2p;
        trafomat[[base + tblite_dxy * dim + tblite_dxy]] = cost * cos2p;
    }
    // y-direction (ic=1): uses cospy, sinpy
    {
        let base = 1 * dim * dim;
        trafomat[[base + tblite_dz2 * dim + tblite_dz2]] = (3.0 * cost * cost - 1.0) * 0.5;
        trafomat[[base + tblite_dxz * dim + tblite_dz2]] = sqrt3 * sin2t * cospy * 0.5;
        trafomat[[base + tblite_dyz * dim + tblite_dz2]] = sqrt3 * sin2t * sinpy * 0.5;
        trafomat[[base + tblite_dx2y2 * dim + tblite_dz2]] = sqrt3 * sint * sint * cos2py * 0.5;
        trafomat[[base + tblite_dxy * dim + tblite_dz2]] = sqrt3 * sint * sint * sin2py * 0.5;
        trafomat[[base + tblite_dz2 * dim + tblite_dxz]] = -sqrt3 * sin2t * 0.5;
        trafomat[[base + tblite_dxz * dim + tblite_dxz]] = cos2t * cospy;
        trafomat[[base + tblite_dyz * dim + tblite_dxz]] = cos2t * sinpy;
        trafomat[[base + tblite_dx2y2 * dim + tblite_dxz]] = sin2t * cos2py * 0.5;
        trafomat[[base + tblite_dxy * dim + tblite_dxz]] = sin2t * sin2py * 0.5;
        trafomat[[base + tblite_dz2 * dim + tblite_dyz]] = 0.0;
        trafomat[[base + tblite_dxz * dim + tblite_dyz]] = -cost * sinpy;
        trafomat[[base + tblite_dyz * dim + tblite_dyz]] = cost * cospy;
        trafomat[[base + tblite_dx2y2 * dim + tblite_dyz]] = -sint * sin2py;
        trafomat[[base + tblite_dxy * dim + tblite_dyz]] = sint * cos2py;
        trafomat[[base + tblite_dz2 * dim + tblite_dx2y2]] = sqrt3 * sint * sint * 0.5;
        trafomat[[base + tblite_dxz * dim + tblite_dx2y2]] = -sin2t * cospy * 0.5;
        trafomat[[base + tblite_dyz * dim + tblite_dx2y2]] = -sin2t * sinpy * 0.5;
        trafomat[[base + tblite_dx2y2 * dim + tblite_dx2y2]] = (1.0 + cost * cost) * cos2py * 0.5;
        trafomat[[base + tblite_dxy * dim + tblite_dx2y2]] = (1.0 + cost * cost) * sin2py * 0.5;
        trafomat[[base + tblite_dz2 * dim + tblite_dxy]] = 0.0;
        trafomat[[base + tblite_dxz * dim + tblite_dxy]] = sint * sinpy;
        trafomat[[base + tblite_dyz * dim + tblite_dxy]] = -sint * cospy;
        trafomat[[base + tblite_dx2y2 * dim + tblite_dxy]] = -cost * sin2py;
        trafomat[[base + tblite_dxy * dim + tblite_dxy]] = cost * cos2py;
    }
    // z-direction (ic=2): same as x
    {
        let base = 2 * dim * dim;
        for i in 0..9 {
            for j in 0..9 {
                trafomat[[base + i * dim + j]] = trafomat[[0 * dim * dim + i * dim + j]];
            }
        }
    }

    // Derivatives w.r.t. theta (x- or z-direction)
    {
        // x-direction uses cosp, sinp
        trafomat_dt[[tblite_dz2, tblite_dz2]] = -3.0 * sin2t * 0.5;
        trafomat_dt[[tblite_dxz, tblite_dz2]] = sqrt3 * dsin2t * cosp * 0.5;
        trafomat_dt[[tblite_dyz, tblite_dz2]] = sqrt3 * dsin2t * sinp * 0.5;
        trafomat_dt[[tblite_dx2y2, tblite_dz2]] = sqrt3 * sin2t * cos2p * 0.5;
        trafomat_dt[[tblite_dxy, tblite_dz2]] = sqrt3 * sin2t * sin2p * 0.5;
        trafomat_dt[[tblite_dz2, tblite_dxz]] = -sqrt3 * dsin2t * 0.5;
        trafomat_dt[[tblite_dxz, tblite_dxz]] = dcos2t * cosp;
        trafomat_dt[[tblite_dyz, tblite_dxz]] = dcos2t * sinp;
        trafomat_dt[[tblite_dx2y2, tblite_dxz]] = dsin2t * cos2p * 0.5;
        trafomat_dt[[tblite_dxy, tblite_dxz]] = dsin2t * sin2p * 0.5;
        trafomat_dt[[tblite_dz2, tblite_dyz]] = 0.0;
        trafomat_dt[[tblite_dxz, tblite_dyz]] = sint * sinp;
        trafomat_dt[[tblite_dyz, tblite_dyz]] = -sint * cosp;
        trafomat_dt[[tblite_dx2y2, tblite_dyz]] = -cost * sin2p;
        trafomat_dt[[tblite_dxy, tblite_dyz]] = cost * cos2p;
        trafomat_dt[[tblite_dz2, tblite_dx2y2]] = sqrt3 * sin2t * 0.5;
        trafomat_dt[[tblite_dxz, tblite_dx2y2]] = -dsin2t * cosp * 0.5;
        trafomat_dt[[tblite_dyz, tblite_dx2y2]] = -dsin2t * sinp * 0.5;
        trafomat_dt[[tblite_dx2y2, tblite_dx2y2]] = -sin2t * cos2p * 0.5;
        trafomat_dt[[tblite_dxy, tblite_dx2y2]] = -sin2t * sin2p * 0.5;
        trafomat_dt[[tblite_dz2, tblite_dxy]] = 0.0;
        trafomat_dt[[tblite_dxz, tblite_dxy]] = cost * sinp;
        trafomat_dt[[tblite_dyz, tblite_dxy]] = -cost * cosp;
        trafomat_dt[[tblite_dx2y2, tblite_dxy]] = sint * sin2p;
        trafomat_dt[[tblite_dxy, tblite_dxy]] = -sint * cos2p;
    }
    {
        // y-direction uses cospy, sinpy
        trafomat_dty[[tblite_dz2, tblite_dz2]] = -3.0 * sin2t * 0.5;
        trafomat_dty[[tblite_dxz, tblite_dz2]] = sqrt3 * dsin2t * cospy * 0.5;
        trafomat_dty[[tblite_dyz, tblite_dz2]] = sqrt3 * dsin2t * sinpy * 0.5;
        trafomat_dty[[tblite_dx2y2, tblite_dz2]] = sqrt3 * sin2t * cos2py * 0.5;
        trafomat_dty[[tblite_dxy, tblite_dz2]] = sqrt3 * sin2t * sin2py * 0.5;
        trafomat_dty[[tblite_dz2, tblite_dxz]] = -sqrt3 * dsin2t * 0.5;
        trafomat_dty[[tblite_dxz, tblite_dxz]] = dcos2t * cospy;
        trafomat_dty[[tblite_dyz, tblite_dxz]] = dcos2t * sinpy;
        trafomat_dty[[tblite_dx2y2, tblite_dxz]] = dsin2t * cos2py * 0.5;
        trafomat_dty[[tblite_dxy, tblite_dxz]] = dsin2t * sin2py * 0.5;
        trafomat_dty[[tblite_dz2, tblite_dyz]] = 0.0;
        trafomat_dty[[tblite_dxz, tblite_dyz]] = sint * sinpy;
        trafomat_dty[[tblite_dyz, tblite_dyz]] = -sint * cospy;
        trafomat_dty[[tblite_dx2y2, tblite_dyz]] = -cost * sin2py;
        trafomat_dty[[tblite_dxy, tblite_dyz]] = cost * cos2py;
        trafomat_dty[[tblite_dz2, tblite_dx2y2]] = sqrt3 * sin2t * 0.5;
        trafomat_dty[[tblite_dxz, tblite_dx2y2]] = -dsin2t * cospy * 0.5;
        trafomat_dty[[tblite_dyz, tblite_dx2y2]] = -dsin2t * sinpy * 0.5;
        trafomat_dty[[tblite_dx2y2, tblite_dx2y2]] = -sin2t * cos2py * 0.5;
        trafomat_dty[[tblite_dxy, tblite_dx2y2]] = -sin2t * sin2py * 0.5;
        trafomat_dty[[tblite_dz2, tblite_dxy]] = 0.0;
        trafomat_dty[[tblite_dxz, tblite_dxy]] = cost * sinpy;
        trafomat_dty[[tblite_dyz, tblite_dxy]] = -cost * cospy;
        trafomat_dty[[tblite_dx2y2, tblite_dxy]] = sint * sin2py;
        trafomat_dty[[tblite_dxy, tblite_dxy]] = -sint * cos2py;
    }

    // Derivatives w.r.t. phi (x- or z-direction)
    {
        // x-direction uses cosp, sinp
        trafomat_dp[[tblite_dz2, tblite_dz2]] = 0.0;
        trafomat_dp[[tblite_dxz, tblite_dz2]] = -sqrt3 * sin2t * sinp * 0.5;
        trafomat_dp[[tblite_dyz, tblite_dz2]] = sqrt3 * sin2t * cosp * 0.5;
        trafomat_dp[[tblite_dx2y2, tblite_dz2]] = sqrt3 * sint * sint * dcos2p * 0.5;
        trafomat_dp[[tblite_dxy, tblite_dz2]] = sqrt3 * sint * sint * dsin2p * 0.5;
        trafomat_dp[[tblite_dz2, tblite_dxz]] = 0.0;
        trafomat_dp[[tblite_dxz, tblite_dxz]] = -cos2t * sinp;
        trafomat_dp[[tblite_dyz, tblite_dxz]] = cos2t * cosp;
        trafomat_dp[[tblite_dx2y2, tblite_dxz]] = sin2t * dcos2p * 0.5;
        trafomat_dp[[tblite_dxy, tblite_dxz]] = sin2t * dsin2p * 0.5;
        trafomat_dp[[tblite_dz2, tblite_dyz]] = 0.0;
        trafomat_dp[[tblite_dxz, tblite_dyz]] = -cost * cosp;
        trafomat_dp[[tblite_dyz, tblite_dyz]] = -cost * sinp;
        trafomat_dp[[tblite_dx2y2, tblite_dyz]] = -sint * dsin2p;
        trafomat_dp[[tblite_dxy, tblite_dyz]] = sint * dcos2p;
        trafomat_dp[[tblite_dz2, tblite_dx2y2]] = 0.0;
        trafomat_dp[[tblite_dxz, tblite_dx2y2]] = sin2t * sinp * 0.5;
        trafomat_dp[[tblite_dyz, tblite_dx2y2]] = -sin2t * cosp * 0.5;
        trafomat_dp[[tblite_dx2y2, tblite_dx2y2]] = (1.0 + cost * cost) * dcos2p * 0.5;
        trafomat_dp[[tblite_dxy, tblite_dx2y2]] = (1.0 + cost * cost) * dsin2p * 0.5;
        trafomat_dp[[tblite_dz2, tblite_dxy]] = 0.0;
        trafomat_dp[[tblite_dxz, tblite_dxy]] = sint * cosp;
        trafomat_dp[[tblite_dyz, tblite_dxy]] = sint * sinp;
        trafomat_dp[[tblite_dx2y2, tblite_dxy]] = -cost * dsin2p;
        trafomat_dp[[tblite_dxy, tblite_dxy]] = cost * dcos2p;
    }
    {
        // y-direction uses cospy, sinpy
        trafomat_dpy[[tblite_dz2, tblite_dz2]] = 0.0;
        trafomat_dpy[[tblite_dxz, tblite_dz2]] = -sqrt3 * sin2t * sinpy * 0.5;
        trafomat_dpy[[tblite_dyz, tblite_dz2]] = sqrt3 * sin2t * cospy * 0.5;
        trafomat_dpy[[tblite_dx2y2, tblite_dz2]] = sqrt3 * sint * sint * dcos2py * 0.5;
        trafomat_dpy[[tblite_dxy, tblite_dz2]] = sqrt3 * sint * sint * dsin2py * 0.5;
        trafomat_dpy[[tblite_dz2, tblite_dxz]] = 0.0;
        trafomat_dpy[[tblite_dxz, tblite_dxz]] = -cos2t * sinpy;
        trafomat_dpy[[tblite_dyz, tblite_dxz]] = cos2t * cospy;
        trafomat_dpy[[tblite_dx2y2, tblite_dxz]] = sin2t * dcos2py * 0.5;
        trafomat_dpy[[tblite_dxy, tblite_dxz]] = sin2t * dsin2py * 0.5;
        trafomat_dpy[[tblite_dz2, tblite_dyz]] = 0.0;
        trafomat_dpy[[tblite_dxz, tblite_dyz]] = -cost * cospy;
        trafomat_dpy[[tblite_dyz, tblite_dyz]] = -cost * sinpy;
        trafomat_dpy[[tblite_dx2y2, tblite_dyz]] = -sint * dsin2py;
        trafomat_dpy[[tblite_dxy, tblite_dyz]] = sint * dcos2py;
        trafomat_dpy[[tblite_dz2, tblite_dx2y2]] = 0.0;
        trafomat_dpy[[tblite_dxz, tblite_dx2y2]] = sin2t * sinpy * 0.5;
        trafomat_dpy[[tblite_dyz, tblite_dx2y2]] = -sin2t * cospy * 0.5;
        trafomat_dpy[[tblite_dx2y2, tblite_dx2y2]] = (1.0 + cost * cost) * dcos2py * 0.5;
        trafomat_dpy[[tblite_dxy, tblite_dx2y2]] = (1.0 + cost * cost) * dsin2py * 0.5;
        trafomat_dpy[[tblite_dz2, tblite_dxy]] = 0.0;
        trafomat_dpy[[tblite_dxz, tblite_dxy]] = sint * cospy;
        trafomat_dpy[[tblite_dyz, tblite_dxy]] = sint * sinpy;
        trafomat_dpy[[tblite_dx2y2, tblite_dxy]] = -cost * dsin2py;
        trafomat_dpy[[tblite_dxy, tblite_dxy]] = cost * dcos2py;
    }

    if maxl <= 2 {
        for i in 0..9 {
            for j in 0..9 {
                let b0 = 0 * dim * dim + i * dim + j;
                let b1 = 1 * dim * dim + i * dim + j;
                let b2 = 2 * dim * dim + i * dim + j;
                dtrafomat[[b0]] = dpdx * trafomat_dp[[i, j]] + dtdx * trafomat_dt[[i, j]];
                dtrafomat[[b1]] = dpdy * trafomat_dpy[[i, j]] + dtdy * trafomat_dty[[i, j]];
                dtrafomat[[b2]] = dtdz * trafomat_dt[[i, j]];
            }
        }
        return;
    }

    // f functions (16x16): identity, no transformation
    for ic in 0..3 {
        for m in 10..16 {
            trafomat[[ic * dim * dim + m * dim + m]] = 1.0;
        }
    }
    if maxl <= 3 {
        // For f, derivatives are zero (no transformation), but we still need to set
        // dtrafomat entries based on the chain rule.
        // Since trafomat_dp/dt are all zero for f-indices (not set above),
        // and the identity transformation has zero derivative w.r.t. anything,
        // dtrafomat entries remain 0.
        // But we need to apply chain rule: dtrafomat = dp * d(trafomat)/d(phi) + dt * d(trafomat)/d(theta)
        // For identity: d(trafomat)/d(phi) = 0, d(trafomat)/d(theta) = 0
        // So dtrafomat entries for f-indices stay 0.
        // However, the Fortran code applies the chain rule to the identity block too,
        // and since d(trafomat)/d(phi)=0 and d(trafomat)/d(theta)=0 for f,
        // dtrafomat for f is 0. We already have dtrafomat zeroed, so nothing to do.
        for ic in 0..3 {
            for i in 10..16 {
                for j in 10..16 {
                    let base = ic * dim * dim + i * dim + j;
                    // Identity: derivative w.r.t. spherical coords is 0
                    // dt = 0, dp = 0 for these indices
                    // But the Fortran code applies the chain rule with dpdx, dtdx etc.
                    // to the (zero) derivative of the identity block.
                    // So dtrafomat stays 0. Already zeroed.
                    let _ = base; // silence unused warning
                }
            }
        }
        return;
    }

    // g functions (25x25): identity, no transformation
    for ic in 0..3 {
        for m in 16..25 {
            trafomat[[ic * dim * dim + m * dim + m]] = 1.0;
        }
    }
    // g derivatives are zero (identity block), already zeroed
}

/// Gradient of diatomic frame scaled overlap transformation
///
/// Computes both the transformed overlap and its derivative w.r.t.
/// Cartesian displacement of the two atoms.
///
/// Reference: tblite/src/tblite/integral/diat_trafo.f90
///
/// # Arguments
/// * `block_overlap` - Diatomic block of CGTO overlap to be transformed (+ scaled) [n, m]
/// * `block_doverlap` - Derivative of diatomic block of CGTO overlap [3, n, m]
/// * `vec` - Displacement vector between atoms (j - i) in Cartesian coordinates
/// * `ksig` - Scaling factor for sigma interactions
/// * `kpi` - Scaling factor for pi interactions
/// * `kdel` - Scaling factor for delta interactions
/// * `nsh_j` - Number of shells on atom j (highest angular momentum + 1)
/// * `nsh_i` - Number of shells on atom i (highest angular momentum + 1)
pub fn diat_trafo_grad(
    block_overlap: &mut Array2<Real>,
    block_doverlap: &mut Array3<Real>,
    vec: &[Real; 3],
    ksig: Real,
    kpi: Real,
    kdel: Real,
    nsh_j: usize,
    nsh_i: usize,
) {
    let maxlj = nsh_j.saturating_sub(1);
    let maxli = nsh_i.saturating_sub(1);
    let maxl = max(maxlj, maxli);

    let dimj = SDIM[maxlj];
    let dimi = SDIM[maxli];
    let dim = SDIM[maxl];

    // Allocate temporaries
    // trafomat and dtrafomat: [3, dim, dim] flattened as [3*dim*dim]
    let mut trafomat = Array1::<Real>::zeros(3 * dim * dim);
    let mut dtrafomat = Array1::<Real>::zeros(3 * dim * dim);
    let mut interm_oso = Array2::zeros((dimj, dimi));
    // [3, dimj, dimi] flattened as [3*dimj*dimi]
    let mut interm_doso = Array1::<Real>::zeros(3 * dimj * dimi);
    let mut interm_osdo = Array1::<Real>::zeros(3 * dimj * dimi);
    let mut interm_odso = Array1::<Real>::zeros(3 * dimj * dimi);
    let mut tmp = Array2::zeros((dimj, dimi));

    // 1. Setup transformation matrix and its derivative
    d_harmtr(maxl, vec, &mut trafomat, &mut dtrafomat);

    // Helper: extract [ic, i, j] from flat [3*dim*dim] array
    let tmat = |ic: usize, i: usize, j: usize| -> Real { trafomat[[ic * dim * dim + i * dim + j]] };
    let dtmat =
        |ic: usize, i: usize, j: usize| -> Real { dtrafomat[[ic * dim * dim + i * dim + j]] };
    // Helper: extract [ic, i, j] from flat [3*dimj*dimi] array
    let t_interm = |interm: &Array1<Real>, ic: usize, i: usize, j: usize| -> Real {
        interm[[ic * dimj * dimi + i * dimi + j]]
    };
    // Helper: set [ic, i, j] in flat [3*dimj*dimi] array
    let set_interm = |interm: &mut Array1<Real>, ic: usize, i: usize, j: usize, v: Real| {
        interm[[ic * dimj * dimi + i * dimi + j]] = v;
    };

    // 2. Transform to diatomic frame: S' = O^T * S * O
    if maxl > 0 {
        // Extract O^T(3,:,:) — shape [dim, dimj], O^T[i,j] = O[j,i]
        let mut o_t = Array2::<Real>::zeros((dim, dimj));
        for i in 0..dim {
            for j in 0..dim {
                o_t[[i, j]] = tmat(2, j, i);
            }
        }
        // tmp = O^T * S
        gemm2(&o_t, block_overlap, &mut tmp, 1.0, 0.0, "N", "N");

        // Extract O(3,:,:) — shape [dim, dimi]
        let mut o_slice = Array2::<Real>::zeros((dim, dimi));
        for i in 0..dim {
            for j in 0..dim {
                o_slice[[i, j]] = tmat(2, i, j);
            }
        }
        // interm_oso = tmp * O(3,:,:) = O^T * S * O
        gemm2(&tmp, &o_slice, &mut interm_oso, 1.0, 0.0, "N", "N");

        // Compute derivative intermediates
        for ic in 0..3 {
            // Extract dO(ic,:,:)^T — shape [dim, dimj]
            let mut do_t = Array2::<Real>::zeros((dim, dimj));
            for i in 0..dim {
                for j in 0..dim {
                    do_t[[i, j]] = dtmat(ic, j, i);
                }
            }
            // s_o = S * O(ic,:,:) — shape [dimj, dimi]
            let mut s_o = Array2::<Real>::zeros((dimj, dimi));
            gemm2(block_overlap, &o_slice, &mut s_o, 1.0, 0.0, "N", "N");
            // interm_doso(ic,:,:) = dO(ic,:,:)^T * s_o = dO(ic,:,:)^T * S * O(3,:,:)
            let mut do_t_so = Array2::<Real>::zeros((dim, dimi));
            gemm2(&do_t, &s_o, &mut do_t_so, 1.0, 0.0, "N", "N");
            for i in 0..dim {
                for j in 0..dimi {
                    set_interm(&mut interm_doso, ic, i, j, do_t_so[[i, j]]);
                }
            }

            // s_o = S * O(ic,:,:) for osdo (recompute with same o_slice)
            gemm2(block_overlap, &o_slice, &mut s_o, 1.0, 0.0, "N", "N");
            // interm_osdo(ic,:,:) = O(3,:,:)^T * s_o = O(3,:,:)^T * S * O(ic,:,:)
            let mut o_t_so = Array2::<Real>::zeros((dim, dimi));
            gemm2(&o_t, &s_o, &mut o_t_so, 1.0, 0.0, "N", "N");
            for i in 0..dimj {
                for j in 0..dimi {
                    set_interm(&mut interm_osdo, ic, i, j, o_t_so[[i, j]]);
                }
            }

            // Extract dO(ic,:,:) — shape [dim, dimi]
            let mut do_slice = Array2::<Real>::zeros((dim, dimi));
            for i in 0..dim {
                for j in 0..dimi {
                    do_slice[[i, j]] = dtmat(ic, i, j);
                }
            }
            // Extract dS (block_doverlap[ic,:,:]) — shape [dimj, dimi]
            let mut ds_slice = Array2::<Real>::zeros((dimj, dimi));
            for i in 0..dimj {
                for j in 0..dimi {
                    ds_slice[[i, j]] = block_doverlap[[ic, i, j]];
                }
            }
            // interm_odso(ic,:,:) = O(3,:,:)^T * ds_slice = O(3,:,:)^T * dS * O(3,:,:)
            let mut o_t_ds = Array2::<Real>::zeros((dim, dimi));
            gemm2(&o_t, &ds_slice, &mut o_t_ds, 1.0, 0.0, "N", "N");
            let mut o_t_ds_o = Array2::<Real>::zeros((dimj, dimi));
            gemm2(&o_t_ds, &o_slice, &mut o_t_ds_o, 1.0, 0.0, "N", "N");
            for i in 0..dimj {
                for j in 0..dimi {
                    set_interm(&mut interm_odso, ic, i, j, o_t_ds_o[[i, j]]);
                }
            }
        }
    } else {
        // maxl == 0: only s functions
        interm_oso[[0, 0]] = block_overlap[[0, 0]];
        for ic in 0..3 {
            set_interm(&mut interm_doso, ic, 0, 0, 0.0);
            set_interm(&mut interm_osdo, ic, 0, 0, 0.0);
            set_interm(&mut interm_odso, ic, 0, 0, block_doverlap[[ic, 0, 0]]);
        }
    }

    // 3. Scale in diatomic frame
    if maxl > 0 {
        scale_diatomic_frame(&mut interm_oso, ksig, kpi, kdel, maxlj, maxli);

        for ic in 0..3 {
            let mut tmp_doso = Array2::<Real>::zeros((dimj, dimi));
            let mut tmp_osdo = Array2::<Real>::zeros((dimj, dimi));
            let mut tmp_odso = Array2::<Real>::zeros((dimj, dimi));
            for i in 0..dimj {
                for j in 0..dimi {
                    tmp_doso[[i, j]] = t_interm(&interm_doso, ic, i, j);
                    tmp_osdo[[i, j]] = t_interm(&interm_osdo, ic, i, j);
                    tmp_odso[[i, j]] = t_interm(&interm_odso, ic, i, j);
                }
            }
            scale_diatomic_frame(&mut tmp_doso, ksig, kpi, kdel, maxlj, maxli);
            scale_diatomic_frame(&mut tmp_osdo, ksig, kpi, kdel, maxlj, maxli);
            scale_diatomic_frame(&mut tmp_odso, ksig, kpi, kdel, maxlj, maxli);
            for i in 0..dimj {
                for j in 0..dimi {
                    set_interm(&mut interm_doso, ic, i, j, tmp_doso[[i, j]]);
                    set_interm(&mut interm_osdo, ic, i, j, tmp_osdo[[i, j]]);
                    set_interm(&mut interm_odso, ic, i, j, tmp_odso[[i, j]]);
                }
            }
        }
    }

    // 4. Transform back to original frame
    if maxl > 0 {
        // Extract O(3,:,:) — shape [dim, dimj]
        let mut o3 = Array2::<Real>::zeros((dim, dimj));
        for i in 0..dim {
            for j in 0..dimj {
                o3[[i, j]] = tmat(2, i, j);
            }
        }
        // Extract O(3,:,:)^T — shape [dimj, dim]
        let mut o3_t = Array2::<Real>::zeros((dimj, dim));
        for i in 0..dim {
            for j in 0..dimj {
                o3_t[[j, i]] = tmat(2, i, j);
            }
        }

        // block_overlap = O(3,:,:) * interm_oso * O(3,:,:)^T
        let mut oso_o3t = Array2::<Real>::zeros((dimj, dimi));
        gemm2(&interm_oso, &o3_t, &mut oso_o3t, 1.0, 0.0, "N", "N");
        let mut block_ov = Array2::<Real>::zeros((dimj, dimi));
        gemm2(&o3, &oso_o3t, &mut block_ov, 1.0, 0.0, "N", "N");
        for i in 0..dimj {
            for j in 0..dimi {
                block_overlap[[i, j]] = block_ov[[i, j]];
            }
        }

        // block_doverlap accumulation
        for ic in 0..3 {
            // Extract dO(ic,:,:) — [dim, dimj]
            let mut do3 = Array2::<Real>::zeros((dim, dimj));
            for i in 0..dim {
                for j in 0..dimj {
                    do3[[i, j]] = dtmat(ic, i, j);
                }
            }
            // Extract dO(ic,:,:)^T — [dimj, dim]
            let mut do3_t = Array2::<Real>::zeros((dimj, dim));
            for i in 0..dim {
                for j in 0..dimj {
                    do3_t[[j, i]] = dtmat(ic, i, j);
                }
            }

            // block_doverlap += dO(ic,:,:) * interm_oso * O(3,:,:)^T
            let mut contrib = Array2::<Real>::zeros((dimj, dimi));
            gemm2(&interm_oso, &o3_t, &mut contrib, 1.0, 0.0, "N", "N");
            let mut do3_contrib = Array2::<Real>::zeros((dimj, dimi));
            gemm2(&do3, &contrib, &mut do3_contrib, 1.0, 0.0, "N", "N");

            // block_doverlap += O(3,:,:) * interm_oso * dO(ic,:,:)^T
            let mut oso_do3t = Array2::<Real>::zeros((dimj, dimi));
            gemm2(&o3, &do3_t, &mut oso_do3t, 1.0, 0.0, "N", "N");
            let mut o3_oso_do3t = Array2::<Real>::zeros((dimj, dimi));
            gemm2(&oso_do3t, &interm_oso, &mut o3_oso_do3t, 1.0, 0.0, "N", "N");

            // Accumulate: block_doverlap += do3_contrib + o3_oso_do3t
            for i in 0..dimj {
                for j in 0..dimi {
                    block_doverlap[[ic, i, j]] += do3_contrib[[i, j]] + o3_oso_do3t[[i, j]];
                }
            }

            // block_doverlap += O(3,:,:) * interm_doso(ic,:,:) * O(3,:,:)^T
            let mut tmp_doso = Array2::<Real>::zeros((dimj, dimi));
            for i in 0..dimj {
                for j in 0..dimi {
                    tmp_doso[[i, j]] = t_interm(&interm_doso, ic, i, j);
                }
            }
            let mut oso_doso = Array2::<Real>::zeros((dimj, dimi));
            gemm2(&tmp_doso, &o3_t, &mut oso_doso, 1.0, 0.0, "N", "N");
            let mut o3_os_doso = Array2::<Real>::zeros((dimj, dimi));
            gemm2(&o3, &oso_doso, &mut o3_os_doso, 1.0, 0.0, "N", "N");
            for i in 0..dimj {
                for j in 0..dimi {
                    block_doverlap[[ic, i, j]] += o3_os_doso[[i, j]];
                }
            }

            // block_doverlap += O(3,:,:) * interm_osdo(ic,:,:) * O(3,:,:)^T
            let mut tmp_osdo = Array2::<Real>::zeros((dimj, dimi));
            for i in 0..dimj {
                for j in 0..dimi {
                    tmp_osdo[[i, j]] = t_interm(&interm_osdo, ic, i, j);
                }
            }
            let mut oso_osdo = Array2::<Real>::zeros((dimj, dimi));
            gemm2(&tmp_osdo, &o3_t, &mut oso_osdo, 1.0, 0.0, "N", "N");
            let mut o3_os_osdo = Array2::<Real>::zeros((dimj, dimi));
            gemm2(&o3, &oso_osdo, &mut o3_os_osdo, 1.0, 0.0, "N", "N");
            for i in 0..dimj {
                for j in 0..dimi {
                    block_doverlap[[ic, i, j]] += o3_os_osdo[[i, j]];
                }
            }

            // block_doverlap += O(3,:,:) * interm_odso(ic,:,:) * O(3,:,:)^T
            let mut tmp_odso = Array2::<Real>::zeros((dimj, dimi));
            for i in 0..dimj {
                for j in 0..dimi {
                    tmp_odso[[i, j]] = t_interm(&interm_odso, ic, i, j);
                }
            }
            let mut oso_odso = Array2::<Real>::zeros((dimj, dimi));
            gemm2(&tmp_odso, &o3_t, &mut oso_odso, 1.0, 0.0, "N", "N");
            let mut o3_os_odso = Array2::<Real>::zeros((dimj, dimi));
            gemm2(&o3, &oso_odso, &mut o3_os_odso, 1.0, 0.0, "N", "N");
            for i in 0..dimj {
                for j in 0..dimi {
                    block_doverlap[[ic, i, j]] += o3_os_odso[[i, j]];
                }
            }
        }
    } else {
        block_overlap[[0, 0]] = interm_oso[[0, 0]];
        for ic in 0..3 {
            block_doverlap[[ic, 0, 0]] = t_interm(&interm_odso, ic, 0, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_harmtr_s() {
        // Test s-function transformation (should be identity)
        let vec = [1.0, 0.0, 0.0];
        let trafomat = harmtr(0, &vec);

        assert!((trafomat[[0, 0]] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_harmtr_p_z_axis() {
        // Test p-function transformation with vector along z-axis
        let vec = [0.0, 0.0, 1.0];
        let trafomat = harmtr(1, &vec);

        // For z-axis alignment, the transformation should be simple
        // pz maps to pz, px and py stay in xy plane
        assert!((trafomat[[2, 2]] - 1.0).abs() < 1e-10); // pz->pz
        assert!((trafomat[[1, 1]] - 1.0).abs() < 1e-10); // py->py
        assert!((trafomat[[3, 3]] - 1.0).abs() < 1e-10); // px->px
    }

    #[test]
    fn test_harmtr_p_x_axis() {
        // Test p-function transformation with vector along x-axis
        let vec = [1.0, 0.0, 0.0];
        let trafomat = harmtr(1, &vec);

        // For x-axis, px should map to pz (aligned with bond)
        // and pz should map to -px
        assert!((trafomat[[3, 2]] - 1.0).abs() < 1e-10); // px->pz
        assert!((trafomat[[2, 3]] - (-1.0)).abs() < 1e-10); // pz->-px
    }

    #[test]
    fn test_scale_diatomic_frame_ss() {
        let mut mat = Array2::from_shape_vec((1, 1), vec![1.0]).unwrap();
        scale_diatomic_frame(&mut mat, 2.0, 1.5, 1.0, 0, 0);
        assert!((mat[[0, 0]] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_scale_diatomic_frame_pp() {
        // Create a 4x4 matrix for s and p functions
        let mut mat = Array2::<Real>::zeros((4, 4));
        mat[[2, 2]] = 1.0; // pz-pz
        mat[[3, 3]] = 1.0; // px-px
        mat[[1, 1]] = 1.0; // py-py

        scale_diatomic_frame(&mut mat, 2.0, 1.5, 1.0, 1, 1);

        // pz-pz should be scaled by ksig
        assert!((mat[[2, 2]] - 2.0).abs() < 1e-10);
        // px-px and py-py should be scaled by kpi
        assert!((mat[[3, 3]] - 1.5).abs() < 1e-10);
        assert!((mat[[1, 1]] - 1.5).abs() < 1e-10);
    }

    #[test]
    fn test_diat_trafo_ss() {
        // Create a simple 1x1 overlap matrix (s-s interaction)
        let mut overlap = Array2::from_shape_vec((1, 1), vec![0.5]).unwrap();
        let vec = [0.0, 0.0, 1.0];

        diat_trafo(&mut overlap, &vec, 2.0, 1.5, 1.0, 1, 1);

        // Should be scaled by ksig = 2.0
        assert!((overlap[[0, 0]] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_diat_trafo_sp() {
        // Create a 4x4 overlap matrix for s-p interaction
        let mut overlap = Array2::<Real>::zeros((4, 4));
        overlap[[0, 0]] = 1.0; // s-s
        overlap[[2, 0]] = 0.5; // pz-s (atom j has p, atom i has s)
        overlap[[0, 2]] = 0.5; // s-pz

        let vec = [0.0, 0.0, 1.0];
        diat_trafo(&mut overlap, &vec, 2.0, 1.5, 1.0, 2, 1);

        // s-s should be scaled by ksig
        assert!((overlap[[0, 0]] - 2.0).abs() < 1e-10);
        // pz-s should be scaled by ksig
        assert!((overlap[[2, 0]] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_diat_trafo_matches_gxtb_binary_water_oh_block() {
        // Captured from the ARM64 g-xTB H0 path with
        // `scripts/gxtb_h0_lldb_dump.py --probe h0-diat-trafo`.
        // LLDB reads the Fortran matrix in column-major order; fill ndarray
        // entries explicitly as row/column pairs.
        let mut overlap = Array2::<Real>::zeros((4, 4));
        overlap[[0, 0]] = 0.509584906987;
        overlap[[2, 0]] = 0.235888760679;
        overlap[[3, 0]] = 0.354851007823;

        let vec = [1.433550017589, 0.0, 0.952958649028];
        diat_trafo(
            &mut overlap,
            &vec,
            2.5699512641058604,
            0.0,
            3.5,
            2,
            2,
        );

        assert!((overlap[[0, 0]] - 1.309608375880).abs() < 1.0e-10);
        assert!((overlap[[2, 0]] - 0.606222618696).abs() < 1.0e-10);
        assert!((overlap[[3, 0]] - 0.911949796123).abs() < 1.0e-10);
    }
}
