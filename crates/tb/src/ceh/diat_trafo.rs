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
    diat_trafo_with_harmonics(
        block_overlap,
        vec,
        ksig,
        kpi,
        kdel,
        nsh_j,
        nsh_i,
        harmtr_ceh_layout,
    );
}

/// Checked-in tblite diatomic transform.
///
/// This source-exact entry point is separate from the historical CEH layout
/// retained by [`diat_trafo`] and from the released-g-xTB accumulation basis.
pub fn diat_trafo_tblite_source(
    block_overlap: &mut Array2<Real>,
    vec: &[Real; 3],
    ksig: Real,
    kpi: Real,
    kdel: Real,
    nsh_j: usize,
    nsh_i: usize,
) {
    diat_trafo_with_harmonics(block_overlap, vec, ksig, kpi, kdel, nsh_j, nsh_i, harmtr);
}

/// Released g-xTB diatomic transform with its evidence-pinned accumulation
/// basis.
///
/// The checked-in tblite/CEH transform remains [`diat_trafo`].  This separately
/// named entry point is restricted to the released g-xTB H0 path whose MnO2
/// d-d return boundary records the last-bit accumulation ordering.
pub fn diat_trafo_gxtb_ordered(
    block_overlap: &mut Array2<Real>,
    vec: &[Real; 3],
    ksig: Real,
    kpi: Real,
    kdel: Real,
    nsh_j: usize,
    nsh_i: usize,
) {
    diat_trafo_with_harmonics(
        block_overlap,
        vec,
        ksig,
        kpi,
        kdel,
        nsh_j,
        nsh_i,
        harmtr_gxtb_ordered_accumulation,
    );
}

fn diat_trafo_with_harmonics(
    block_overlap: &mut Array2<Real>,
    vec: &[Real; 3],
    ksig: Real,
    kpi: Real,
    kdel: Real,
    nsh_j: usize,
    nsh_i: usize,
    harmonic_builder: fn(usize, &[Real; 3]) -> Array2<Real>,
) {
    // nsh_j and nsh_i represent maxl+1, so maxl = nsh - 1
    let maxlj = nsh_j.saturating_sub(1);
    let maxli = nsh_i.saturating_sub(1);
    let maxl = maxlj.max(maxli);

    let dimj = SDIM[maxlj];
    let dimi = SDIM[maxli];

    let trafomat = harmonic_builder(maxl, vec);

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
/// Transformation matrix of size `SDIM[maxl] × SDIM[maxl]`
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
    // Checked-in tblite and the released x86 worker both use exact equality.
    let (sint, cosp, sinp) = if cost.abs() == 1.0 {
        // Vector parallel to z-axis, phi is arbitrary
        (0.0, 1.0, 0.0)
    } else if cost.abs() == 0.0 {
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

    // Spherical d-orbitals use zero-based indices 4..9 in the order
    // (dxy, dyz, dz2, dxz, dx2-y2).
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

    // Checked-in Fortran columns 9 and 5 respectively (zero-based 8 and 4).
    trafomat[[tblite_dz2, tblite_dx2y2]] = sqrt3 * sint * sint * 0.5;
    trafomat[[tblite_dxz, tblite_dx2y2]] = -sin2t * cosp * 0.5;
    trafomat[[tblite_dyz, tblite_dx2y2]] = -sin2t * sinp * 0.5;
    trafomat[[tblite_dx2y2, tblite_dx2y2]] = (1.0 + cost * cost) * cos2p * 0.5;
    trafomat[[tblite_dxy, tblite_dx2y2]] = (1.0 + cost * cost) * sin2p * 0.5;

    trafomat[[tblite_dz2, tblite_dxy]] = 0.0;
    trafomat[[tblite_dxz, tblite_dxy]] = sint * sinp;
    trafomat[[tblite_dyz, tblite_dxy]] = -sint * cosp;
    trafomat[[tblite_dx2y2, tblite_dxy]] = -cost * sin2p;
    trafomat[[tblite_dxy, tblite_dxy]] = cost * cos2p;

    if maxl <= 2 {
        return trafomat;
    }

    // f functions (16x16): Fortran indices 10:16 map to zero-based 9..16.
    for i in 9..16 {
        trafomat[[i, i]] = 1.0;
    }

    if maxl <= 3 {
        return trafomat;
    }

    // g functions (25x25): Fortran indices 17:25 map to zero-based 16..25.
    for i in 16..25 {
        trafomat[[i, i]] = 1.0;
    }

    trafomat
}

/// Return the source harmonic matrix in the accumulation basis used by the
/// released g-xTB replay on this Rust implementation.
///
/// `harmtr` itself stays an exact translation of checked-in tblite and of the
/// released x86 `.V/.A` worker. For the complete transform, the two d-shell
/// delta columns may be permuted because `scale_diatomic_frame` assigns both
/// the identical `kdel` eigenvalue. The permutation is therefore algebraically
/// neutral. It changes only floating-point accumulation order, which is
/// observable for the multi-stable MnO2 SCF. The named released boundaries are
/// `component_boundary/mno2_diat_trafo_dd.json` and the captured 34x34 H0
/// matrix with SHA-256
/// `363f94d2f88cd06a27d13c54060b45a307b5c49e2c118938b52ae4d8f747df03`.
fn harmtr_gxtb_ordered_accumulation(maxl: usize, vec: &[Real; 3]) -> Array2<Real> {
    let mut trafomat = harmtr(maxl, vec);
    if maxl >= 2 {
        for row in 0..SDIM[maxl] {
            trafomat.swap([row, 4], [row, 8]);
        }
    }
    trafomat
}

/// Preserve the pre-recovery CEH harmonic layout without applying it to g-xTB.
///
/// The existing CEH implementation used the two equal-delta columns in the
/// opposite accumulation order and did not instantiate the first inert f/g
/// diagonal.  Its charge regressions are independent of g-xTB recovery, so the
/// shared CEH entry point keeps that established layout while the source-exact
/// and released-g-xTB paths above remain separately named and tested.
fn harmtr_ceh_layout(maxl: usize, vec: &[Real; 3]) -> Array2<Real> {
    let length = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
    let cost = vec[2] / length;
    let snapped;
    let source_vec = if (cost.abs() - 1.0).abs() < 1.0e-10 && cost.abs() != 1.0 {
        snapped = [0.0, 0.0, cost.signum()];
        &snapped
    } else if cost.abs() < 1.0e-10 && cost.abs() != 0.0 {
        snapped = [vec[0] / length, vec[1] / length, 0.0];
        &snapped
    } else {
        vec
    };
    let mut trafomat = harmtr(maxl, source_vec);
    if maxl >= 2 {
        for row in 0..SDIM[maxl] {
            trafomat.swap([row, 4], [row, 8]);
        }
    }
    if maxl >= 3 {
        trafomat[[9, 9]] = 0.0;
    }
    if maxl >= 4 {
        trafomat[[16, 16]] = 0.0;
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
///
/// Flat index into a conceptual `[3, dim, dim]` array.
///
/// The transformation matrices are stored flat but indexed structurally as
/// `[cartesian_direction, row, column]`. Routing every access through this
/// helper keeps the row/column structure readable at the call site without
/// writing out `ic * dim * dim + i * dim + j` (whose literal-zero forms are
/// correct but trip `clippy::erasing_op` / `identity_op`).
#[inline(always)]
fn flat3(ic: usize, row: usize, col: usize, dim: usize) -> usize {
    (ic * dim + row) * dim + col
}

fn d_harmtr(
    maxl: usize,
    vec: &[Real; 3],
    trafomat: &mut Array1<Real>,
    dtrafomat: &mut Array1<Real>,
) {
    // Both arrays are pre-allocated with shape [3, SDIM[maxl], SDIM[maxl]]
    // We use 2D arrays with flat index: [ic * dim * dim + i * dim + j]
    let dim = SDIM[maxl];
    // Helper to zero a 3D-slice [ic, i, j] -> flat [ic*dim*dim + i*dim + j]
    let zero_slice = |t: &mut Array1<Real>| {
        t.fill(0.0);
    };
    zero_slice(trafomat);
    zero_slice(dtrafomat);

    // s functions (1x1): constant = 1
    for ic in 0..3 {
        trafomat[[flat3(ic, 0, 0, dim)]] = 1.0;
        dtrafomat[[flat3(ic, 0, 0, dim)]] = 0.0;
    }

    if maxl == 0 {
        return;
    }

    // Normalize the vector
    let len = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
    let norm_vec = [vec[0] / len, vec[1] / len, vec[2] / len];

    // Prepare spherical coordinates
    let cost = norm_vec[2];
    let (sint, cosp, sinp, cospy, sinpy) = if cost.abs() == 1.0 {
        // Released tblite/x86 pole convention.  The value of phi is arbitrary
        // for vec || z, but the Cartesian x/y derivatives require distinct
        // limiting orientations for transformed p/d shells.
        let (cospy, sinpy) = if maxl == 1 || maxl == 2 {
            (0.0, -1.0)
        } else {
            (1.0, 0.0)
        };
        (0.0, 1.0, 0.0, cospy, sinpy)
    } else if cost.abs() == 0.0 {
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
    let sqv2 = vec[0] * vec[0] + vec[1] * vec[1];
    let (dpdx, dpdy) = if sqv2 == 0.0 {
        (0.0, 0.0)
    } else {
        let sqv = sqv2.sqrt();
        (-sinp / sqv, cospy / sqv)
    };
    let dtdx = cost * cosp / len;
    let dtdy = cost * sinpy / len;
    let dtdz = -sint / len;

    // p functions (4x4): ic=0 (x-dir), ic=1 (y-dir), ic=2 (z-dir same as x)
    // tblite ordering: 0=s, 1=py, 2=pz, 3=px
    // MSINDO: (2,:)=px -> (4,:)=tblite, (3,:)=py -> (2,:)=tblite, (4,:)=pz -> (3,:)=tblite
    // x-direction (ic=0): uses cosp, sinp
    {
        let base = flat3(0, 0, 0, dim);
        trafomat[[base + 3 * dim + 2]] = sint * cosp; // (px, pz)
        trafomat[[base + dim + 2]] = sint * sinp; // (py, pz)
        trafomat[[base + 2 * dim + 2]] = cost; // (pz, pz)
        trafomat[[base + 3 * dim + 3]] = cost * cosp; // (px, px)
        trafomat[[base + dim + 3]] = cost * sinp; // (py, px)
        trafomat[[base + 2 * dim + 3]] = -sint; // (pz, px)
        trafomat[[base + 3 * dim + 1]] = -sinp; // (px, py)
        trafomat[[base + dim + 1]] = cosp; // (py, py)
        trafomat[[base + 2 * dim + 1]] = 0.0; // (pz, py)
    }
    // y-direction (ic=1): uses cospy, sinpy
    {
        let base = dim * dim;
        trafomat[[base + 3 * dim + 2]] = sint * cospy; // (px, pz)
        trafomat[[base + dim + 2]] = sint * sinpy; // (py, pz)
        trafomat[[base + 2 * dim + 2]] = cost; // (pz, pz)
        trafomat[[base + 3 * dim + 3]] = cost * cospy; // (px, px)
        trafomat[[base + dim + 3]] = cost * sinpy; // (py, px)
        trafomat[[base + 2 * dim + 3]] = -sint; // (pz, px)
        trafomat[[base + 3 * dim + 1]] = -sinpy; // (px, py)
        trafomat[[base + dim + 1]] = cospy; // (py, py)
        trafomat[[base + 2 * dim + 1]] = 0.0; // (pz, py)
    }
    // z-direction (ic=2): same as x
    {
        let base = 2 * dim * dim;
        for i in 0..4 {
            for j in 0..4 {
                trafomat[[base + i * dim + j]] = trafomat[[flat3(0, i, j, dim)]];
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
                let base0 = flat3(0, i, j, dim);
                let base1 = dim * dim + i * dim + j;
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
        let base = flat3(0, 0, 0, dim);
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
        let base = dim * dim;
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
                trafomat[[base + i * dim + j]] = trafomat[[flat3(0, i, j, dim)]];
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
                let b0 = flat3(0, i, j, dim);
                let b1 = dim * dim + i * dim + j;
                let b2 = 2 * dim * dim + i * dim + j;
                dtrafomat[[b0]] = dpdx * trafomat_dp[[i, j]] + dtdx * trafomat_dt[[i, j]];
                dtrafomat[[b1]] = dpdy * trafomat_dpy[[i, j]] + dtdy * trafomat_dty[[i, j]];
                dtrafomat[[b2]] = dtdz * trafomat_dt[[i, j]];
            }
        }
        return;
    }

    // f functions (16x16): Fortran indices 10:16 map to zero-based 9..16.
    for ic in 0..3 {
        for m in 9..16 {
            trafomat[[ic * dim * dim + m * dim + m]] = 1.0;
        }
    }
    if maxl <= 3 {
        // The f block itself is inert, but the embedded s/p/d blocks still rotate.
        // Match tblite's full 1:16 chain-rule assignment so introducing f shells
        // cannot erase their transformation derivatives.
        for i in 0..16 {
            for j in 0..16 {
                let b0 = i * dim + j;
                let b1 = dim * dim + i * dim + j;
                let b2 = 2 * dim * dim + i * dim + j;
                dtrafomat[[b0]] = dpdx * trafomat_dp[[i, j]] + dtdx * trafomat_dt[[i, j]];
                dtrafomat[[b1]] = dpdy * trafomat_dpy[[i, j]] + dtdy * trafomat_dty[[i, j]];
                dtrafomat[[b2]] = dtdz * trafomat_dt[[i, j]];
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
    if maxl <= 4 {
        // As for f, only the new g block is inert.  Preserve the lower-shell
        // derivatives using tblite's full 1:25 chain-rule assignment.
        for i in 0..25 {
            for j in 0..25 {
                let b0 = i * dim + j;
                let b1 = dim * dim + i * dim + j;
                let b2 = 2 * dim * dim + i * dim + j;
                dtrafomat[[b0]] = dpdx * trafomat_dp[[i, j]] + dtdx * trafomat_dt[[i, j]];
                dtrafomat[[b1]] = dpdy * trafomat_dpy[[i, j]] + dtdy * trafomat_dty[[i, j]];
                dtrafomat[[b2]] = dtdz * trafomat_dt[[i, j]];
            }
        }
    }
}

/// Apply only the entries that change in the bond frame. For each matched
/// magnetic component the correction is (k - 1) B <B,S>, where B = u vᵀ.
/// Differentiate both occurrences of B for motion and only S for charges.
/// The reference uses different transverse frames at a pole.
pub(crate) fn scale_gxtb_bond_derivatives(
    overlap: &mut Array2<Real>,
    gradient: &mut Array3<Real>,
    left: &mut Array2<Real>,
    right: &mut Array2<Real>,
    vector: &[Real; 3],
    scales: [Real; 3],
    shells: [usize; 2],
) {
    let [nj, ni] = shells;
    let maxl = nj.max(ni).saturating_sub(1).min(2);
    let dim = SDIM[maxl];
    let length = vector.iter().map(|x| x * x).sum::<Real>().sqrt();
    if (vector[2] / length).abs() == 1.0 {
        let [sigma, pi, delta] = scales;
        diat_trafo_grad_tblite_source(
            overlap, gradient, vector, sigma, pi, delta, nj.min(3), ni.min(3),
        );
        for block in [left, right] {
            diat_trafo_gxtb_ordered(block, vector, sigma, pi, delta, nj, ni);
        }
        return;
    }
    let mut rotation = Array1::zeros(3 * dim * dim);
    let mut derivative = Array1::zeros(3 * dim * dim);
    d_harmtr(maxl, vector, &mut rotation, &mut derivative);

    // Rotations preserve angular momentum. A single d × d block holds at most 25 entries.
    for lj in 0..nj.min(3) {
        for li in 0..ni.min(3) {
            let rows = lj * lj..(lj + 1) * (lj + 1);
            let cols = li * li..(li + 1) * (li + 1);
            let mut correction = [[0.0; 6]; 25];
            let width = cols.len();
            let common = li.min(lj);
            for index in 0..=2 * common {
                let a = lj * (lj + 1) + index - common;
                let b = li * (li + 1) + index - common;
                let scale = scales[index.abs_diff(common)] - 1.0;
                let mut projection = [0.0; 6];
                let mut basis = [[0.0; 4]; 25];
                for (j, row) in rows.clone().enumerate() {
                    for (i, col) in cols.clone().enumerate() {
                        let u = rotation[row * dim + a];
                        let v = rotation[col * dim + b];
                        let entry = &mut basis[j * width + i];
                        entry[0] = u * v;
                        let s = overlap[[row, col]];
                        projection[0] += entry[0] * s;
                        for axis in 0..3 {
                            let db = derivative[flat3(axis, row, a, dim)] * v
                                + u * derivative[flat3(axis, col, b, dim)];
                            entry[axis + 1] = db;
                            projection[axis + 1] += db * s + entry[0] * gradient[[axis, row, col]];
                        }
                        projection[4] += entry[0] * left[[row, col]];
                        projection[5] += entry[0] * right[[row, col]];
                    }
                }
                for value in &mut projection {
                    *value *= scale;
                }
                for k in 0..rows.len() * width {
                    for z in 0..6 {
                        correction[k][z] += basis[k][0] * projection[z];
                    }
                    for z in 1..4 {
                        correction[k][z] += basis[k][z] * projection[0];
                    }
                }
            }
            for (j, row) in rows.clone().enumerate() {
                for (i, col) in cols.clone().enumerate() {
                    let delta = correction[j * width + i];
                    overlap[[row, col]] += delta[0];
                    for axis in 0..3 {
                        gradient[[axis, row, col]] += delta[axis + 1];
                    }
                    left[[row, col]] += delta[4];
                    right[[row, col]] += delta[5];
                }
            }
        }
    }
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
    diat_trafo_grad_tblite_source(
        block_overlap,
        block_doverlap,
        vec,
        ksig,
        kpi,
        kdel,
        nsh_j,
        nsh_i,
    );
}

/// Source-exact implementation behind [`diat_trafo_grad`].
///
/// The explicit name lets g-xTB document which convention it consumes while
/// the established public entry point remains source compatible.
pub fn diat_trafo_grad_tblite_source(
    block_overlap: &mut Array2<Real>,
    block_doverlap: &mut Array3<Real>,
    vec: &[Real; 3],
    ksig: Real,
    kpi: Real,
    kdel: Real,
    nsh_j: usize,
    nsh_i: usize,
) {
    diat_trafo_grad_tblite_source_impl(
        block_overlap,
        block_doverlap,
        vec,
        ksig,
        kpi,
        kdel,
        nsh_j,
        nsh_i,
        None,
    );
}

#[derive(Debug, Clone, PartialEq)]
struct DiatTrafoGradGemmTrace {
    stage: String,
    a_shape: Vec<usize>,
    b_shape: Vec<usize>,
    c_shape: Vec<usize>,
    transa: &'static str,
    transb: &'static str,
    alpha: Real,
    beta: Real,
}

fn diat_trafo_grad_gemm<F>(
    stage: F,
    a: &Array2<Real>,
    b: &Array2<Real>,
    c: &mut Array2<Real>,
    transa: &'static str,
    transb: &'static str,
    beta: Real,
    trace: &mut Option<&mut Vec<DiatTrafoGradGemmTrace>>,
) where
    F: FnOnce() -> String,
{
    let alpha = 1.0;
    if let Some(records) = trace.as_deref_mut() {
        records.push(DiatTrafoGradGemmTrace {
            stage: stage(),
            a_shape: a.shape().to_vec(),
            b_shape: b.shape().to_vec(),
            c_shape: c.shape().to_vec(),
            transa,
            transb,
            alpha,
            beta,
        });
    }
    gemm2(a, b, c, alpha, beta, transa, transb);
}

#[allow(clippy::too_many_arguments)]
fn diat_trafo_grad_tblite_source_impl(
    block_overlap: &mut Array2<Real>,
    block_doverlap: &mut Array3<Real>,
    vec: &[Real; 3],
    ksig: Real,
    kpi: Real,
    kdel: Real,
    nsh_j: usize,
    nsh_i: usize,
    mut trace: Option<&mut Vec<DiatTrafoGradGemmTrace>>,
) {
    let maxlj = nsh_j.saturating_sub(1);
    let maxli = nsh_i.saturating_sub(1);
    let maxl = max(maxlj, maxli);

    let dimj = SDIM[maxlj];
    let dimi = SDIM[maxli];
    let dim = SDIM[maxl];

    assert!(block_overlap.nrows() >= dimj && block_overlap.ncols() >= dimi);
    assert!(
        block_doverlap.shape()[0] >= 3
            && block_doverlap.shape()[1] >= dimj
            && block_doverlap.shape()[2] >= dimi
    );
    if maxl == 0 {
        block_overlap[[0, 0]] *= ksig;
        for direction in 0..3 {
            block_doverlap[[direction, 0, 0]] *= ksig;
        }
        return;
    }

    let source_overlap =
        Array2::from_shape_fn((dimj, dimi), |(row, col)| block_overlap[[row, col]]);
    let source_doverlap: [Array2<Real>; 3] = std::array::from_fn(|direction| {
        Array2::from_shape_fn((dimj, dimi), |(row, col)| {
            block_doverlap[[direction, row, col]]
        })
    });

    let mut trafomat = Array1::<Real>::zeros(3 * dim * dim);
    let mut dtrafomat = Array1::<Real>::zeros(3 * dim * dim);
    d_harmtr(maxl, vec, &mut trafomat, &mut dtrafomat);

    let transform_j: [Array2<Real>; 3] = std::array::from_fn(|direction| {
        Array2::from_shape_fn((dimj, dimj), |(row, col)| {
            trafomat[direction * dim * dim + row * dim + col]
        })
    });
    let transform_i: [Array2<Real>; 3] = std::array::from_fn(|direction| {
        Array2::from_shape_fn((dimi, dimi), |(row, col)| {
            trafomat[direction * dim * dim + row * dim + col]
        })
    });
    let dtransform_j: [Array2<Real>; 3] = std::array::from_fn(|direction| {
        Array2::from_shape_fn((dimj, dimj), |(row, col)| {
            dtrafomat[direction * dim * dim + row * dim + col]
        })
    });
    let dtransform_i: [Array2<Real>; 3] = std::array::from_fn(|direction| {
        Array2::from_shape_fn((dimi, dimi), |(row, col)| {
            dtrafomat[direction * dim * dim + row * dim + col]
        })
    });

    let mut interm_oso = Array2::<Real>::zeros((dimj, dimi));
    let mut interm_doso: [Array2<Real>; 3] = std::array::from_fn(|_| Array2::zeros((dimj, dimi)));
    let mut interm_osdo: [Array2<Real>; 3] = std::array::from_fn(|_| Array2::zeros((dimj, dimi)));
    let mut interm_odso: [Array2<Real>; 3] = std::array::from_fn(|_| Array2::zeros((dimj, dimi)));
    let mut tmp = Array2::<Real>::zeros((dimj, dimi));

    // Exact staged-GEMM order from ref/tblite diat_trafo_grad, confirmed at
    // the released x86 boundary in component_boundary/uo2cl2_diat_trafo_grad.json.
    // The capture pins all 52 dynamic calls, including derivative beta=1
    // accumulation. This changes numerical organization only; no g-xTB term,
    // coefficient, selector, or fallback is introduced here.
    if maxl > 0 {
        diat_trafo_grad_gemm(
            || "forward.oso.left".into(),
            &transform_j[2],
            &source_overlap,
            &mut tmp,
            "T",
            "N",
            0.0,
            &mut trace,
        );
        diat_trafo_grad_gemm(
            || "forward.oso.right".into(),
            &tmp,
            &transform_i[2],
            &mut interm_oso,
            "N",
            "N",
            0.0,
            &mut trace,
        );
        for direction in 0..3 {
            diat_trafo_grad_gemm(
                || format!("forward.doso[{direction}].left"),
                &dtransform_j[direction],
                &source_overlap,
                &mut tmp,
                "T",
                "N",
                0.0,
                &mut trace,
            );
            diat_trafo_grad_gemm(
                || format!("forward.doso[{direction}].right"),
                &tmp,
                &transform_i[direction],
                &mut interm_doso[direction],
                "N",
                "N",
                0.0,
                &mut trace,
            );
            diat_trafo_grad_gemm(
                || format!("forward.osdo[{direction}].left"),
                &transform_j[direction],
                &source_overlap,
                &mut tmp,
                "T",
                "N",
                0.0,
                &mut trace,
            );
            diat_trafo_grad_gemm(
                || format!("forward.osdo[{direction}].right"),
                &tmp,
                &dtransform_i[direction],
                &mut interm_osdo[direction],
                "N",
                "N",
                0.0,
                &mut trace,
            );
            diat_trafo_grad_gemm(
                || format!("forward.odso[{direction}].left"),
                &transform_j[direction],
                &source_doverlap[direction],
                &mut tmp,
                "T",
                "N",
                0.0,
                &mut trace,
            );
            diat_trafo_grad_gemm(
                || format!("forward.odso[{direction}].right"),
                &tmp,
                &transform_i[direction],
                &mut interm_odso[direction],
                "N",
                "N",
                0.0,
                &mut trace,
            );
        }
    } else {
        interm_oso[[0, 0]] = source_overlap[[0, 0]];
        for direction in 0..3 {
            interm_odso[direction][[0, 0]] = source_doverlap[direction][[0, 0]];
        }
    }

    scale_diatomic_frame(&mut interm_oso, ksig, kpi, kdel, maxlj, maxli);
    for direction in 0..3 {
        scale_diatomic_frame(&mut interm_doso[direction], ksig, kpi, kdel, maxlj, maxli);
        scale_diatomic_frame(&mut interm_osdo[direction], ksig, kpi, kdel, maxlj, maxli);
        scale_diatomic_frame(&mut interm_odso[direction], ksig, kpi, kdel, maxlj, maxli);
    }

    let mut output_overlap = Array2::<Real>::zeros((dimj, dimi));
    let mut output_doverlap: [Array2<Real>; 3] =
        std::array::from_fn(|_| Array2::zeros((dimj, dimi)));
    if maxl > 0 {
        diat_trafo_grad_gemm(
            || "back.overlap.left".into(),
            &transform_j[2],
            &interm_oso,
            &mut tmp,
            "N",
            "N",
            0.0,
            &mut trace,
        );
        diat_trafo_grad_gemm(
            || "back.overlap.right".into(),
            &tmp,
            &transform_i[2],
            &mut output_overlap,
            "N",
            "T",
            0.0,
            &mut trace,
        );

        for direction in 0..3 {
            let terms = [
                (
                    "doso_left",
                    &dtransform_j[direction],
                    &interm_oso,
                    &transform_i[direction],
                    0.0,
                ),
                (
                    "osdo_right",
                    &transform_j[direction],
                    &interm_oso,
                    &dtransform_i[direction],
                    1.0,
                ),
                (
                    "doso_inner",
                    &transform_j[direction],
                    &interm_doso[direction],
                    &transform_i[direction],
                    1.0,
                ),
                (
                    "odso_inner",
                    &transform_j[direction],
                    &interm_odso[direction],
                    &transform_i[direction],
                    1.0,
                ),
                (
                    "osdo_inner",
                    &transform_j[direction],
                    &interm_osdo[direction],
                    &transform_i[direction],
                    1.0,
                ),
            ];
            for (term, left, middle, right, beta) in terms {
                diat_trafo_grad_gemm(
                    || format!("back.doverlap[{direction}].{term}.left"),
                    left,
                    middle,
                    &mut tmp,
                    "N",
                    "N",
                    0.0,
                    &mut trace,
                );
                diat_trafo_grad_gemm(
                    || format!("back.doverlap[{direction}].{term}.right"),
                    &tmp,
                    right,
                    &mut output_doverlap[direction],
                    "N",
                    "T",
                    beta,
                    &mut trace,
                );
            }
        }
    } else {
        output_overlap[[0, 0]] = interm_oso[[0, 0]];
        for direction in 0..3 {
            output_doverlap[direction][[0, 0]] = interm_odso[direction][[0, 0]];
        }
    }

    for row in 0..dimj {
        for col in 0..dimi {
            block_overlap[[row, col]] = output_overlap[[row, col]];
            for direction in 0..3 {
                block_doverlap[[direction, row, col]] = output_doverlap[direction][[row, col]];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bond_projections_match_ordered_derivatives() {
        for vector in [[1.2, -0.7, 0.4], [-0.5, 1.2, 0.0], [0.0, 0.0, -2.0], [0.01, -0.02, 3.0]] {
            for nj in 1..=4 {
                for ni in 1..=4 {
                    let (m, n) = (SDIM[nj - 1], SDIM[ni - 1]);
                    let mut s = Array2::from_shape_fn((m, n), |(i, j)| ((i * n + j) as f64).cos());
                    let mut g = Array3::from_shape_fn((3, m, n), |(d, i, j)| {
                        ((d * m * n + i * n + j) as f64).sin()
                    });
                    let mut l = s.mapv(|x| 0.2 - x);
                    let mut r = s.mapv(|x| 2.0 * x);
                    let (mut value, mut grad, mut a, mut b) = (s.clone(), g.clone(), l.clone(), r.clone());
                    diat_trafo_grad_tblite_source(
                        &mut value, &mut grad, &vector, 1.7, -0.4, 2.3, nj.min(3), ni.min(3),
                    );
                    for block in [&mut a, &mut b] {
                        diat_trafo_gxtb_ordered(block, &vector, 1.7, -0.4, 2.3, nj, ni);
                    }
                    scale_gxtb_bond_derivatives(
                        &mut s, &mut g, &mut l, &mut r, &vector, [1.7, -0.4, 2.3], [nj, ni],
                    );
                    for (x, y) in s.iter().chain(&g).chain(&l).chain(&r)
                        .zip(value.iter().chain(&grad).chain(&a).chain(&b))
                    {
                        assert!((x - y).abs() < 1e-12, "{nj} {ni} {vector:?} {x} vs {y}");
                    }
                }
            }
        }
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
        diat_trafo_gxtb_ordered(&mut overlap, &vec, 2.5699512641058604, 0.0, 3.5, 2, 2);

        assert!((overlap[[0, 0]] - 1.309608375880).abs() < 1.0e-10);
        assert!((overlap[[2, 0]] - 0.606222618696).abs() < 1.0e-10);
        assert!((overlap[[3, 0]] - 0.911949796123).abs() < 1.0e-10);
    }

    #[test]
    fn test_diat_trafo_preserves_first_f_harmonic_in_value_and_gradient() {
        // tblite's Fortran `trafomat(10:16,10:16)` is 1-based.  The first f
        // harmonic is therefore zero-based index 9 and must be part of the
        // identity block in both the value and derivative transformations.
        let vec = [0.73, -0.41, 0.29];
        let mut overlap = Array2::<Real>::zeros((16, 16));
        overlap[[9, 9]] = 0.73;
        diat_trafo_tblite_source(&mut overlap, &vec, 2.0, 1.5, 1.25, 4, 4);
        assert_eq!(overlap[[9, 9]], 0.73);

        let mut overlap = Array2::<Real>::zeros((16, 16));
        overlap[[9, 9]] = 0.73;
        let mut gradient = Array3::<Real>::zeros((3, 16, 16));
        gradient[[0, 9, 9]] = 0.11;
        gradient[[1, 9, 9]] = -0.17;
        gradient[[2, 9, 9]] = 0.23;
        diat_trafo_grad_tblite_source(&mut overlap, &mut gradient, &vec, 2.0, 1.5, 1.25, 4, 4);
        assert_eq!(overlap[[9, 9]], 0.73);
        assert_eq!(gradient[[0, 9, 9]], 0.11);
        assert_eq!(gradient[[1, 9, 9]], -0.17);
        assert_eq!(gradient[[2, 9, 9]], 0.23);
    }

    #[test]
    fn test_spdf_p_p_transform_matches_released_x86_h0_boundary() {
        // Central-image Ce-Ce H0 call captured at the released x86
        // `diat_trafo_grad` boundary.  Only the p-p block is needed to prove
        // that the lower-shell derivative remains live inside maxl=3.
        let vec = [3.675517312386757, -2.1219678880240993, 5.878937973694191];
        let input_overlap = [
            0.3270229359031916,
            0.16513519171193222,
            0.10324267048528067,
            0.16513519171193222,
            -0.07088156074094748,
            -0.2860350806659426,
            0.10324267048528067,
            -0.2860350806659426,
            0.20779811671331477,
        ];
        let input_gradient = [
            -0.04146265931635746,
            0.08011600750718208,
            -0.06631893734354141,
            -0.019924278100189294,
            -0.06631893734354143,
            -0.0037793114426511584,
            0.015632613072141036,
            -0.04146265931635746,
            -0.01992427810018929,
            -0.019924278100189294,
            -0.06631893734354141,
            -0.00377931144265115,
            0.00654624639456746,
            -0.0037793114426511536,
            -0.14517281227855558,
            -0.043310345616707276,
            -0.019924278100189294,
            0.006546246394567455,
            0.01563261307214104,
            -0.04146265931635746,
            -0.019924278100189294,
            -0.04331034561670728,
            -0.01992427810018929,
            0.006546246394567469,
            -0.12438608635158652,
            0.01563261307214104,
            -0.04331034561670728,
        ];
        let expected_overlap = [
            0.5782676622213113,
            0.27040605860744826,
            0.16905811121552125,
            0.27040605860744826,
            -0.07329416130214578,
            -0.4683775637676647,
            0.16905811121552122,
            -0.4683775637676647,
            0.3830390552169406,
        ];
        let expected_gradient = [
            -0.07208186174242072,
            0.1336061230625973,
            -0.11529391870471506,
            -0.035937048297295285,
            -0.10668438425496168,
            -0.011485068112634732,
            0.02352785759155475,
            -0.06669917305557713,
            -0.035937048297295264,
            -0.0359370482972953,
            -0.10668438425496171,
            -0.011485068112634724,
            0.014510904859116179,
            -0.008377507577898562,
            -0.2316534913485436,
            -0.06518421707288793,
            -0.03593704829729527,
            0.019893593545959737,
            0.023527857591554777,
            -0.06669917305557711,
            -0.035937048297295264,
            -0.0651842170728879,
            -0.03593704829729527,
            0.01989359354595974,
            -0.2054767960145178,
            0.02663541812629095,
            -0.0737937515226413,
        ];

        let mut overlap = Array2::<Real>::zeros((16, 16));
        let mut gradient = Array3::<Real>::zeros((3, 16, 16));
        let mut index = 0;
        for col in 1..4 {
            for row in 1..4 {
                overlap[[row, col]] = input_overlap[index];
                index += 1;
            }
        }
        index = 0;
        for col in 1..4 {
            for row in 1..4 {
                for direction in 0..3 {
                    gradient[[direction, row, col]] = input_gradient[index];
                    index += 1;
                }
            }
        }

        diat_trafo_grad_tblite_source(
            &mut overlap,
            &mut gradient,
            &vec,
            1.4991995914,
            1.7481144464,
            4.0,
            4,
            4,
        );

        index = 0;
        for col in 1..4 {
            for row in 1..4 {
                assert!(
                    (overlap[[row, col]] - expected_overlap[index]).abs() <= 2.0e-15,
                    "p-p overlap row={row} col={col}: actual={} expected={}",
                    overlap[[row, col]],
                    expected_overlap[index]
                );
                index += 1;
            }
        }
        index = 0;
        for col in 1..4 {
            for row in 1..4 {
                for direction in 0..3 {
                    assert!(
                        (gradient[[direction, row, col]] - expected_gradient[index]).abs()
                            <= 2.0e-15,
                        "p-p gradient dir={direction} row={row} col={col}: actual={} expected={}",
                        gradient[[direction, row, col]],
                        expected_gradient[index]
                    );
                    index += 1;
                }
            }
        }
    }
}
