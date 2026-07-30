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
        harmtr_ceh_compatibility,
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
pub fn diat_trafo_released_gxtb(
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
        harmtr_released_gxtb_accumulation,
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
fn harmtr_released_gxtb_accumulation(maxl: usize, vec: &[Real; 3]) -> Array2<Real> {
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
fn harmtr_ceh_compatibility(maxl: usize, vec: &[Real; 3]) -> Array2<Real> {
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
                let b1 = 1 * dim * dim + i * dim + j;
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
#[allow(clippy::too_many_arguments)]
#[cfg(all(test, feature = "fixtures"))]
fn diat_trafo_grad_tblite_source_traced(
    block_overlap: &mut Array2<Real>,
    block_doverlap: &mut Array3<Real>,
    vec: &[Real; 3],
    ksig: Real,
    kpi: Real,
    kdel: Real,
    nsh_j: usize,
    nsh_i: usize,
) -> Vec<DiatTrafoGradGemmTrace> {
    let mut trace = Vec::new();
    diat_trafo_grad_tblite_source_impl(
        block_overlap,
        block_doverlap,
        vec,
        ksig,
        kpi,
        kdel,
        nsh_j,
        nsh_i,
        Some(&mut trace),
    );
    trace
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
    fn test_harmtr_matches_value_matrix_returned_by_d_harmtr_through_d_shells() {
        // Both routines translate the same checked-in Fortran transformation.
        // `d_harmtr` carries three direction-specific pole frames, while away
        // from a pole each value matrix must be identical to `harmtr`.
        let vec = [0.73, -0.41, 0.29];
        for maxl in 1..=2 {
            let expected = harmtr(maxl, &vec);
            let dim = SDIM[maxl];
            let mut actual = Array1::<Real>::zeros(3 * dim * dim);
            let mut derivative = Array1::<Real>::zeros(3 * dim * dim);
            d_harmtr(maxl, &vec, &mut actual, &mut derivative);
            for i in 0..dim {
                for j in 0..dim {
                    assert_eq!(
                        actual[2 * dim * dim + i * dim + j],
                        expected[[i, j]],
                        "maxl={maxl}, row={i}, column={j}"
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(feature = "fixtures")]
    fn test_diat_trafo_dd_matches_released_mno2_h0_boundary() {
        // Named released-binary boundary captured from
        // `tblite_integral_diat_trafo_mp_diat_trafo_.V` while its caller was
        // `tblite_xtb_h0_mp_get_hamiltonian_.V`. This pins the complete
        // transform/scale/back-transform contract, including numerical order,
        // independently of a live SCF residual.
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/gxtb/component_boundary/mno2_diat_trafo_dd.json"
        ))
        .expect("released MnO2 d-d transform fixture");
        assert_eq!(
            fixture["binary_sha256"],
            "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
        );
        assert_eq!(
            fixture["function"],
            "tblite_integral_diat_trafo_mp_diat_trafo_.V"
        );

        let vec_values = fixture["vec"].as_array().expect("vec");
        let vec = [
            vec_values[0].as_f64().unwrap(),
            vec_values[1].as_f64().unwrap(),
            vec_values[2].as_f64().unwrap(),
        ];
        let input = fixture["input_fortran_column_major"]
            .as_array()
            .expect("input matrix");
        let expected = fixture["output_fortran_column_major"]
            .as_array()
            .expect("output matrix");
        assert_eq!(input.len(), 81);
        assert_eq!(expected.len(), 81);

        let mut actual = Array2::<Real>::zeros((9, 9));
        for col in 0..9 {
            for row in 0..9 {
                actual[[row, col]] = input[col * 9 + row].as_f64().unwrap();
            }
        }
        diat_trafo_released_gxtb(
            &mut actual,
            &vec,
            fixture["ksig"].as_f64().unwrap(),
            fixture["kpi"].as_f64().unwrap(),
            fixture["kdel"].as_f64().unwrap(),
            3,
            3,
        );

        let mut max_error = 0.0_f64;
        let mut worst = (0, 0);
        for col in 0..9 {
            for row in 0..9 {
                let error = (actual[[row, col]] - expected[col * 9 + row].as_f64().unwrap()).abs();
                if error > max_error {
                    max_error = error;
                    worst = (row, col);
                }
            }
        }
        assert!(
            max_error <= 2.0e-18,
            "released MnO2 d-d transform max error {max_error:.16e} at {worst:?}"
        );
    }

    #[test]
    #[cfg(feature = "fixtures")]
    fn test_diat_trafo_grad_matches_released_uo2cl2_spdf_boundary() {
        // Released x86 boundary capture from the first maxlj=3 H0-gradient
        // call in UO2Cl2. The caller owns full 16x16 work arrays while the
        // maxl arguments select the active 16x4 spdf-by-sp window.
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/gxtb/component_boundary/uo2cl2_diat_trafo_grad.json"
        ))
        .expect("released UO2Cl2 spdf gradient fixture");
        assert_eq!(
            fixture["provenance"]["binary_sha256"],
            "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
        );
        assert_eq!(fixture["gemm_calls"].as_array().unwrap().len(), 52);

        let dimj = fixture["dimensions"]["dimj"].as_u64().unwrap() as usize;
        let dimi = fixture["dimensions"]["dimi"].as_u64().unwrap() as usize;
        assert_eq!((dimj, dimi), (16, 4));
        let vec_values = fixture["vec"].as_array().expect("vec");
        let vec = [
            vec_values[0].as_f64().unwrap(),
            vec_values[1].as_f64().unwrap(),
            vec_values[2].as_f64().unwrap(),
        ];

        let input_overlap = fixture["entry"]["overlap"]["values"]
            .as_array()
            .expect("entry overlap");
        let input_doverlap = fixture["entry"]["doverlap"]["values"]
            .as_array()
            .expect("entry derivative");
        let expected_overlap = fixture["return"]["overlap"]["values"]
            .as_array()
            .expect("return overlap");
        let expected_doverlap = fixture["return"]["doverlap"]["values"]
            .as_array()
            .expect("return derivative");

        let capacity = 16;
        let mut overlap = Array2::<Real>::zeros((dimj, dimi));
        let mut doverlap = Array3::<Real>::zeros((3, dimj, dimi));
        for col in 0..dimi {
            for row in 0..dimj {
                overlap[[row, col]] = input_overlap[col * capacity + row].as_f64().unwrap();
                for direction in 0..3 {
                    doverlap[[direction, row, col]] = input_doverlap
                        [(col * capacity + row) * 3 + direction]
                        .as_f64()
                        .unwrap();
                }
            }
        }

        diat_trafo_grad_tblite_source(
            &mut overlap,
            &mut doverlap,
            &vec,
            fixture["ksig"].as_f64().unwrap(),
            fixture["kpi"].as_f64().unwrap(),
            fixture["kdel"].as_f64().unwrap(),
            fixture["maxlj"].as_u64().unwrap() as usize + 1,
            fixture["maxli"].as_u64().unwrap() as usize + 1,
        );

        let mut max_overlap_error = 0.0_f64;
        let mut max_doverlap_error = 0.0_f64;
        for col in 0..dimi {
            for row in 0..dimj {
                max_overlap_error = max_overlap_error.max(
                    (overlap[[row, col]]
                        - expected_overlap[col * capacity + row].as_f64().unwrap())
                    .abs(),
                );
                for direction in 0..3 {
                    max_doverlap_error = max_doverlap_error.max(
                        (doverlap[[direction, row, col]]
                            - expected_doverlap[(col * capacity + row) * 3 + direction]
                                .as_f64()
                                .unwrap())
                        .abs(),
                    );
                }
            }
        }
        eprintln!(
            "UO2Cl2 staged spdf boundary overlap={max_overlap_error:.16e} derivative={max_doverlap_error:.16e}"
        );
        assert!(
            max_overlap_error <= 2.0e-15,
            "released UO2Cl2 overlap max error {max_overlap_error:.16e}"
        );
        assert!(
            max_doverlap_error <= 2.0e-15,
            "released UO2Cl2 derivative max error {max_doverlap_error:.16e}"
        );
    }

    #[test]
    #[cfg(feature = "fixtures")]
    fn test_diat_trafo_grad_uses_released_uo2cl2_52_gemm_topology() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/gxtb/component_boundary/uo2cl2_diat_trafo_grad.json"
        ))
        .expect("released UO2Cl2 spdf gradient fixture");
        let expected = fixture["gemm_calls"].as_array().expect("GEMM calls");

        let mut overlap = Array2::<Real>::zeros((16, 4));
        let mut doverlap = Array3::<Real>::zeros((3, 16, 4));
        for row in 0..16 {
            for col in 0..4 {
                overlap[[row, col]] = ((row * 7 + col * 3 + 1) as Real).sin() * 0.1;
                for direction in 0..3 {
                    doverlap[[direction, row, col]] =
                        ((direction * 71 + row * 7 + col * 3 + 2) as Real).cos() * 0.03;
                }
            }
        }
        let trace = diat_trafo_grad_tblite_source_traced(
            &mut overlap,
            &mut doverlap,
            &[0.73, -0.41, 0.29],
            2.033712651904366,
            2.422718122487388,
            3.7333333333333334,
            4,
            2,
        );

        assert_eq!(trace.len(), 52);
        for (index, (actual, expected)) in trace.iter().zip(expected).enumerate() {
            let shape = |field: &str| {
                expected[field]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|value| value.as_u64().unwrap() as usize)
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                actual.stage,
                expected["stage"].as_str().unwrap(),
                "call {index}"
            );
            assert_eq!(actual.a_shape, shape("a_shape"), "call {index} A shape");
            assert_eq!(actual.b_shape, shape("b_shape"), "call {index} B shape");
            assert_eq!(actual.c_shape, shape("c_shape"), "call {index} C shape");
            assert_eq!(
                actual.transa,
                expected["transa"].as_str().unwrap(),
                "call {index}"
            );
            assert_eq!(
                actual.transb,
                expected["transb"].as_str().unwrap(),
                "call {index}"
            );
            assert_eq!(
                actual.alpha,
                expected["alpha"].as_f64().unwrap(),
                "call {index}"
            );
            assert_eq!(
                actual.beta,
                expected["beta"].as_f64().unwrap(),
                "call {index}"
            );
        }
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
        diat_trafo_released_gxtb(&mut overlap, &vec, 2.5699512641058604, 0.0, 3.5, 2, 2);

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
    fn test_d_harmtr_preserves_embedded_spd_derivatives_with_inert_f_and_g_shells() {
        // tblite leaves f/g harmonics unrotated, but adding either shell must not
        // erase the already constructed s/p/d rotation derivatives.  Compare the
        // embedded top-left block directly so this remains independent of any
        // g-xTB parametrization or caller contraction.
        let vec = [0.73, -0.41, 0.29];
        let spd_dim = SDIM[2];
        let mut spd_trafo = Array1::<Real>::zeros(3 * spd_dim * spd_dim);
        let mut spd_dtrafo = Array1::<Real>::zeros(3 * spd_dim * spd_dim);
        d_harmtr(2, &vec, &mut spd_trafo, &mut spd_dtrafo);

        for maxl in [3, 4] {
            let dim = SDIM[maxl];
            let mut extended_trafo = Array1::<Real>::zeros(3 * dim * dim);
            let mut extended_dtrafo = Array1::<Real>::zeros(3 * dim * dim);
            d_harmtr(maxl, &vec, &mut extended_trafo, &mut extended_dtrafo);

            for ic in 0..3 {
                for i in 0..spd_dim {
                    for j in 0..spd_dim {
                        let expected = spd_dtrafo[ic * spd_dim * spd_dim + i * spd_dim + j];
                        let actual = extended_dtrafo[ic * dim * dim + i * dim + j];
                        assert_eq!(
                            actual, expected,
                            "maxl={maxl}, component={ic}, row={i}, column={j}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_spdf_diatomic_transform_gradient_matches_value_finite_difference() {
        // Exercise lower-shell rotations inside a full spdf block.  With a
        // coordinate-independent source overlap, diat_trafo_grad must be the
        // Cartesian derivative of diat_trafo itself.
        let vec = [0.73, -0.41, 0.29];
        let mut source = Array2::<Real>::zeros((16, 16));
        for i in 0..16 {
            for j in 0..16 {
                source[[i, j]] = (((i + 2) * (j + 3) + 5) as Real).sin() * 0.07;
            }
        }

        let mut analytic_overlap = source.clone();
        let mut analytic_gradient = Array3::<Real>::zeros((3, 16, 16));
        diat_trafo_grad_tblite_source(
            &mut analytic_overlap,
            &mut analytic_gradient,
            &vec,
            1.37,
            0.83,
            1.11,
            4,
            4,
        );

        let step = 1.0e-6;
        for ic in 0..3 {
            let mut plus_vec = vec;
            let mut minus_vec = vec;
            plus_vec[ic] += step;
            minus_vec[ic] -= step;
            let mut plus = source.clone();
            let mut minus = source.clone();
            diat_trafo_tblite_source(&mut plus, &plus_vec, 1.37, 0.83, 1.11, 4, 4);
            diat_trafo_tblite_source(&mut minus, &minus_vec, 1.37, 0.83, 1.11, 4, 4);

            for i in 0..16 {
                for j in 0..16 {
                    let finite_difference = (plus[[i, j]] - minus[[i, j]]) / (2.0 * step);
                    assert!(
                        (analytic_gradient[[ic, i, j]] - finite_difference).abs() < 2.0e-9,
                        "component={ic}, row={i}, column={j}: analytic={}, finite_difference={finite_difference}",
                        analytic_gradient[[ic, i, j]],
                    );
                }
            }
        }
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
