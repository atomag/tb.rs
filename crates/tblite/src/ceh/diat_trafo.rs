//! Diatomic frame transformation for CEH
//!
//! Reference: tblite/src/tblite/integral/diat_trafo.f90
//!
//! This module implements the transformation of overlap integrals from Cartesian
//! to diatomic frame, where the z-axis is aligned with the internuclear axis.
//! This allows angular-momentum dependent scaling of the interactions.

use mctc::env::Real;
use ndarray::Array2;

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
}
