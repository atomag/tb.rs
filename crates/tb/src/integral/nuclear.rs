//! Nuclear attraction integral calculation

use crate::basis::r#type::BasisSet;
use crate::integral::overlap::MSAO;
pub use ::integral::tblite::nuclear::{
    boys_function, nuclear_3d, nuclear_cgto, AuxHermite, LX,
};
use mctc::env::{Real, Result};
use mctc::io::Structure;
use ndarray::Array2;

pub fn compute_nuclear(basis: &BasisSet, structure: &Structure) -> Result<Array2<Real>> {
    let nao = basis.nao;
    let mut nuclear = Array2::zeros((nao, nao));

    for iat in 0..structure.natoms {
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        let ri = [
            structure.positions[iat].x,
            structure.positions[iat].y,
            structure.positions[iat].z,
        ];

        for jat in 0..structure.natoms {
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let rj = [
                structure.positions[jat].x,
                structure.positions[jat].y,
                structure.positions[jat].z,
            ];

            let vec = [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let ish_type = basis.sh2type[ish];
                let ii = basis.iao_sh[ish];

                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    let jsh_type = basis.sh2type[jsh];
                    let jj = basis.iao_sh[jsh];

                    let cgtoi = &basis.cgtos[local_ish * basis.nsh_id.len() + ish_type][0];
                    let cgtoj = &basis.cgtos[local_jsh * basis.nsh_id.len() + jsh_type][0];

                    for k in 0..structure.natoms {
                        let znuc = structure.elements[k].atomic_number() as Real;
                        let r_nuc = [
                            structure.positions[k].x,
                            structure.positions[k].y,
                            structure.positions[k].z,
                        ];

                        let v =
                            nuclear_cgto(cgtoj, cgtoi, r2, &vec, &ri, basis.intcut, znuc, &r_nuc);

                        let nao_i = MSAO[cgtoi.angular];
                        let nao_j = MSAO[cgtoj.angular];
                        for iao in 0..nao_i {
                            for jao in 0..nao_j {
                                nuclear[[jj + jao, ii + iao]] += v[[jao, iao]];
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(nuclear)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_boys_recurrence_relation() {
        let xs = [0.02, 0.1, 1.0, 3.0, 8.0];
        for &x in &xs {
            for n in 0..8 {
                let fnv = boys_function(n, x);
                let fn1 = boys_function(n + 1, x);
                let lhs = (2.0 * n as Real + 1.0) * fnv;
                let rhs = 2.0 * x * fn1 + (-x).exp();
                assert!(
                    (lhs - rhs).abs() < 1e-10,
                    "n={}, x={}, lhs={}, rhs={}",
                    n,
                    x,
                    lhs,
                    rhs
                );
            }
        }
    }

    #[test]
    fn test_auxiliary_hermite_recurrence_identity() {
        let p = 1.7;
        let pc = [0.3, -0.4, 0.2];
        let mut aux = AuxHermite::new(4, 3, 2, pc, p);

        let lhs = aux.r(3, 1, 0, 0);
        let rhs = 2.0 * aux.r(1, 1, 0, 1) + pc[0] * aux.r(2, 1, 0, 1);
        assert!((lhs - rhs).abs() < 1e-12, "lhs={}, rhs={}", lhs, rhs);

        let lhs_y = aux.r(0, 2, 1, 0);
        let rhs_y = aux.r(0, 0, 1, 1) + pc[1] * aux.r(0, 1, 1, 1);
        assert!(
            (lhs_y - rhs_y).abs() < 1e-12,
            "lhs={}, rhs={}",
            lhs_y,
            rhs_y
        );
    }

    #[test]
    fn test_nuclear_ss_matches_closed_form() {
        let ai = 0.8;
        let aj = 1.1;
        let p = ai + aj;
        let znuc = 6.0;

        let a = [0.2, -0.1, 0.5];
        let b = [-0.4, 0.3, 0.0];
        let c = [0.7, -0.2, 0.1];

        let vec = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let rpi = [-vec[0] * aj / p, -vec[1] * aj / p, -vec[2] * aj / p];
        let rpj = [vec[0] * ai / p, vec[1] * ai / p, vec[2] * ai / p];

        let p_center = [a[0] + rpi[0], a[1] + rpi[1], a[2] + rpi[2]];
        let pc = [p_center[0] - c[0], p_center[1] - c[1], p_center[2] - c[2]];

        let li = [0, 0, 0];
        let lj = [0, 0, 0];

        let v = nuclear_3d(&rpj, &rpi, &lj, &li, pc, p, znuc);

        let t = p * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]);
        let expected = -znuc * (2.0 * std::f64::consts::PI / p) * boys_function(0, t);

        assert!(
            (v - expected).abs() < 1e-12,
            "v={}, expected={}",
            v,
            expected
        );
    }

    #[test]
    fn test_nuclear_symmetry_swap_centers() {
        let ai = 0.7;
        let aj = 1.3;
        let p = ai + aj;
        let znuc = 1.0;

        let a = [0.3, -0.2, 0.4];
        let b = [-0.5, 0.1, -0.3];
        let c = [0.2, 0.2, 0.2];

        let vec = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let rpi = [-vec[0] * aj / p, -vec[1] * aj / p, -vec[2] * aj / p];
        let rpj = [vec[0] * ai / p, vec[1] * ai / p, vec[2] * ai / p];

        let p_center = [a[0] + rpi[0], a[1] + rpi[1], a[2] + rpi[2]];
        let pc = [p_center[0] - c[0], p_center[1] - c[1], p_center[2] - c[2]];

        let li = [1, 0, 0];
        let lj = [0, 1, 1];

        let vab = nuclear_3d(&rpj, &rpi, &lj, &li, pc, p, znuc);
        let vba = nuclear_3d(&rpi, &rpj, &li, &lj, pc, p, znuc);

        assert!((vab - vba).abs() < 1e-12, "vab={}, vba={}", vab, vba);
    }
}
