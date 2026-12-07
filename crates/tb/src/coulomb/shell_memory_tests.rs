use super::*;
use mctc::io::Element;
use nalgebra::Point3;

fn fixture() -> (Structure, BasisSet, EffectiveCoulomb, Array1<f64>) {
    let mol = Structure::new(
        vec![
            Element::Carbon,
            Element::Oxygen,
            Element::Hydrogen,
            Element::Sulfur,
            Element::Lithium,
        ],
        vec![
            Point3::new(0.2, -0.3, 0.1),
            Point3::new(2.4, 0.7, -0.8),
            Point3::new(-1.0, 1.2, 0.4),
            Point3::new(1.2, 3.1, -1.1),
            Point3::new(3.2, -0.2, 2.1),
        ],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&mol).unwrap();
    let model = EffectiveCoulomb::from_gfn2(&mol);
    let q = Array1::from_shape_fn(basis.nsh, |i| ((i * 7 % 11) as f64 - 5.0) / 32.0);
    (mol, basis, model, q)
}

#[test]
fn contracted_quadratic_matches_tensor_oracle_and_conserves_force() {
    {
        let (mol, basis, mut model, q) = fixture();
        for exponent in [1.0, 2.0, 1.4] {
            for screening in [None, Some(1.7)] {
                model.charge.gexp = exponent;
                model.charge.hubbard_screening = screening;
                for scale in [1.0, 1.0e-4] {
                    let q = &q * scale;
                    let mut d = Array3::zeros((3, mol.natoms, basis.nsh));
                    let mut l = Array3::zeros((3, 3, basis.nsh));
                    accumulate_shell_coulomb_derivs_0d(
                        &mol,
                        &basis,
                        model.charge.hubbard.as_ref().unwrap(),
                        model.charge.atom_types.as_deref(),
                        exponent,
                        screening,
                        &q,
                        &mut d,
                        &mut l,
                    );
                    let mut expected_g = Array2::from_elem((mol.natoms, 3), 0.125);
                    let mut expected_s = Array2::from_elem((3, 3), -0.25);
                    contract_shell_coulomb_derivs(&q, &d, &l, &mut expected_g, &mut expected_s);
                    let mut g = Array2::from_elem((mol.natoms, 3), 0.125);
                    let mut s = Array2::from_elem((3, 3), -0.25);
                    quadratic_shell_coulomb_gradient_sigma_0d_into(
                        &model, &mol, &basis, &q, &mut g, &mut s,
                    )
                    .unwrap();
                    for (a, b) in g
                        .iter()
                        .chain(s.iter())
                        .zip(expected_g.iter().chain(expected_s.iter()))
                    {
                        assert!(
                            (a - b).abs() < 3e-15,
                            "{a} != {b}, exponent={exponent}, screening={screening:?}"
                        );
                    }
                }
            }
        }
    }
    {
        let (mol, basis, model, q) = fixture();
        let mut g = Array2::zeros((mol.natoms, 3));
        let mut s = Array2::zeros((3, 3));
        quadratic_shell_coulomb_gradient_sigma_0d_into(&model, &mol, &basis, &q, &mut g, &mut s)
            .unwrap();
        assert!(g.iter().any(|v| v.abs() > 1e-5));
        for c in 0..3 {
            assert!(g.column(c).sum().abs() < 1e-16);
        }
    }
}
