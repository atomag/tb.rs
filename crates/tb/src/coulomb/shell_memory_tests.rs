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
fn contracted_quadratic_matches_retained_tensor_oracle() {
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

// Independent scalar energy from tblite get_damat_0d's underlying kernel.
// Same-center terms are geometry-independent and cancel in finite differences.
fn pair_energy(
    mol: &Structure,
    basis: &BasisSet,
    model: &EffectiveCoulomb,
    q: &Array1<f64>,
) -> f64 {
    let hubbard = model.charge.hubbard.as_ref().unwrap();
    let types = model.charge.atom_types.as_ref().unwrap();
    let mut e = 0.0;
    for i in 0..mol.natoms {
        for j in 0..i {
            let r = (mol.positions[i] - mol.positions[j]).norm();
            for si in 0..basis.nsh_at[i] {
                for sj in 0..basis.nsh_at[j] {
                    let gamma = hubbard[[sj, si, types[j], types[i]]];
                    e += q[basis.ish_at[i] + si] * q[basis.ish_at[j] + sj]
                        / (r.powf(model.charge.gexp) + gamma.powf(-model.charge.gexp))
                            .powf(1.0 / model.charge.gexp);
                }
            }
        }
    }
    e
}

#[test]
fn contracted_quadratic_gradient_and_stress_match_energy_differences() {
    let (mol, basis, model, q) = fixture();
    let mut g = Array2::zeros((mol.natoms, 3));
    let mut s = Array2::zeros((3, 3));
    quadratic_shell_coulomb_gradient_sigma_0d_into(&model, &mol, &basis, &q, &mut g, &mut s)
        .unwrap();
    assert!(g.iter().any(|v| v.abs() > 1e-5));
    let h = 1e-5;
    for i in 0..mol.natoms {
        for c in 0..3 {
            let mut p = mol.clone();
            let mut m = mol.clone();
            p.positions[i][c] += h;
            m.positions[i][c] -= h;
            let fd = (pair_energy(&p, &basis, &model, &q) - pair_energy(&m, &basis, &model, &q))
                / (2.0 * h);
            assert!((g[[i, c]] - fd).abs() < 2e-11);
        }
    }
    for c in 0..3 {
        assert!(g.column(c).sum().abs() < 1e-16);
        for d in 0..3 {
            let mut p = mol.clone();
            let mut m = mol.clone();
            for i in 0..mol.natoms {
                p.positions[i][c] += h * mol.positions[i][d];
                m.positions[i][c] -= h * mol.positions[i][d];
            }
            let fd = (pair_energy(&p, &basis, &model, &q) - pair_energy(&m, &basis, &model, &q))
                / (2.0 * h);
            assert!((s[[c, d]] - fd).abs() < 2e-11);
        }
    }
}

#[test]
fn contracted_quadratic_production_releases_old_tensor_owners() {
    let (mol, basis, model, q) = fixture();
    let mut d = Array3::zeros((3, mol.natoms, basis.nsh));
    let mut l = Array3::zeros((3, 3, basis.nsh));
    let mut g = Array2::zeros((mol.natoms, 3));
    let mut s = Array2::zeros((3, 3));
    shell_coulomb_gradient_sigma_into_with_cache_and_scratch(
        &model, &mol, &basis, &q, None, &mut d, &mut l, &mut g, &mut s,
    )
    .unwrap();
    assert!(d.is_empty() && l.is_empty());
    assert!(g.iter().any(|v| v.abs() > 1e-5));
    let expected = g.clone();
    g.fill(0.0);
    s.fill(0.0);
    shell_coulomb_gradient_sigma_into_with_cache_and_scratch(
        &model, &mol, &basis, &q, None, &mut d, &mut l, &mut g, &mut s,
    )
    .unwrap();
    assert!(d.is_empty() && l.is_empty());
    assert_eq!(g, expected);
}

#[test]
fn contracted_quadratic_accepts_strided_charges_and_handles_empty_ranges() {
    let (mol, basis, model, q) = fixture();
    let mut storage = Array1::zeros(2 * q.len());
    storage.slice_mut(s![..;2]).assign(&q);
    let strided = storage.slice_move(s![..;2]);
    let mut g = Array2::zeros((mol.natoms, 3));
    let mut s = Array2::zeros((3, 3));
    let mut expected_g = g.clone();
    let mut expected_s = s.clone();
    quadratic_shell_coulomb_gradient_sigma_0d_into(
        &model,
        &mol,
        &basis,
        &q,
        &mut expected_g,
        &mut expected_s,
    )
    .unwrap();
    quadratic_shell_coulomb_gradient_sigma_0d_into(&model, &mol, &basis, &strided, &mut g, &mut s)
        .unwrap();
    assert_eq!(g, expected_g);
    assert_eq!(s, expected_s);
    let mut partition_g = Array2::zeros((mol.natoms, 3));
    let mut partition_s = [[0.0; 3]; 3];
    for range in [0..0, 0..2, 2..5] {
        accumulate_bilinear_shell_coulomb_0d_range::<true>(
            range,
            &mol,
            &basis,
            model.charge.hubbard.as_ref().unwrap(),
            model.charge.atom_types.as_deref(),
            model.charge.gexp,
            model.charge.hubbard_screening,
            q.as_slice().unwrap(),
            q.as_slice().unwrap(),
            &mut partition_g,
            &mut partition_s,
        );
    }
    assert_eq!(g, partition_g);
    for c in 0..3 {
        for d in 0..3 {
            assert_eq!(s[[c, d]], partition_s[c][d]);
        }
    }
}
