use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array2;
use serde_json::Value;
use std::path::PathBuf;
use tb::xtb::revgxtb::{MatchedExternalRHF, PhysicalExternalSpace, PhysicalRHF};
use tb::xtb::{Gxtb, ScfOptions};
fn helium() -> Structure {
    Structure::new(vec![Element::HE], vec![Point3::origin()]).unwrap()
}
fn scalar(x: f64) -> Array2<f64> {
    Array2::from_elem((1, 1), x)
}
#[test]
fn one_center_coulomb_energy_and_exchange_are_counted_once() {
    // Two electrons in a normalized hydrogenic 1s orbital, Z=zeta=2:
    // h=-Z^2/2=-2 and (ss|ss)=5*zeta/8=1.25 Hartree.
    // This is a finite one-orbital HF trial, with no exact-helium claim.
    let model = PhysicalRHF::new(helium(), scalar(1.), scalar(-2.), vec![1.25]).unwrap();
    let (e, f) = model.energy_fock(&scalar(2.)).unwrap();
    assert_eq!(e, -2.75);
    assert_eq!(f[[0, 0]], -0.75);
    assert!(model.energy_fock(&scalar(1.)).is_err());
    assert!(model.energy_fock(&scalar(f64::NAN)).is_err());
}
#[test]
fn metric_electron_and_element_domains_are_checked() {
    for s in [0., -1., f64::NAN] {
        assert!(PhysicalRHF::new(helium(), scalar(s), scalar(-2.), vec![1.25]).is_err());
    }
    let mut charged = helium();
    charged.total_charge = 1.;
    assert!(PhysicalRHF::new(charged, scalar(1.), scalar(-2.), vec![1.25]).is_err());
    let li = Structure::new(vec![Element::Lithium], vec![Point3::origin()]).unwrap();
    assert!(PhysicalRHF::new(li, scalar(1.), scalar(-2.), vec![1.25]).is_err());
    assert!(PhysicalRHF::new(helium(), scalar(1.), scalar(-2.), vec![1.25, 0.]).is_err());
    let mut eri = vec![0.; 16];
    eri[1] = 0.1;
    assert!(PhysicalRHF::new(helium(), Array2::eye(2), Array2::eye(2), eri).is_err());
}

fn mat(v: &Value) -> Array2<f64> {
    let a = v.as_array().unwrap();
    let n = a.len();
    let m = a[0].as_array().unwrap().len();
    Array2::from_shape_fn((n, m), |(i, j)| v[i][j].as_f64().unwrap())
}

#[test]
fn pure_rust_external_space_matches_independent_coulomb_integrals_and_gradients() {
    let options = ScfOptions {
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 200,
        ..Default::default()
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/revgxtb-external-matching-20261023");
    for (suffix, scales) in [("p1", &[1.0][..]), ("p2", &[1.0, 0.5][..])] {
        let fixture_path = root.join(format!("physical-integrals-{suffix}.json"));
        let data: Value = serde_json::from_slice(&std::fs::read(fixture_path).unwrap()).unwrap();
        for row in data["rows"].as_array().unwrap() {
            let z: Vec<Element> = row["z"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| match x.as_u64().unwrap() {
                    1 => Element::H,
                    2 => Element::HE,
                    _ => unreachable!(),
                })
                .collect();
            let pos: Vec<Point3<f64>> = row["positions_bohr"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| {
                    Point3::new(
                        r[0].as_f64().unwrap(),
                        r[1].as_f64().unwrap(),
                        r[2].as_f64().unwrap(),
                    )
                })
                .collect();
            let mut mol = Structure::new(z, pos).unwrap();
            mol.total_charge = row["charge"].as_f64().unwrap();
            let mut calc = Gxtb::default().prepare(mol).unwrap();
            assert!(calc.energy(&options).unwrap().convergence.converged);
            let state = calc.state().unwrap().unwrap();

            let space = PhysicalExternalSpace::from_native(&calc, scales).unwrap();
            let ref_s = mat(&row["overlap"]);
            let max_s_err = space
                .physical
                .overlap()
                .iter()
                .zip(&ref_s)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_s_err < 1e-13, "{suffix} overlap error {max_s_err}");

            for dim in 0..3 {
                let ref_d = mat(&row["dipoles"][dim]);
                let max_d_err = space.dipoles[dim]
                    .iter()
                    .zip(&ref_d)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(max_d_err < 1e-13, "{suffix} dipole[{dim}] error {max_d_err}");
            }

            let oracle_p = mat(&row["oracle_density"]);
            let (e_rust, f_rust) = space.physical.energy_fock(&oracle_p).unwrap();
            let e_ref = row["oracle_energy"].as_f64().unwrap();
            let f_ref = mat(&row["oracle_fock"]);
            let e_err = (e_rust - e_ref).abs();
            let f_err = f_rust
                .iter()
                .zip(&f_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                e_err < 1e-12 && f_err < 1e-12,
                "{suffix} RHF oracle energy_err={e_err} fock_err={f_err}"
            );

            // End-to-end pure-Rust MatchedExternalRHF preparation and derivative check.
            let matched =
                MatchedExternalRHF::prepare_from_space(&calc, &options, state, &space).unwrap();
            let dim = matched.dimension();
            let x: Vec<f64> = (0..dim).map(|i| 0.02 * ((i + 1) as f64).sin()).collect();
            let eval = matched.evaluate(&x, Some(&space.dipoles[2])).unwrap();
            let mut plus = x.clone();
            let mut minus = x.clone();
            let h = 1e-5;
            plus[0] += h;
            minus[0] -= h;
            let fd = (matched
                .evaluate(&plus, Some(&space.dipoles[2]))
                .unwrap()
                .energy_hartree
                - matched
                    .evaluate(&minus, Some(&space.dipoles[2]))
                    .unwrap()
                    .energy_hartree)
                / (2.0 * h);
            assert!((fd - eval.gradient[0]).abs() < 1e-8);
        }
    }
}
