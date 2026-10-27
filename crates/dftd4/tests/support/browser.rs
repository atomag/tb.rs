//! Browser fixtures use the existing independent CPU image-sum oracle.
use super::*;
#[path = "periodic_oracle.rs"]
mod oracle;

#[test]
fn browser_reference() {
    let h = 1e-4;
    for periodic in [false, true] {
        let mut s = fixture();
        if periodic {
            s = s.with_lattice(
                Lattice::new(nalgebra::Matrix3::identity() * 24.0),
                PeriodicBoundary::Bulk,
            );
        }
        for (name, rev, eeq, damping) in [
            ("d4-supplied", false, false, "pbe"),
            ("revd4-supplied", true, false, "gxtb"),
            ("d4-eeq", false, true, "pbe"),
            ("r2scan-supplied", false, false, "r2scan"),
            ("r2scan-eeq", false, true, "r2scan"),
        ] {
            let model: Model = if rev {
                RevD4Model::new(&s).into()
            } else {
                D4Model::new(&s, D4QMod::Eeq).into()
            };
            let mut options = Options::gxtb();
            if !rev {
                options.damping = Damping::Rational(if damping == "pbe" {
                    RationalDampingParameters::new(1.0, 0.95948085, 1.0, 0.38574991, 4.80688534)
                } else {
                    RationalDampingParameters::new(1.0, 0.60187490, 1.0, 0.51559235, 5.77342911)
                });
            }
            let supplied = vec![0.3, -0.45, -0.1, 0.15, 0.2, -0.1];
            let charges = |structure: &Structure| {
                if eeq {
                    charges::Eeq2019State::new(structure, 0.0)
                        .unwrap()
                        .charges()
                        .to_vec()
                } else {
                    supplied.clone()
                }
            };
            let energy = |structure: &Structure| {
                oracle::scalar_periodic(structure, &model, &charges(structure), options)
                    .iter()
                    .sum::<f64>()
            };
            let q = charges(&s);
            let value = energy(&s);
            let mut gradient = vec![[0.0; 3]; s.natoms];
            let mut potential = vec![0.0; s.natoms];
            for i in 0..s.natoms {
                for k in 0..3 {
                    let mut plus = s.clone();
                    let mut minus = s.clone();
                    plus.positions[i][k] += h;
                    minus.positions[i][k] -= h;
                    gradient[i][k] = (energy(&plus) - energy(&minus)) / (2.0 * h);
                }
                let mut plus = q.clone();
                let mut minus = q.clone();
                plus[i] += h;
                minus[i] -= h;
                potential[i] = (oracle::scalar_periodic(&s, &model, &plus, options)
                    .iter()
                    .sum::<f64>()
                    - oracle::scalar_periodic(&s, &model, &minus, options)
                        .iter()
                        .sum::<f64>())
                    / (2.0 * h);
            }
            let mut sigma = [[0.0; 3]; 3];
            for a in 0..3 {
                for b in 0..3 {
                    let deform = |step: f64| {
                        let mut f = nalgebra::Matrix3::identity();
                        f[(a, b)] += step;
                        let mut out = s.clone();
                        for p in &mut out.positions {
                            *p = Point3::from(f * p.coords);
                        }
                        if let Some(lattice) = &s.lattice {
                            out.lattice = Some(Lattice::new(f * lattice.vectors));
                        }
                        out
                    };
                    sigma[a][b] = (energy(&deform(h)) - energy(&deform(-h))) / (2.0 * h);
                }
            }
            let positions: Vec<[f64; 3]> = s.positions.iter().map(|p| [p.x, p.y, p.z]).collect();
            let elements: Vec<_> = s.elements.iter().map(|e| e.symbol()).collect();
            let cell = if periodic {
                "[[24.0,0.0,0.0],[0.0,24.0,0.0],[0.0,0.0,24.0]]"
            } else {
                "null"
            };
            let charge_json = if eeq {
                "null".into()
            } else {
                format!("{supplied:?}")
            };
            println!("BROWSER_D4_ORACLE {{\"name\":\"{name}-{periodic}\",\"input\":{{\"elements\":{elements:?},\"positions_bohr\":{positions:?},\"cell_bohr\":{cell},\"model\":{:?},\"damping\":{:?},\"charge_model\":{:?},\"charges\":{charge_json},\"total_charge\":0.0}},\"energy_hartree\":{value},\"gradient\":{gradient:?},\"sigma\":{sigma:?},\"charge_potential\":{potential:?}}}", if rev {"revd4"} else {"d4"}, damping, if eeq {"eeq2019"} else {"supplied"});
            assert!(value.is_finite() && value.abs() > 1e-5);
            assert!(gradient.iter().flatten().all(|v| v.is_finite()));
        }
    }
}
