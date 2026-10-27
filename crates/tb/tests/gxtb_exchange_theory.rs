//! Theory-only tests; no released executable is needed.
//! SI 149 and 153: papers/gxtb-supporting-information.pdf, rendered pp. 75,77.
//! Spin-summed RHF normalization follows SI 153: at S=I, F=-gamma*P/2.
//! The localized-band gate concerns infinite-crystal accuracy; the raw finite
//! BvK quadrature is a separate, mathematically well-defined approximation.
#![cfg(feature = "gxtb-audit")]

use mctc::io::{read_poscar, CoordinateUnit, PeriodicBoundary, Structure};
use ndarray::{array, Array2};
use serde_json::{json, Value};
use std::{fs::File, path::PathBuf};
use tb::audit::exchange::{
    gxtb_kfock_default_parameter_table, gxtb_mfx_effective_pair_hardness,
    gxtb_mfx_reference_distances_from_tables, gxtb_mfx_shell_hardness, mfx_energy_from_fock,
    mfx_fock_matrix_compact, mfx_screened_gamma_from_effective_hardness,
};
use tb::basis::BasisSet;
use tb::xtb::gxtb::exchange::mulliken::Kernel;

fn structure(name: &str) -> Structure {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(p).unwrap(), CoordinateUnit::Angstrom).unwrap()
}

fn atomic_limit(phase: &str, raw_bvk: bool) -> Value {
    let s = structure(phase);
    let b = BasisSet::new_gfn2(&s).unwrap();
    let mut periodic = gxtb_kfock_default_parameter_table(&s, &b).unwrap();
    if raw_bvk {
        periodic.density = tb::audit::exchange::gxtb_mfx_untruncated_lattice_sum(&s, &b, None).unwrap().0;
    }
    let mut finite = s.clone();
    finite.periodic = PeriodicBoundary::None;
    finite.lattice = None;
    let central = gxtb_kfock_default_parameter_table(&finite, &b).unwrap();
    let expand = |t: &Array2<f64>| {
        Array2::from_shape_fn((b.nao, b.nao), |(i, j)| t[[b.ao2sh[i], b.ao2sh[j]]])
    };
    let gp = expand(&periodic.density);
    let gc = expand(&central.density);
    let overlap = Array2::<f64>::eye(b.nao);
    let carbon = phase == "graphite";
    let make_density = |promoted: bool| {
        let mut p = Array2::<f64>::zeros((b.nao, b.nao));
        for a in 0..s.natoms {
            let sh = b.ish_at[a];
            assert_eq!(b.nao_sh[sh], 1);
            assert_eq!(b.nao_sh[sh + 1], 3);
            let s_ao = b.iao_sh[sh];
            let p_ao = b.iao_sh[sh + 1];
            if carbon {
                p[[p_ao, p_ao]] = 2.0;
                let other = if promoted { p_ao + 1 } else { s_ao };
                p[[other, other]] = 2.0;
            } else {
                let orbital = if promoted { p_ao } else { s_ao };
                p[[orbital, orbital]] = 1.0;
            }
        }
        p
    };
    let energy = |gamma: &Array2<f64>, p: &Array2<f64>| {
        let f = mfx_fock_matrix_compact(overlap.view(), p.view(), gamma.view()).unwrap();
        mfx_energy_from_fock(f.view(), p.view()).unwrap() / s.natoms as f64
    };
    let mut records = Vec::new();
    for promoted in [false, true] {
        let p = make_density(promoted);
        let raw = energy(&gp, &p);
        let exact = energy(&gc, &p);
        let derived = -0.25
            * (0..b.nao)
                .map(|i| (gp[[i, i]] - gc[[i, i]]) * p[[i, i]].powi(2))
                .sum::<f64>()
            / s.natoms as f64;
        assert!((raw - exact - derived).abs() < 1e-11);
        records.push(json!({"promoted":promoted,"raw_gamma_mfx_hartree_per_atom":raw,
            "localized_band_exact_mfx_hartree_per_atom":exact,"self_alias_hartree_per_atom":raw-exact,
            "density_electrons_per_atom":p.diag().sum()/s.natoms as f64,
            "orthogonal_density_min":p.diag().iter().copied().fold(f64::INFINITY,f64::min),
            "orthogonal_density_max":p.diag().iter().copied().fold(0.0,f64::max)}));
    }
    let v = |i: usize, k: &str| records[i][k].as_f64().unwrap();
    json!({"phase":phase,"scope":"orthogonal localized-band limit of MFX only; no SCF and no voltage prediction",
        "rows":records,"extra_s_to_p_bias_hartree_per_atom":v(1,"self_alias_hartree_per_atom")-v(0,"self_alias_hartree_per_atom"),
        "shell_self_alias_hartree":[periodic.density[[0,0]]-central.density[[0,0]],periodic.density[[1,1]]-central.density[[1,1]]]})
}

#[test]
fn gamma_mfx_self_alias_and_shell_promotion_are_analytic() {
    for phase in ["graphite", "liBcc"] {
        let r = atomic_limit(phase, true);
        assert!(r["extra_s_to_p_bias_hartree_per_atom"].as_f64().unwrap() < -1.0);
        println!("EXCHANGE_THEORY {}", r);
    }
}

#[test]
fn gamma_mfx_matches_exact_localized_band_limit() {
    let r = atomic_limit("graphite", false);
    println!("EXCHANGE_THEORY {}", r);
    let error = r["rows"][0]["self_alias_hartree_per_atom"]
        .as_f64()
        .unwrap()
        .abs();
    assert!(error<1e-8,"physical Gamma fails localized-band MFX limit by {error:e} Ha/atom");
}

// Explicit translation-index convolution, independent of dense supercell dot.
fn conv(a: &[Array2<f64>], b: &[Array2<f64>]) -> Vec<Array2<f64>> {
    let n = a.len();
    let d = a[0].nrows();
    (0..n)
        .map(|r| {
            Array2::from_shape_fn((d, d), |(i, j)| {
                let mut v = 0.0;
                for t in 0..n {
                    for k in 0..d {
                        v += a[t][[i, k]] * b[(r + n - t) % n][[k, j]];
                    }
                }
                v
            })
        })
        .collect()
}
fn had(a: &[Array2<f64>], b: &[Array2<f64>]) -> Vec<Array2<f64>> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}
fn dense(a: &[Array2<f64>]) -> Array2<f64> {
    let n = a.len();
    let d = a[0].nrows();
    Array2::from_shape_fn((n * d, n * d), |(i, j)| {
        a[(j / d + n - i / d) % n][[i % d, j % d]]
    })
}

#[test]
fn gamma_dense_mfx_matches_explicit_bvk_image_convolution() {
    let s1 = array![[0.10, 0.03], [-0.01, 0.08]];
    let p1 = array![[0.07, 0.02], [0.01, 0.06]];
    let g1 = array![[0.20, 0.13], [0.16, 0.21]];
    let s = vec![
        array![[1.0, 0.1], [0.1, 1.1]],
        s1.clone(),
        s1.t().to_owned(),
    ];
    let p = vec![
        array![[0.6, 0.07], [0.07, 0.4]],
        p1.clone(),
        p1.t().to_owned(),
    ];
    let g = vec![
        array![[0.9, 0.6], [0.6, 0.8]],
        g1.clone(),
        g1.t().to_owned(),
    ];
    let sp = conv(&s, &p);
    let ps = conv(&p, &s);
    let terms = [
        conv(&had(&g, &sp), &s),
        had(&g, &conv(&sp, &s)),
        conv(&conv(&s, &had(&g, &p)), &s),
        conv(&s, &had(&ps, &g)),
    ];
    let f: Vec<_> = (0..s.len())
        .map(|r| (&terms[0][r] + &terms[1][r] + &terms[2][r] + &terms[3][r]) * (-0.125))
        .collect();
    let (sd, pd, gd) = (dense(&s), dense(&p), dense(&g));
    let actual = mfx_fock_matrix_compact(sd.view(), pd.view(), gd.view()).unwrap();
    let expected = dense(&f);
    let err = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(err < 1e-13, "BvK image contraction error {err:e}");
    println!(
        "EXCHANGE_THEORY {}",
        json!({"kind":"independent_image_convolution","fock_abs_error":err,
        "nonorthogonal":true,"image_count":3,"ao_per_image":2,"scope":"MFX SI153 at finite BvK quadrature; no combined onsite proof"})
    );
}

#[test]
fn default_exchange_screening_asymptote_is_exponential() {
    for phase in ["graphite", "liBcc"] {
        let s = structure(phase);
        let k = Kernel::gxtb_2025_defaults();
        let r0 = gxtb_mfx_reference_distances_from_tables(&s).unwrap()[[0, 0]];
        let z = s.elements[0].atomic_number() as usize;
        let u = gxtb_mfx_shell_hardness(z, 1).unwrap();
        let u = gxtb_mfx_effective_pair_hardness(u, u, 1.0, 1, 1, false).unwrap();
        let beta = k.screening_intercept + k.screening_reference_distance_slope * r0;
        assert!(beta < 0.0);
        let rows: Vec<_> = [5.0, 10.0, 20.0, 50.0, 100.0, 200.0]
            .into_iter()
            .map(|r| {
                let gamma = mfx_screened_gamma_from_effective_hardness(r, r0, u, k).unwrap();
                json!({"distance_bohr":r,"gamma_hartree":gamma,"r_gamma":r*gamma,
                "screening_length_bohr":(-beta*r).exp()/u})
            })
            .collect();
        assert!(rows.last().unwrap()["r_gamma"].as_f64().unwrap() < 1e-8);
        println!(
            "EXCHANGE_THEORY {}",
            json!({"kind":"screening_asymptote","phase":phase,
            "beta_inverse_bohr":beta,"effective_hardness_hartree":u,"r0_bohr":r0,
            "rows":rows,"paper_prose_describes_decaying_screening":true,
            "sign_change_applied":false,"scope":"paper-intent versus recovered-parameter conflict; provenance unresolved"})
        );
    }
}
