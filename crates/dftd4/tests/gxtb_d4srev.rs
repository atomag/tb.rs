use dftd4::model::{dzeta_tanh, zeta_tanh, D4Model, D4QMod, GxtbD4SRevModel};
use mctc::io::{Element, Structure};
use nalgebra::Point3;

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual {actual:.16e} expected {expected:.16e} diff {:.3e} tol {tol:.3e}",
        (actual - expected).abs()
    );
}

#[test]
fn zeta_tanh_matches_si_eq_167_and_decompiled_utility() {
    // H row from the closed x64 `dftd4_data_tanh::tanh_params` table.
    let (aa, ba, ca, da): (f64, f64, f64, f64) = (3.59492496, -3.59492496, 1.61471003, 0.91145542);
    let qref: f64 = 0.0;
    let q: f64 = 0.25;

    let numerator = aa + ba * (ca * q + da).tanh();
    let denominator = aa + ba * (ca * qref + da).tanh();
    let expected = numerator / denominator;

    assert_close(zeta_tanh(aa, ba, ca, da, qref, q), expected, 1.0e-14);
    assert_close(zeta_tanh(aa, ba, ca, da, qref, qref), 1.0, 1.0e-14);
}

#[test]
fn dzeta_tanh_matches_si_eq_175b_and_finite_difference() {
    // O row from the closed x64 `dftd4_data_tanh::tanh_params` table.
    let (aa, ba, ca, da): (f64, f64, f64, f64) =
        (1.89932711, -1.89932711, 0.188509812, 0.514569333);
    let qref: f64 = -0.316;
    let q: f64 = -0.2;

    let denom = aa + ba * (ca * qref + da).tanh();
    let sech = 1.0 / (ca * q + da).cosh();
    let expected = ba * ca * sech * sech / denom;

    let h = 1.0e-6;
    let finite_difference = (zeta_tanh(aa, ba, ca, da, qref, q + h)
        - zeta_tanh(aa, ba, ca, da, qref, q - h))
        / (2.0 * h);

    assert_close(dzeta_tanh(aa, ba, ca, da, qref, q), expected, 1.0e-14);
    assert_close(
        dzeta_tanh(aa, ba, ca, da, qref, q),
        finite_difference,
        2.0e-10,
    );
}

#[test]
fn gxtb_d4srev_model_uses_extracted_h_o_reference_tables() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Oxygen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.0, 0.0)],
    )
    .unwrap();

    let model = GxtbD4SRevModel::new(&structure);

    assert_eq!(model.ncoup, 2);
    assert_eq!(model.unique_vec, vec![1, 8]);
    assert_eq!(model.ref_count, vec![2, 4]);

    // `q` must come from `dftd4_model_reference_d4srev::gxtbq`, not the
    // generic D4/GFN2/EEQ reference charge tables.
    assert_close(model.q[0][0], 0.0, 1.0e-14);
    assert_close(model.q[1][0], 0.0, 1.0e-14);
    assert_close(model.q[0][1], 0.0, 1.0e-14);
    assert_close(model.q[1][1], -0.316, 1.0e-14);
    assert_close(model.q[2][1], -0.611, 1.0e-14);

    assert_close(model.cn[1][0], 0.91167370372952, 1.0e-14);
    assert_close(model.cn[1][1], 0.99341045880647, 1.0e-14);
    assert_close(model.cn[2][1], 1.99040783645624, 1.0e-14);
    assert_close(model.aiw[0][0][0], 5.054016, 1.0e-12);
    assert_close(model.aiw[0][0][1], 5.196709, 1.0e-12);

    assert_close(model.tanh_params[0][0], 3.59492496, 1.0e-12);
    assert_close(model.tanh_params[1][2], 0.188509812, 1.0e-12);
    assert_close(model.wf[0][1], 4.395535714, 1.0e-12);
    assert_close(model.wf[1][0], 4.395535714, 1.0e-12);
    assert_close(model.wf[1][1], 6.0, 1.0e-14);
}

#[test]
fn standard_d4_gxtb_qmod_uses_gxtb_tanh_reference_family() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.0, 0.0)],
    )
    .unwrap();

    let standard = D4Model::new(&structure, Some(D4QMod::Gxtb));
    let reference = GxtbD4SRevModel::new(&structure);

    // Both recovered routes are backed by the same closed-binary
    // set_refq_gxtb/set_refalpha_gxtb tables.  The standard model is the
    // standalone executable's ncoup=1 route; the D4SRev model keeps the
    // pair-coupled reference-weight surface for equation-level audits.
    assert_eq!(standard.unique_vec, reference.unique_vec);
    for species in 0..standard.unique_vec.len() {
        for iref in 0..standard.ref_count[species] {
            assert_close(
                standard.q[iref][species],
                reference.q[iref][species],
                1.0e-15,
            );
            for iw in 0..23 {
                assert_close(
                    standard.aiw[iw][iref][species],
                    reference.aiw[iw][iref][species],
                    1.0e-12,
                );
            }
        }
    }
}
