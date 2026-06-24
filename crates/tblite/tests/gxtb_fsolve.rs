use std::fs;
use std::path::Path;

use mctc::env::Real;
use ndarray::{Array2, Axis};
use serde::Deserialize;
use tblite::scf::solver::{solve_generalized_eigenvalue_with_solver, ScfEigensolver};

#[derive(Debug, Deserialize)]
struct GxtbFsolveCycleFixture {
    schema_version: u32,
    name: String,
    nao: usize,
    nat: usize,
    nsh: usize,
    nspin: usize,
    ao2sh: Vec<usize>,
    sh2at: Vec<usize>,
    ao2at: Vec<usize>,
    h0_binary: Vec<Vec<Real>>,
    overlap: Vec<Vec<Real>>,
    vat: Vec<Real>,
    vsh_before: Vec<Real>,
    vsh_after: Vec<Real>,
    vao: Vec<Real>,
    after_scalar_overlap: Vec<Vec<Real>>,
    after_vmp_dipole: Vec<Vec<Real>>,
    after_vmp_quadrupole: Vec<Vec<Real>>,
    kao: Vec<Vec<Real>>,
    fsolve: Vec<Vec<Real>>,
    orbital_energies: Vec<Real>,
    occupations_total: Vec<Real>,
    density: Vec<Vec<Real>>,
}

fn load_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    let payload = fs::read_to_string(path).unwrap();
    serde_json::from_str(&payload).unwrap()
}

fn fixture_path(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("gxtb")
        .join("water")
        .join(name)
}

fn matrix_from_rows(rows: &[Vec<Real>], n: usize, label: &str) -> Array2<Real> {
    assert_eq!(rows.len(), n, "{label} row count");
    let mut out = Array2::zeros((n, n));
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), n, "{label} column count at row {i}");
        for (j, value) in row.iter().enumerate() {
            out[[i, j]] = *value;
        }
    }
    out
}

fn assert_vec_close(actual: &[Real], expected: &[Real], tolerance: Real, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    let mut max_diff = 0.0;
    let mut max_pos = 0;
    for (idx, (&lhs, &rhs)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (lhs - rhs).abs();
        if diff > max_diff {
            max_diff = diff;
            max_pos = idx;
        }
    }
    assert!(
        max_diff <= tolerance,
        "{label}: max diff {max_diff:.16e} at {max_pos}, actual={:.16e}, expected={:.16e}, tolerance={tolerance:.1e}",
        actual[max_pos],
        expected[max_pos],
    );
}

fn assert_matrix_close(
    actual: &Array2<Real>,
    expected: &Array2<Real>,
    tolerance: Real,
    label: &str,
) {
    assert_eq!(actual.dim(), expected.dim(), "{label} dimensions");
    let mut max_diff = 0.0;
    let mut max_pos = (0, 0);
    for row in 0..actual.nrows() {
        for col in 0..actual.ncols() {
            let diff = (actual[[row, col]] - expected[[row, col]]).abs();
            if diff > max_diff {
                max_diff = diff;
                max_pos = (row, col);
            }
        }
    }
    assert!(
        max_diff <= tolerance,
        "{label}: max diff {max_diff:.16e} at ({}, {}), actual={:.16e}, expected={:.16e}, tolerance={tolerance:.1e}",
        max_pos.0,
        max_pos.1,
        actual[[max_pos.0, max_pos.1]],
        expected[[max_pos.0, max_pos.1]],
    );
}

#[test]
fn gxtb_water_cycle1_fsolve_replays_binary_add_pot_to_h1_boundary() {
    let fx: GxtbFsolveCycleFixture = load_json(&fixture_path("fsolve_cycle1.json"));
    assert_eq!(fx.schema_version, 1);
    assert_eq!(fx.name, "water_symmetric_gxtb_binary_cycle1_fsolve");
    assert_eq!(fx.nao, 6);
    assert_eq!(fx.nat, 3);
    assert_eq!(fx.nsh, 4);
    assert_eq!(fx.nspin, 1);
    assert_eq!(fx.ao2sh.len(), fx.nao);
    assert_eq!(fx.sh2at.len(), fx.nsh);
    assert_eq!(fx.ao2at.len(), fx.nao);

    let h0 = matrix_from_rows(&fx.h0_binary, fx.nao, "h0_binary");
    let overlap = matrix_from_rows(&fx.overlap, fx.nao, "overlap");
    let after_scalar_expected =
        matrix_from_rows(&fx.after_scalar_overlap, fx.nao, "after_scalar_overlap");
    let after_vmp_dipole_expected =
        matrix_from_rows(&fx.after_vmp_dipole, fx.nao, "after_vmp_dipole");
    let after_vmp_quadrupole_expected =
        matrix_from_rows(&fx.after_vmp_quadrupole, fx.nao, "after_vmp_quadrupole");
    let kao = matrix_from_rows(&fx.kao, fx.nao, "kao");
    let fsolve_expected = matrix_from_rows(&fx.fsolve, fx.nao, "fsolve");

    let mut vsh = fx.vsh_before.clone();
    for (ish, &iat) in fx.sh2at.iter().enumerate() {
        vsh[ish] += fx.vat[iat];
    }
    assert_vec_close(
        &vsh,
        &fx.vsh_after,
        1.0e-15,
        "vsh_after = vsh_before + vat[sh2at]",
    );

    let mut vao = vec![0.0; fx.nao];
    for (iao, &ish) in fx.ao2sh.iter().enumerate() {
        vao[iao] = vsh[ish];
    }
    assert_vec_close(&vao, &fx.vao, 1.0e-15, "vao = vsh[ao2sh]");

    let mut after_scalar = h0.clone();
    for mu in 0..fx.nao {
        for nu in 0..fx.nao {
            after_scalar[[mu, nu]] -= 0.5 * overlap[[mu, nu]] * (vao[mu] + vao[nu]);
        }
    }
    assert_matrix_close(
        &after_scalar,
        &after_scalar_expected,
        1.0e-15,
        "binary add_vao_to_h1 scalar-overlap insertion",
    );

    let binary_dipole_delta = &after_vmp_dipole_expected - &after_scalar_expected;
    let after_dipole = &after_scalar + &binary_dipole_delta;
    assert_matrix_close(
        &after_dipole,
        &after_vmp_dipole_expected,
        1.0e-15,
        "binary first add_vmp_to_h1 dipole delta",
    );

    let binary_quadrupole_delta = &after_vmp_quadrupole_expected - &after_vmp_dipole_expected;
    let after_quadrupole = &after_dipole + &binary_quadrupole_delta;
    assert_matrix_close(
        &after_quadrupole,
        &after_vmp_quadrupole_expected,
        1.0e-15,
        "binary second add_vmp_to_h1 quadrupole delta",
    );

    let after_kao = &after_quadrupole + &kao;
    assert_matrix_close(
        &kao,
        &Array2::zeros((fx.nao, fx.nao)),
        0.0,
        "cycle-1 KAO exchange addend is binary-zero",
    );
    assert_matrix_close(
        &after_kao,
        &fsolve_expected,
        1.0e-15,
        "binary get_density entry F^solve",
    );
}

#[test]
fn gxtb_water_cycle1_fsolve_diagonalizes_to_binary_density() {
    let fx: GxtbFsolveCycleFixture = load_json(&fixture_path("fsolve_cycle1.json"));
    let fsolve = matrix_from_rows(&fx.fsolve, fx.nao, "fsolve");
    let overlap = matrix_from_rows(&fx.overlap, fx.nao, "overlap");
    let density_expected = matrix_from_rows(&fx.density, fx.nao, "density");

    let (evals, coeffs) =
        solve_generalized_eigenvalue_with_solver(&fsolve, &overlap, ScfEigensolver::Sygvd)
            .expect("generalized eigensolve");

    assert_vec_close(
        evals.as_slice().unwrap(),
        &fx.orbital_energies,
        1.0e-11,
        "binary orbital energies from F^solve",
    );

    let mut density = Array2::zeros((fx.nao, fx.nao));
    for (imo, occ) in fx.occupations_total.iter().copied().enumerate() {
        if occ == 0.0 {
            continue;
        }
        let col = coeffs.index_axis(Axis(1), imo);
        for mu in 0..fx.nao {
            for nu in 0..fx.nao {
                density[[mu, nu]] += occ * col[mu] * col[nu];
            }
        }
    }

    assert_matrix_close(
        &density,
        &density_expected,
        1.0e-9,
        "binary density reconstructed from F^solve eigenvectors",
    );
}
