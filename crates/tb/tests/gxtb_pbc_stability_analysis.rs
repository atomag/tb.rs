//! Diagnostic analysis of the periodic g-xTB second-order stability problem.
//!
//! The SCF functional restricted to the monopole/dipole/quadrupole sector is
//! an exact quadratic form
//!   E2(q, mu, theta) = 1/2 qsh' A qsh + mu' SD q + 1/2 mu' DD mu + theta' SQ q
//! with q = P qsh (shell-to-atom collapse).  The AES part carries no onsite
//! diagonal in the mu/theta sectors at all, so the form is indefinite by
//! construction; this test measures how indefinite it is for rutile TiO2 (the
//! system whose periodic SCF collapses into charge/multipole-disproportionated
//! states) and how much onsite multipole hardness closes the spectrum.
//!
//! Run with:
//!   cargo test -p tb --release --features recovery-tests \
//!     --test gxtb_pbc_stability_analysis -- --nocapture

#![cfg(feature = "recovery-tests")]

use mctc::io::{read_poscar, CoordinateUnit};
use ndarray::Array2;
use std::path::PathBuf;
use tb::coulomb::shell::shell_coulomb_cache;
use tb::xtb::gxtb::charge::GxtbSecondOrderShellTb;
use tb::xtb::gxtb::environment::gxtb_internal_coordination_numbers;
use tb::xtb::gxtb::multipole::electrostatics::GxtbAnisotropicElectrostatics;
use tb::xtb::gxtb::Model;

fn rutile_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity_systems/TiO2_rutile.poscar")
}

/// Symmetric Jacobi eigenvalue iteration; good enough for the ~100x100
/// diagnostic matrix and keeps the test free of solver plumbing.
fn jacobi_eigenvalues(mut a: Array2<f64>) -> Vec<f64> {
    let n = a.nrows();
    for _sweep in 0..200 {
        let mut off = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                off += a[[i, j]] * a[[i, j]];
            }
        }
        if off.sqrt() < 1.0e-11 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[[p, q]];
                if apq.abs() < 1.0e-14 {
                    continue;
                }
                let app = a[[p, p]];
                let aqq = a[[q, q]];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[[k, p]];
                    let akq = a[[k, q]];
                    a[[k, p]] = c * akp - s * akq;
                    a[[k, q]] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[[p, k]];
                    let aqk = a[[q, k]];
                    a[[p, k]] = c * apk - s * aqk;
                    a[[q, k]] = s * apk + c * aqk;
                }
            }
        }
    }
    let mut eig: Vec<f64> = (0..n).map(|i| a[[i, i]]).collect();
    eig.sort_by(|x, y| x.partial_cmp(y).unwrap());
    eig
}

#[test]
#[cfg(feature = "recovery-tests")]
// Opt-in: diagnostic analysis, run with --features recovery-tests --nocapture
fn rutile_joint_second_order_quadratic_form_spectrum() {
    let file = std::fs::File::open(rutile_path()).expect("open rutile poscar");
    let structure = read_poscar(file, CoordinateUnit::Angstrom).expect("read rutile poscar");
    let nat = structure.natoms;

    // Basis + shell layout via the production pre-SCF preparation path.
    let model = Model::from_gxtb_tables(&structure).expect("gxtb model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect("pre-SCF components");
    let basis = &prepared.h0_basis;
    let nsh = basis.nsh;

    let cn = gxtb_internal_coordination_numbers(&structure, prepared.state.translations())
        .expect("internal CN");
    let cn = cn.as_slice().expect("contiguous CN").to_vec();

    // TB2 shell-resolved Ewald matrix (paper-screened kernel).
    let tb2 = GxtbSecondOrderShellTb::from_gxtb_tables(&structure, basis, &cn).expect("TB2 model");
    let cache = shell_coulomb_cache(tb2.effective_coulomb(), &structure, basis).expect("TB2 amat");
    let amat = cache.amat().clone();

    // AES model with production tables.
    let aes =
        GxtbAnisotropicElectrostatics::from_gxtb_tables_with_coordination_numbers(&structure, &cn)
            .expect("AES model");

    // Assemble the AES quadratic form by exact second differences of the
    // (exactly quadratic) energy in the 10*nat coordinates
    // x = (q[nat], mu[3*nat], theta[6*nat]).
    let dim_q = nat;
    let dim_mu = 3 * nat;
    let dim_th = 6 * nat;
    let dim = dim_q + dim_mu + dim_th;

    let eval = |x: &[f64]| -> f64 {
        let charges: Vec<f64> = x[0..dim_q].to_vec();
        let mut dipoles = Array2::<f64>::zeros((3, nat));
        for a in 0..nat {
            for k in 0..3 {
                dipoles[[k, a]] = x[dim_q + 3 * a + k];
            }
        }
        let mut quads = Array2::<f64>::zeros((6, nat));
        for a in 0..nat {
            for m in 0..6 {
                quads[[m, a]] = x[dim_q + dim_mu + 6 * a + m];
            }
        }
        aes.energy(&structure, &charges, &dipoles, &quads)
            .expect("AES energy")
    };

    let mut m_aes = Array2::<f64>::zeros((dim, dim));
    let mut e_unit = vec![0.0; dim];
    let mut single = vec![0.0; dim];
    for i in 0..dim {
        e_unit.iter_mut().for_each(|v| *v = 0.0);
        e_unit[i] = 1.0;
        single[i] = eval(&e_unit);
    }
    for i in 0..dim {
        for j in i..dim {
            let mut x = vec![0.0; dim];
            x[i] += 1.0;
            x[j] += 1.0;
            let eij = eval(&x);
            let mij = if i == j {
                // E(2 e_i) = 4 E(e_i) for the pure quadratic; diagonal from single.
                2.0 * single[i]
            } else {
                eij - single[i] - single[j]
            };
            m_aes[[i, j]] = mij;
            m_aes[[j, i]] = mij;
        }
    }

    // Quadratic check: E(e_i + e_j) must equal the form's prediction.
    let mut x = vec![0.0; dim];
    x[0] = 1.0;
    x[dim_q + 1] = 1.0;
    x[dim_q + dim_mu + 2] = 1.0;
    let direct = eval(&x);
    let mut form = 0.0;
    for i in 0..dim {
        for j in 0..dim {
            form += 0.5 * m_aes[[i, j]] * x[i] * x[j];
        }
    }
    assert!(
        (direct - form).abs() < 1.0e-8,
        "AES energy is not the assembled quadratic form: {direct} vs {form}"
    );

    // Shell-to-atom collapse for the TB2 block: full joint space
    // y = (qsh[nsh], mu, theta) with q_at = P qsh.
    let jdim = nsh + dim_mu + dim_th;
    let mut m = Array2::<f64>::zeros((jdim, jdim));
    for ish in 0..nsh {
        for jsh in 0..nsh {
            m[[ish, jsh]] = amat[[ish, jsh]];
        }
    }
    // atom index of each shell
    let mut shell_atom = vec![0usize; nsh];
    for a in 0..nat {
        for s in 0..basis.nsh_at[a] {
            shell_atom[basis.ish_at[a] + s] = a;
        }
    }
    for ish in 0..nsh {
        let a = shell_atom[ish];
        for k in 0..(dim_mu + dim_th) {
            let coupling = m_aes[[a, dim_q + k]];
            m[[ish, nsh + k]] += coupling;
            m[[nsh + k, ish]] += coupling;
        }
    }
    for i in 0..(dim_mu + dim_th) {
        for j in 0..(dim_mu + dim_th) {
            m[[nsh + i, nsh + j]] += m_aes[[dim_q + i, dim_q + j]];
        }
    }

    // Project onto the charge-neutral subspace: replace qsh coordinates by
    // deviations orthogonal to the uniform total-charge direction.
    // (Simplest: add a large penalty on total charge so the neutral-subspace
    // spectrum is unaffected while the total-charge mode is pushed up.)
    let penalty = 1.0e3;
    for ish in 0..nsh {
        for jsh in 0..nsh {
            m[[ish, jsh]] += penalty;
        }
    }

    let eig0 = jacobi_eigenvalues(m.clone());
    println!("joint (qsh, mu, theta) spectrum WITHOUT onsite hardness:");
    println!("  lowest 8: {:?}", &eig0[0..8]);

    // Sector diagnostics: pure-theta block is exactly zero, pure-mu block is DD.
    let mut dd = Array2::<f64>::zeros((dim_mu, dim_mu));
    for i in 0..dim_mu {
        for j in 0..dim_mu {
            dd[[i, j]] = m_aes[[dim_q + i, dim_q + j]];
        }
    }
    let dd_eig = jacobi_eigenvalues(dd);
    println!(
        "  DD sector eigenvalues: min={:.6e} max={:.6e}",
        dd_eig[0],
        dd_eig[dd_eig.len() - 1]
    );

    // Coupling magnitudes.
    let mut max_sd = 0.0f64;
    let mut max_sq = 0.0f64;
    for a in 0..dim_q {
        for k in 0..dim_mu {
            max_sd = max_sd.max(m_aes[[a, dim_q + k]].abs());
        }
        for k in 0..dim_th {
            max_sq = max_sq.max(m_aes[[a, dim_q + dim_mu + k]].abs());
        }
    }
    println!("  max |SD| coupling = {max_sd:.6e}, max |SQ| coupling = {max_sq:.6e}");

    // Scan onsite hardness: eta_mu |mu_A|^2 + eta_th sum_m G_m theta_m^2 with
    // the Fortran-order duplication metric G = (1,2,1,2,2,1).
    let g_metric = [1.0, 2.0, 1.0, 2.0, 2.0, 1.0];
    for (eta_mu, eta_th) in [
        (0.05, 0.005),
        (0.1, 0.01),
        (0.1, 0.02),
        (0.2, 0.02),
        (0.2, 0.05),
        (0.5, 0.05),
        (0.5, 0.1),
    ] {
        let mut ms = m.clone();
        for a in 0..nat {
            for k in 0..3 {
                let idx = nsh + 3 * a + k;
                ms[[idx, idx]] += 2.0 * eta_mu;
            }
            for mm in 0..6 {
                let idx = nsh + dim_mu + 6 * a + mm;
                ms[[idx, idx]] += 2.0 * eta_th * g_metric[mm];
            }
        }
        let eig = jacobi_eigenvalues(ms);
        println!(
            "  eta_mu={eta_mu:5.3} eta_th={eta_th:5.3} -> lowest 4: [{:.5e}, {:.5e}, {:.5e}, {:.5e}]",
            eig[0], eig[1], eig[2], eig[3]
        );
    }
}
