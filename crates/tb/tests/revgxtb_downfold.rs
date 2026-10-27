//! Model-driven, same-energy Schur elimination. No learned labels or tensor tables.
use tb::xtb::revgxtb::{PhysicalResponseBlocks, RevGxtbResponse, StableSchurDownfold};

fn physical_blocks() -> (RevGxtbResponse, StableSchurDownfold) {
    // Model curvature can have an unstable retained mode; external Q stays SPD.
    // All blocks originate from the one quadratic energy assembled below.
    let pp = [-0.3, 0.2, 0.2, 1.2];
    let qp = [0.2, -0.3, 0.6, 0.1];
    let qq = [4.0, 0.5, 0.5, 3.0];
    let gp = [0.4, -0.2];
    let gq = [1.0, -0.7];
    let reduced = StableSchurDownfold::from_physical_blocks(PhysicalResponseBlocks {
        anchor_energy_hartree: -10.0,
        retained_gradient: &gp,
        eliminated_gradient: &gq,
        retained_hessian: &pp,
        coupling_qp: &qp,
        eliminated_hessian: &qq,
    })
    .unwrap();
    let full = RevGxtbResponse::new(
        -10.0,
        vec![gp[0], gp[1], gq[0], gq[1]],
        vec![
            pp[0], pp[1], qp[0], qp[2], pp[2], pp[3], qp[1], qp[3], qp[0], qp[1], qq[0], qq[1],
            qp[2], qp[3], qq[2], qq[3],
        ],
    )
    .unwrap();
    (full, reduced)
}

#[test]
fn block_schur_energy_fock_and_stationary_reconstruction() {
    let (full, reduced) = physical_blocks();
    assert_eq!(reduced.retained_indices(), &[0, 1]);
    assert_eq!(reduced.eliminated_indices(), &[2, 3]);
    assert_eq!(reduced.reduced().dimension(), 2);
    for trial in [[0.0, 0.0], [0.42, -0.17], [-0.51, 0.62]] {
        let mut x = [0.0; 4];
        reduced.reconstruct_into(&trial, &mut x).unwrap();
        let mut fg = [0.0; 4];
        let e_full = full.energy_gradient(&x, &mut fg).unwrap();
        let mut rg = [0.0; 2];
        let e_red = reduced.reduced().energy_gradient(&trial, &mut rg).unwrap();
        assert!((e_full - e_red).abs() < 3e-14, "energy {e_full} {e_red}");
        for i in 0..2 {
            assert!((fg[i] - rg[i]).abs() < 3e-14);
        }
        for q in &fg[2..] {
            assert!(q.abs() < 3e-14, "eliminated mode {q}");
        }
        // Check the envelope derivative independently through the unreduced scalar.
        for i in 0..2 {
            let h = 1e-5;
            let mut plus = trial;
            plus[i] += h;
            let mut minus = trial;
            minus[i] -= h;
            let mut xp = [0.0; 4];
            let mut xm = [0.0; 4];
            reduced.reconstruct_into(&plus, &mut xp).unwrap();
            reduced.reconstruct_into(&minus, &mut xm).unwrap();
            let fd = (full.energy_gradient(&xp, &mut [0.0; 4]).unwrap()
                - full.energy_gradient(&xm, &mut [0.0; 4]).unwrap())
                / (2.0 * h);
            assert!((fd - rg[i]).abs() < 2e-10, "envelope derivative {i}");
        }
    }
    let compact = reduced.into_reduced();
    assert_eq!(compact.dimension(), 2);
}

#[test]
fn block_input_rejects_soft_modes_invalid_shapes_and_asymmetry() {
    let pp = [1.0];
    let gp = [0.1];
    let gq = [1.0];
    for curvature in [0.0, -1.0, 1e-20, f64::NAN] {
        let qq = [curvature];
        let qp = [0.3];
        let bad = StableSchurDownfold::from_physical_blocks(PhysicalResponseBlocks {
            anchor_energy_hartree: 0.0,
            retained_gradient: &gp,
            eliminated_gradient: &gq,
            retained_hessian: &pp,
            coupling_qp: &qp,
            eliminated_hessian: &qq,
        });
        assert!(
            bad.is_err(),
            "must explicitly retain soft/unstable response {curvature}"
        );
    }
    let q = [3.0, 0.0, 0.0, 4.0];
    let bad = StableSchurDownfold::from_physical_blocks(PhysicalResponseBlocks {
        anchor_energy_hartree: 0.0,
        retained_gradient: &gp,
        eliminated_gradient: &[0.2, -0.1],
        retained_hessian: &pp,
        coupling_qp: &[0.1],
        eliminated_hessian: &q,
    });
    assert!(bad.is_err(), "mismatched coupling dimensions");
    let bad = StableSchurDownfold::from_physical_blocks(PhysicalResponseBlocks {
        anchor_energy_hartree: 0.0,
        retained_gradient: &[0.1, 0.2],
        eliminated_gradient: &gq,
        retained_hessian: &[1.0, 0.2, 0.1, 1.0],
        coupling_qp: &[0.3, 0.4],
        eliminated_hessian: &[2.0],
    });
    assert!(bad.is_err(), "asymmetric retained Hessian");
    let (_, reduced) = physical_blocks();
    assert!(reduced
        .reconstruct_into(&[f64::INFINITY, 0.0], &mut [0.0; 4])
        .is_err());
    assert!(reduced
        .reconstruct_into(&[0.0, 0.0], &mut [0.0; 3])
        .is_err());
}

#[test]
fn real_response_replay_preserves_energy_minimum_and_cross_center_coupling() {
    // Frozen independent R3/R6 response fixture. This tests exact algebra in
    // nontrivial measured Hessians, with no claim of a completed physical SCF.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/revgxtb/molecular-response.json");
    let rows: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut cases = 0;
    for row in rows.as_array().unwrap() {
        let vector = |key: &str| -> Vec<f64> {
            row[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        };
        let full = RevGxtbResponse::new(
            row["anchor_Ha"].as_f64().unwrap(),
            vector("gradient"),
            vector("hessian"),
        )
        .unwrap();
        let exact = full.minimum().unwrap();
        for keep in [&[0, 1, 2][..], &[5, 3, 1][..]] {
            let reduced = full.downfold_stable(keep).unwrap();
            assert_eq!(reduced.reduced().dimension(), 3);
            assert_eq!(reduced.retained_indices(), keep);
            let active = reduced.reduced().minimum().unwrap();
            let mut reconstruct = [0.0; 6];
            reduced
                .reconstruct_into(&active.coordinates, &mut reconstruct)
                .unwrap();
            assert!((exact.energy_hartree - active.energy_hartree).abs() < 5e-11);
            for (a, b) in reconstruct.iter().zip(&exact.coordinates) {
                assert!((a - b).abs() < 2e-10, "molecular relaxation differs");
            }
            let mut whole_gradient = [0.0; 6];
            let original = full
                .energy_gradient(&reconstruct, &mut whole_gradient)
                .unwrap();
            assert!((original - active.energy_hartree).abs() < 5e-11);
            assert!(whole_gradient.iter().all(|x| x.abs() < 3e-10));
        }
        cases += 1;
    }
    assert!(cases >= 5);
    let (full, _) = physical_blocks();
    assert!(full.downfold_stable(&[]).is_err());
    assert!(full.downfold_stable(&[0, 0]).is_err());
    assert!(full.downfold_stable(&[4]).is_err());
    assert!(full.downfold_stable(&[0, 1, 2, 3]).is_err());
}

#[test]
fn matrix_free_physical_hessian_actions_give_identical_schur_energy() {
    let (full, expected) = physical_blocks();
    let h = [
        -0.3, 0.2, 0.2, 0.6, 0.2, 1.2, -0.3, 0.1, 0.2, -0.3, 4.0, 0.5, 0.6, 0.1, 0.5, 3.0,
    ];
    let mut calls = 0;
    let candidate = StableSchurDownfold::from_hessian_actions(
        -10.0,
        &[0.4, -0.2, 1.0, -0.7],
        2,
        |direction, out| {
            calls += 1;
            for (row, dest) in h.chunks_exact(4).zip(out.iter_mut()) {
                *dest = row.iter().zip(direction).map(|(x, y)| x * y).sum();
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(
        calls, 4,
        "each independent response direction requested once"
    );
    for p in [[0.0, 0.0], [0.2, -0.4]] {
        let mut x = [0.0; 4];
        candidate.reconstruct_into(&p, &mut x).unwrap();
        let mut gx = [0.0; 4];
        let f = full.energy_gradient(&x, &mut gx).unwrap();
        let f_model = candidate
            .reduced()
            .energy_gradient(&p, &mut [0.0; 2])
            .unwrap();
        let f_expected = expected
            .reduced()
            .energy_gradient(&p, &mut [0.0; 2])
            .unwrap();
        assert!((f - f_model).abs() < 2e-14);
        assert!((f_model - f_expected).abs() < 2e-14);
    }
    // A response operator with an inconsistent adjoint must fail instead
    // of silently symmetrizing a non-variational model.
    let bad = StableSchurDownfold::from_hessian_actions(0.0, &[0.0, 0.0], 1, |direction, out| {
        out[0] = 2.0 * direction[0] + 0.7 * direction[1];
        out[1] = 0.2 * direction[0] + 3.0 * direction[1];
        Ok(())
    });
    assert!(bad.is_err());
}

#[test]
fn disconnected_stable_external_modes_are_size_consistent() {
    let compact = StableSchurDownfold::from_physical_blocks(PhysicalResponseBlocks {
        anchor_energy_hartree: -6.0,
        retained_gradient: &[0.1, 0.2],
        eliminated_gradient: &[0.3, 0.4],
        retained_hessian: &[1.0, 0.0, 0.0, 2.0],
        coupling_qp: &[0.2, 0.0, 0.0, 0.3],
        eliminated_hessian: &[3.0, 0.0, 0.0, 4.0],
    })
    .unwrap();
    let a = StableSchurDownfold::from_physical_blocks(PhysicalResponseBlocks {
        anchor_energy_hartree: -2.0,
        retained_gradient: &[0.1],
        eliminated_gradient: &[0.3],
        retained_hessian: &[1.0],
        coupling_qp: &[0.2],
        eliminated_hessian: &[3.0],
    })
    .unwrap();
    let b = StableSchurDownfold::from_physical_blocks(PhysicalResponseBlocks {
        anchor_energy_hartree: -4.0,
        retained_gradient: &[0.2],
        eliminated_gradient: &[0.4],
        retained_hessian: &[2.0],
        coupling_qp: &[0.3],
        eliminated_hessian: &[4.0],
    })
    .unwrap();
    let e = compact
        .reduced()
        .energy_gradient(&[0.15, -0.23], &mut [0.0; 2])
        .unwrap();
    let ea = a.reduced().energy_gradient(&[0.15], &mut [0.0; 1]).unwrap();
    let eb = b
        .reduced()
        .energy_gradient(&[-0.23], &mut [0.0; 1])
        .unwrap();
    assert!((e - ea - eb).abs() < 3e-15);
}
