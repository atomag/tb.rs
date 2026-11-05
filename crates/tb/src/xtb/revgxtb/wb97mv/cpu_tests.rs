use super::*;
use crate::xtb::Gxtb;
use mctc::io::Element;
use nalgebra::Point3;

fn water(shift: f64) -> (GxtbCalculation, ScfOptions) {
    let mol = Structure::new(
        vec![Element::Oxygen, Element::H, Element::H],
        vec![
            Point3::origin(),
            Point3::new(shift, 1.43, 1.107),
            Point3::new(0.0, -1.43, 1.107),
        ],
    )
    .unwrap();
    let options = ScfOptions {
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 200,
        ..Default::default()
    };
    let mut native = Gxtb::default().prepare(mol).unwrap();
    assert!(native.energy(&options).unwrap().convergence.converged);
    (native, options)
}
fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (&x, &y) in a.iter().zip(b) {
        assert!((x - y).abs() < 2e-11 * (1.0 + y.abs()), "{x} != {y}");
    }
}

#[test]
fn revgxtb_selected_cayley() {
    let (n, o, native, q) = (13, 3, 6, 7);
    let frame = DMatrix::from_fn(n, native + q, |i, j| ((i * 13 + j * 7 + 2) as f64).sin());
    let reference = frame.columns(0, o).into_owned();
    let coordinates: Vec<_> = (0..o * q).map(|i| 0.13 * ((i + 1) as f64).sin()).collect();
    let chart = bipartite_cayley_occ(o, q, &coordinates).unwrap();
    let external = frame.columns(native, q);
    let full = &reference * &chart.u11 + external * &chart.u21;
    let u12 = -&chart.p1 * chart.b.transpose();
    let u22 = DMatrix::identity(q, q) - 0.5 * &chart.u21 * chart.b.transpose();
    let dense = &reference * u12 + external * u22;
    let selected = [0, 3, 6];
    let mut target = Array2::zeros((n, 5));
    selected_cayley_columns(
        &frame,
        &reference,
        &full,
        &chart.b,
        &selected,
        native,
        &mut target.slice_mut(ndarray::s![.., 1..4]),
    );
    for (col, &src) in selected.iter().enumerate() {
        for row in 0..n {
            assert!((target[[row, col + 1]] - dense[(row, src)]).abs() < 2e-14);
        }
    }
    assert!(
        target
            .column(0)
            .iter()
            .chain(target.column(4).iter())
            .all(|&v| v == 0.0)
    );
}

#[test]
fn revgxtb_cpu_grid_cache() {
    for shift in [0.0, 0.11] {
        let (native, opts) = water(shift);
        let state = native.state().unwrap().unwrap();
        let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0)
            .unwrap()
            .with_cpu_grid_budget(0);
        let model =
            MatchedExternalWb97mV::prepare_from_space(&native, &opts, state, &space).unwrap();
        let n = space.physical.dimension();
        let ng = space.physical.grid_points();
        let ao_bytes = 32 * ng * n;
        let mo_bytes = 32 * ng * model.nocc;
        for budget in [0, mo_bytes, ao_bytes, ao_bytes + mo_bytes] {
            let cached = space.clone().with_cpu_grid_budget(budget);
            for repeat in 0..3 {
                let x: Vec<_> = (0..model.dimension())
                    .map(|i| 0.011 * ((i + 1 + repeat) as f64).sin())
                    .collect();
                let p = model.retained_dimension();
                let retained = model.prepare_retained(&x[..p]).unwrap();
                let n0 = model.native_coeff.nrows();
                let nq = model.frame.ncols() - n0;
                let cq = bipartite_cayley_occ(model.nocc, nq, &x[p..]).unwrap();
                let full = &retained.ref_occ * &cq.u11 + model.frame.columns(n0, nq) * &cq.u21;
                let dm = density(&full, model.nocc);
                for probe in [None, Some(&space.dipoles[2])] {
                    let a = space.physical.energy_fock_occ(&full, &dm, probe).unwrap();
                    let b = cached.physical.energy_fock_occ(&full, &dm, probe).unwrap();
                    close(&[a.0, a.1], &[b.0, b.1]);
                    close(a.2.as_slice(), b.2.as_slice());
                    close(a.3.as_slice().unwrap(), b.3.as_slice().unwrap());
                    if probe.is_none() {
                        let (e, f) = space.physical.energy_fock(&dm).unwrap();
                        close(&[b.0], &[e]);
                        close(b.2.as_slice(), (matrix(&f) * &full).as_slice());
                    }
                }
            }
        }
    }
}

#[test]
fn revgxtb_polarized_grid_cache_and_closed_shell_uks_equivalence() {
    let mol = Structure::new(
        vec![Element::Oxygen, Element::H, Element::H],
        vec![
            Point3::origin(),
            Point3::new(0.0, 1.43, 1.107),
            Point3::new(0.0, -1.43, 1.107),
        ],
    )
    .unwrap();
    let opts = ScfOptions {
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 200,
        ..Default::default()
    };
    let mut rks_native = Gxtb::default().prepare(mol.clone()).unwrap();
    assert!(rks_native.energy(&opts).unwrap().convergence.converged);
    let rks_state = rks_native.state().unwrap().unwrap();
    let rks_space = Wb97mVExternalSpace::from_native(&rks_native, &[1.0], 0)
        .unwrap()
        .with_cpu_grid_budget(0);
    let rks_model =
        MatchedExternalWb97mV::prepare_from_space(&rks_native, &opts, rks_state, &rks_space)
            .unwrap();

    let mut uks_native = Gxtb::default()
        .with_spin_polarization()
        .prepare(mol)
        .unwrap();
    assert!(uks_native.energy(&opts).unwrap().convergence.converged);
    let uks_scf_state = uks_native.state().unwrap().unwrap();
    for (&a, &b) in (uks_scf_state.density[0].clone() + &uks_scf_state.density[1])
        .iter()
        .zip(rks_state.density[0].iter())
    {
        assert!((a - b).abs() < 2e-7, "{a} != {b}");
    }
    let mut uks_state = uks_scf_state.clone();
    uks_state.coeff = vec![rks_state.coeff[0].clone(), rks_state.coeff[0].clone()];
    let half_nat = 0.5 * &rks_state.density[0];
    uks_state.density = vec![half_nat.clone(), half_nat];
    uks_state.emo = vec![rks_state.emo[0].clone(), rks_state.emo[0].clone()];
    let uks_space = Wb97mVExternalSpace::from_native(&uks_native, &[1.0], 0)
        .unwrap()
        .with_cpu_grid_budget(0);
    let uks_model =
        MatchedExternalWb97mV::prepare_from_space(&uks_native, &opts, &uks_state, &uks_space)
            .unwrap();

    assert_eq!(rks_model.nspin(), 1);
    assert_eq!(uks_model.nspin(), 2);
    assert_eq!(uks_model.spin_occupied(), [rks_model.nocc, rks_model.nocc]);
    assert_eq!(uks_model.dimension(), 2 * rks_model.dimension());

    // Closed-shell UKS at x = 0 matches RKS energy, spin densities, S^2, UCCSD(T), and bandgap:
    let x0_rks = vec![0.0; rks_model.dimension()];
    let x0_uks = vec![0.0; uks_model.dimension()];
    let eval_rks0 = rks_model.evaluate(&x0_rks, None).unwrap();
    let eval_uks0 = uks_model.evaluate(&x0_uks, None).unwrap();
    assert!((eval_rks0.energy_hartree - eval_uks0.energy_hartree).abs() < 1e-10);
    let ([dm_a0, dm_b0], [nat_a0, nat_b0]) = uks_model.spin_densities(&x0_uks).unwrap();
    close(
        (&nat_a0 + &nat_b0).as_slice().unwrap(),
        eval_rks0.native_density.as_slice().unwrap(),
    );
    let (_, _, rcc_dm0) = rks_model.evaluate_ccsd_t_at(&x0_rks).unwrap();
    for (&a, &b) in (&dm_a0 + &dm_b0)
        .iter()
        .zip((&eval_rks0.density + &(1.2 * &rcc_dm0)).iter())
    {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }
    let (s2_exact, s2_calc) = uks_model.spin_squared(&x0_uks).unwrap();
    assert!(s2_exact.abs() < 1e-14 && s2_calc.abs() < 1e-10);

    let (rcc_res, _, rcc_dm) = rks_model.evaluate_ccsd_t_at(&x0_rks).unwrap();
    let (ucc_res, _, [ucc_dma, ucc_dmb]) = uks_model.evaluate_uccsd_t_at(&x0_uks).unwrap();
    assert!((rcc_res.e_mp2 - ucc_res.e_mp2).abs() < 1e-12);
    assert!((rcc_res.e_corr - ucc_res.e_corr).abs() < 1e-6);
    assert!((rcc_res.e_t.unwrap() - ucc_res.e_t.unwrap()).abs() < 1e-6);
    for (&a, &b) in (&ucc_dma + &ucc_dmb).iter().zip(rcc_dm.iter()) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }

    let gap_rks = rks_model.quasiparticle_bandgap_ev(&x0_rks).unwrap();
    let gap_uks = uks_model.quasiparticle_bandgap_ev(&x0_uks).unwrap();
    assert!((gap_rks.fundamental_gap_ev - gap_uks.fundamental_gap_ev).abs() < 1e-5);

    // Polarized grid cache & dense vs occupied-MO Fock equivalence under unequal α/β rotations:
    let n = uks_space.physical.dimension();
    let ng = uks_space.physical.grid_points();
    let [noa, nob] = uks_model.spin_occupied();
    let ao_bytes = 32 * ng * n;
    let mo_bytes = 32 * ng * (noa + nob);
    let x_spin: Vec<f64> = (0..uks_model.dimension())
        .map(|i| 0.013 * ((i + 1) as f64).sin())
        .collect();
    let p = uks_model.retained_dimension();
    let retained = uks_model.prepare_retained_spin(&x_spin[..p]).unwrap();
    let n0 = uks_model.native_coeff.nrows();
    let nq = uks_model.frame.ncols() - n0;
    let qa_len = uks_model.spin_external[0].len();
    let cqa = bipartite_cayley_occ(noa, nq, &x_spin[p..p + qa_len]).unwrap();
    let cqb = bipartite_cayley_occ(nob, nq, &x_spin[p + qa_len..]).unwrap();
    let full_a = &retained.ref_occ[0] * &cqa.u11 + uks_model.spin_frame[0].columns(n0, nq) * &cqa.u21;
    let full_b = &retained.ref_occ[1] * &cqb.u11 + uks_model.spin_frame[1].columns(n0, nq) * &cqb.u21;
    let full_occ = [full_a, full_b];
    let dms = [
        spin_density(&full_occ[0], noa),
        spin_density(&full_occ[1], nob),
    ];
    let (e_dense, f_dense) = uks_space
        .physical
        .energy_fock_polarized(&dms[0], &dms[1])
        .unwrap();
    for budget in [0, mo_bytes, ao_bytes, ao_bytes + mo_bytes] {
        let cached = uks_space.clone().with_cpu_grid_budget(budget);
        let (e_occ, _, fc_occ, _) = cached
            .physical
            .energy_fock_occ_polarized(&full_occ, &dms, None)
            .unwrap();
        close(&[e_occ], &[e_dense]);
        close(
            fc_occ[0].as_slice(),
            (matrix(&f_dense[0]) * &full_occ[0]).as_slice(),
        );
        close(
            fc_occ[1].as_slice(),
            (matrix(&f_dense[1]) * &full_occ[1]).as_slice(),
        );
    }
}

#[cfg(feature = "webgpu")]
#[test]
fn revgxtb_gpu_host_reference() {
    let (native, _) = water(0.0);
    let cpu = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
    let mut dm = cpu.physical.overlap().clone();
    dm.fill(0.0);
    dm[[0, 0]] = cpu.physical.valence_electrons / cpu.physical.overlap()[[0, 0]];
    assert!(cpu.physical.energy_fock(&dm).is_ok());
    let gpu = cpu.clone().with_webgpu().expect("hardware WebGPU required");
    assert!(gpu.physical.eri().is_empty());
    let error = gpu.physical.energy_fock(&dm).unwrap_err().to_string();
    assert!(error.contains("host integrals"), "{error}");
    assert!(!cpu.physical.eri().is_empty());
    assert!(cpu.physical.energy_fock(&dm).is_ok());
}
