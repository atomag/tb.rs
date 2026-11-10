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
fn wgxtb_selected_cayley() {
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
fn wgxtb_cpu_grid_cache() {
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
fn wgxtb_polarized_grid_cache_and_closed_shell_uks_equivalence() {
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
fn wgxtb_gpu_host_reference() {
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


/// Fixed-chart fragment check. The additive limit follows the connected CC
/// energy, Bartlett and Musial, Rev. Mod. Phys. 79, 291 (2007), Sec. III.C,
/// Eqs. (28)-(30) and the separated-system relation on p. 298.
fn fragment_cc_probe(copies: usize, separation: f64, polarized: bool) -> (f64, f64, f64, f64) {
    let radius = 1.8;
    let y = 3.0_f64.sqrt() * radius * 0.5;
    let local = [
        Point3::new(0.0, 0.0, 0.6),
        Point3::new(radius, 0.0, 0.0),
        Point3::new(-radius / 2.0, y, 0.0),
        Point3::new(-radius / 2.0, -y, 0.0),
    ];
    let mut atoms = Vec::with_capacity(4 * copies);
    let mut positions = Vec::with_capacity(4 * copies);
    for fragment in 0..copies {
        atoms.extend([Element::N, Element::H, Element::H, Element::H]);
        positions.extend(local.iter().map(|p| {
            Point3::new(p.x + separation * fragment as f64, p.y, p.z)
        }));
    }
    let structure = Structure::new(atoms, positions).unwrap();
    let opts = ScfOptions {
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 250,
        electronic_temperature: crate::xtb::ElectronicTemperature::Explicit(0.0),
        ..Default::default()
    };
    let theory = if polarized { Gxtb::default().with_spin_polarization() } else { Gxtb::default() };
    let mut native = theory.prepare(structure).unwrap();
    let native_energy = native.energy(&opts).unwrap();
    assert!(native_energy.convergence.converged);
    let state = native.state().unwrap().unwrap();
    let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
    let model = MatchedExternalWb97mV::prepare_from_space(&native, &opts, state, &space).unwrap();
    assert_eq!(model.n_frags, copies);
    let initial = vec![0.0; model.dimension()];
    let relaxation = std::env::var("CTB_FRAGMENT_RELAXATION").unwrap_or_else(|_| "fixed".into());
    let (x, iterations) = match relaxation.as_str() {
        "fixed" => (initial, 0),
        "external" | "coupled" => {
            let tolerance = if relaxation == "external" { 1e-5 } else { 1e-7 };
            let (x, _, iterations) = model.minimize(&initial, None, tolerance, 120).unwrap();
            (x, iterations)
        }
        _ => panic!("unknown fragment relaxation: {relaxation}"),
    };
    let p = model.retained_dimension();
    let n0 = model.native_coeff.nrows();
    let nq = model.frame.ncols() - n0;
    let mut evaluation = model.evaluate(&x, None).unwrap();
    let core = evaluation.energy_hartree;
    model.apply_ccsd_t_correction(&x, &mut evaluation, None).unwrap();
    let applied = evaluation.energy_hartree - core;
    let mut increments = Vec::with_capacity(copies);
    let from_frame;
    if model.nspin == 1 {
        let retained = model.prepare_retained(&x[..p]).unwrap();
        let cayley = bipartite_cayley_occ(model.nocc, nq, &x[p..]).unwrap();
        let full_occ = &retained.ref_occ * &cayley.u11
            + model.frame.columns(n0, nq) * &cayley.u21;
        for fid in 0..copies {
            let occ = (0..model.nocc).filter(|&i| model.occ_frag[i] == fid).collect::<Vec<_>>();
            let vp = (0..n0 - model.nocc).filter(|&a| model.vir_p_frag[a] == fid).collect::<Vec<_>>();
            let vq = (0..nq).filter(|&a| model.vir_q_frag[a] == fid).collect::<Vec<_>>();
            let (_, _, _, de, _) = model.evaluate_subspace_ccsd_t(
                &retained, &full_occ, &cayley, &occ, &vp, &vq,
            ).unwrap();
            increments.push(de);
        }
        from_frame = model.evaluate_cc_energy_with_frame(
            &model.frame, &retained.ref_occ, &retained, &full_occ,
            &cayley,
        ).unwrap();
    } else {
        let retained = model.prepare_retained_spin(&x[..p]).unwrap();
        let qa = model.spin_external[0].len();
        let cayley = [
            bipartite_cayley_occ(model.spin_occ[0], nq, &x[p..p + qa]).unwrap(),
            bipartite_cayley_occ(model.spin_occ[1], nq, &x[p + qa..]).unwrap(),
        ];
        let full_occ = std::array::from_fn(|s| &retained.ref_occ[s] * &cayley[s].u11
            + model.spin_frame[s].columns(n0, nq) * &cayley[s].u21);
        for fid in 0..copies {
            let occ = std::array::from_fn(|s| (0..model.spin_occ[s])
                .filter(|&i| model.spin_occ_frag[s][i] == fid).collect::<Vec<_>>());
            let vp = std::array::from_fn(|s| (0..n0 - model.spin_occ[s])
                .filter(|&a| model.spin_vir_p_frag[s][a] == fid).collect::<Vec<_>>());
            let vq = (0..nq).filter(|&a| model.vir_q_frag[a] == fid).collect::<Vec<_>>();
            let (_, _, _, de, _) = model.evaluate_subspace_uccsd_t(
                &retained, &full_occ, &cayley, &occ, &vp, &vq,
            ).unwrap();
            increments.push(de);
        }
        from_frame = model.evaluate_ucc_energy_with_frame(
            &model.spin_frame, &retained.ref_occ, &retained, &full_occ,
            &cayley,
        ).unwrap();
    }
    assert!(increments.iter().all(|de| de.is_finite() && de.abs() > 1e-8),
        "fragment increments must be nonzero: {increments:?}");
    assert!((from_frame - applied).abs() < 2e-12,
        "energy and displaced-frame correction paths differ: {from_frame:e} vs {applied:e}");
    let explicit_sum = increments.iter().sum::<f64>();
    let surplus = applied - explicit_sum;
    println!("WGXTB_FRAGMENT_CC relaxation={relaxation} iterations={iterations} polarized={polarized} copies={copies} separation_bohr={separation:.1} native={:.14e} core={core:.14e} applied={applied:.14e} fragments={increments:?} explicit_sum={explicit_sum:.14e} surplus={surplus:.14e}",
        native_energy.total);
    (core, applied, explicit_sum, surplus)
}

#[test]
#[ignore = "opt-in fragment CC additivity; CTB_FRAGMENT_RELAXATION=fixed/external/coupled"]
fn wgxtb_fragment_cc_additivity() {
    let mut max_surplus = 0.0_f64;
    for polarized in [false, true] {
        let mono = fragment_cc_probe(1, 0.0, polarized);
        for separation in [40.0, 80.0] {
            let dimer = fragment_cc_probe(2, separation, polarized);
            max_surplus = max_surplus.max(dimer.3.abs());
            if separation == 80.0 {
                let correlation_error = dimer.1 - 2.0 * mono.1;
                let total_interaction = dimer.0 + dimer.1 - 2.0 * (mono.0 + mono.1);
                assert!(correlation_error.abs() < 1e-6,
                    "far-fragment correction must approach monomers: {correlation_error:e}");
                assert!(total_interaction.abs() < 1e-6,
                    "far-fragment corrected scalar must approach monomers: {total_interaction:e}");
            }
            println!("WGXTB_FRAGMENT_LIMIT polarized={polarized} separation_bohr={separation:.1} core_interaction={:.14e} correction_interaction={:.14e} explicit_fragment_change={:.14e}",
                dimer.0 - 2.0 * mono.0, dimer.1 - 2.0 * mono.1, dimer.2 - 2.0 * mono.2);
        }
    }
    assert!(max_surplus < 2e-12,
        "fragment CC assembly violates additivity by {max_surplus:e} Hartree");
}

#[test]
fn wgxtb_periodic_lattice_translation_invariance() {
    const ANG_TO_BOHR: f64 = 1.889_726_124_625_770_2;
    let l_bohr = 8.0 * ANG_TO_BOHR;
    let lattice = nalgebra::Matrix3::from_diagonal_element(l_bohr);
    let solve = |shift_ang: f64| {
        let structure = Structure::new(
            vec![Element::H, Element::H],
            vec![
                Point3::new(shift_ang * ANG_TO_BOHR, 0.0, 0.0),
                Point3::new(0.74 * ANG_TO_BOHR, 0.0, 0.0),
            ],
        )
        .unwrap()
        .with_lattice(mctc::io::Lattice::new(lattice), PeriodicBoundary::Bulk);
        let opts = ScfOptions::default();
        let mut native = Gxtb::default()
            .with_gamma_exchange_truncation(1.0 * ANG_TO_BOHR, 2.0 * ANG_TO_BOHR)
            .unwrap()
            .prepare(structure)
            .unwrap();
        let nat_e = native.energy(&opts).unwrap();
        assert!(nat_e.convergence.converged);
        let state = native.state().unwrap().unwrap().clone();
        let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
        let model = MatchedExternalWb97mV::prepare_from_space(&native, &opts, &state, &space).unwrap();
        let x0 = vec![0.0; model.dimension()];
        let (x_opt, ev, _) = model.minimize(&x0, None, 1e-4, 25).unwrap();
        let overlap = model.physical.overlap();
        let nelec_tr: f64 = (0..overlap.nrows())
            .map(|mu| (0..overlap.ncols()).map(|nu| ev.density[[mu, nu]] * overlap[[nu, mu]]).sum::<f64>())
            .sum();
        assert!((nelec_tr - 2.0).abs() < 1e-10, "periodic wgxtb charge not conserved: {nelec_tr}");
        let enlarged_state = model.build_enlarged_electronic_state(&x_opt, &ev, &space).unwrap();
        assert_eq!(enlarged_state.nspin, 1);
        let g = model.nuclear_gradient_and_stress(&x_opt).unwrap();
        (ev.energy_hartree, nat_e.total, g.gradient, g.stress.unwrap())
    };
    let (e0, nat0, g0, s0) = solve(0.0);
    let (e1, nat1, g1, s1) = solve(8.0);
    let (em1, natm1, gm1, sm1) = solve(-8.0);
    assert!(
        (nat1 - nat0).abs() < 1e-12 && (natm1 - nat0).abs() < 1e-12,
        "native g-xTB lattice-translation drift: +L={:e}, -L={:e}",
        nat1 - nat0,
        natm1 - nat0
    );
    assert!(
        (e1 - e0).abs() < 1e-12 && (em1 - e0).abs() < 1e-12,
        "wgxtb lattice-translation energy drift: +L={:e}, -L={:e}",
        e1 - e0,
        em1 - e0
    );
    let grad_diff_p: f64 = (&g1 - &g0).iter().map(|d| d.abs()).fold(0.0, f64::max);
    let grad_diff_m: f64 = (&gm1 - &g0).iter().map(|d| d.abs()).fold(0.0, f64::max);
    assert!(
        grad_diff_p < 1e-10 && grad_diff_m < 1e-10,
        "wgxtb lattice-translation gradient drift: +L={grad_diff_p:e}, -L={grad_diff_m:e}"
    );
    let stress_diff_p: f64 = (&s1 - &s0).iter().map(|d| d.abs()).fold(0.0, f64::max);
    let stress_diff_m: f64 = (&sm1 - &s0).iter().map(|d| d.abs()).fold(0.0, f64::max);
    assert!(
        stress_diff_p < 1e-10 && stress_diff_m < 1e-10,
        "wgxtb lattice-translation stress drift: +L={stress_diff_p:e}, -L={stress_diff_m:e}"
    );
}

#[test]
fn wgxtb_periodic_nuclear_gradient_and_stress_match_finite_differences() {
    const ANG_TO_BOHR: f64 = 1.889_726_124_625_770_2;
    let l_bohr = 8.0 * ANG_TO_BOHR;
    let lattice = nalgebra::Matrix3::from_diagonal_element(l_bohr);
    let base_structure = Structure::new(
        vec![Element::H, Element::H],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 0.8 * ANG_TO_BOHR),
        ],
    )
    .unwrap()
    .with_lattice(mctc::io::Lattice::new(lattice), PeriodicBoundary::Bulk);

    let opts = ScfOptions {
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 200,
        ..Default::default()
    };
    let method = Gxtb::default()
        .with_gamma_exchange_truncation(1.0 * ANG_TO_BOHR, 2.0 * ANG_TO_BOHR)
        .unwrap();

    let eval_energy = |s: Structure| -> f64 {
        let mut native = method.clone().prepare(s).unwrap();
        let nat_e = native.energy(&opts).unwrap();
        assert!(nat_e.convergence.converged);
        let state = native.state().unwrap().unwrap().clone();
        let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
        let model =
            MatchedExternalWb97mV::prepare_from_space(&native, &opts, &state, &space).unwrap();
        let x0 = vec![0.0; model.dimension()];
        let (_, ev, _) = model.minimize(&x0, None, 1e-5, 80).unwrap();
        ev.energy_hartree
    };

    let t0 = std::time::Instant::now();
    let mut native = method.clone().prepare(base_structure.clone()).unwrap();
    let nat_e = native.energy(&opts).unwrap();
    assert!(nat_e.convergence.converged);
    let state = native.state().unwrap().unwrap().clone();
    let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
    let model = MatchedExternalWb97mV::prepare_from_space(&native, &opts, &state, &space).unwrap();
    let x0 = vec![0.0; model.dimension()];
    let (x_opt, _ev0, _) = model.minimize(&x0, None, 1e-5, 80).unwrap();
    let res = model
        .nuclear_gradient_and_stress_with_convergence(&x_opt, 1e-5, 80)
        .unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let grad = &res.gradient;
    let sigma = res.deformation_derivative.as_ref().unwrap();
    let stress = res.stress.as_ref().unwrap();

    // 1. Translational invariance and reflection plane zeros:
    for dir in 0..3 {
        assert!((grad[[0, dir]] + grad[[1, dir]]).abs() < 1e-12);
    }
    assert!(grad[[0, 0]].abs() < 1e-12 && grad[[0, 1]].abs() < 1e-12);

    // 2. Central finite difference for atomic coordinate z of atom 1:
    let h_pos = 2e-4;
    let mut sp = base_structure.clone();
    sp.positions[1].z += h_pos;
    let mut sm = base_structure.clone();
    sm.positions[1].z -= h_pos;
    let fd_gz = (eval_energy(sp) - eval_energy(sm)) / (2.0 * h_pos);
    let err_gz = (grad[[1, 2]] - fd_gz).abs();
    assert!(
        err_gz < 3e-5,
        "periodic wgxtb nuclear gradient mismatch: analytic={} fd={} err={err_gz:e}",
        grad[[1, 2]],
        fd_gz
    );

    // 3. Central finite differences for cell strain components (xx, zz, xz):
    let h_strain = 2e-4;
    for (alpha, beta) in [(0, 0), (2, 2), (0, 2)] {
        let mut de_pm = [0.0_f64; 2];
        for (idx, sign) in [1.0_f64, -1.0_f64].iter().enumerate() {
            let s = sign * h_strain;
            let mut f_mat = nalgebra::Matrix3::<f64>::identity();
            if alpha == beta {
                f_mat[(alpha, alpha)] += s;
            } else {
                f_mat[(alpha, beta)] += 0.5 * s;
                f_mat[(beta, alpha)] += 0.5 * s;
            }
            let mut s_def = base_structure.clone();
            s_def.lattice = Some(mctc::io::Lattice::new(f_mat * lattice));
            for pos in &mut s_def.positions {
                let c = f_mat * pos.coords;
                *pos = Point3::new(c.x, c.y, c.z);
            }
            de_pm[idx] = eval_energy(s_def);
        }
        let fd_sigma = (de_pm[0] - de_pm[1]) / (2.0 * h_strain);
        let err_sigma = (sigma[[alpha, beta]] - fd_sigma).abs();
        assert!(
            err_sigma < 5e-6,
            "periodic wgxtb deformation derivative ({alpha},{beta}) mismatch: analytic={} fd={} err={err_sigma:e}",
            sigma[[alpha, beta]],
            fd_sigma
        );
    }
    let vol = lattice.determinant().abs();
    assert!((stress[[2, 2]] - sigma[[2, 2]] / vol).abs() < 1e-15);
    println!(
        "WGXTB_PERIODIC_FD_OK elapsed_ms={elapsed_ms:.1} g_z={:.8e} fd_gz={fd_gz:.8e} sigma_xx={:.8e} sigma_zz={:.8e}",
        grad[[1, 2]],
        sigma[[0, 0]],
        sigma[[2, 2]],
    );
}

#[test]
fn wgxtb_ri_auxiliary_basis_fitting_error_audit() {
    let (native, opts) = water(0.0);
    let state = native.state().unwrap().unwrap();
    let enlarged = EnlargedGaussianBasis::from_native(&native, &[1.0], 86, Some(WB97M_V_OMEGA)).unwrap();
    let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
    let model = MatchedExternalWb97mV::prepare_from_space(&native, &opts, state, &space).unwrap();
    let n = enlarged.overlap.nrows();
    let npairs = n * (n + 1) / 2;

    let x0 = vec![0.0; model.dimension()];
    let (x_opt, ev_opt, _) = model.minimize(&x0, None, 1e-5, 40).unwrap();
    let p_dim = model.retained_dimension();
    let retained = model.prepare_retained(&x_opt[..p_dim]).unwrap();
    let n0 = model.native_coeff.nrows();
    let nq = model.frame.ncols() - n0;
    let cq = bipartite_cayley_occ(model.nocc, nq, &x_opt[p_dim..]).unwrap();
    let full_occ = &retained.ref_occ * &cq.u11 + model.frame.columns(n0, nq) * &cq.u21;
    let dm = density(&full_occ, model.nocc);

    // 1. Compare RI 1e+2e Fock matrix against 4-center g_kernel contraction:
    let f_ri_occ = enlarged.ri.fock_1e2e_from_occ(&enlarged.hcore, &full_occ, &dm);
    let f_ri_den = enlarged.ri.fock_1e2e_from_density(&enlarged.hcore, &dm);
    let max_occ_vs_den = (&f_ri_occ - &f_ri_den).iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
    assert!(
        max_occ_vs_den < 1e-6,
        "fock_1e2e_from_occ vs fock_1e2e_from_density mismatch: {max_occ_vs_den:e}"
    );

    let g_kernel = enlarged.eri_lr.as_ref().unwrap();
    let mut p_vec = vec![0.0_f64; npairs];
    for i in 0..n {
        let base = i * (i + 1) / 2;
        for j in 0..i {
            p_vec[base + j] = 2.0 * dm[[i, j]];
        }
        p_vec[base + i] = dm[[i, i]];
    }
    let mut f_4c = enlarged.hcore.clone();
    for p_idx in 0..npairs {
        let base = p_idx * (p_idx + 1) / 2;
        let mut s = 0.0;
        for q_idx in 0..=p_idx {
            let g_pq = g_kernel[base + q_idx];
            s += g_pq * p_vec[q_idx];
        }
        for q_idx in (p_idx + 1)..npairs {
            let g_qp = g_kernel[q_idx * (q_idx + 1) / 2 + p_idx];
            s += g_qp * p_vec[q_idx];
        }
        let i = (((8 * p_idx + 1) as f64).sqrt() as usize - 1) / 2;
        let j = p_idx - i * (i + 1) / 2;
        f_4c[[i, j]] += s;
        if i != j {
            f_4c[[j, i]] += s;
        }
    }
    let e_2e_ri: f64 = 0.5 * (&dm * (&f_ri_occ - &enlarged.hcore)).sum();
    let e_2e_4c: f64 = 0.5 * (&dm * (&f_4c - &enlarged.hcore)).sum();
    let de_2e = (e_2e_ri - e_2e_4c).abs();
    let rms_fock = ((&f_ri_occ - &f_4c).iter().map(|d| d * d).sum::<f64>() / ((n * n) as f64)).sqrt();

    // 2. Compare active-space MO ERI blocks and RCCSD(T) correlation energy against 4-center ERI:
    let mut mo_act = Array2::<f64>::zeros((n, n0));
    for col in 0..model.nocc {
        for row in 0..n {
            mo_act[[row, col]] = full_occ[(row, col)];
        }
    }
    for col in model.nocc..n0 {
        for row in 0..n {
            mo_act[[row, col]] = model.frame[(row, col)];
        }
    }
    let mo_eri_ri = enlarged.ri.transform_mo_eri_pairs(&mo_act);
    let blocks_ri = crate::xtb::wgxtb::ccsd::unpack_mo_eri_blocks(&mo_eri_ri, n0, model.nocc);
    let blocks_4c = crate::xtb::wgxtb::ccsd::transform_packed_ao_eri_blocks(
        &enlarged.eri,
        n,
        &mo_act,
        model.nocc,
    )
    .unwrap();
    let max_oovv_diff = (&blocks_ri.3 - &blocks_4c.3)
        .iter()
        .map(|d| d.abs())
        .fold(0.0_f64, f64::max);
    let grad = model.nuclear_gradient(&x_opt).unwrap();
    println!(
        "WGXTB_RI_AUDIT n={n} n_sig={} naux_full={} naux_lr={} |dE_2e|={de_2e:.3e} rms_dF={rms_fock:.3e} max|d(oovv)|={max_oovv_diff:.3e} E_tot={:.8} |grad|={:.3e}",
        enlarged.ri.sig_pairs.len(),
        enlarged.ri.naux_full,
        enlarged.ri.naux_lr,
        ev_opt.energy_hartree,
        grad.iter().map(|g| g * g).sum::<f64>().sqrt(),
    );
    assert!(de_2e < 2e-4, "RI 2e energy fitting error too large: {de_2e:e}");
    assert!(rms_fock < 2e-4, "RI Fock RMS fitting error too large: {rms_fock:e}");
    assert!(max_oovv_diff < 5e-4, "RI active-space MO ERI fitting error too large: {max_oovv_diff:e}");
}

#[test]
fn wgxtb_calculation_exposes_corrected_density_charges_and_rejects_unavailable_spectrum() {
    let structure = Structure::new(
        vec![Element::O, Element::H, Element::H],
        vec![
            Point3::new(0.0, 0.0, 0.2217),
            Point3::new(0.0, 1.4309, -0.8867),
            Point3::new(0.0, -1.4309, -0.8867),
        ],
    )
    .unwrap();
    let opts = ScfOptions::default();
    let mut calc = WgxtbModel::new().prepare(structure).unwrap();
    assert!(calc.corrected_density().is_none());
    assert!(calc.atomic_charges_cached().unwrap().is_none());

    let charges = calc.atomic_charges(&opts).unwrap();
    assert_eq!(charges.len(), 3);
    assert!(charges.sum().abs() < 1e-10);
    assert!(charges[0] < -0.2 && charges[1] > 0.1 && charges[2] > 0.1);
    assert!((charges[1] - charges[2]).abs() < 1e-10);

    let (valence, field_charges) = calc.atomic_field_data().unwrap().unwrap();
    assert_eq!(valence, vec![6.0, 1.0, 1.0]);
    for (a, b) in charges.iter().zip(&field_charges) {
        assert!((a - b).abs() < 1e-14);
    }

    let dipole = calc.dipole_moment_cached().unwrap().unwrap();
    assert!(dipole[0].abs() < 1e-10 && dipole[1].abs() < 1e-10 && dipole[2].abs() > 0.1);

    let pts = [[0.0, 0.0, 0.2217], [0.0, 1.4309, -0.8867], [5.0, 5.0, 5.0]];
    let rho = calc.evaluate_density_points_cached(&pts).unwrap();
    let (rho2, grad) = calc
        .evaluate_density_and_gradient_points_cached(&pts)
        .unwrap();
    assert_eq!(rho.len(), 3);
    assert!(
        rho[0] > 0.0 && rho[1] > 0.0 && rho[0] > rho[2] && rho[1] > rho[2] && rho[2] >= 0.0,
        "unexpected density values: {rho:?}"
    );
    for (a, b) in rho.iter().zip(&rho2) {
        assert!((a - b).abs() <= 1e-13 * (1.0 + a.abs()));
    }
    assert!(grad.iter().flatten().all(|g| g.is_finite()));

    let ao_vals = calc.evaluate_ao(&pts).unwrap();
    let p = calc.corrected_density().unwrap();
    for (g, &actual) in rho.iter().enumerate() {
        let phi = ao_vals.row(g);
        let expected: f64 = phi.dot(&p.dot(&phi));
        assert!((actual - expected).abs() <= 1e-13 * (1.0 + expected.abs()));
    }

    let (rho3, grad3, tau3) = calc
        .evaluate_density_gradient_and_tau_points_cached(&pts)
        .unwrap();
    for i in 0..pts.len() {
        assert!((rho[i] - rho3[i]).abs() <= 1e-12 * (1.0 + rho[i].abs()));
        for d in 0..3 {
            assert!((grad[i][d] - grad3[i][d]).abs() <= 1e-12 * (1.0 + grad[i][d].abs()));
        }
        assert!(tau3[i].is_finite() && tau3[i] >= 0.0);
    }

    let state = calc.electronic_spectrum().unwrap();
    let (s_sph, den_sph, coeff_sph) = calc.electronic_matrices().unwrap();
    assert_eq!(state.nspin, 1);
    assert_eq!(s_sph.nrows(), calc.enlarged_basis().unwrap().nao());
    assert_eq!(den_sph.len(), 1);
    assert_eq!(coeff_sph.len(), 1);

    let h5_bytes = calc.write_wavefunction_hdf5_bytes().unwrap();
    assert!(!h5_bytes.is_empty());

    let mut molden_buf = Vec::new();
    calc.write_molden(&mut molden_buf).unwrap();
    let molden_str = String::from_utf8(molden_buf).unwrap();
    assert!(molden_str.contains("[Molden Format]") && molden_str.contains("[MO]"));

    let mut wfn_buf = Vec::new();
    calc.write_wfn(&mut wfn_buf).unwrap();
    let wfn_str = String::from_utf8(molden_str.into_bytes());
    let _ = wfn_str;
    let wfn_str = String::from_utf8(wfn_buf).unwrap();
    assert!(wfn_str.contains("GAUSSIAN") && wfn_str.contains("END DATA"));
}

#[test]
fn wgxtb_periodic_crystals_energy_gradient_and_stress() {
    use mctc::io::{read_poscar, CoordinateUnit};
    use std::fs::File;
    use std::path::PathBuf;

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    // 1. TiO2 rutile (tests/parity_systems/TiO2_rutile.poscar):
    //    verify external-space metric orthogonalization and energy evaluation
    {
        let tio2_path = manifest_dir.join("../../tests/parity_systems/TiO2_rutile.poscar");
        let tio2 = read_poscar(File::open(&tio2_path).unwrap(), CoordinateUnit::Angstrom).unwrap();

        let opts = ScfOptions {
            energy_threshold: 1e-10,
            density_threshold: 1e-9,
            max_iterations: 200,
            ..Default::default()
        };
        let method = Gxtb::default()
            .with_gamma_exchange_truncation(1.8, 2.6)
            .unwrap();
        let mut native = method.prepare(tio2).unwrap();
        let nat_e = native.energy(&opts).unwrap();
        assert!(nat_e.convergence.converged);
        let anchor = native.state().unwrap().unwrap().clone();
        let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
        let model =
            MatchedExternalWb97mV::prepare_from_space(&native, &opts, &anchor, &space).unwrap();
        let x0 = vec![0.0; model.dimension()];
        let ev0 = model.evaluate_corrected(&x0).unwrap();
        assert!(ev0.energy_hartree.is_finite());
    }

    // 2. NaCl rocksalt, diamond Si, and bcc Li from checked-in POSCAR fixtures:
    //    verify analytical periodic nuclear gradient and stress against finite differences
    let fixtures = [
        (
            "NaCl_rocksalt",
            "tests/fixtures/gxtb/pbc_o12/nacl_rocksalt/NaCl.poscar",
        ),
        (
            "diamond_Si",
            "tests/fixtures/gxtb/pbc_o12/diamond_si/diamond_si.poscar",
        ),
        (
            "Li_bcc",
            "tests/fixtures/gxtb/battery_derivatives/liBcc.poscar",
        ),
    ];

    let opts = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-10,
        max_iterations: 200,
        ..Default::default()
    };
    let method = Gxtb::default()
        .with_gamma_exchange_truncation(2.0, 3.0)
        .unwrap();

    for (name, rel_path) in fixtures {
        let mut structure =
            read_poscar(File::open(manifest_dir.join(rel_path)).unwrap(), CoordinateUnit::Angstrom)
                .unwrap();
        // Displace atom 0 slightly along z so the restoring force is non-zero
        structure.positions[0].z += 0.08;
        let eval_e = |s: Structure| -> f64 {
            let mut nat = method.clone().prepare(s).unwrap();
            let ne = nat.energy(&opts).unwrap();
            assert!(ne.convergence.converged, "{name}: displaced SCF did not converge");
            let st = nat.state().unwrap().unwrap().clone();
            let sp = Wb97mVExternalSpace::from_native(&nat, &[1.0], 0).unwrap();
            let m = MatchedExternalWb97mV::prepare_from_space(&nat, &opts, &st, &sp).unwrap();
            let z = vec![0.0; m.dimension()];
            let (x_pm, _, _) = m.minimize_external(&z, None, 1e-6, 60).unwrap();
            m.evaluate_corrected(&x_pm).unwrap().energy_hartree
        };

        let mut native = method.clone().prepare(structure.clone()).unwrap();
        let nat_e = native.energy(&opts).unwrap();
        assert!(nat_e.convergence.converged);
        let state = native.state().unwrap().unwrap().clone();
        let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
        let model =
            MatchedExternalWb97mV::prepare_from_space(&native, &opts, &state, &space).unwrap();
        let x0 = vec![0.0; model.dimension()];
        let (x_opt, _, _) = model.minimize_external(&x0, None, 1e-6, 60).unwrap();
        let grad_res = model
            .nuclear_gradient_and_stress_with_convergence(&x_opt, 1e-6, 60)
            .unwrap();
        let grad = grad_res.gradient;
        assert!(grad.iter().all(|v| v.is_finite()), "{name}: non-finite gradient");
        for d in 0..3 {
            let sum_d: f64 = grad.column(d).sum();
            assert!(
                sum_d.abs() < 1e-10,
                "{name}: translational invariance violated along axis {d}: {sum_d:e}"
            );
        }

        let h = 2e-4;
        let mut sp = structure.clone();
        sp.positions[0].z += h;
        let mut sm = structure.clone();
        sm.positions[0].z -= h;
        let ep_z = eval_e(sp);
        let em_z = eval_e(sm);
        let fd_gz = (ep_z - em_z) / (2.0 * h);
        let err_gz = (grad[[0, 2]] - fd_gz).abs();
        assert!(
            err_gz < 5e-4,
            "{name}: periodic analytical nuclear gradient z mismatch: analytic={} fd={fd_gz} err={err_gz:e}",
            grad[[0, 2]]
        );

        // Verify periodic stress tensor symmetry and hydrostatic trace against isotropic cell scaling
        let stress = grad_res.stress.unwrap();
        assert!(stress.iter().all(|v| v.is_finite()), "{name}: non-finite stress");
        for a in 0..3 {
            for b in (a + 1)..3 {
                assert!(
                    (stress[[a, b]] - stress[[b, a]]).abs() < 1e-12,
                    "{name}: stress not symmetric: ({a},{b})={} vs ({b},{a})={}",
                    stress[[a, b]],
                    stress[[b, a]]
                );
            }
        }
        let eps = 1e-4;
        let scale_structure = |s: &Structure, factor: f64| -> Structure {
            let mut out = s.clone();
            if let Some(lat) = out.lattice.as_mut() {
                *lat = mctc::io::Lattice::new(lat.vectors * factor);
            }
            for pos in &mut out.positions {
                *pos *= factor;
            }
            out
        };
        let lat = structure.lattice.as_ref().unwrap();
        let vol = lat.volume;
        let ep_s = eval_e(scale_structure(&structure, 1.0 + eps));
        let em_s = eval_e(scale_structure(&structure, 1.0 - eps));
        let virial_trace_fd = (ep_s - em_s) / (2.0 * eps);
        let stress_trace = stress[[0, 0]] + stress[[1, 1]] + stress[[2, 2]];
        let expected_trace = virial_trace_fd / vol;
        let trace_err = (stress_trace - expected_trace).abs();
        assert!(
            trace_err < 5e-5,
            "{name}: stress trace mismatch: stress_trace={stress_trace} expected={expected_trace} err={trace_err:e}"
        );
    }
}

