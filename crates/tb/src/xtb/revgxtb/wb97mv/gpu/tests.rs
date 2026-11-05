use super::*;
use crate::xtb::Gxtb;
use mctc::io::{Element, Structure};
use nalgebra::Point3;

#[test]
fn revgxtb_gpu_cayley_pullback() {
    let gpu = RevgxtbGpu::new(1, 1, &[1.0; 4], &[1.0]).expect("hardware WebGPU required");
    for (o, v) in [(1, 0), (1, 1), (3, 5), (8, 9)] {
        let m: Vec<_> = (0..(o + v) * o)
            .map(|i| 0.7 * ((i * 7 + 1) as f64).cos())
            .collect();
        let m1 = DMatrix::from_row_slice(o, o, &m[..o * o]);
        let m2 = DMatrix::from_row_slice(v, o, &m[o * o..]);
        for scale in [0.0, 0.03, 0.8] {
            let x: Vec<_> = (0..o * v)
                .map(|i| scale * ((i * 13 + 2) as f64).sin())
                .collect();
            let cpu = bipartite_cayley_occ(o, v, &x).unwrap();
            let mut grad = Vec::new();
            bipartite_cayley_pullback(&cpu, &m1, &m2, &mut grad);
            let (chart, actual, status) = gpu.test_resident_cayley(o, v, &x, &m, true).unwrap();
            let eig = (cpu.u11.transpose() * &cpu.u11)
                .symmetric_eigen()
                .eigenvalues;
            let rank_ok = eig.iter().all(|&e| e > 1e-10 && e.is_finite());
            assert_eq!(status == 0, rank_ok);
            for row in 0..o + v {
                for col in 0..o {
                    let r = if row < o {
                        cpu.u11[(row, col)]
                    } else {
                        cpu.u21[(row - o, col)]
                    };
                    assert!((chart[row * o + col] - r).abs() < 2e-12);
                }
            }
            for (&a, &b) in actual.iter().zip(&grad) {
                assert!((a - b).abs() < 1e-10);
            }
        }
    }
    for (x, expected) in [(1.99, 0), (2.0, 4)] {
        let (_, _, status) = gpu
            .test_resident_cayley(1, 1, &[x], &[0.3, 0.4], true)
            .unwrap();
        assert_eq!(status, expected);
    }
}

#[test]
fn revgxtb_gpu_cc_chain() {
    use crate::scf::f32_native::{CcFragment, ResidentCcInput};
    use crate::xtb::revgxtb::{ccsd_t, RccsdOptions};
    let fixtures = [
        Structure::new(
            vec![Element::H, Element::H],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 1.4)],
        )
        .unwrap(),
        Structure::new(
            vec![Element::Oxygen, Element::H, Element::H],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.0, 1.43, 1.107),
                Point3::new(0.0, -1.43, 1.107),
            ],
        )
        .unwrap(),
    ];
    let options = ScfOptions {
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 200,
        ..Default::default()
    };
    for molecule in fixtures {
        let mut native = Gxtb::default().prepare(molecule).unwrap();
        assert!(native.energy(&options).unwrap().convergence.converged);
        let anchor = native.state().unwrap().unwrap();
        let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
        let model =
            MatchedExternalWb97mV::prepare_from_space(&native, &options, anchor, &space).unwrap();
        let p = &space.physical;
        let n = p.dimension();
        let n0 = model.native_coeff.nrows();
        let nq = model.frame.ncols() - n0;
        let gpu = RevgxtbGpu::new(n, p.ao_grid.ngrids, &p.ao_grid.to_vec(), &p.g_kernel)
            .expect("hardware WebGPU required");
        let x: Vec<_> = (0..model.dimension())
            .map(|i| 0.017 * ((i * 3 + 1) as f64).sin())
            .collect();
        let retained = model
            .prepare_retained(&x[..model.retained_dimension()])
            .unwrap();
        let cq = bipartite_cayley_occ(model.nocc, nq, &x[model.retained_dimension()..]).unwrap();
        let frame_q = model.frame.columns(n0, nq);
        let full = &retained.ref_occ * &cq.u11 + frame_q * &cq.u21;
        let fragment = CcFragment {
            occupied: (0..model.nocc).collect(),
            native_virtual: (0..n0 - model.nocc).collect(),
            external: (0..nq).collect(),
        };
        let (result, eris, density, decc, deext) = model
            .evaluate_subspace_ccsd_t(
                &retained,
                &full,
                &cq,
                &fragment.occupied,
                &fragment.native_virtual,
                &fragment.external,
            )
            .unwrap();
        let spectra: Vec<_> = retained
            .f_nat_diag
            .iter()
            .chain(&retained.eps_occ_phys)
            .chain(&retained.eps_ext_phys)
            .copied()
            .collect();
        let settings = RccsdOptions {
            max_cycles: 4,
            conv_tol: 2e-4,
            conv_tol_normt: 5e-3,
            iterative_damping: 0.85,
            level_shift: 0.08,
            compute_diagnostics: false,
            ..Default::default()
        };
        let actual = gpu
            .evaluate_resident_cc(
                &ResidentCcInput {
                    nocc: model.nocc,
                    native: n0,
                    nq,
                    fragment: &fragment,
                    periodic: false,
                    ao_eri: &p.eri,
                    frame: model.frame.as_slice(),
                    reference_occ: retained.ref_occ.as_slice(),
                    full_occ: full.as_slice(),
                    rotation: &x[model.retained_dimension()..],
                    spectra: &spectra,
                },
                &settings,
            )
            .unwrap();
        let mut reference = Vec::new();
        reference.extend(eris.fock.iter().copied());
        reference.extend(eris.mo_energy.iter().copied());
        for block in [
            &eris.oooo, &eris.ovoo, &eris.ovov, &eris.oovv, &eris.ovvo, &eris.ovvv, &eris.vvvv,
        ] {
            reference.extend(block.iter().copied());
        }
        assert_eq!(actual.eris.len(), reference.len());
        let dg = actual
            .eris
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let dp = actual
            .density
            .iter()
            .zip(density.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        eprintln!("resident molecular CC nao={n} nq={nq}: max|dERI|={dg:.3e}, max|dP|={dp:.3e}, |dEcc|={:.3e}, selected={:?}",(actual.state[7]-decc).abs(),actual.selected);
        assert!(dg < 2e-10);
        assert!(dp < 1e-8);
        assert_eq!(actual.state[9], 0.0);
        assert_eq!(actual.state[5] as usize, result.cycles);
        assert_eq!(actual.state[4] != 0.0, result.converged);
        assert!((actual.state[0] - result.e_mp2).abs() < 1e-10);
        assert!((actual.state[1] - result.e_corr).abs() < 1e-10);
        assert!((actual.state[6] - ccsd_t(&eris, &result.amplitudes).unwrap()).abs() < 1e-10);
        assert!((actual.state[7] - decc).abs() < 1e-10);
        assert!((actual.state[8] - deext).abs() < 1e-10);
    }
}

#[test]
fn revgxtb_gpu_physical_wb97mv() {
    let molecule = Structure::new(
        vec![Element::Oxygen, Element::H, Element::H],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 1.43, 1.107),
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
    let mut native = Gxtb::default().prepare(molecule).unwrap();
    assert!(native.energy(&options).unwrap().convergence.converged);
    let anchor = native.state().unwrap().unwrap();
    for level in [0, 1] {
        let space = Wb97mVExternalSpace::from_native(&native, &[1.0], level).unwrap();
        let model =
            MatchedExternalWb97mV::prepare_from_space(&native, &options, anchor, &space).unwrap();
        let p = &space.physical;
        let n = p.dimension();
        let gpu = RevgxtbGpu::new(n, p.ao_grid.ngrids, &p.ao_grid.to_vec(), &p.g_kernel)
            .expect("hardware WebGPU required");
        let coordinates: Vec<_> = (0..model.dimension())
            .map(|i| 0.013 * ((i + 1) as f64).sin())
            .collect();
        let retained = model
            .prepare_retained(&coordinates[..model.retained_dimension()])
            .unwrap();
        let nq = model.frame.ncols() - model.native_coeff.nrows();
        let cq = bipartite_cayley_occ(model.nocc, nq, &coordinates[model.retained_dimension()..])
            .unwrap();
        let full = &retained.ref_occ * &cq.u11
            + model.frame.columns(model.native_coeff.nrows(), nq) * &cq.u21;
        let density = density(&full, model.nocc);
        for potential in [None, Some(&space.dipoles[2])] {
            let (ec, pc, fc, fock) = p.energy_fock_occ(&full, &density, potential).unwrap();
            let (eg, pg, fg, kg, rg) = gpu
                .evaluate_resident_physical(
                    &p.resident_input().unwrap(),
                    model.nocc,
                    full.as_slice(),
                    potential.map(|v| v.as_slice().unwrap()),
                )
                .unwrap();
            let maxerr = |a: &[f64], b: &[f64]| {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max)
            };
            let df = maxerr(&fg, fc.as_slice());
            let dk = maxerr(&kg, fock.as_slice().unwrap());
            let dp = maxerr(&rg, density.as_slice().unwrap());
            eprintln!("resident WB97M-V level={level}, probe={}: dE={:.3e}, dFC={df:.3e}, dF={dk:.3e}, dP={dp:.3e}",potential.is_some(),(eg-ec).abs());
            assert!((eg - ec).abs() < 1e-9);
            assert!((pg - pc).abs() < 1e-10);
            assert!(df < 1e-8);
            assert!(dk < 1e-10);
            assert!(dp < 2e-12);
        }
    }
}

#[test]
fn revgxtb_gpu_nuclear_gradient_and_hessian() {
    let molecule = Structure::new(
        vec![Element::H, Element::H],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 1.45)],
    )
    .unwrap();
    let options = ScfOptions {
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 200,
        ..Default::default()
    };
    let mut native = Gxtb::default().prepare(molecule).unwrap();
    assert!(native.energy(&options).unwrap().convergence.converged);
    let anchor = native.state().unwrap().unwrap();
    let space_cpu = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
    let space_gpu = space_cpu.clone().with_webgpu().unwrap();
    let matched_cpu =
        MatchedExternalWb97mV::prepare_from_space(&native, &options, &anchor, &space_cpu).unwrap();
    let matched_gpu =
        MatchedExternalWb97mV::prepare_from_space(&native, &options, &anchor, &space_gpu).unwrap();
    let zero = vec![0.0; matched_cpu.dimension()];
    let (x_cpu, _, _) = matched_cpu.minimize(&zero, None, 1e-5, 40).unwrap();
    let (x_gpu, _, _) = matched_gpu.minimize(&zero, None, 1e-5, 40).unwrap();
    let g_cpu = matched_cpu.nuclear_gradient(&x_cpu).unwrap();
    let g_gpu = matched_gpu.nuclear_gradient(&x_gpu).unwrap();
    let dg = (&g_cpu - &g_gpu)
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    assert!(dg < 1e-8, "CPU vs WebGPU nuclear_gradient max diff = {dg:.3e}");
    let h_cpu = matched_cpu.nuclear_hessian(&x_cpu, 2e-3).unwrap();
    let h_gpu = matched_gpu.nuclear_hessian(&x_gpu, 2e-3).unwrap();
    let dh = (&h_cpu - &h_gpu)
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    assert!(dh < 1e-6, "CPU vs WebGPU nuclear_hessian max diff = {dh:.3e}");
}
