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
