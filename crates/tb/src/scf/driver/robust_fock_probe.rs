// Opt-in CPU experiment: physical roots and elapsed work are separate outcomes.
#[test]
#[ignore = "CPU g-xTB root/throughput experiment; GXTB_CPU_CASE and GXTB_CPU_OUTPUT"]
fn cpu_gxtb_fock_robustness_probe() {
    use serde_json::json;
    use std::sync::{Arc, Mutex};
    let case = std::env::var("GXTB_CPU_CASE").unwrap_or_else(|_| "lic6".into());
    let phase = case.split(':').next().unwrap();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{phase}.poscar"));
    let path = std::env::var("GXTB_CPU_INPUT")
        .map(PathBuf::from)
        .unwrap_or(path);
    let mut structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    if case.contains("double") {
        let mut cell = structure.lattice.as_ref().unwrap().vectors;
        let shift = cell.column(0).into_owned();
        let mut positions = structure.positions.clone();
        positions.extend(structure.positions.iter().map(|p| p + shift));
        let mut elements = structure.elements.clone();
        elements.extend_from_slice(&structure.elements);
        cell.column_mut(0).scale_mut(2.0);
        structure = Structure::new(elements, positions)
            .unwrap()
            .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk);
    }
    let mut options = crate::xtb::ScfOptions {
        energy_threshold: 1e-10,
        density_threshold: 1e-8,
        max_iterations: 250,
        ..Default::default()
    };
    if let Ok(value) = std::env::var("GXTB_CPU_ENERGY_THRESHOLD") {
        options.energy_threshold = value.parse().unwrap();
    }
    if let Ok(value) = std::env::var("GXTB_CPU_RESIDUAL_THRESHOLD") {
        options.density_threshold = value.parse().unwrap();
    }
    if let Ok(period) = std::env::var("GXTB_CPU_PERIOD") {
        let mixing = std::env::var("GXTB_CPU_DAMPING").unwrap_or_else(|_| "0.2".into());
        options.gxtb_periodic_pulay = Some(
            crate::scf::types::ScfGxtbPeriodicPulay::new(
                period.parse().unwrap(),
                mixing.parse().unwrap(),
            )
            .unwrap(),
        );
    }
    assert!(std::env::var_os("GXTB_CPU_HISTORY").is_none());
    assert!(std::env::var_os("GXTB_CPU_COMMUTATOR").is_none());
    if case.contains("afm") {
        let mut moments = (0..structure.natoms)
            .map(|i| if i % 2 == 0 { 0.2 } else { -0.2 })
            .collect::<Vec<_>>();
        let target = if structure.natoms % 2 == 0 { 0.0 } else { 1.0 };
        let correction = (moments.iter().sum::<f64>() - target) / moments.len() as f64;
        for value in &mut moments {
            *value -= correction;
        }
        options.initial_magnetic_moments = Some(moments);
    }
    let repeats = std::env::var("GXTB_CPU_REPEATS")
        .unwrap_or_else(|_| "1".into())
        .parse::<usize>()
        .unwrap();
    assert!(repeats > 0);
    let trace = Arc::new(Mutex::new(Vec::new()));
    let history = trace.clone();
    options.scf_progress = Some(crate::scf::types::ScfProgressCallback::new(move |p| {
        history
            .lock()
            .unwrap()
            .push(json!({"iteration":p.iteration,"energy":p.energy,
            "delta_e":p.delta_e,"residual":p.density_rmsd,"status":format!("{:?}",p.status)}));
    }));
    let mut measurements = Vec::new();
    let mut last = None;
    for _ in 0..repeats {
        trace.lock().unwrap().clear();
        let start = std::time::Instant::now();
        let mut calc = crate::xtb::Gxtb::default()
            .prepare(structure.clone())
            .unwrap();
        let value = calc.energy(&options).unwrap();
        let seconds = start.elapsed().as_secs_f64();
        measurements.push(json!({"seconds":seconds,"energy":value.total,
            "converged":value.convergence.converged,"cycles":value.convergence.iterations}));
        last = Some((calc, value));
    }
    let (calc, value) = last.unwrap();
    let state = calc.state().unwrap().unwrap();
    let ledger = calc.fixed_density_full_ledger(state, &options).unwrap();
    let overlap = &ledger.matrices.overlap;
    let n = overlap.nrows();
    let s = nalgebra::DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
    let l = s.clone().cholesky().unwrap().l();
    let x = l.transpose().try_inverse().unwrap();
    let focks = ledger.matrices.hamiltonian.as_ref().unwrap();
    let mut physical = Vec::new();
    for spin in 0..state.nspin {
        let f = nalgebra::DMatrix::from_fn(n, n, |i, j| focks[spin][[i, j]]);
        let p = nalgebra::DMatrix::from_fn(n, n, |i, j| state.density[spin][[i, j]]);
        let eig = nalgebra::linalg::SymmetricEigen::new(x.transpose() * &f * &x);
        let mut order = (0..n).collect::<Vec<_>>();
        order.sort_by(|&i, &j| eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]));
        let c = &x * &eig.eigenvectors;
        let occupations = state.logical_occupation(spin).unwrap();
        let occupied = occupations.iter().rposition(|&o| o > 1e-8).unwrap() + 1;
        let mut q = nalgebra::DMatrix::zeros(n, n);
        for rank in 0..n {
            let weight = occupations[rank];
            if weight != 0.0 {
                let column = c.column(order[rank]);
                q += weight * column * column.transpose();
            }
        }
        let residual = &f * &p * &s - &s * &p * &f;
        let projector = l.transpose() * (q - &p) * &l;
        physical.push(json!({"spin":spin,"electrons":(&p*&s).trace(),
            "commutator_max":residual.iter().map(|v|v.abs()).fold(0.0_f64,f64::max),
            "projector_frobenius":projector.norm(),
            "gap_hartree":(occupied<n).then(||eig.eigenvalues[order[occupied]]-eig.eigenvalues[order[occupied-1]])}));
    }
    let mut restart = None;
    if value.convergence.converged {
        let mut fresh = crate::xtb::Gxtb::default()
            .prepare(structure.clone())
            .unwrap();
        fresh.replace_state(state.clone()).unwrap();
        let mut controls = options.clone();
        controls.scf_progress = None;
        let second = fresh.energy(&controls).unwrap();
        restart = Some(json!({"converged":second.convergence.converged,
            "cycles":second.convergence.iterations,"energy":second.total,"energy_difference":second.total-value.total}));
    }
    let report = json!({"case":case,"input":path,
        "period":std::env::var("GXTB_CPU_PERIOD").ok(),
        "history":std::env::var("GXTB_CPU_HISTORY").ok(),
        "damping":std::env::var("GXTB_CPU_DAMPING").ok(),
        "commutator_diis":std::env::var_os("GXTB_CPU_COMMUTATOR").is_some(),
        "natoms":structure.natoms,"nao":n,"nspin":state.nspin,
        "temperature_hartree":state.kt,"nominal_electrons":state.nel,"options":format!("{options:?}"),
        "measurements":measurements,"physical":physical,"restart":restart,"trace":*trace.lock().unwrap()});
    let output = std::env::var("GXTB_CPU_OUTPUT").unwrap();
    fs::write(
        &output,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    println!(
        "{}",
        json!({"case":case,"measurements":report["measurements"],
        "physical":report["physical"],"restart":report["restart"],"output":output})
    );
}
