//! Opt-in closed-shell molecular physics oracle for future analytical Hessians.
//!
//! This uses independently converged scalar energies, not the Hessian under test.
//! NH3's signed umbrella coordinate moves N through a fixed equilateral H3 plane.
//! The scan is a fixed-radius cut, not an optimized inversion barrier.
use mctc::io::{Element, Structure};
use std::time::Instant;
use tb::xtb::gxtb::CpuDensityRequest;
#[cfg(feature = "wgxtb")]
use tb::xtb::wgxtb::{MatchedExternalWb97mV, Wb97mVExternalSpace};
use tb::xtb::{ElectronicTemperature, Gxtb, ScfOptions};

fn metric_power(
    overlap: &ndarray::Array2<f64>,
    power: f64,
) -> Result<nalgebra::DMatrix<f64>, Box<dyn std::error::Error>> {
    let matrix =
        nalgebra::DMatrix::from_fn(overlap.nrows(), overlap.ncols(), |i, j| overlap[[i, j]]);
    let eig = matrix.symmetric_eigen();
    if eig
        .eigenvalues
        .iter()
        .any(|value| !value.is_finite() || *value <= 1e-10)
    {
        return Err("unresolved AO metric".into());
    }
    let weighted =
        nalgebra::DMatrix::from_diagonal(&eig.eigenvalues.map(|value| value.powf(power)));
    Ok(&eig.eigenvectors * weighted * eig.eigenvectors.transpose())
}

fn ammonia(height: f64, radius: f64) -> Structure {
    let root = 3.0_f64.sqrt() * 0.5;
    Structure::new(
        vec![Element::N, Element::H, Element::H, Element::H],
        vec![
            [0.0, 0.0, height].into(),
            [radius, 0.0, 0.0].into(),
            [-0.5 * radius, root * radius, 0.0].into(),
            [-0.5 * radius, -root * radius, 0.0].into(),
        ],
    )
    .unwrap()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        return Err(
            "usage: closed_shell_response_physics gxtb|wgxtb GRID_LEVEL RADIUS_BOHR HEIGHT_BOHR..."
                .into(),
        );
    }
    let method = args[0].as_str();
    if method != "gxtb" && !(cfg!(feature = "wgxtb") && method == "wgxtb") {
        return Err("unknown method".into());
    }
    let grid_level: usize = args[1].parse()?;
    if grid_level > 1 {
        return Err("grid level must be 0 or 1".into());
    }
    let radius: f64 = args[2].parse()?;
    if !radius.is_finite() || radius <= 0.0 {
        return Err("invalid radius".into());
    }
    let options = ScfOptions {
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        max_iter: 250,
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..Default::default()
    };
    // Common electronic coordinates in the symmetric orthonormal AO frame.
    // This is a frozen-electron validation surface, not a new physical model.
    let frozen_reference = if method == "gxtb" {
        let mut reference = Gxtb::default().prepare(ammonia(0.0, radius))?;
        let energy = reference.energy(&options)?;
        if !energy.convergence.converged {
            return Err("frozen reference SCF failed".into());
        }
        let p = &reference.state()?.ok_or("missing reference state")?.density[0];
        let p = nalgebra::DMatrix::from_fn(p.nrows(), p.ncols(), |i, j| p[[i, j]]);
        let sqrt = metric_power(reference.overlap()?, 0.5)?;
        Some(&sqrt * p * sqrt)
    } else {
        None
    };
    for height in args[3..].iter().map(|s| s.parse::<f64>()) {
        let height = height?;
        if !height.is_finite() {
            return Err("invalid height".into());
        }
        let structure = ammonia(height, radius);
        let started = Instant::now();
        let mut calculation = Gxtb::default().prepare(structure)?;
        let native = calculation.energy(&options)?;
        if !native.convergence.converged {
            return Err("native SCF did not converge".into());
        }
        let state = calculation.state()?.ok_or("missing native state")?;
        if state.nspin != 1 || state.nel[0] != state.nel[1] {
            return Err("physics oracle requires a restricted singlet".into());
        }
        let mut report = serde_json::json!({
            "method": method, "grid_level": grid_level, "case": "NH3 umbrella", "radius_bohr": radius,
            "height_bohr": height, "native_energy_hartree": native.total,
            "native_iterations": native.convergence.iterations, "spin_channels": state.nspin,
            "temperature_hartree": state.kt, "native_converged": true,
        });
        if method == "gxtb" {
            report["energy_hartree"] = native.total.into();
            let inverse = metric_power(calculation.overlap()?, -0.5)?;
            let frozen = &inverse * frozen_reference.as_ref().unwrap() * inverse;
            let frozen =
                ndarray::Array2::from_shape_fn((frozen.nrows(), frozen.ncols()), |(i, j)| {
                    frozen[(i, j)]
                });
            let value =
                calculation.evaluate_cpu_density(&[frozen], &options, CpuDensityRequest::Energy)?;
            report["frozen_energy_hartree"] = value.total_energy.into();
        }
        #[cfg(feature = "wgxtb")]
        if method == "wgxtb" {
            let space = Wb97mVExternalSpace::from_native(&calculation, &[1.0], grid_level)?;
            let matched =
                MatchedExternalWb97mV::prepare_from_space(&calculation, &options, state, &space)?;
            let (coordinates, corrected, iterations) =
                matched.minimize(&vec![0.0; matched.dimension()], None, 1e-7, 120)?;
            // Qualify the actual stationary orbital objective independently of
            // the correction added after minimize. Do not identify these energies.
            let orbital = matched.evaluate(&coordinates, None)?;
            let residual = orbital
                .gradient
                .iter()
                .fold(0.0_f64, |n, value| n.hypot(*value));
            let (cc, _, _) = matched.evaluate_ccsd_t_at(&coordinates)?;
            if !cc.converged {
                return Err("CCSD amplitudes did not converge".into());
            }
            report["energy_hartree"] = corrected.energy_hartree.into();
            report["stationary_orbital_energy_hartree"] = orbital.energy_hartree.into();
            report["post_optimization_correction_hartree"] =
                (corrected.energy_hartree - orbital.energy_hartree).into();
            report["orbital_residual_norm"] = residual.into();
            report["orbital_dimension"] = matched.dimension().into();
            report["orbital_iterations"] = iterations.into();
            report["ccsd_cycles"] = cc.cycles.into();
            report["ccsd_converged"] = cc.converged.into();
            report["orbital_converged"] = (residual <= 1e-7).into();
        }
        report["elapsed_seconds"] = started.elapsed().as_secs_f64().into();
        println!("{report}");
    }
    Ok(())
}
