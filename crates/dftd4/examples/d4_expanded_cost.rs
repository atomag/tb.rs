//! Phase-separated standalone D4/revD4 timings. Measure process RSS externally.
use dftd4::webgpu::{EeqGpuD4, GpuD4, GpuD4Context, Options};
use dftd4::{
    D4Model, D4QMod, Element, Lattice, Model, PeriodicBoundary, Point3, RealspaceCutoff,
    RevD4Model, Structure,
};
use nalgebra::Matrix3;
use std::{sync::Arc, time::Instant};
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let n = args.get(1).map_or("65", String::as_str).parse::<usize>()?;
    let boundary = args.get(2).map_or("molecule", String::as_str);
    let policy = args.get(3).map_or("eeq", String::as_str);
    let automatic = matches!(policy, "eeq" | "eeqgpu" | "eeqgpulowmem");
    let rev = args.get(4).map_or("d4", String::as_str) == "revd4";
    if n == 0 {
        return Err("atom count must be positive".into());
    }
    let width = (n as f64).cbrt().ceil() as usize;
    let height = n.div_ceil(width * width);
    let elements = [
        Element::Carbon,
        Element::Oxygen,
        Element::Nitrogen,
        Element::Hydrogen,
    ];
    let mut s = Structure::new(
        (0..n).map(|i| elements[i % 4]).collect(),
        (0..n)
            .map(|i| {
                Point3::new(
                    0.31 + 3.1 * (i % width) as f64,
                    0.43 + 3.3 * ((i / width) % width) as f64,
                    0.57 + 3.7 * (i / (width * width)) as f64,
                )
            })
            .collect(),
    )?;
    let periodic = match boundary {
        "molecule" => PeriodicBoundary::None,
        "bulk" => PeriodicBoundary::Bulk,
        "chain" => PeriodicBoundary::Chain,
        "slab" => PeriodicBoundary::Slab,
        _ => return Err("boundary must be molecule, chain, slab or bulk".into()),
    };
    if periodic != PeriodicBoundary::None {
        s = s.with_lattice(
            Lattice::new(Matrix3::new(
                3.1 * width as f64,
                0.0,
                0.0,
                0.0,
                3.3 * width as f64,
                0.0,
                0.0,
                0.0,
                3.7 * height as f64,
            )),
            periodic,
        );
    }
    let model: Model = if rev {
        RevD4Model::new(&s).into()
    } else {
        D4Model::new(&s, D4QMod::Eeq).into()
    };
    let mut options = if rev {
        Options::gxtb()
    } else {
        Options::gfn2()
    };
    options.cutoff = RealspaceCutoff {
        cn: 12.0,
        disp2: 12.0,
        disp3: 6.0,
    };
    options.widths = [2.0, 1.0];
    let t = Instant::now();
    let context = pollster::block_on(GpuD4Context::request())?;
    let context_ms = t.elapsed().as_secs_f64() * 1e3;
    println!("DEVICE {:?}", context.adapter_info());
    let kind = if rev { "revd4" } else { "d4" };
    let mut totals = Vec::new();
    let mut dispersion = Vec::new();
    let mut response = Vec::new();
    if automatic {
        let t = Instant::now();
        let mut calc = if policy == "eeqgpulowmem" {
            EeqGpuD4::new_gpu_low_memory(Arc::clone(&context), &s, &model, options)?
        } else if policy == "eeqgpu" {
            EeqGpuD4::new_gpu(Arc::clone(&context), &s, &model, options)?
        } else {
            EeqGpuD4::new(Arc::clone(&context), &s, &model, options)?
        };
        let prepare_ms = t.elapsed().as_secs_f64() * 1e3;
        let solve_ms = calc.charge_preparation_seconds() * 1e3;
        let t = Instant::now();
        let original = calc.evaluate()?;
        let cold_ms = t.elapsed().as_secs_f64() * 1e3;
        for _ in 0..2 {
            calc.evaluate()?;
        }
        for _ in 0..7 {
            let t = Instant::now();
            let out = calc.evaluate()?;
            totals.push(t.elapsed().as_secs_f64() * 1e3);
            let phases = calc.timing();
            dispersion.push(phases.gpu_and_readback_seconds * 1e3);
            response.push(phases.charge_response_seconds * 1e3);
            // Periodic ATM neighbor slots are claimed atomically, so the
            // summation order (and the last bits) can differ between runs.
            assert!((out.energy - original.energy).abs() <= 1e-10 * original.energy.abs());
        }
        let bytes = calc.allocated_bytes();
        s.positions[0].x += 0.027;
        let t = Instant::now();
        calc.update_geometry(&s)?;
        let update_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let changed = calc.evaluate()?;
        let changed_eval_ms = t.elapsed().as_secs_f64() * 1e3;
        let update_total_ms = update_ms + changed_eval_ms;
        assert!((changed.energy - original.energy).abs() > 1e-10);
        assert_eq!(bytes, calc.allocated_bytes());
        if let Some((reciprocal, iterations)) = calc.periodic_charge_work() {
            println!("PERIODIC_EEQ reciprocal_vectors={reciprocal} charge_iterations={} adjoint_iterations={}", iterations[0], iterations[1]);
        }
        println!("D4_EXPANDED n={n} boundary={boundary} kind={kind} charges={policy} precision=compensated context_ms={context_ms:.6} prepare_ms={prepare_ms:.6} charge_solve_ms={solve_ms:.6} cold_ms={cold_ms:.6} warm_total_ms={:.6} gpu_readback_ms={:.6} charge_response_ms={:.6} update_ms={update_ms:.6} changed_eval_ms={changed_eval_ms:.6} update_total_ms={update_total_ms:.6} gpu_bytes={bytes} charge_matrix_bytes={} images={} energy={:.12e} charge_error={:.12e}",
            median(&mut totals),median(&mut dispersion),median(&mut response),calc.charge_factor_bytes(),calc.image_count(),original.energy,(calc.charges().iter().sum::<f64>()-s.total_charge).abs());
    } else {
        let q: Vec<_> = (0..n).map(|i| 0.025 * ((i % 9) as f64 - 4.0)).collect();
        let t = Instant::now();
        let mut calc = GpuD4::new(Arc::clone(&context), &s, &model, options, &q)?;
        let prepare_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let original = calc.evaluate()?;
        let cold_ms = t.elapsed().as_secs_f64() * 1e3;
        for _ in 0..2 {
            calc.evaluate()?;
        }
        for _ in 0..7 {
            let t = Instant::now();
            let out = calc.evaluate()?;
            totals.push(t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(original.energy, out.energy);
            assert_eq!(original.gradient, out.gradient);
        }
        let bytes = calc.allocated_bytes();
        s.positions[0].x += 0.027;
        let t = Instant::now();
        calc.update_inputs(&s, &q)?;
        let update_ms = t.elapsed().as_secs_f64() * 1e3;
        let changed = calc.evaluate()?;
        assert!((changed.energy - original.energy).abs() > 1e-10);
        assert_eq!(bytes, calc.allocated_bytes());
        let total = median(&mut totals);
        println!("D4_EXPANDED n={n} boundary={boundary} kind={kind} charges=provided precision=compensated context_ms={context_ms:.6} prepare_ms={prepare_ms:.6} charge_solve_ms=0 cold_ms={cold_ms:.6} warm_total_ms={total:.6} gpu_readback_ms={total:.6} charge_response_ms=0 update_ms={update_ms:.6} gpu_bytes={bytes} charge_matrix_bytes=0 images={} energy={:.12e} charge_error=0",calc.image_count(),original.energy);
    }
    println!("RAW total_ms={totals:?} dispersion_ms={dispersion:?} response_ms={response:?}");
    Ok(())
}
