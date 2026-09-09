use super::*;
use crate::D3Dispersion;
use mctc::io::{Element, Lattice};
use nalgebra::Matrix3;
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
mod lifecycle;

fn fixture(name: &str) -> (Structure, D3Parameters, D3Cutoff, Vec<f64>) {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/d3-periodic-wgpu-20260909");
    let text = std::fs::read_to_string(root.join("inputs").join(format!("{name}.pbc"))).unwrap();
    let a: Vec<f64> = text
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    let n = a[0] as usize;
    assert_eq!(a.len(), 22 + 4 * n);
    let cut = D3Cutoff::new(a[4], a[5], a[6]);
    let par = D3Parameters::new(a[7], a[8], a[9], a[10], a[11]).with_alp(a[12]);
    let cell = Lattice::new(Matrix3::from_column_slice(&a[13..22]));
    let elements = (0..n)
        .map(|i| match a[22 + 4 * i] as u8 {
            22 => Element::Titanium,
            8 => Element::Oxygen,
            _ => panic!("unexpected element"),
        })
        .collect();
    let positions = (0..n)
        .map(|i| [a[23 + 4 * i], a[24 + 4 * i], a[25 + 4 * i]].into())
        .collect();
    let mol = Structure::new(elements, positions)
        .unwrap()
        .with_lattice(cell, PeriodicBoundary::Bulk);
    let expected = std::fs::read_to_string(root.join("reference").join(format!("{name}.txt")))
        .unwrap()
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    (mol, par, cut, expected)
}
fn metric(a: &[f64], b: &[f64]) -> [f64; 3] {
    assert_eq!(a.len(), b.len());
    let (mut ss, mut nn, mut mm, mut bm) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (&a, &b) in a.iter().zip(b) {
        assert!(a.is_finite() && b.is_finite());
        let d = (a - b).abs();
        ss += d * d;
        nn += b * b;
        mm = mm.max(d);
        bm = bm.max(b.abs());
    }
    [(ss / nn.max(1e-60)).sqrt(), mm / bm.max(1e-30), mm]
}
fn flattened(result: &GpuD3Result) -> Vec<f64> {
    let mut out = vec![f64::from(result.energy)];
    out.extend(result.gradient.as_flattened().iter().map(|&v| f64::from(v)));
    out.extend(result.sigma.as_flattened().iter().map(|&v| f64::from(v)));
    out
}
fn check_reference(
    gpu: &GpuPeriodicD3,
    mol: &Structure,
    par: D3Parameters,
    cut: D3Cutoff,
    reference: &[f64],
) -> GpuD3Result {
    let cpu = D3Dispersion::new(par, mol)
        .unwrap()
        .with_cutoff(cut)
        .unwrap()
        .with_num_threads(1)
        .unwrap();
    let (e, atom_energies, g, s) = cpu.energy_atomwise_gradient_sigma(mol).unwrap();
    let mut c = vec![e];
    c.extend(g.iter());
    c.extend(s.iter());
    let cpu_error = metric(&c, reference);
    assert!(cpu_error[0] < 1e-9, "CPU Fortran mismatch: {cpu_error:?}");
    gpu.submit();
    let result = gpu.readback().unwrap();
    let a = flattened(&result);
    let atom_gpu: Vec<_> = result.atom_energies.iter().map(|&v| f64::from(v)).collect();
    assert!(metric(&atom_gpu, atom_energies.as_slice().unwrap())[0] < 1e-3);
    let cn = cpu.coordination_numbers(mol).unwrap();
    let cn_gpu: Vec<_> = result
        .coordination_numbers
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    assert!(metric(&cn_gpu, cn.as_slice().unwrap())[0] < 1e-3);
    let end = 1 + 3 * mol.natoms;
    for (label, range) in [
        ("energy", 0..1),
        ("gradient", 1..end),
        ("sigma", end..end + 9),
    ] {
        let cm = metric(&c[range.clone()], &reference[range.clone()]);
        let gm = metric(&a[range.clone()], &c[range.clone()]);
        assert!(cm[0] < 1e-8 && cm[1] < 1e-8, "CPU/Fortran {label}: {cm:?}");
        assert!(gm[0] < 1e-3 && gm[1] < 1e-3, "GPU/CPU {label}: {gm:?}");
        println!(
            "CPU_FORTRAN {label} L2={:.12e} Linf={:.12e} abs={:.12e}",
            cm[0], cm[1], cm[2]
        );
        println!(
            "GPU_CPU {label} L2={:.12e} Linf={:.12e} abs={:.12e}",
            gm[0], gm[1], gm[2]
        );
        let m = metric(&a[range.clone()], &reference[range]);
        println!(
            "PERIODIC atoms={} {label} L2={:.9e} Linf={:.9e} abs={:.9e}",
            mol.natoms, m[0], m[1], m[2]
        );
        assert!(m[0] < 1e-3 && m[1] < 1e-3, "{label} mismatch {m:?}");
    }
    result
}
#[cfg(not(target_arch = "wasm32"))]
fn check_damping_cpu(
    gpu: &GpuPeriodicD3,
    mol: &Structure,
    damping: D3DampingParameters,
    cut: D3Cutoff,
) -> GpuD3Result {
    let cpu = D3Dispersion::new_with_damping(damping, mol)
        .unwrap()
        .with_cutoff(cut)
        .unwrap()
        .with_num_threads(1)
        .unwrap();
    let (energy, _, gradient, sigma) = cpu.energy_atomwise_gradient_sigma(mol).unwrap();
    gpu.submit();
    let result = gpu.readback().unwrap();
    let gpu_energy = [f64::from(result.energy)];
    let energy_metric = metric(&gpu_energy, &[energy]);
    assert!(energy_metric[0] < 1e-3 && energy_metric[1] < 1e-3);
    let gpu_gradient: Vec<_> = result
        .gradient
        .as_flattened()
        .iter()
        .map(|&value| f64::from(value))
        .collect();
    let gradient_metric = metric(&gpu_gradient, gradient.as_slice().unwrap());
    assert!(gradient_metric[0] < 1e-3 && gradient_metric[1] < 1e-3);
    let gpu_sigma: Vec<_> = result
        .sigma
        .as_flattened()
        .iter()
        .map(|&value| f64::from(value))
        .collect();
    let sigma_metric = metric(&gpu_sigma, sigma.as_slice().unwrap());
    assert!(sigma_metric[0] < 1e-3 && sigma_metric[1] < 1e-3);
    println!(
        "GPU_CPU_DAMPING {} atoms={} energy={energy_metric:?} gradient={gradient_metric:?} sigma={sigma_metric:?}",
        damping.scheme().name(),
        mol.natoms
    );
    result
}

#[test]
fn periodic_wgsl_validates() {
    let src = format!("{WGSL}\n{PERIODIC_WGSL}");
    let module =
        naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    assert!(PERIODIC_ENTRIES
        .iter()
        .all(|entry| module.entry_points.iter().any(|e| e.name == *entry)));
}
#[test]
#[ignore = "explicit hardware periodic damping-family acceptance"]
#[cfg(not(target_arch = "wasm32"))]
fn hardware_periodic_all_pinned_pair_damping_families() {
    let context = pollster::block_on(GpuD3Context::request()).expect("GPU required");
    let (mol, _, cut, _) = fixture("perturbed6");
    let mut dampings = [
        D3DampingScheme::Zero,
        D3DampingScheme::ModifiedZero,
        D3DampingScheme::OptimizedPower,
        D3DampingScheme::Cso,
    ]
    .into_iter()
    .map(|scheme| D3DampingParameters::from_method("PBE", scheme).unwrap())
    .collect::<Vec<_>>();
    dampings.push(D3DampingParameters::Z(crate::D3ZParameters::new(
        1.0, 1.0, 1.0, 200770.0,
    )));
    for damping in dampings {
        let gpu = pollster::block_on(GpuPeriodicD3::new_with_damping(
            Arc::clone(&context),
            &mol,
            damping,
            cut,
        ))
        .unwrap();
        check_damping_cpu(&gpu, &mol, damping, cut);
        println!("PERIODIC_GPU_DAMPING {} OK", damping.scheme().name());
    }
}

#[test]
#[ignore = "explicit hardware periodic CSO/Z TiO2-192 acceptance"]
#[cfg(not(target_arch = "wasm32"))]
fn hardware_periodic_cso_z_tio2_192() {
    let context = pollster::block_on(GpuD3Context::request()).expect("GPU required");
    let (mol, _, cut, _) = fixture("perturbed192");
    let dampings = [
        D3DampingParameters::from_method("PBE", D3DampingScheme::Cso).unwrap(),
        D3DampingParameters::Z(crate::D3ZParameters::new(1.0, 1.0, 1.0, 200770.0)),
    ];
    for damping in dampings {
        let gpu = pollster::block_on(GpuPeriodicD3::new_with_damping(
            Arc::clone(&context),
            &mol,
            damping,
            cut,
        ))
        .unwrap();
        let result = check_damping_cpu(&gpu, &mol, damping, cut);
        let reference = match damping.scheme() {
            D3DampingScheme::Cso => include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../benchmarks/d3-periodic-cpu-parallel-20260909/fortran-cso.txt"
            )),
            D3DampingScheme::Z => include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../benchmarks/d3-periodic-cpu-parallel-20260909/fortran-z.txt"
            )),
            _ => unreachable!(),
        };
        let reference: Vec<f64> = reference
            .split_whitespace()
            .map(|value| value.parse().unwrap())
            .collect();
        let actual = flattened(&result);
        assert_eq!(reference.len(), actual.len());
        let end = 1 + 3 * mol.natoms;
        let energy = metric(&actual[..1], &reference[..1]);
        let gradient = metric(&actual[1..end], &reference[1..end]);
        let sigma = metric(&actual[end..], &reference[end..]);
        for values in [energy, gradient, sigma] {
            assert!(values[0] < 1e-3 && values[1] < 1e-3);
        }
        println!(
            "GPU_FORTRAN_192 {} energy={energy:?} gradient={gradient:?} sigma={sigma:?} E={:.12e} bytes={}",
            damping.scheme().name(),
            result.energy,
            gpu.allocated_bytes()
        );
    }
}

#[test]
#[ignore = "explicit hardware periodic acceptance against fresh Fortran"]
#[cfg(not(target_arch = "wasm32"))]
fn hardware_periodic_fortran_all_fixtures() {
    let context = pollster::block_on(GpuD3Context::request()).expect("GPU required");
    println!("ADAPTER {:?}", context.adapter_info());
    for name in [
        "rutile6",
        "perturbed6",
        "sheared6",
        "rutile12",
        "perturbed48",
        "perturbed192",
        "long6",
    ] {
        let (mol, par, cut, reference) = fixture(name);
        println!("FIXTURE {name}");
        let gpu =
            pollster::block_on(GpuPeriodicD3::new(Arc::clone(&context), &mol, par, cut)).unwrap();
        assert!(gpu.readback().is_err());
        let first = check_reference(&gpu, &mol, par, cut, &reference);
        println!("GPU_ARRAY {name} {:?}", flattened(&first));
        let started = std::time::Instant::now();
        let mut encoder = context.device.create_command_encoder(&Default::default());
        for _ in 0..3 {
            gpu.encode(&mut encoder);
        }
        let submission = context.queue.submit([encoder.finish()]);
        context
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(8)),
            })
            .unwrap();
        println!(
            "RESIDENT_WALL_MS {name} {:.6}",
            started.elapsed().as_secs_f64() * 1000.0 / 3.0
        );
        let next = gpu.readback().unwrap();
        assert_eq!(first.energy, next.energy);
        assert_eq!(first.gradient, next.gradient);
        assert_eq!(first.sigma, next.sigma);
        println!(
            "ACCEPT {name} bytes={} E={:.12e}",
            gpu.allocated_bytes(),
            first.energy
        );
    }
}
