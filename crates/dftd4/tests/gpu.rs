#![cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
#![recursion_limit = "256"]
use dftd4::{
    webgpu::{AtmCharges, Damping, GpuD4, GpuD4Context, Options, Precision},
    *,
};
use ndarray::{Array1, Array2, Array3};
use std::sync::{Arc, OnceLock};
use wgpu::util::DeviceExt;

#[path = "support/benchmark.rs"]
mod benchmark;
#[path = "support/dedup.rs"]
mod dedup;
#[path = "support/expanded.rs"]
mod expanded;
#[path = "support/expanded_lifecycle.rs"]
mod expanded_lifecycle;
#[path = "support/browser.rs"]
mod browser;

fn context() -> Arc<GpuD4Context> {
    static CONTEXT: OnceLock<Arc<GpuD4Context>> = OnceLock::new();
    CONTEXT
        .get_or_init(|| {
            let c = pollster::block_on(GpuD4Context::request())
                .expect("hardware GPU required for D4 acceptance");
            eprintln!("D4_DEVICE {:?}", c.adapter_info());
            c
        })
        .clone()
}
fn fixture() -> Structure {
    Structure::new(
        vec![
            Element::Carbon,
            Element::Oxygen,
            Element::Nitrogen,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Cerium,
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.4, 0.4, 0.1),
            Point3::new(-1.2, 2.2, -0.4),
            Point3::new(0.1, -1.8, 0.3),
            Point3::new(-2.5, 2.5, 1.1),
            Point3::new(6.1, 2.7, -1.0),
        ],
    )
    .unwrap()
}
fn cn(s: &Structure, m: &Model, cutoff: f64) -> Vec<f64> {
    let n = s.natoms;
    let mut xyz = Array2::zeros((3, n));
    let mut radii = vec![0.0; 119];
    let mut en = vec![0.0; 119];
    for (i, &z) in m.unique_vec().iter().enumerate() {
        radii[z as usize] = m.rcov()[i];
        en[z as usize] = m.en()[i];
    }
    for (i, p) in s.positions.iter().enumerate() {
        for k in 0..3 {
            xyz[[k, i]] = p[k];
        }
    }
    let at = s
        .elements
        .iter()
        .map(|e| e.atomic_number() as usize)
        .collect::<Vec<_>>();
    let trans = mctc::lattice::lattice_points_for_structure_cutoff(s,cutoff).unwrap();
    let mut out = Array1::zeros(n);
    if matches!(m, Model::D4SRev(_)) {
        ncoord::get_coordination_number_erf(
            n, &at, &xyz, &trans, cutoff, &radii, &mut out, None, None,
        );
    } else {
        ncoord::get_coordination_number(
            n, &at, &xyz, &trans, cutoff, &radii, &en, &mut out, None, None,
        );
    }
    out.to_vec()
}
fn c6(s: &Structure, m: &Model, c: &[f64], q: &[f64]) -> Array2<f64> {
    let mut w = Array3::zeros((m.max_reference_count(), s.natoms, m.ncoup()));
    m.fill_reference_weights(s, c, q, &mut w, None, None);
    let mut out = Array2::zeros((s.natoms, s.natoms));
    m.fill_atomic_c6(s, &w, None, None, &mut out, None, None);
    out
}
fn switch(r: f64, cutoff: f64, width: f64) -> f64 {
    let w = width.min(cutoff);
    if r > cutoff {
        0.0
    } else if w == 0.0 || r <= cutoff - w {
        1.0
    } else {
        let x = (cutoff - r) / w;
        x.powi(3) * (10.0 + x * (-15.0 + 6.0 * x))
    }
}
// Independent scalar expressed directly in pair distances and triangle cosines.
// Production CN/reference coefficients remain the f64 oracle; no GPU helper is used.
fn scalar(
    s: &Structure,
    m: &Model,
    q: &[f64],
    o: Options,
    explicit_cn: Option<&[f64]>,
) -> [f64; 2] {
    let cn = explicit_cn
        .map(|v| v.to_vec())
        .unwrap_or_else(|| cn(s, m, o.cutoff.cn));
    let live = c6(s, m, &cn, q);
    let neutral = if o.atm_charges == AtmCharges::Neutral {
        c6(s, m, &cn, &vec![0.0; s.natoms])
    } else {
        live.clone()
    };
    let species = m.element_indices(s);
    let radial = |i: usize, j: usize| (3.0 * m.r4r2()[species[i]] * m.r4r2()[species[j]]).sqrt();
    let mut result = [0.0; 2];
    for i in 0..s.natoms {
        for j in 0..i {
            let r = (s.positions[i] - s.positions[j]).norm();
            let rd = radial(i, j);
            let kernel = match o.damping {
                Damping::Rational(p) => {
                    p.s6 / (r.powi(6) + (p.a1 * rd + p.a2).powi(6))
                        + p.s8 * rd * rd / (r.powi(8) + (p.a1 * rd + p.a2).powi(8))
                }
                Damping::Screened(p) => {
                    let d =
                        r + (p.a1 * rd + p.a2) * 0.5 * (1.0 + libm::erf(-p.beta * (r - p.rs * rd)));
                    p.s6 / d.powi(6) + p.s8 * rd * rd / d.powi(8)
                }
            };
            result[0] -= live[[i, j]] * kernel * switch(r, o.cutoff.disp2, o.widths[0]);
            for k in 0..j {
                let v = s.positions[i] - s.positions[j];
                let w = s.positions[i] - s.positions[k];
                let u = s.positions[j] - s.positions[k];
                let d = [v.norm(), w.norm(), u.norm()];
                let rd = [radial(i, j), radial(i, k), radial(j, k)];
                let cos = [
                    v.dot(&w) / (d[0] * d[1]),
                    -v.dot(&u) / (d[0] * d[2]),
                    w.dot(&u) / (d[1] * d[2]),
                ];
                let angular = 1.0 + 3.0 * cos[0] * cos[1] * cos[2];
                let product = d[0] * d[1] * d[2];
                let damping = match o.damping {
                    Damping::Rational(p) => {
                        let shifted = rd.map(|r| p.a1 * r + p.a2);
                        p.s9 / (1.0
                            + 6.0 * (shifted.iter().product::<f64>() / product).powf(p.alp / 3.0))
                    }
                    Damping::Screened(p) => {
                        p.s9 * (0..3)
                            .map(|a| {
                                let r = d[a]
                                    + (p.a1 * rd[a] + p.a2)
                                        * 0.5
                                        * (1.0 + libm::erf(-p.beta * (d[a] - p.rs * rd[a])));
                                (d[a] / r).powi(3)
                            })
                            .product::<f64>()
                    }
                };
                let c9 = (neutral[[i, j]] * neutral[[i, k]] * neutral[[j, k]]).sqrt();
                result[1] += c9 * angular / product.powi(3)
                    * damping
                    * d.iter()
                        .map(|&r| switch(r, o.cutoff.disp3, o.widths[1]))
                        .product::<f64>();
            }
        }
    }
    result
}
fn total(s: &Structure, m: &Model, q: &[f64], o: Options) -> f64 {
    scalar(s, m, q, o, None).iter().sum()
}
fn read_values(ctx: &GpuD4Context, source: &wgpu::Buffer) -> Vec<f32> {
    let staging = ctx.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("test buffer observation"),
        size: source.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = ctx.device().create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, source.size());
    let submission = ctx.queue().submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging.map_async(wgpu::MapMode::Read, .., move |r| {
        tx.send(r).unwrap();
    });
    ctx.device()
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(std::time::Duration::from_secs(8)),
        })
        .unwrap();
    rx.recv().unwrap().unwrap();
    let view = staging.get_mapped_range(..).unwrap();
    let out = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
    drop(view);
    staging.unmap();
    out
}
fn close(got: f64, want: f64, tol: f64, label: &str) {
    assert!(
        got.is_finite() && want.is_finite() && (got - want).abs() <= tol * (1.0 + want.abs()),
        "{label}: got={got:.16e} reference={want:.16e} error={:.8e}",
        (got - want).abs()
    );
}
#[test]
fn gpu_family_matches_f64_energy_charge_cn_gradient_and_strain() {
    let ctx = context();
    let s = fixture();
    let q = [0.3, -0.45, -0.1, 0.15, 0.2, -0.1];
    let models = [
        Model::from(D4Model::new(&s, D4QMod::Gfn2)),
        Model::from(D4SModel::new(&s, D4QMod::Gfn2)),
        Model::from(RevD4Model::new(&s)),
    ];
    for (kind, m) in models.iter().enumerate() {
        for policy in [AtmCharges::Neutral, AtmCharges::Provided] {
            let mut o = if kind == 2 {
                Options::gxtb()
            } else {
                Options::gfn2()
            };
            o.atm_charges = policy;
            o.cutoff.disp2 = 7.0;
            o.cutoff.disp3 = 6.7;
            o.widths = [2.5, 1.7];
            let mut gpu = GpuD4::new(ctx.clone(), &s, m, o, &q).unwrap();
            assert!(gpu.readback().is_err());
            gpu.submit();
            let out = gpu.readback().unwrap();
            let expected = scalar(&s, m, &q, o, None);
            let coefficients = read_values(&ctx, gpu.c6_buffer());
            let expected_c6 = c6(&s, m, &cn(&s, m, o.cutoff.cn), &q);
            for (actual, expected) in coefficients
                .chunks_exact(4)
                .take(s.natoms * s.natoms)
                .zip(expected_c6.iter())
            {
                close(
                    f64::from(actual[0]),
                    *expected,
                    3e-6,
                    "public live C6 buffer",
                );
            }
            assert!(
                coefficients.chunks_exact(4).any(|v| v[0] > 1.0),
                "nonzero device C6 required"
            );
            close(out.two_body_energy, expected[0], 2e-7, "pair energy");
            close(out.three_body_energy, expected[1], 2e-7, "ATM energy");
            close(out.energy, expected.iter().sum(), 2e-7, "total energy");
            assert!(expected[0].abs() > 1e-5 && expected[1].abs() > 1e-10);
            let h = 1e-4;
            let mut errors = [0.0_f64; 4];
            let c = cn(&s, m, o.cutoff.cn);
            for i in 0..s.natoms {
                close(out.coordination_numbers[i], c[i], 2e-6, "CN");
                let mut qp = q;
                let mut qm = q;
                qp[i] += h;
                qm[i] -= h;
                let fd = (total(&s, m, &qp, o) - total(&s, m, &qm, o)) / (2.0 * h);
                close(out.charge_potential[i], fd, 2e-6, "charge potential");
                errors[0] = errors[0].max((out.charge_potential[i] - fd).abs());
                let mut cp = c.clone();
                let mut cm = c.clone();
                cp[i] += h;
                cm[i] -= h;
                let ep: f64 = scalar(&s, m, &q, o, Some(&cp)).iter().sum();
                let em: f64 = scalar(&s, m, &q, o, Some(&cm)).iter().sum();
                close(
                    out.cn_potential[i],
                    (ep - em) / (2.0 * h),
                    2e-6,
                    "CN potential",
                );
                errors[1] = errors[1].max((out.cn_potential[i] - (ep - em) / (2.0 * h)).abs());
                for a in 0..3 {
                    let mut sp = s.clone();
                    let mut sm = s.clone();
                    sp.positions[i][a] += h;
                    sm.positions[i][a] -= h;
                    let fd = (total(&sp, m, &q, o) - total(&sm, m, &q, o)) / (2.0 * h);
                    close(out.gradient[i][a], fd, 2e-6, "fixed-charge gradient");
                    errors[2] = errors[2].max((out.gradient[i][a] - fd).abs());
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    let mut sp = s.clone();
                    let mut sm = s.clone();
                    for i in 0..s.natoms {
                        sp.positions[i][a] += h * s.positions[i][b];
                        sm.positions[i][a] -= h * s.positions[i][b];
                    }
                    let fd = (total(&sp, m, &q, o) - total(&sm, m, &q, o)) / (2.0 * h);
                    close(out.sigma[a][b], fd, 3e-6, "strain derivative");
                    errors[3] = errors[3].max((out.sigma[a][b] - fd).abs());
                }
            }
            assert!(out.charge_potential.iter().any(|x| x.abs() > 1e-7));
            assert!(out.cn_potential.iter().any(|x| x.abs() > 1e-7));
            eprintln!("D4_GPU_PARITY kind={kind} atm={policy:?} energy_error={:.8e} errors_dq_cn_grad_sigma={errors:?}",
            (out.energy-expected.iter().sum::<f64>()).abs());
        }
    }
}
#[test]
fn gpu_replay_device_inputs_and_invalid_state_recover_without_reallocation() {
    let ctx = context();
    let s = fixture();
    let q = [0.3, -0.45, -0.1, 0.15, 0.2, -0.1];
    let m = Model::from(RevD4Model::new(&s));
    let mut gpu = GpuD4::new(ctx.clone(), &s, &m, Options::gxtb(), &q).unwrap();
    let bytes = gpu.allocated_bytes();
    let buffer = gpu.result_buffer().clone();
    gpu.submit();
    let original = gpu.readback().unwrap();
    let mut shifted = s.clone();
    shifted.positions[1].x += 0.4;
    gpu.update_inputs(&shifted, &q).unwrap();
    assert!(gpu.readback().is_err());
    gpu.submit();
    let changed = gpu.readback().unwrap();
    assert!((changed.energy - original.energy).abs() > 1e-7);
    gpu.update_inputs(&s, &q).unwrap();
    gpu.submit();
    let replay = gpu.readback().unwrap();
    assert_eq!(original.energy, replay.energy);
    assert_eq!(original.gradient, replay.gradient);
    let positions = s
        .positions
        .iter()
        .map(|p| [p.x as f32, p.y as f32, p.z as f32, 0.0])
        .collect::<Vec<_>>();
    let make = |data: &[u8]| {
        ctx.device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("external D4 input"),
                contents: data,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            })
    };
    let p = make(bytemuck::cast_slice(&positions));
    let mut invalid = q.map(|x| x as f32);
    invalid[1] = f32::NAN;
    let qs = make(bytemuck::cast_slice(&invalid));
    let mut encoder = ctx.device().create_command_encoder(&Default::default());
    gpu.encode_with_inputs(&mut encoder, &p, &qs).unwrap();
    ctx.queue().submit([encoder.finish()]);
    assert!(gpu.readback().is_err());
    ctx.queue()
        .write_buffer(&qs, 0, bytemuck::cast_slice(&q.map(|x| x as f32)));
    let mut encoder = ctx.device().create_command_encoder(&Default::default());
    gpu.encode_with_inputs(&mut encoder, &p, &qs).unwrap();
    ctx.queue().submit([encoder.finish()]);
    assert_eq!(gpu.readback().unwrap().energy, original.energy);
    assert_eq!(gpu.allocated_bytes(), bytes);
    assert_eq!(gpu.result_buffer(), &buffer);
    let mut bad = q;
    bad[0] = f64::NAN;
    assert!(gpu.update_inputs(&s, &bad).is_err());
    assert_eq!(gpu.readback().unwrap().energy, original.energy);
    eprintln!(
        "D4_GPU_REPLAY retained_bytes={bytes} records={} exact_replay=true",
        2 + 2 * s.natoms
    );

    let external = |data: &[u8]| {
        ctx.device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("zero-copy D4 producer"),
                contents: data,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
    };
    // No COPY_SRC: successful execution proves direct binding rather than an input copy.
    let p = external(bytemuck::cast_slice(&positions));
    let qs = external(bytemuck::cast_slice(&q.map(|x| x as f32)));
    let mut direct =
        GpuD4::from_device_inputs(ctx.clone(), &s, &m, Options::gxtb(), &p, &qs).unwrap();
    assert_eq!(direct.allocated_bytes() + 20 * s.natoms as u64, bytes);
    let retained = direct.result_buffer().clone();
    for _ in 0..3 {
        let out = direct.evaluate().unwrap();
        assert_eq!(out.energy, original.energy);
        assert_eq!(out.gradient, original.gradient);
    }
    assert_eq!(direct.result_buffer(), &retained);
    assert!(direct.update_inputs(&s, &q).is_err());
    let mut changed = q.map(|x| x as f32);
    changed[0] += 0.1;
    ctx.queue()
        .write_buffer(&qs, 0, bytemuck::cast_slice(&changed));
    direct.submit();
    assert!((direct.readback().unwrap().energy - original.energy).abs() > 1e-7);
    assert!(GpuD4::from_device_inputs(ctx.clone(), &s, &m, Options::gxtb(), &qs, &p).is_err());
}
#[test]
fn gpu_strided_tail_and_precision_policies() {
    let ctx = context();
    let n = 65;
    let s = Structure::new(
        vec![Element::Carbon; n],
        (0..n)
            .map(|i| {
                Point3::new(
                    3.1 * (i % 5) as f64,
                    3.3 * ((i / 5) % 5) as f64,
                    3.7 * (i / 25) as f64,
                )
            })
            .collect(),
    )
    .unwrap();
    let q = (0..n)
        .map(|i| 0.025 * ((i % 9) as f64 - 4.0))
        .collect::<Vec<_>>();
    let m = Model::from(D4Model::new(&s, D4QMod::Gfn2));
    let mut o = Options::gfn2();
    if let Damping::Rational(ref mut p) = o.damping {
        p.s9 = 0.0;
    }
    let expected = total(&s, &m, &q, o);
    for precision in [Precision::F32, Precision::Compensated] {
        o.precision = precision;
        let mut gpu = GpuD4::new(ctx.clone(), &s, &m, o, &q).unwrap();
        gpu.submit();
        let out = gpu.readback().unwrap();
        close(out.energy, expected, 1e-6, "strided-tail energy");
        assert!(out.atom_energies[n - 1].abs() > 1e-5);
        eprintln!(
            "D4_GPU_PRECISION n={n} mode={precision:?} energy_error={:.8e}",
            (out.energy - expected).abs()
        );
    }
}
