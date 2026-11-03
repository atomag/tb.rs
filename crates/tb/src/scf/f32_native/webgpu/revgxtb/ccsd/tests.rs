use super::*;
use crate::xtb::revgxtb::{Rccsd, RccsdAmplitudes, RccsdEris};
use ndarray::{Array2, Array4};

#[test]
fn revgxtb_gpu_rccsd_solver() {
    let gpu = RevgxtbGpu::new(1, 1, &[1.0; 4], &[1.0]).expect("hardware WebGPU required");
    for (o, v) in [(1, 2), (2, 3), (3, 5)] {
        for diis in [false, true] {
            for loose in [false, true] {
                let options = RccsdOptions {
                    max_cycles: if loose { 4 } else { 10 },
                    conv_tol: if loose { 2e-4 } else { 1e-12 },
                    conv_tol_normt: if loose { 5e-3 } else { 1e-10 },
                    level_shift: 0.08,
                    iterative_damping: 0.85,
                    diis,
                    compute_diagnostics: false,
                    ..Default::default()
                };
                let cpu = Rccsd::new(fixture(o, v), options.clone());
                let reference = cpu.kernel().unwrap();
                let graph = ResidentRccsd::new(&gpu, o, v, v / 2, &options).unwrap();
                upload_eris(&gpu, &graph, &cpu.eris);
                for repeat in 0..2 {
                    let mut encoder = gpu
                        .context
                        .device
                        .create_command_encoder(&Default::default());
                    graph.encode_solve(&gpu, &mut encoder).unwrap();
                    let (actual, state) = gpu
                        .context
                        .begin_readback_many(
                            encoder,
                            &[
                                (&graph.amplitudes, graph.layout.at(4) * 8),
                                (&graph.state, 16 * 8),
                            ],
                            "CC terminal solver result",
                        )
                        .unwrap()
                        .finish(|s| Ok((unpack(s[0], graph.layout.at(4))?, unpack(s[1], 16)?)))
                        .unwrap();
                    assert_eq!(state[9], 0.0);
                    assert_eq!(state[4] != 0.0, reference.converged);
                    assert_eq!(state[5] as usize, reference.cycles);
                    assert!((state[0] - reference.e_mp2).abs() < 1e-12);
                    assert!((state[1] - reference.e_corr).abs() < 1e-11);
                    assert!((state[2] - reference.norm_t).abs() < 1e-9);
                    assert!((state[3] - reference.energy_delta).abs() < 1e-11);
                    let err = close(&actual, &amp_values(&reference.amplitudes));
                    eprintln!("resident RCCSD solve o={o} v={v} diis={diis} loose={loose} repeat={repeat} cycles={} max|dT|={err:.3e}",reference.cycles);
                }
            }
        }
    }
}

#[test]
fn revgxtb_gpu_rccsd_triples() {
    use crate::xtb::revgxtb::{build_rccsd_rdm1, ccsd_t, rccsd_gamma1_unrelaxed};
    let gpu = RevgxtbGpu::new(1, 1, &[1.0; 4], &[1.0]).expect("hardware WebGPU required");
    for (o, v) in [(1, 2), (2, 3), (3, 5)] {
        let options = RccsdOptions {
            compute_diagnostics: false,
            ..Default::default()
        };
        let cpu = Rccsd::new(fixture(o, v), options.clone());
        let (mp2, mut amps) = cpu.init_amps();
        for i in 0..o {
            for a in 0..v {
                amps.t1[[i, a]] += 0.031 * ((i * v + a + 1) as f64).cos();
            }
        }
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        amps.t2[[i, j, a, b]] += 0.13 * ((i * v + a + j * v + b + 1) as f64).sin();
                    }
                }
            }
        }
        let et = ccsd_t(&cpu.eris, &amps).unwrap();
        if o > 1 {
            assert!(et.abs() > 1e-8, "triples fixture must be nonzero");
        }
        for nv in [0, v / 2, v] {
            let graph = ResidentRccsd::new(&gpu, o, v, nv, &options).unwrap();
            upload_eris(&gpu, &graph, &cpu.eris);
            gpu.context.queue.write_buffer(
                &graph.amplitudes,
                0,
                bytemuck::cast_slice(&pack(&amp_values(&amps)).unwrap()),
            );
            let mut state = vec![0.0; 16];
            state[0] = mp2;
            state[1] = cpu.energy(&amps);
            gpu.context.queue.write_buffer(
                &graph.state,
                0,
                bytemuck::cast_slice(&pack(&state).unwrap()),
            );
            let mut encoder = gpu
                .context
                .device
                .create_command_encoder(&Default::default());
            graph.encode_post(&gpu, &mut encoder).unwrap();
            let (actual, dm) = gpu
                .context
                .begin_readback_many(
                    encoder,
                    &[(&graph.state, 128), (&graph.post.rdm, (o + v).pow(2) * 8)],
                    "CC post terminal result",
                )
                .unwrap()
                .finish(|s| Ok((unpack(s[0], 16)?, unpack(s[1], (o + v).pow(2))?)))
                .unwrap();
            assert_eq!(actual[9], 0.0);
            assert!((actual[6] - et).abs() < 1e-12);
            let mut modified = amps.clone();
            for i in 0..o {
                for a in 0..nv {
                    modified.t1[[i, a]] = 0.0;
                    for j in 0..o {
                        for b in 0..nv {
                            modified.t2[[i, j, a, b]] /= nv.max(1) as f64;
                        }
                    }
                }
            }
            let reference_dm = build_rccsd_rdm1(&rccsd_gamma1_unrelaxed(&modified), None, false);
            let dp = close(&dm, reference_dm.as_slice().unwrap());
            let (mut epp, mut mpp, mut stretch) = (0.0, 0.0, 0.0);
            let e = &cpu.eris;
            for i in 0..o {
                for j in 0..o {
                    for a in 0..nv {
                        for b in 0..nv {
                            let tau = amps.t2[[i, j, a, b]] + amps.t1[[i, a]] * amps.t1[[j, b]];
                            let g = 2.0 * e.ovov[[i, a, j, b]] - e.ovov[[i, b, j, a]];
                            let pair = tau * g;
                            epp += pair;
                            mpp += e.ovov[[i, a, j, b]]
                                / (e.mo_energy[i] + e.mo_energy[j]
                                    - e.mo_energy[o + a]
                                    - e.mo_energy[o + b])
                                * g;
                            if i == j && a == b && amps.t2[[i, i, a, a]].abs() > 0.095 {
                                stretch += (amps.t2[[i, i, a, a]].abs() - 0.095) * pair;
                            }
                        }
                    }
                }
            }
            let ext = (cpu.energy(&amps) - mp2) - (epp - mpp);
            let de = 0.40 * (epp - mpp) + 2.2 * ext + 1.4 * et + 4.5 * stretch;
            assert!((actual[7] - de).abs() < 1e-12);
            assert!((actual[8] - ext).abs() < 1e-12);
            close(&actual[10..13], &[epp, mpp, stretch]);
            eprintln!(
                "resident CC post o={o} v={v} native={nv}: |dTenergy|={:.3e}, max|dRDM|={dp:.3e}",
                (actual[6] - et).abs()
            );
        }
    }
}

fn fixture(o: usize, v: usize) -> RccsdEris {
    let m = o + v;
    let pair = |i: usize, j: usize| {
        let a = i.max(j);
        a * (a + 1) / 2 + i.min(j)
    };
    let np = m * (m + 1) / 2;
    let factors: Vec<_> = (0..np * 5)
        .map(|i| 0.025 * ((i * 13 % 41) as f64 - 20.0) / 21.0)
        .collect();
    let eri = Array4::from_shape_fn((m, m, m, m), |(i, j, k, l)| {
        let a = pair(i, j);
        let b = pair(k, l);
        (0..5)
            .map(|q| factors[5 * a + q] * factors[5 * b + q])
            .sum::<f64>()
    });
    let fock = Array2::from_shape_fn((m, m), |(i, j)| {
        if i == j {
            if i < o {
                -0.9 + 0.13 * i as f64
            } else {
                0.4 + 0.17 * (i - o) as f64
            }
        } else {
            0.007 * ((i + j + 2) as f64).sin()
        }
    });
    RccsdEris::from_mo_integrals(fock, &eri, o, -2.0).unwrap()
}

fn upload_eris(gpu: &RevgxtbGpu, graph: &ResidentRccsd, eris: &RccsdEris) {
    let mut values = Vec::new();
    values.extend(eris.fock.iter().copied());
    values.extend(eris.mo_energy.iter().copied());
    for block in [
        &eris.oooo, &eris.ovoo, &eris.ovov, &eris.oovv, &eris.ovvo, &eris.ovvv, &eris.vvvv,
    ] {
        values.extend(block.iter().copied());
    }
    assert_eq!(values.len(), graph.layout.eri_len);
    gpu.context.queue.write_buffer(
        &graph.eris,
        0,
        bytemuck::cast_slice(&pack(&values).unwrap()),
    );
}
fn amp_values(amps: &RccsdAmplitudes) -> Vec<f64> {
    amps.t1.iter().chain(amps.t2.iter()).copied().collect()
}
fn close(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut largest = 0.0_f64;
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        let err = (a - b).abs();
        largest = largest.max(err);
        assert!(
            err < 2e-11 * (1.0 + b.abs()),
            "amplitude {i}: GPU={a:.17e}, CPU={b:.17e}"
        );
    }
    largest
}
#[test]
fn revgxtb_gpu_rccsd_update() {
    let gpu = RevgxtbGpu::new(1, 1, &[1.0; 4], &[1.0]).expect("hardware WebGPU required");
    for (o, v) in [(1, 2), (2, 3), (3, 5)] {
        for shift in [0.0, 0.08] {
            let options = RccsdOptions {
                level_shift: shift,
                compute_diagnostics: false,
                ..Default::default()
            };
            let eris = fixture(o, v);
            let cpu = Rccsd::new(eris, options.clone());
            let graph = ResidentRccsd::new(&gpu, o, v, v / 2, &options).unwrap();
            upload_eris(&gpu, &graph, &cpu.eris);
            let (_, mut amps) = cpu.init_amps();
            let mut encoder = gpu
                .context
                .device
                .create_command_encoder(&Default::default());
            graph.encode_initialize(&gpu, &mut encoder).unwrap();
            let initial = gpu
                .context
                .begin_readback_many(
                    encoder,
                    &[(&graph.amplitudes, graph.layout.at(4) * 8)],
                    "CC init oracle",
                )
                .unwrap()
                .finish(|s| unpack(s[0], graph.layout.at(4)))
                .unwrap();
            close(&initial, &amp_values(&amps));
            for i in 0..o {
                for a in 0..v {
                    amps.t1[[i, a]] += 0.011 * ((i * v + a + 1) as f64).cos();
                }
            }
            for i in 0..o {
                for j in 0..o {
                    for a in 0..v {
                        for b in 0..v {
                            amps.t2[[i, j, a, b]] +=
                                0.007 * ((i * v + a + j * v + b + 1) as f64).sin();
                        }
                    }
                }
            }
            gpu.context.queue.write_buffer(
                &graph.amplitudes,
                0,
                bytemuck::cast_slice(&pack(&amp_values(&amps)).unwrap()),
            );
            let expected = cpu.update_amps(&amps).unwrap();
            let mut encoder = gpu
                .context
                .device
                .create_command_encoder(&Default::default());
            graph.encode_update(&gpu, &mut encoder).unwrap();
            let actual = gpu
                .context
                .begin_readback_many(
                    encoder,
                    &[(&graph.next, graph.layout.at(4) * 8)],
                    "CC update oracle",
                )
                .unwrap()
                .finish(|s| unpack(s[0], graph.layout.at(4)))
                .unwrap();
            let err = close(&actual, &amp_values(&expected));
            eprintln!("resident RCCSD update o={o} v={v} shift={shift}: max|dT|={err:.3e}");
        }
    }
}
