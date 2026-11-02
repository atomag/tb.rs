//! Explicit model-driven molecular external-space experiments.
use mctc::io::{Element, Structure};
use nalgebra::DMatrix;
use nalgebra::Point3;
use ndarray::Array2;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Instant;
use tb::xtb::qvszp::qvszp_primitive_gaussian_normalization;
use tb::xtb::revgxtb::{
    MatchedExternalEvaluation, MatchedExternalRHF, NativeOrbitalResponse, PhysicalExternalSpace,
    PhysicalRHF, RevGxtbResponse, StableResponseCompression,
};
use tb::xtb::{Gxtb, ScfOptions};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/revgxtb-external-matching-20261023")
}
fn options() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 200,
        ..Default::default()
    }
}
fn nested(a: &Array2<f64>) -> Vec<Vec<f64>> {
    a.rows().into_iter().map(|r| r.to_vec()).collect()
}
fn geometry(z: &[u8], r: &[[f64; 3]], charge: f64) -> Structure {
    let mut s = Structure::new(
        z.iter()
            .map(|z| match z {
                1 => Element::H,
                2 => Element::HE,
                _ => panic!("H/He scope"),
            })
            .collect(),
        r.iter().map(|r| Point3::new(r[0], r[1], r[2])).collect(),
    )
    .unwrap();
    s.total_charge = charge;
    s
}
#[test]
#[ignore = "fresh native descriptor generation for independent Coulomb integral experiment"]
fn export_native_external_inputs() {
    std::fs::create_dir_all(root()).unwrap();
    let output = root().join("native-inputs.json");
    assert!(!output.exists(), "preserve previous experiment evidence");
    let cases = vec![
        (
            "H2_1p4",
            vec![1, 1],
            vec![[0., 0., -0.7], [0., 0., 0.7]],
            0.,
        ),
        (
            "H2_2p0",
            vec![1, 1],
            vec![[0., 0., -1.0], [0., 0., 1.0]],
            0.,
        ),
        (
            "HeH_plus",
            vec![2, 1],
            vec![[0., 0., 0.], [0., 0., 1.5]],
            1.,
        ),
        (
            "H3_plus",
            vec![1, 1, 1],
            vec![[0., 0., 0.], [1.6, 0., 0.], [0.5, 1.4, 0.]],
            1.,
        ),
    ];
    let mut rows = Vec::new();
    for (name, z, r, charge) in cases {
        let start = Instant::now();
        let mut calc = Gxtb::default().prepare(geometry(&z, &r, charge)).unwrap();
        let prep = start.elapsed().as_secs_f64();
        let e = calc.energy(&options()).unwrap();
        assert!(e.convergence.converged, "{name}");
        let state = calc.state().unwrap().unwrap();
        let b = calc.basis();
        let mut shells = Vec::new();
        for a in 0..z.len() {
            for sh in b.ish_at[a]..b.ish_at[a] + b.nsh_at[a] {
                let cg = b.shell_cgto(sh).unwrap();
                assert_eq!(cg.angular, 0, "s-only native H/He basis required");
                let normalized: Vec<_> = cg
                    .exponents
                    .iter()
                    .zip(&cg.coefficients)
                    .map(|(&a, &c)| c / qvszp_primitive_gaussian_normalization(0, a).unwrap())
                    .collect();
                shells.push(json!({"atom":a,"l":cg.angular,"exponents":cg.exponents,"raw_coefficients":cg.coefficients,"normalized_primitive_coefficients":normalized}));
            }
        }
        rows.push(json!({"system":name,"z":z,"positions_bohr":r,"charge":charge,"shells":shells,
            "native_overlap":nested(calc.overlap().unwrap()),"native_coeff":nested(&state.coeff[0]),
            "native_density":nested(&state.density[0]),"occupations":state.logical_occupation(0).unwrap().to_vec(),
            "native_energy":e.total,"native_prepare_s":prep,"native_total_s":start.elapsed().as_secs_f64()}));
        println!(
            "EXTERNAL_NATIVE {name} energy={:.12} nao={}",
            e.total,
            b.nao()
        );
    }
    std::fs::write(
        output,
        serde_json::to_vec_pretty(&json!({"schema":1,"rows":rows,"molecular_fit":false})).unwrap(),
    )
    .unwrap();
}

fn mat(v: &Value) -> Array2<f64> {
    let a = v.as_array().unwrap();
    let n = a.len();
    let m = a[0].as_array().unwrap().len();
    Array2::from_shape_fn((n, m), |(i, j)| v[i][j].as_f64().unwrap())
}
fn fixture_structure(v: &Value) -> Structure {
    let z: Vec<_> = v["z"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u8)
        .collect();
    let r: Vec<_> = v["positions_bohr"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            [
                r[0].as_f64().unwrap(),
                r[1].as_f64().unwrap(),
                r[2].as_f64().unwrap(),
            ]
        })
        .collect();
    geometry(&z, &r, v["charge"].as_f64().unwrap())
}
fn physical(v: &Value) -> PhysicalRHF {
    PhysicalRHF::new(
        fixture_structure(v),
        mat(&v["overlap"]),
        mat(&v["hcore"]),
        v["eri"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect(),
    )
    .unwrap()
}
fn cases() -> Vec<Value> {
    let suffix = std::env::var("REV_EXT_SUFFIX").unwrap_or("p1".into());
    assert!(suffix
        .chars()
        .all(|x| x.is_ascii_alphanumeric() || x == '-'));
    let all: Value = serde_json::from_slice(
        &std::fs::read(root().join(format!("physical-integrals-{suffix}.json"))).unwrap(),
    )
    .unwrap();
    let selected = std::env::var("REV_EXT_CASE").unwrap_or_default();
    let out: Vec<_> = all["rows"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| selected.is_empty() || r["system"] == selected)
        .cloned()
        .collect();
    assert!(!out.is_empty());
    out
}
fn norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |a, v| a.hypot(*v))
}
fn contract(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn save(name: &str, rows: Vec<Value>) {
    let run = std::env::var("REV_EXT_RUN").expect("explicit immutable run id");
    assert!(run.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'));
    let output = root().join(format!("{name}-{run}.json"));
    assert!(!output.exists());
    std::fs::write(
        output,
        serde_json::to_vec_pretty(
            &json!({"rows":rows,"fitted_parameters":0,"production_default_changed":false}),
        )
        .unwrap(),
    )
    .unwrap();
}
fn hessian(model: &RevGxtbResponse) -> Vec<f64> {
    let n = model.dimension();
    let mut x = vec![0.; n];
    let mut g0 = vec![0.; n];
    model.energy_gradient(&x, &mut g0).unwrap();
    let mut h = vec![0.; n * n];
    for j in 0..n {
        x[j] = 1.;
        let mut g = vec![0.; n];
        model.energy_gradient(&x, &mut g).unwrap();
        for i in 0..n {
            h[i * n + j] = g[i] - g0[i];
        }
        x[j] = 0.;
    }
    h
}
fn minimize(
    model: &MatchedExternalRHF<'_>,
    initial: &[f64],
    v: Option<&Array2<f64>>,
) -> Result<(Vec<f64>, MatchedExternalEvaluation, usize), String> {
    let mut x = initial.to_vec();
    for iteration in 0..25 {
        let e = model.evaluate(&x, v).map_err(|e| e.to_string())?;
        if norm(&e.gradient) < 2e-11 {
            return Ok((x, e, iteration));
        }
        let quad = model
            .quadratic_at(&x, v, 5e-5, 2e-7)
            .map_err(|e| e.to_string())?;
        let mut direction = quad
            .minimum()
            .map_err(|e| format!("true Hessian has nonpositive curvature: {e}"))?
            .coordinates;
        let length = norm(&direction);
        if length > 0.3 {
            for a in &mut direction {
                *a *= 0.3 / length;
            }
        }
        let slope: f64 = direction.iter().zip(&e.gradient).map(|(a, b)| a * b).sum();
        if slope >= 0. {
            return Err("non-descent true Newton step".into());
        }
        let mut accepted = None;
        let mut scale = 1.;
        for _ in 0..18 {
            let next: Vec<_> = x
                .iter()
                .zip(&direction)
                .map(|(x, d)| x + scale * d)
                .collect();
            let trial = model.evaluate(&next, v).map_err(|e| e.to_string())?;
            if trial.energy_hartree <= e.energy_hartree + 1e-4 * scale * slope + 2e-13 {
                accepted = Some(next);
                break;
            }
            scale *= 0.5;
        }
        x = accepted.ok_or_else(|| "physical-scalar line search failed".to_string())?;
    }
    Err("25-step nonlinear stationarity gate failed".into())
}

#[test]
#[ignore = "requires independently generated current-geometry Gaussian integrals"]
fn molecular_scalar_and_derivative_gate() {
    let opts = options();
    let mut rows = Vec::new();
    for v in cases() {
        let phys = physical(&v);
        let (ep, fp) = phys.energy_fock(&mat(&v["oracle_density"])).unwrap();
        let eerr = (ep - v["oracle_energy"].as_f64().unwrap()).abs();
        let ferr = fp
            .iter()
            .zip(mat(&v["oracle_fock"]))
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        assert!(
            eerr < 2e-11 && ferr < 2e-11,
            "independent Coulomb RHF oracle"
        );
        let mut calc = Gxtb::default().prepare(fixture_structure(&v)).unwrap();
        assert!(calc.energy(&opts).unwrap().convergence.converged);
        let state = calc.state().unwrap().unwrap();
        let model = MatchedExternalRHF::prepare(
            &calc,
            &opts,
            state,
            &phys,
            mat(&v["embedding"]),
            mat(&v["external"]),
        )
        .unwrap();
        let n = model.dimension();
        let p = model.retained_dimension();
        let mut maxgrad = 0.0_f64;
        let mut maxzero = 0.0_f64;
        for retained in [0.0, 0.03, -0.05] {
            let mut x = vec![0.; n];
            for (i, a) in x[..p].iter_mut().enumerate() {
                *a = retained * ((i + 1) as f64).cos();
            }
            let e = model.evaluate(&x, None).unwrap();
            maxzero = maxzero.max(e.external_increment_hartree.abs());
            assert!(maxzero < 2e-12);
        }
        let x: Vec<_> = (0..n).map(|i| 0.025 * ((i + 1) as f64).sin()).collect();
        let e = model.evaluate(&x, None).unwrap();
        for j in 0..n {
            let mut plus = x.clone();
            let mut minus = x.clone();
            let h = 1e-5;
            plus[j] += h;
            minus[j] -= h;
            let fd = (model.evaluate(&plus, None).unwrap().energy_hartree
                - model.evaluate(&minus, None).unwrap().energy_hartree)
                / (2. * h);
            maxgrad = maxgrad.max((fd - e.gradient[j]).abs());
        }
        assert!(maxgrad < 2e-8, "gradient: {maxgrad}");
        let electrons: f64 = state.logical_occupation(0).unwrap().sum();
        assert!((contract(&e.density, phys.overlap()) - electrons).abs() < 2e-10);
        let idempotent = e.density.dot(phys.overlap()).dot(&e.density) - &e.density * 2.;
        assert!(idempotent.iter().all(|v| v.abs() < 2e-9));
        let gauge = phys.overlap() * 0.17;
        let shifted = model.evaluate(&x, Some(&gauge)).unwrap();
        assert!((shifted.energy_hartree - e.energy_hartree - 0.17 * electrons).abs() < 2e-11);
        assert!(e
            .gradient
            .iter()
            .zip(&shifted.gradient)
            .all(|(a, b)| (a - b).abs() < 2e-10));
        assert!(model.evaluate(&vec![f64::NAN; n], None).is_err());
        let mut singular = vec![0.; n];
        singular[p] = 2.0;
        assert!(
            model.evaluate(&singular, None).is_err(),
            "a fully external occupied orbital has no native retraction"
        );
        // An orthogonal rotation of the external basis with contragredient
        // amplitudes must leave the full determinant and matched scalar unchanged.
        let q = n - p;
        let mut rotation = Array2::<f64>::eye(q);
        let t = 0.37_f64;
        rotation[[0, 0]] = t.cos();
        rotation[[1, 1]] = t.cos();
        rotation[[0, 1]] = -t.sin();
        rotation[[1, 0]] = t.sin();
        let rotated = MatchedExternalRHF::prepare(
            &calc,
            &opts,
            state,
            &phys,
            mat(&v["embedding"]),
            mat(&v["external"]).dot(&rotation),
        )
        .unwrap();
        let mut xr = x.clone();
        for j in 0..q {
            xr[p + j] = (0..q).map(|i| rotation[[i, j]] * x[p + i]).sum();
        }
        let er = rotated.evaluate(&xr, None).unwrap();
        assert!((er.energy_hartree - e.energy_hartree).abs() < 2e-12);
        assert!(er
            .density
            .iter()
            .zip(&e.density)
            .all(|(a, b)| (a - b).abs() < 2e-12));
        // Two-electron pilot: the native occupied projector recovered from the
        // parent density equals the separate determinant used in subtraction.
        let emb = mat(&v["embedding"]);
        let sn = calc.overlap().unwrap();
        let snm = DMatrix::from_fn(sn.nrows(), sn.ncols(), |i, j| sn[[i, j]]);
        let map = emb.t().dot(phys.overlap());
        let mapm = DMatrix::from_fn(map.nrows(), map.ncols(), |i, j| map[[i, j]]);
        let pull = snm.lu().solve(&mapm).unwrap();
        let pull = Array2::from_shape_fn((pull.nrows(), pull.ncols()), |(i, j)| pull[(i, j)]);
        let projected = pull.dot(&e.density).dot(&pull.t());
        let trace = contract(&projected, sn);
        let normalized = projected * (2.0 / trace);
        assert!(normalized
            .iter()
            .zip(&e.native_density)
            .all(|(a, b)| (a - b).abs() < 2e-11));
        let mut bad = mat(&v["external"]);
        bad[[0, 0]] += 0.1;
        assert!(
            MatchedExternalRHF::prepare(&calc, &opts, state, &phys, mat(&v["embedding"]), bad)
                .is_err()
        );
        rows.push(json!({"system":v["system"],"rhf_energy_error":eerr,"rhf_fock_error":ferr,"zero_increment_error":maxzero,"max_gradient_error":maxgrad,"modes":n,"external_modes":n-p}));
        println!("EXTERNAL_DERIVATIVE {}", rows.last().unwrap());
    }
    save("derivatives", rows);
}

#[test]
#[ignore = "nonlinear molecular external-space relaxation and field experiment"]
fn molecular_variational_response_panel() {
    let opts = options();
    let mut rows = Vec::new();
    let mut failures = 0;
    for v in cases() {
        let started = Instant::now();
        let phys = physical(&v);
        let mut calc = Gxtb::default().prepare(fixture_structure(&v)).unwrap();
        let native = calc.energy(&opts).unwrap();
        assert!(native.convergence.converged);
        let state = calc.state().unwrap().unwrap();
        let embed = mat(&v["embedding"]);
        let model = MatchedExternalRHF::prepare(
            &calc,
            &opts,
            state,
            &phys,
            embed.clone(),
            mat(&v["external"]),
        )
        .unwrap();
        let n = model.dimension();
        let retained = model.retained_dimension();
        let prep = started.elapsed().as_secs_f64();
        let result = minimize(&model, &vec![0.; n], None);
        let (x, e, iterations) = match result {
            Ok(v) => v,
            Err(err) => {
                failures += 1;
                rows.push(json!({"system":v["system"],"converged":false,"error":err}));
                continue;
            }
        };
        let solve_s = started.elapsed().as_secs_f64() - prep;
        let h = hessian(&model.quadratic_at(&x, None, 5e-5, 2e-7).unwrap());
        let eigen = DMatrix::from_row_slice(n, n, &h)
            .symmetric_eigen()
            .eigenvalues
            .min();
        assert!(eigen > 0.);
        let native_response = NativeOrbitalResponse::prepare(
            &calc,
            &opts,
            state,
            NativeOrbitalResponse::all_modes(state).unwrap(),
            None,
            Default::default(),
        )
        .unwrap();
        let dipx = mat(&v["dipoles"][0]);
        let dipz = mat(&v["dipoles"][2]);
        let ao: Vec<_> = v["ao2atom"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        let fragment = Array2::from_shape_fn(phys.overlap().dim(), |(i, j)| {
            0.5 * phys.overlap()[[i, j]]
                * (usize::from(ao[i] == 0) + usize::from(ao[j] == 0)) as f64
        });
        let mut probes = Vec::new();
        for (name, potential) in [
            ("electric_x", dipx),
            ("electric_z", dipz),
            ("fragment_bias", fragment),
        ] {
            let with = model.evaluate(&x, Some(&potential)).unwrap();
            let b: Vec<_> = with
                .gradient
                .iter()
                .zip(&e.gradient)
                .map(|(a, b)| a - b)
                .collect();
            let forced = RevGxtbResponse::new(0., b.clone(), h.clone()).unwrap();
            let full = forced.minimum().unwrap();
            let alpha = -b
                .iter()
                .zip(&full.coordinates)
                .map(|(a, b)| a * b)
                .sum::<f64>();
            let keep: Vec<_> = (0..retained).collect();
            let schur = forced.downfold_stable(&keep).unwrap();
            let small = schur.reduced().minimum().unwrap();
            let mut recovered = vec![0.; n];
            schur
                .reconstruct_into(&small.coordinates, &mut recovered)
                .unwrap();
            let schur_error = recovered
                .iter()
                .zip(&full.coordinates)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f64::max);
            assert!(schur_error < 2e-9);
            let nv = embed.t().dot(&potential).dot(&embed);
            let nb = native_response.probe_gradient(&[nv]).unwrap();
            let nm =
                RevGxtbResponse::new(0., nb.clone(), native_response.hessian().to_vec()).unwrap();
            let native_alpha = -nb
                .iter()
                .zip(nm.minimum().unwrap().coordinates)
                .map(|(a, b)| a * b)
                .sum::<f64>();
            let mut fd = Vec::new();
            let mut density_errors = Vec::new();
            for field in [5e-4, 2.5e-4] {
                let (_, ep, _) = minimize(&model, &x, Some(&(&potential * field))).unwrap();
                let (_, em, _) = minimize(&model, &x, Some(&(&potential * (-field)))).unwrap();
                fd.push(
                    -(contract(&ep.density, &potential) - contract(&em.density, &potential))
                        / (2. * field),
                );
                density_errors.push(
                    (contract(&ep.density, phys.overlap()) - contract(&em.density, phys.overlap()))
                        .abs(),
                );
            }
            let extrap = (4. * fd[1] - fd[0]) / 3.;
            let err = (extrap - alpha).abs();
            assert!(err < 3e-6 * (1. + alpha.abs()), "{name} field error {err}");
            probes.push(json!({"probe":name,"susceptibility":alpha,"native_susceptibility":native_alpha,"finite_field":extrap,"finite_field_error":err,"schur_error":schur_error,"particle_change":density_errors}));
        }
        let row = json!({"system":v["system"],"converged":true,"native_energy":native.total,"matched_energy":e.energy_hartree,"energy_change":e.energy_hartree-native.total,
            "gradient_norm":norm(&e.gradient),"lowest_curvature":eigen,"coordinate_norm":norm(&x),"retained_modes":retained,"external_modes":n-retained,"iterations":iterations,
            "loaded_prepare_s":prep,"nonlinear_solve_s":solve_s,"physical_preparation_s":v["integral_prepare_s"],"integral_bytes":v["integral_bytes"],"probes":probes});
        println!("EXTERNAL_PANEL {}", row);
        rows.push(row);
    }
    save("panel", rows);
    assert_eq!(failures, 0, "failed cases retained in report");
}

#[test]
#[ignore = "live molecular curvature-weighted compression experiment"]
fn molecular_response_compression() {
    use tb::xtb::revgxtb::StableResponseCompression;
    let opts = options();
    let mut rows = Vec::new();
    for v in cases() {
        let phys = physical(&v);
        let mut calc = Gxtb::default().prepare(fixture_structure(&v)).unwrap();
        assert!(calc.energy(&opts).unwrap().convergence.converged);
        let state = calc.state().unwrap().unwrap();
        let model = MatchedExternalRHF::prepare(
            &calc,
            &opts,
            state,
            &phys,
            mat(&v["embedding"]),
            mat(&v["external"]),
        )
        .unwrap();
        let n = model.dimension();
        let p = model.retained_dimension();
        let q = n - p;
        let (x, center, _) = minimize(&model, &vec![0.; n], None).unwrap();
        let h = hessian(&model.quadratic_at(&x, None, 5e-5, 2e-7).unwrap());
        let mut stiffness = vec![0.; q * q];
        for i in 0..q {
            for j in 0..q {
                stiffness[i * q + j] = h[(p + i) * n + p + j];
            }
        }
        let d = p + 5;
        let mut drives = vec![0.; q * d];
        for i in 0..q {
            drives[i * d] = center.gradient[p + i];
            for j in 0..p {
                drives[i * d + 1 + j] = h[(p + i) * n + j];
            }
        }
        let ao: Vec<_> = v["ao2atom"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        let mut probes: Vec<_> = (0..3).map(|i| mat(&v["dipoles"][i])).collect();
        probes.push(Array2::from_shape_fn(phys.overlap().dim(), |(i, j)| {
            0.5 * phys.overlap()[[i, j]]
                * (usize::from(ao[i] == 0) + usize::from(ao[j] == 0)) as f64
        }));
        for (j, probe) in probes.iter().enumerate() {
            let e = model.evaluate(&x, Some(probe)).unwrap();
            for i in 0..q {
                drives[i * d + p + 1 + j] = e.gradient[p + i] - center.gradient[p + i];
            }
        }
        for budget in [1e-12, 1e-6, 1e-3] {
            let tick = Instant::now();
            let compact =
                StableResponseCompression::new(q, d, &stiffness, &drives, budget).unwrap();
            let preparation = tick.elapsed().as_secs_f64();
            let mut maxerr = 0.0_f64;
            let mut maxg = 0.0_f64;
            for sample in 0..8 {
                let a: Vec<_> = (0..d)
                    .map(|i| 0.001 * ((i + 1 + sample * d) as f64).sin())
                    .collect();
                let g: Vec<_> = drives
                    .chunks_exact(d)
                    .map(|row| row.iter().zip(&a).map(|(b, a)| b * a).sum())
                    .collect();
                let exact = RevGxtbResponse::new(0., g, stiffness.clone())
                    .unwrap()
                    .minimum()
                    .unwrap();
                let mut work = vec![0.; compact.rank()];
                let mut grad = vec![0.; d];
                let result = compact.evaluate_into(&a, &mut work, &mut grad).unwrap();
                let delta = result.relaxation_hartree - exact.relaxation_hartree;
                assert!(delta >= -1e-18 && delta <= result.quadratic_energy_tail_bound + 1e-17);
                let exactg: Vec<f64> = (0..d)
                    .map(|j| {
                        (0..q)
                            .map(|i| drives[i * d + j] * exact.coordinates[i])
                            .sum()
                    })
                    .collect();
                let dg = grad
                    .iter()
                    .zip(exactg)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!(dg <= result.amplitude_gradient_tail_bound + 1e-14);
                maxerr = maxerr.max(delta.abs());
                maxg = maxg.max(dg);
            }
            let row = json!({"system":v["system"],"external_modes":q,"physical_channels":d,"retained_rank":compact.rank(),"tail_budget":budget,"actual_tail_squared":compact.discarded_norm_squared(),"max_energy_error":maxerr,"max_amplitude_gradient_error":maxg,"singular_values":compact.singular_values(),"factorization_s":preparation});
            println!("EXTERNAL_COMPRESSION {}", row);
            rows.push(row);
        }
    }
    save("compression", rows);
}

#[test]
fn pure_rust_molecular_external_matching_pipeline() {
    let opts = options();
    let molecules = [
        ("H2_1p4", &[1u8, 1][..], &[[0., 0., -0.7], [0., 0., 0.7]][..], 0.),
        ("HeH_plus", &[2u8, 1][..], &[[0., 0., 0.], [0., 0., 1.5]][..], 1.),
    ];
    for (name, z, r, charge) in molecules {
        let mut calc = Gxtb::default().prepare(geometry(z, r, charge)).unwrap();
        let native = calc.energy(&opts).unwrap();
        assert!(native.convergence.converged, "{name}");
        let state = calc.state().unwrap().unwrap();
        let space = PhysicalExternalSpace::from_native(&calc, &[1.0]).unwrap();
        let model = MatchedExternalRHF::prepare_from_space(&calc, &opts, state, &space).unwrap();
        let n = model.dimension();
        let p = model.retained_dimension();
        let q = n - p;

        // Exact native energy matching at q = 0 for arbitrary retained coordinates.
        let mut x0 = vec![0.0; n];
        if p > 0 {
            x0[0] = 0.03;
        }
        let e0 = model.evaluate(&x0, None).unwrap();
        assert!(e0.external_increment_hartree.abs() < 2e-12);

        // Variational relaxation in the enlarged space lowers the energy.
        let (x_opt, e_opt, iters) = model.minimize(&vec![0.0; n], None, 2e-11, 40).unwrap();
        assert!(iters > 0 && iters <= 20);
        assert!(e_opt.energy_hartree < native.total);
        assert!(norm(&e_opt.gradient) < 2e-11);

        // Positive-definite Hessian, Schur downfold, and response compression in pure Rust.
        let quad = model.quadratic_at(&x_opt, None, 5e-5, 2e-7).unwrap();
        let h = hessian(&quad);
        if p > 0 {
            let keep: Vec<usize> = (0..p).collect();
            let with_field = model.evaluate(&x_opt, Some(&space.dipoles[2])).unwrap();
            let b: Vec<f64> = with_field
                .gradient
                .iter()
                .zip(&e_opt.gradient)
                .map(|(a, b)| a - b)
                .collect();
            let forced = RevGxtbResponse::new(0.0, b, h.clone()).unwrap();
            let full = forced.minimum().unwrap();
            let schur = forced.downfold_stable(&keep).unwrap();
            let small = schur.reduced().minimum().unwrap();
            let mut recovered = vec![0.0; n];
            schur
                .reconstruct_into(&small.coordinates, &mut recovered)
                .unwrap();
            for (a, b) in recovered.iter().zip(&full.coordinates) {
                assert!((a - b).abs() < 2e-9);
            }
        }
        let mut stiffness = vec![0.0; q * q];
        for i in 0..q {
            for j in 0..q {
                stiffness[i * q + j] = h[(p + i) * n + p + j];
            }
        }
        let mut drives = vec![0.0; q * 3];
        for (dim, dip) in space.dipoles.iter().enumerate() {
            let ef = model.evaluate(&x_opt, Some(dip)).unwrap();
            for i in 0..q {
                drives[i * 3 + dim] = ef.gradient[p + i] - e_opt.gradient[p + i];
            }
        }
        let compressed = StableResponseCompression::new(q, 3, &stiffness, &drives, 1e-12).unwrap();
        let mut work = vec![0.0; compressed.rank()];
        let mut grad = vec![0.0; 3];
        let eval = compressed
            .evaluate_into(&[0.01, -0.02, 0.03], &mut work, &mut grad)
            .unwrap();
        assert!(eval.relaxation_hartree <= 0.0);
    }
}
