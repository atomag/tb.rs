//! Fixed-geometry gap diagnosis. No parameter changes or accepted voltage.
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use serde_json::json;
use std::time::Instant;
use tb::xtb::gxtb::{CpuDensityRequest, LocalResponseTable, ResponseLevel};
use tb::xtb::{Gxtb, ScfOptions};

fn structure(name: &str) -> Structure {
    if name == "Li" {
        let mut s = Structure::new(vec![Element::Lithium], vec![Point3::origin()]).unwrap();
        s.num_unpaired = 1;
        return s;
    }
    let mut elements = Vec::new();
    let mut positions = Vec::new();
    let bohr = 1.0 / 0.529177210544;
    for (e, r) in [(Element::C, 1.40), (Element::H, 2.49)] {
        for i in 0..6 {
            let a = std::f64::consts::PI * (i as f64 / 3.0 + 1.0 / 6.0);
            elements.push(e);
            positions.push(Point3::new(r * a.cos() * bohr, r * a.sin() * bohr, 0.0));
        }
    }
    if let Some(h) = name.strip_prefix("Li_benzene_") {
        elements.push(Element::Lithium);
        positions.push(Point3::new(0.0, 0.0, h.parse::<f64>().unwrap() * bohr));
    }
    let mut s = Structure::new(elements, positions).unwrap();
    s.num_unpaired = usize::from(s.natoms == 13);
    s
}
fn method(mode: &str, s: &Structure) -> Gxtb {
    let mut m = Gxtb::default();
    if mode != "native" {
        let mut labels = vec![0; s.natoms];
        let q = if s.natoms == 13 {
            labels[12] = 1;
            vec![0.0, 0.0]
        } else {
            vec![0.0]
        };
        m = m.with_eeqbc_fragment(tb::multicharge::EeqbcFragmentSpec::new(labels, q).unwrap());
    }
    if mode == "no_d4" {
        m = m.without_dispersion();
    }
    if mode == "paired" {
        m = m.with_local_response(LocalResponseTable::transverse_coulomb_exchange_2026());
    }
    m
}
fn options() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-10,
        max_iterations: 250,
        ..ScfOptions::default()
    }
}

#[test]
#[ignore = "explicit larger-basis teacher and dispersion-ablation evidence"]
fn gap_minimal_export() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = root.join("benchmarks/gxtb-wb97mv-gap-20261014/native-snapshots.json");
    assert!(!out.exists(), "preserve previous evidence");
    let mut rows = Vec::new();
    for name in [
        "Li",
        "benzene",
        "Li_benzene_2.2",
        "Li_benzene_2.8",
        "Li_benzene_3.6",
        "Li_benzene_160",
    ] {
        for mode in ["native", "fragment", "no_d4", "paired"] {
            let s = structure(name);
            let t = Instant::now();
            let mut calc = method(mode, &s)
                .with_response_level(ResponseLevel::Energy)
                .prepare(s.clone())
                .unwrap();
            let prep = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let e = calc.energy(&options()).unwrap();
            let scf = t.elapsed().as_secs_f64();
            assert!(e.convergence.converged && e.total.is_finite());
            let st = calc.state().unwrap().unwrap().clone();
            let (terms, fock) = if mode != "no_d4" {
                let v = calc
                    .evaluate_cpu_density(&st.density, &options(), CpuDensityRequest::EnergyAndFock)
                    .unwrap();
                assert!((v.total_energy - e.total).abs() < 1e-8);
                (
                    json!(v.energy_terms),
                    json!(v
                        .fock
                        .unwrap()
                        .iter()
                        .map(|p| p.rows().into_iter().map(|r| r.to_vec()).collect::<Vec<_>>())
                        .collect::<Vec<_>>()),
                )
            } else {
                (json!(null), json!(null))
            };
            let b = calc.basis();
            let mut shells = Vec::new();
            for sh in 0..b.nsh {
                let cg = b.shell_cgto(sh).unwrap();
                let coefficients: Vec<f64> = cg
                    .exponents
                    .iter()
                    .zip(&cg.coefficients)
                    .map(|(&a, &c)| {
                        c / tb::xtb::qvszp::qvszp_primitive_gaussian_normalization(cg.angular, a)
                            .unwrap()
                    })
                    .collect();
                let ids: Vec<_> = (0..b.nao()).filter(|&i| b.ao2sh[i] == sh).collect();
                shells.push(json!({"atom":b.sh2at[sh],"angular":cg.angular,"ao_indices":ids,"exponents":cg.exponents,"coefficients":coefficients}));
            }
            let row = json!({"system":name,"mode":mode,"energy_Ha":e.total,"terms":terms,
                "preparation_seconds":prep,"SCF_seconds":scf,"cycles":e.convergence.iterations,"converged":true,
                "nao":b.nao(),"dispersion":calc.dispersion_model_name(),"atomic_numbers":b.atomic_numbers,
                "positions_Bohr":s.positions.iter().map(|r|vec![r.x,r.y,r.z]).collect::<Vec<_>>(),
                "unpaired":s.num_unpaired,"nspin":st.nspin,"basis_shells":shells,"fock":fock,
                "density":st.density.iter().map(|p|p.rows().into_iter().map(|r|r.to_vec()).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "overlap":calc.overlap().unwrap().rows().into_iter().map(|r|r.to_vec()).collect::<Vec<_>>()});
            println!(
                "GAP_NATIVE {}",
                json!({"system":name,"mode":mode,"energy_Ha":e.total,"preparation_s":prep,"scf_s":scf,"cycles":e.convergence.iterations})
            );
            rows.push(row);
        }
    }
    serde_json::to_writer_pretty(std::fs::File::create_new(out).unwrap(), &rows).unwrap();
    assert_eq!(rows.len(), 24);
}

#[test]
#[ignore = "cross-functional density evaluation in the identical q-vSZP metric"]
fn gap_parent_density_cross_evaluation() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = root.join("benchmarks/gxtb-wb97mv-gap-20261014");
    let rows: serde_json::Value = serde_json::from_reader(
        std::fs::File::open(dir.join("parent-density-input.json")).unwrap(),
    )
    .unwrap();
    let mut out = Vec::new();
    for row in rows.as_array().unwrap() {
        let name = row["system"].as_str().unwrap();
        let s = structure(name);
        let mut calc = method("fragment", &s)
            .with_response_level(ResponseLevel::Energy)
            .prepare(s)
            .unwrap();
        let own = calc.energy(&options()).unwrap();
        assert!(own.convergence.converged);
        let n = calc.basis().nao();
        let density: Vec<ndarray::Array2<f64>> = row["density"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| {
                assert_eq!(p.as_array().unwrap().len(), n);
                ndarray::Array2::from_shape_fn((n, n), |(i, j)| p[i][j].as_f64().unwrap())
            })
            .collect();
        let ev = calc
            .evaluate_cpu_density(&density, &options(), CpuDensityRequest::EnergyAndFock)
            .unwrap();
        let result = json!({"system":name,"self_consistent_energy_Ha":own.total,"energy_on_parent_small_density_Ha":ev.total_energy,"change_Ha":ev.total_energy-own.total,"terms":ev.energy_terms});
        println!("GAP_PARENT_DENSITY {}", result);
        out.push(result);
    }
    assert_eq!(out.len(), 3);
    serde_json::to_writer_pretty(
        std::fs::File::create_new(dir.join("parent-density-cross.json")).unwrap(),
        &out,
    )
    .unwrap();
}

#[test]
#[ignore = "isolated reversed preparation/SCF timings, excludes audit work"]
fn gap_reversed_timing() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = root.join("benchmarks/gxtb-wb97mv-gap-20261014/reversed-timing.json");
    assert!(!out.exists());
    let mut rows = Vec::new();
    for name in ["benzene", "Li_benzene_2.2", "Li_benzene_160"] {
        let s = structure(name);
        for mode in ["native", "fragment", "paired"] {
            let e = method(mode, &s)
                .with_response_level(ResponseLevel::Energy)
                .prepare(s.clone())
                .unwrap()
                .energy(&options())
                .unwrap();
            assert!(e.convergence.converged);
        }
        for repeat in 0..5 {
            for mode in [
                "native", "fragment", "paired", "paired", "fragment", "native",
            ] {
                let start = Instant::now();
                let mut calc = method(mode, &s)
                    .with_response_level(ResponseLevel::Energy)
                    .prepare(s.clone())
                    .unwrap();
                let prep = start.elapsed().as_secs_f64();
                let start = Instant::now();
                let e = calc.energy(&options()).unwrap();
                let seconds = start.elapsed().as_secs_f64();
                assert!(e.convergence.converged && e.total.is_finite());
                rows.push(json!({"system":name,"mode":mode,"repeat":repeat,"preparation_seconds":prep,"SCF_seconds":seconds,"cycles":e.convergence.iterations,"energy_Ha":e.total}));
            }
        }
    }
    assert_eq!(rows.len(), 90);
    serde_json::to_writer_pretty(std::fs::File::create_new(out).unwrap(), &rows).unwrap();
    println!("GAP_TIMING_ROWS {}", rows.len());
}

#[test]
#[ignore = "separate geometry-cache miss and hit cost for the transverse kernel"]
fn gap_geometry_cache_timing() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = root.join("benchmarks/gxtb-wb97mv-gap-20261014/geometry-cache-timing.json");
    assert!(!out.exists());
    let mut rows = Vec::new();
    for repeat in 0..10 {
        let name = format!("Li_benzene_{}", 2.2 + (repeat as f64 + 1.0) * 0.0001);
        let s = structure(&name);
        let order = if repeat % 2 == 0 {
            ["native", "paired", "paired", "native"]
        } else {
            ["paired", "native", "native", "paired"]
        };
        let mut paired_count = 0;
        let mut paired_energy: Option<f64> = None;
        for mode in order {
            let hit = mode == "paired" && paired_count > 0;
            let start = Instant::now();
            let mut calc = method(mode, &s)
                .with_response_level(ResponseLevel::Energy)
                .prepare(s.clone())
                .unwrap();
            let prep = start.elapsed().as_secs_f64();
            let start = Instant::now();
            let e = calc.energy(&options()).unwrap();
            let scf = start.elapsed().as_secs_f64();
            assert!(e.convergence.converged);
            if mode == "paired" {
                if let Some(old) = paired_energy {
                    assert!((e.total - old).abs() < 1e-10);
                }
                paired_energy = Some(e.total);
                paired_count += 1;
            }
            rows.push(json!({"system":name,"repeat":repeat,"mode":mode,"expected_geometry_cache_hit":hit,"preparation_seconds":prep,"SCF_seconds":scf,"cycles":e.convergence.iterations,"energy_Ha":e.total}));
        }
    }
    serde_json::to_writer_pretty(std::fs::File::create_new(out).unwrap(), &rows).unwrap();
    println!("GAP_GEOMETRY_CACHE_ROWS {}", rows.len());
}

#[test]
#[ignore = "native, no-dispersion and paired forces versus a Li-height finite difference"]
fn gap_dispersion_force_gate() {
    for mode in ["native", "fragment", "no_d4", "paired"] {
        let s = structure("Li_benzene_2.2");
        let m = method(mode, &s);
        let result = m
            .clone()
            .prepare(s.clone())
            .unwrap()
            .gradient(&options())
            .unwrap();
        assert!(result.energy.convergence.converged);
        let h = 1e-4;
        let mut plus = s.clone();
        plus.positions[12].z += h;
        let mut minus = s;
        minus.positions[12].z -= h;
        let ep = m.clone().prepare(plus).unwrap().energy(&options()).unwrap();
        let em = m.prepare(minus).unwrap().energy(&options()).unwrap();
        assert!(ep.convergence.converged && em.convergence.converged);
        let fd = (ep.total - em.total) / (2.0 * h);
        let err = (fd - result.gradient[[12, 2]]).abs();
        println!(
            "GAP_FORCE {}",
            json!({"mode":mode,"analytic_Ha_per_Bohr":result.gradient[[12,2]],"finite_difference_Ha_per_Bohr":fd,"error_Ha_per_Bohr":err})
        );
        assert!(err < 3e-6, "force mismatch {mode}: {err:e}");
    }
}
