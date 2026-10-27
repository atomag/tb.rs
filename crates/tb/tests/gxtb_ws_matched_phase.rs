//! Matched C12 host cells for independent WS finite-size validation.
//! This is an opt-in experiment, with no new production algorithm or default.
#![cfg(feature = "gxtb-audit")]
use mctc::io::{read_poscar, CoordinateUnit, Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3, Vector3};
use serde_json::json;
use sha2::Digest;
use std::{fs::File, path::PathBuf};
use tb::xtb::gxtb::GxtbPeriodicSampling;
use tb::xtb::{Gxtb, ScfOptions};

#[path = "support/gxtb_p0_audit.rs"]
mod p0_audit;
#[path = "support/gxtb_p0_stability.rs"]
mod p0_stability;

fn input(name: &str) -> Structure {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(p).unwrap(), CoordinateUnit::Angstrom).unwrap()
}
fn common_host(name: &str) -> Structure {
    let s = input(name);
    if name == "graphite" {
        // det(M)=3. The cosets 0,a,2a are distinct modulo M Z^3.
        // sqrt(3) x sqrt(3) in plane, original two-layer c unchanged.
        let transform = Matrix3::new(1., 1., 0., -1., 2., 0., 0., 0., 1.);
        assert_eq!(transform.determinant(), 3.0);
        let old = s.lattice.as_ref().unwrap().vectors;
        let lattice = old * transform;
        let inverse = lattice.try_inverse().unwrap();
        let mut positions = Vec::with_capacity(3 * s.natoms);
        let mut elements = Vec::with_capacity(3 * s.natoms);
        for n in 0..3 {
            for (r, &e) in s.positions.iter().zip(&s.elements) {
                let mut f = inverse * (r.coords + old.column(0) * n as f64);
                f.apply(|x| *x = x.rem_euclid(1.0));
                positions.push(Point3::from(lattice * f));
                elements.push(e);
            }
        }
        Structure::new(elements, positions)
            .unwrap()
            .with_lattice(Lattice::new(lattice), PeriodicBoundary::Bulk)
    } else if name == "lic6" {
        GxtbPeriodicSampling::new(&s, [1, 1, 2], 0, 128)
            .unwrap()
            .supercell()
            .clone()
    } else {
        s
    }
}
fn carbon_coordination(s: &Structure) -> Vec<usize> {
    let l = s.lattice.as_ref().unwrap().vectors;
    s.elements
        .iter()
        .enumerate()
        .filter(|(_, e)| **e == Element::C)
        .map(|(i, _)| {
            let mut count = 0;
            for (j, e) in s.elements.iter().enumerate() {
                if *e != Element::C {
                    continue;
                }
                for x in -2..=2 {
                    for y in -2..=2 {
                        for z in -2..=2 {
                            let d = s.positions[j] - s.positions[i]
                                + l * Vector3::new(x as f64, y as f64, z as f64);
                            if d.norm_squared() > 1e-12 && d.norm_squared() < 2.8 * 2.8 {
                                count += 1;
                            }
                        }
                    }
                }
            }
            count
        })
        .collect()
}
#[test]
fn common_host_construction_preserves_threefold_carbon_network() {
    for name in ["graphite", "lic6", "lic12"] {
        let s = common_host(name);
        assert_eq!(s.elements.iter().filter(|&&e| e == Element::C).count(), 12);
        assert!(
            carbon_coordination(&s).iter().all(|&n| n == 3),
            "bad C topology {name}"
        );
    }
}
#[test]
#[ignore = "matched physical host-cell sampling; no admitted battery voltage"]
fn matched_phase() {
    let name = std::env::var("GXTB_MATCHED_PHASE").unwrap_or("graphite".into());
    assert!(matches!(
        name.as_str(),
        "graphite" | "liBcc" | "lic6" | "lic12"
    ));
    let mesh: [usize; 3] = std::env::var("GXTB_MATCHED_MESH")
        .unwrap_or("2,2,1".into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert!(mesh.iter().all(|&n| n > 0 && n <= 4));
    let common = common_host(&name);
    let spin = usize::from(name == "lic12" && mesh.iter().product::<usize>() % 2 == 1);
    let grid = GxtbPeriodicSampling::new(&common, mesh, spin, 256).unwrap();
    let eeqbc_model = std::env::var("GXTB_MATCHED_EEQBC").unwrap_or_else(|_| "legacy".into());
    assert!(matches!(eeqbc_model.as_str(), "legacy" | "fragment"));
    let (fragment_spec, fragment_specification) = if eeqbc_model == "fragment" {
        let structure = grid.supercell();
        let mixed = structure.elements.iter().any(|&e| e == Element::C)
            && structure.elements.iter().any(|&e| e == Element::Lithium);
        let mut sectors = 1;
        let atom_fragments: Vec<usize> = structure.elements.iter().map(|&element| {
            if mixed && element == Element::Lithium {
                let sector = sectors;
                sectors += 1;
                sector
            } else {
                0
            }
        }).collect();
        let fragment_charges = vec![0.0; sectors];
        let specification = json!({
            "atom_fragments": &atom_fragments,
            "fragment_charges_e": &fragment_charges,
            "partition": "carbon host and individual neutral lithium atoms; pure phases one neutral sector",
            "scope": "explicit asymptotic sectors in full supercell atom order"
        });
        (Some(tb::multicharge::EeqbcFragmentSpec::new(atom_fragments, fragment_charges).unwrap()),
         specification)
    } else {
        (None, serde_json::Value::Null)
    };
    // Audit-only explicit budget for continuing difficult saddle-descent UHF
    // candidates. The normal production 250-cycle budget is unchanged.
    let root_cycles = std::env::var("GXTB_MATCHED_ROOT_CYCLES")
        .map(|value| value.parse::<usize>().expect("invalid root cycle budget"))
        .unwrap_or(250);
    assert!((250..=1500).contains(&root_cycles));
    let mut options = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: root_cycles,
        ..ScfOptions::default()
    };
    // A named, explicit solver experiment; keep Hamiltonian/occupations fixed.
    // Periodic Pulay: Banerjee et al., CPL 647 (2016), 31-35.
    let damped_pulay_requested =
        std::env::var("GXTB_MATCHED_DAMPED_PULAY").as_deref() == Ok("1");
    if damped_pulay_requested {
        options.gxtb_periodic_pulay =
            Some(tb::scf::ScfGxtbPeriodicPulay::new(3, 0.2).unwrap());
    }
    let canonical_requested=std::env::var("GXTB_MATCHED_CANONICAL").as_deref()==Ok("1");
    if canonical_requested {
        options.execution.translation_blocks=tb::scf::ScfTranslationBlockPolicy::Disabled;
    }
    let mut method = Gxtb::default()
        .with_dispersion_cutoff(
            tb::disp::d4::RealspaceCutoff {
                cn: 30.,
                disp2: 50.,
                disp3: 25.,
            },
            [5., 5.],
        )
        .unwrap();
    if let Some(spec) = &fragment_spec {
        method = method.with_eeqbc_fragment(spec.clone());
    }
    let local_response_mode = std::env::var("GXTB_MATCHED_LOCAL_RESPONSE").unwrap_or_else(|_| "baseline".into());
    let local_response_table = match local_response_mode.as_str() {
        "baseline" => None,
        "wb97x" => Some(tb::xtb::gxtb::LocalResponseTable::atomic_wb97x_2026()),
        "wb97mv" => Some(tb::xtb::gxtb::LocalResponseTable::atomic_wb97mv_2026()),
        "transverse" => Some(tb::xtb::gxtb::LocalResponseTable::transverse_product_2026()),
        "paired_transverse" => Some(tb::xtb::gxtb::LocalResponseTable::transverse_coulomb_exchange_2026()),
        "wb97x_jet" => {
            let root=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
            let folder=root.join("benchmarks/gxtb-kernel-completion-20261013");
            let scalar:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(folder.join("scalar-tables.json")).unwrap()).unwrap();
            let linear:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(folder.join("linear-tables.json")).unwrap()).unwrap();
            let atomic_number=|s:&str|match s {"Li"=>3,"C"=>6,"N"=>7,"O"=>8,_=>panic!("unexpected atomic residual element")};
            let mut channels=vec![(1,[0.0;3])];let mut slopes=vec![(1,0.0)];
            for row in scalar["rows"].as_array().unwrap() {
                let ch=&row["teachers"]["wb97x"]["channels"];
                channels.push((atomic_number(row["element"].as_str().unwrap()),[
                    ch["hybrid_charge"]["residual_Ha"].as_f64().unwrap(),ch["hybrid_spin"]["residual_Ha"].as_f64().unwrap(),
                    row["reference_h"].as_f64().unwrap()]));
            }
            for row in linear["rows"].as_array().unwrap() {
                slopes.push((atomic_number(row["element"].as_str().unwrap()),row["teachers"]["wb97x"]["residual_slope_Ha"].as_f64().unwrap()));
            }
            Some(tb::xtb::gxtb::LocalResponseTable::atomic_wb97x_2026()
                .with_hybrid_channels(channels).unwrap().with_hybrid_linear_terms(slopes).unwrap())
        },
        _ => panic!("unrecognized explicit local-response table"),
    };
    if let Some(table) = &local_response_table { method = method.with_local_response(table.clone()); }
    // Directly initialize a named UHF branch when the ordinary restricted
    // reference is unavailable. This is an explicit hypothesis, not a hidden
    // production fallback and not a stability certificate.
    let direct_spin_seed = if name == "graphite"
        && std::env::var("GXTB_MATCHED_DIRECT_SPIN_SEED").as_deref() == Ok("1")
    {
        assert_ne!(
            std::env::var("GXTB_MATCHED_NESTED_SPIN_SEED").as_deref(), Ok("1"),
            "direct and incumbent-competition magnetic seeds are exclusive"
        );
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let relative = "benchmarks/gxtb-p0-20261010/graphite-spin-moment-seed-96c.json";
        let file = std::fs::read(root.join(relative)).unwrap();
        let provenance: serde_json::Value = serde_json::from_slice(&file).unwrap();
        assert_eq!(provenance["schema"], "gxtb-p0-primitive-moment-seed-v1");
        assert_eq!(provenance["source_mesh"], json!([2, 2, 2]));
        assert_eq!(provenance["source_nspin"], 2);
        assert_eq!(provenance["source_natom"], 96);
        let source = provenance["source"].as_str().unwrap();
        assert_eq!(source, "benchmarks/gxtb-p0-20261010/graphite-nested-spin-2x2x2.json");
        let hash = format!("{:x}", sha2::Sha256::digest(std::fs::read(root.join(source)).unwrap()));
        assert_eq!(provenance["source_sha256"], hash);
        assert!(provenance["max_repeated_difference_electrons"].as_f64().unwrap() < 1e-10);
        let moments: Vec<f64> = provenance["input_C12_moments_electrons"]
            .as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(moments.len(), common.natoms);
        assert!(moments.iter().all(|x| x.is_finite() && x.abs() < 1.0));
        assert!(moments.iter().sum::<f64>().abs() < 1e-10);
        options.initial_magnetic_moments = Some(grid.repeat_initial_moments(&moments).unwrap());
        method = method.with_spin_polarization();
        Some(json!({"source_sha256":hash,"seed_sha256":format!("{:x}",sha2::Sha256::digest(&file)),
            "seed_source":relative,"mesh":mesh,"direct_UHF":true,
            "total_unpaired":spin,"seed_spin_absmax":moments.iter().map(|x|x.abs()).fold(0.0_f64,f64::max),
            "density_state_from_source_used":false}))
    } else {None};
    let continued_spin_snapshot=if let Ok(path)=std::env::var("GXTB_MATCHED_SPIN_SNAPSHOT") {
        assert!(direct_spin_seed.is_none(),"choose one explicit initial spin source");
        assert!(path.starts_with("benchmarks/gxtb-p0-20261010/") && !path.contains(".."));
        let root=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let raw=std::fs::read(root.join(&path)).unwrap();
        let source:serde_json::Value=serde_json::from_slice(&raw).unwrap();
        assert_eq!(source["schema"],"gxtb-p0-snapshot-v1");
        assert_eq!(source["phase"],name);assert_eq!(source["nspin"],2);
        let n=source["nao"].as_u64().unwrap() as usize;
        let nat=source["natom"].as_u64().unwrap() as usize;
        assert!(nat>=common.natoms && nat%common.natoms==0 && n>0);
        let matrix=|v:&serde_json::Value| {
            let a:Vec<f64>=v.as_array().unwrap().iter().map(|x|x.as_f64().unwrap()).collect();
            assert_eq!(a.len(),n*n);assert!(a.iter().all(|x|x.is_finite()));a
        };
        let overlap=matrix(&source["overlap"]);
        let pa=matrix(&source["density"][0]);let pb=matrix(&source["density"][1]);
        let ao:Vec<usize>=source["ao_atom"].as_array().unwrap().iter().map(|x|x.as_u64().unwrap() as usize).collect();
        assert_eq!(ao.len(),n);assert!(ao.iter().all(|a|*a<nat));
        let mut atom=vec![0.0;nat];
        for i in 0..n {for j in 0..n {atom[ao[i]]+=(pa[i*n+j]-pb[i*n+j])*overlap[j*n+i];}}
        let count=nat/common.natoms;let mut moments=vec![0.0;common.natoms];
        for block in atom.chunks_exact(common.natoms) {for (a,b) in moments.iter_mut().zip(block) {*a+=b/count as f64;}}
        let spread=atom.iter().enumerate().map(|(i,v)|(v-moments[i%common.natoms]).abs()).fold(0.0_f64,f64::max);
        assert!(spread<1e-7,"source magnetic branch does not repeat the common input cell");
        assert!(moments.iter().all(|v|v.is_finite()));
        let repeated=grid.repeat_initial_moments(&moments).unwrap();
        assert!((repeated.iter().sum::<f64>()-spin as f64).abs()<1e-8);
        options.initial_magnetic_moments=Some(repeated);
        method=method.with_spin_polarization();
        Some(json!({"source":path,"sha256":format!("{:x}",sha2::Sha256::digest(&raw)),
            "source_mesh":source["mesh"],"input_moments":moments,"source_repeat_error":spread,
            "density_transferred":false,"total_spin_excess":spin}))
    }else{None};
    let mut search = grid.prepare(method, options).unwrap();
    let initial = search.qualify_with_polish(250).err().map(|e| e.to_string());
    let graphite_recovery_requested = name == "graphite"
        && std::env::var("GXTB_MATCHED_GRAPHITE_RECOVERY").as_deref() == Ok("1");
    let recovery = if search.certificate().is_none()
        && (matches!(name.as_str(), "lic6" | "lic12") || graphite_recovery_requested) {
        Some(format!(
            "{:?}",
            search.try_thermal_candidate(0.001, 128, 250)
        ))
    } else {
        None
    };
    let root_competition = if std::env::var("GXTB_MATCHED_ROOT_COMPETE").as_deref() == Ok("1") {
        Some(p0_audit::compete(&mut search))
    } else { None };
    let pulay_recovery = if std::env::var("GXTB_MATCHED_PULAY_RECOVERY").as_deref() == Ok("1") && search.certificate().is_none() {
        Some(format!("{:?}",search.recover_if_needed(250)))
    } else { None };
    let nested_spin_seed = if name == "graphite"
        && std::env::var("GXTB_MATCHED_NESTED_SPIN_SEED").as_deref() == Ok("1")
    {
        // A declared 12-C moment pattern obtained from a separately qualified
        // 48-C UHF root. Repeating moments changes only the cold seed, not the
        // Hamiltonian, total alpha/beta populations or acceptance criteria.
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let seed_source = std::env::var("GXTB_MATCHED_NESTED_SPIN_SOURCE")
            .unwrap_or_else(|_| "48c".into());
        let (seed_file, snapshot_file, source_mesh, source_natom) = match seed_source.as_str() {
            "48c" => ("graphite-spin-moment-seed-12C.json", "graphite-spin-2x2x1.json", [2, 2, 1], 48),
            "96c" => ("graphite-spin-moment-seed-96c.json", "graphite-nested-spin-2x2x2.json", [2, 2, 2], 96),
            _ => panic!("GXTB_MATCHED_NESTED_SPIN_SOURCE must be 48c or 96c"),
        };
        let path = root.join("benchmarks/gxtb-p0-20261010").join(seed_file);
        let record: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(record["schema"], "gxtb-p0-primitive-moment-seed-v1");
        assert_eq!(record["source_mesh"], json!(source_mesh));
        assert_eq!(record["source_natom"], source_natom);
        assert_eq!(record["source_nspin"], 2);
        assert!(record["max_repeated_difference_electrons"].as_f64().unwrap() < 1e-10);
        let moments: Vec<f64> = record["input_C12_moments_electrons"]
            .as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(moments.len(), common.natoms);
        assert!(moments.iter().all(|x| x.is_finite() && x.abs() < 1.0));
        assert!(moments.iter().sum::<f64>().abs() < 1e-10);
        let source_path = record["source"].as_str().unwrap();
        assert_eq!(source_path, format!("benchmarks/gxtb-p0-20261010/{snapshot_file}"));
        let raw_source = std::fs::read(root.join(source_path)).unwrap();
        let digest = format!("{:x}", sha2::Sha256::digest(&raw_source));
        assert_eq!(digest, record["source_sha256"].as_str().unwrap());
        let scale = std::env::var("GXTB_MATCHED_NESTED_SPIN_SCALE")
            .unwrap_or_else(|_| "1".into()).parse::<f64>().unwrap();
        assert!(scale.is_finite() && (0.25..=2.0).contains(&scale));
        let moment_seed = grid.repeat_initial_moments(
            &moments.iter().map(|m| m * scale).collect::<Vec<_>>(),
        ).unwrap();
        let incumbent = search.certificate().and_then(|_| search.result().map(|e| e.total));
        let attempt = if incumbent.is_some() {
            let result = search.try_candidate(
                tb::xtb::gxtb::CpuRootSeed::MagneticMoments(moment_seed),
                None,
                250,
            );
            Some(match result {
                Ok(r) => json!({"decision": format!("{:?}", r.decision),
                    "candidate_Ha": r.candidate.map(|e| e.total),
                    "reason": r.reason, "work": format!("{:?}", r.work)}),
                Err(error) => json!({"error": error.to_string()}),
            })
        } else {None};
        let selected = search.certificate().and_then(|_| search.result().map(|e| e.total));
        Some(json!({"seed_source":seed_source,"source_sha256":digest,"moments_sha256":format!("{:x}",sha2::Sha256::digest(std::fs::read(&path).unwrap())),
            "original_C12_spin_moments":moments,"scale":scale,
            "incumbent_Ha":incumbent,"selected_Ha":selected,
            "accepted_lower_branch":match (incumbent,selected) { (Some(a),Some(b))=>b<a-1e-11,_=>false },
            "attempt":attempt,"total_spin_excess":spin,"original_spin_moment_sum":record["sum_moments_electrons"]}))
    } else {None};
    let mut stability_record = None;
    let mut orbital_recovery = None;
    if std::env::var("GXTB_MATCHED_STABILITY").as_deref() == Ok("1") && search.certificate().is_some() {
        let state = search.calculation().state().unwrap().unwrap();
        let before = search.result().unwrap().total;
        let stability = p0_stability::probe(search.calculation(), state, before);
        let seed = if std::env::var("GXTB_MATCHED_FOLLOW_MODE").as_deref() == Ok("1") {
            p0_stability::spin_seed(search.calculation(), state, before, &stability)
        } else { None };
        println!("P0_STABILITY {}", json!({"phase":name,"mesh":mesh,"report":stability}));
        stability_record = Some(stability);
        if let Some((seed,seed_energy)) = seed {
            let result = search.try_candidate(tb::xtb::gxtb::CpuRootSeed::SpinExpandedRestart(seed),None,250);
            orbital_recovery = Some(json!({"before_Ha":before,"seed_Ha":seed_energy,"result":format!("{result:?}"),
                "after_Ha":search.result().map(|v|v.total),"qualified":search.certificate().is_some()}));
        }
    }
    let mut all_orbital_trials=Vec::new();
    if std::env::var("GXTB_MATCHED_REAL_STABILITY").as_deref()==Ok("1") && search.certificate().is_some() {
        let products=std::env::var("GXTB_MATCHED_REAL_PRODUCTS").unwrap_or_else(|_|"40".into()).parse().unwrap();
        let rounds:usize=std::env::var("GXTB_MATCHED_REAL_ROUNDS").unwrap_or_else(|_|"1".into()).parse().unwrap();
        assert!((1..=3).contains(&rounds));
        let follow=std::env::var("GXTB_MATCHED_REAL_FOLLOW").as_deref()==Ok("1");
        for round in 0..rounds {
            let descent=std::env::var("GXTB_MATCHED_REAL_DESCENT_STEPS").unwrap_or_else(|_|"0".into()).parse().unwrap();
            let options=tb::xtb::gxtb::CpuRealStabilityOptions {max_products:products,max_descent_steps:descent,..Default::default()};
            let before=search.result().unwrap().total;
            let (probe,selection)=if follow {
                let trial=search.try_real_stability_candidate(options,root_cycles).unwrap();
                (trial.stability,trial.selection)
            }else{(search.probe_real_stability(options).unwrap(),None)};
            let selected=selection.as_ref().is_some_and(|r|r.decision==tb::xtb::gxtb::CpuRootDecision::Improved);
            let row=json!({"round":round,"before_Ha":before,"after_Ha":search.result().unwrap().total,
                "dimension":probe.dimension,"products":probe.products,"fock_evaluations":probe.fock_evaluations,
                "lowest_curvature_Ha":probe.lowest_curvature,"residual_Ha":probe.residual,
                "response_step_error_Ha":probe.response_step_error,"scalar_curvatures_Ha":probe.scalar_curvatures,
                "seed_energy_Ha":probe.seed_energy,"descent_energies_Ha":probe.descent_energies,"spin_mode_overlap":probe.spin_mode_overlap,
                "ritz_converged":probe.ritz_converged,"status":format!("{:?}",probe.status),
                "negative_mode_confirmed":probe.negative_mode_confirmed,"global_stability_certified":false,
                "selection":selection.map(|r|json!({"decision":format!("{:?}",r.decision),
                    "reason":r.reason,"candidate_Ha":r.candidate.map(|e|e.total),"work":format!("{:?}",r.work)}))});
            println!("P0_ALL_ORBITAL {}",json!({"phase":name,"mesh":mesh,"report":row}));
            all_orbital_trials.push(row);
            if !selected {break;}
        }
    }
    let s = search.calculation().structure();
    let nc = s.elements.iter().filter(|&&e| e == Element::C).count();
    let nli = s
        .elements
        .iter()
        .filter(|&&e| e == Element::Lithium)
        .count();
    let mut record = json!({"phase":name,"mesh":mesh,"common_input_atoms":common.natoms,"carbon_count":nc,"Li_count":nli,"total_spin_excess":spin,"qualified":false,"initial_error":initial,"recovery":recovery,"admitted_voltage_V":null});
    record["eeqbc_model"] = json!(eeqbc_model);
    record["local_response_model"] = json!(local_response_mode);
    record["eeqbc_fragment_specification"] = fragment_specification;
    record["graphite_recovery_requested"] = json!(graphite_recovery_requested);
    record["canonical_eigensolver_requested"] = json!(canonical_requested);
    record["explicit_damped_pulay"] = json!(if damped_pulay_requested {
        Some(json!({"interval":3,"mixing":0.2,"physical_model_changed":false}))
    } else { None });
    record["root_competition"] = json!(root_competition);
    record["pulay_recovery"] = json!(pulay_recovery);
    record["nested_spin_seed"] = json!(nested_spin_seed);
    record["direct_spin_seed"] = json!(direct_spin_seed);
    record["continued_spin_snapshot"] = json!(continued_spin_snapshot);
    record["all_orbital_stability"] = json!(all_orbital_trials);
    record["stability"] = json!(stability_record);
    record["orbital_recovery"] = json!(orbital_recovery);
    record["reference_phase_qualified"] = json!(false);
    if search.certificate().is_some() {
        let state = search.calculation().state().unwrap().unwrap();
        assert_eq!(state.kt, 0.0, "warm energy cannot enter a zero-temperature voltage");
        record["electronic_temperature_Ha"] = json!(state.kt);
        let liq = if nli > 0 {
            Some(
                s.elements
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| **e == Element::Lithium)
                    .map(|(i, _)| state.qat[0][i])
                    .sum::<f64>()
                    / nli as f64,
            )
        } else {
            None
        };
        let energy = search.result().unwrap().total;
        if std::env::var("GXTB_MATCHED_POST_STABILITY").as_deref() == Ok("1") && state.nspin == 2 {
            let post=p0_stability::probe_unrestricted(search.calculation(),state,energy);
            println!("P0_POST_STABILITY {}",json!({"phase":name,"mesh":mesh,"report":post}));
            record["post_stability"]=post;
        }
        record["nspin"] = json!(state.nspin);
        record["atomic_spin_absmax"] = json!(if state.nspin == 2 {
            state.qat[1].iter().map(|v|v.abs()).fold(0.0_f64,f64::max)
        } else {0.0});
        // Post-SCF audit only: close the independent full energy ledger and
        // isolate the two cell-domain terms without modifying this root.
        let calc = search.calculation();
        let mut model = match &fragment_spec {
            Some(spec) => tb::xtb::gxtb::Model::from_gxtb_tables_with_eeqbc_fragment(s, spec.clone()).unwrap(),
            None => tb::xtb::gxtb::Model::from_gxtb_tables(s).unwrap(),
        };
        if let Some(table) = &local_response_table { model = model.with_local_response(table.clone()); }
        let prepared = model.prepare_pre_scf_components_with_gxtb_defaults(s, s.total_charge).unwrap();
        let c = model.fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
            s, &prepared.acp_basis, &prepared.scf_integrals, &prepared.state,
            &prepared.one_electron, state,
        ).unwrap();
        let repulsion = model.repulsion_energy_from_pre_scf_state_with_charges(
            &prepared.state, state.qat[0].as_slice().unwrap(), &mut model.new_cache(),
        ).unwrap();
        let dispersion = calc.d4_summary_source(state).unwrap().total_energy;
        let ledger_total = c.total_energy + repulsion + dispersion + prepared.atomic_increment_energy;
        assert!((ledger_total-energy).abs()<1e-7,"matched phase ledger mismatch {}",ledger_total-energy);
        record["energy_components_Ha"] = json!({
            "eht":c.eeht.energy,"acp":c.eacp.energy,"h1_static":c.eh1_static.energy,
            "tb1":c.e1.energy,"tb2":c.e2.energy,"tb3":c.e3.energy,"tb4":c.e4.energy,
            "aes":c.eaes.energy,"spin":c.espin.energy,"kfock":c.ekfock.energy,
            "repulsion":repulsion,"dispersion":dispersion,"atomic_increment":prepared.atomic_increment_energy
        });
        record["ledger_minus_total_Ha"] = json!(ledger_total-energy);
        let basis = &prepared.acp_basis;
        let shell_gamma = tb::audit::exchange::gxtb_mfx_wigner_seitz(s,basis,None).unwrap().0;
        let bo = tb::audit::exchange::gxtb_bocorr_wigner_seitz(s,None).unwrap().0;
        let gamma = ndarray::Array2::from_shape_fn((basis.nao,basis.nao),|(i,j)|shell_gamma[[basis.ao2sh[i],basis.ao2sh[j]]]);
        let overlap = calc.overlap().unwrap();
        let primitive_phase=p0_audit::primitive_phase(&input(&name),s,basis,state,overlap);
        let production_phase=grid.check_reference_translations(&search,&input(&name),1e-7).unwrap();
        assert_eq!(primitive_phase["preserved"],production_phase.preserved);
        record["production_phase_check"]=json!({"reference_atoms":production_phase.reference_atoms,
            "overlap_errors":production_phase.overlap_errors,"density_errors":production_phase.density_errors,
            "preserved":production_phase.preserved,"tolerance":production_phase.tolerance});
        record["real_stability_status"]=json!(format!("{:?}",search.certificate().unwrap().real_stability));
        record["primitive_phase"] = primitive_phase;
        let mut mfx_energy = 0.0;
        let mut bo_energy = 0.0;
        for density in &state.density {
            let f = tb::audit::exchange::mfx_fock_matrix_compact(overlap.view(),density.view(),gamma.view()).unwrap()*state.nspin as f64;
            mfx_energy += tb::audit::exchange::mfx_energy_from_fock(f.view(),density.view()).unwrap();
            let sp = overlap.dot(density);
            for i in 0..basis.nao { for j in 0..basis.nao {
                let a = basis.sh2at[basis.ao2sh[i]]; let b = basis.sh2at[basis.ao2sh[j]];
                bo_energy += 0.5*state.nspin as f64*bo[[a,b]]*sp[[i,j]]*sp[[j,i]];
            } }
        }
        record["kfock_parts_Ha"] = json!({"mfx":mfx_energy,"bo":bo_energy,"other":c.ekfock.energy-mfx_energy-bo_energy});
        if let Ok(path) = std::env::var("GXTB_MATCHED_SNAPSHOT") {
            record["p0_snapshot"] = p0_audit::snapshot(
                &path, &name, mesh, s, basis, state, overlap, &gamma, &bo, energy, mfx_energy,
            );
        }
        record["energy_supercell_Ha"] = json!(energy);
        record["energy_per_C6_Ha"] = json!(if nc > 0 {
            Some(energy * 6. / nc as f64)
        } else {
            None
        });
        record["energy_per_Li_Ha"] = json!(if nc == 0 {
            Some(energy / nli as f64)
        } else {
            None
        });
        record["Li_mulliken_charge"] = json!(liq);
        record["certificate"] = json!(format!("{:?}", search.certificate()));
        match grid.finish(&mut search, 250, 1e-7) {
            Ok(result) => {
                let force = result
                    .supercell
                    .gradient
                    .iter()
                    .map(|x| x.abs())
                    .fold(0.0, f64::max);
                record["qualified"] = json!(true);
                record["reference_translation_preserved"] = record["primitive_phase"]["preserved"].clone();
                let known_saddle=record["real_stability_status"]=="NegativeModeConfirmed";
                record["reference_phase_qualified"] = json!(p0_audit::reference_phase_qualified(
                    record["primitive_phase"]["preserved"]==true,
                    search.certificate().unwrap().real_stability));
                record["requested_real_stability_passed"] = json!(
                    search.certificate().unwrap().real_stability
                        == tb::xtb::gxtb::CpuRealStabilityStatus::NoNegativeModeResolved);
                record["reference_phase_qualification_scope"] = json!(
                    "primitive translations plus requested real-orbital stability; no global or equilibrium-voltage certificate");
                record["known_orbital_saddle"] = json!(known_saddle);
                record["equilibrium_voltage_qualified"] = json!(false);
                record["max_force_component_Ha_per_Bohr"] = json!(force);
                record["density_translation_error"] = json!(result.density_translation_error);
                record["overlap_translation_error"] = json!(result.overlap_translation_error);
                record["derivative_energy_error_Ha"] =
                    json!(result.supercell.energy.total - energy);
            }
            Err(e) => record["finish_error"] = json!(e.to_string()),
        }
    }
    let work = search.work();
    record["scf_work"] = json!({
        "primary_cycles": work.primary_cycles,
        "candidate_cycles": work.candidate_cycles,
        "restart_cycles": work.restart_cycles,
        "derivative_cycles": work.derivative_cycles,
        "completed_cycles": work.completed_cycles(),
        "candidate_preparations": work.candidate_preparations,
        "restart_preparations": work.restart_preparations,
        "derivative_preparations": work.derivative_preparations,
        "physical_fock_checks": work.physical_fock_checks,
        "errored_operations": work.errored_operations
    });
    println!("WS_MATCHED {record}");
    if std::env::var("GXTB_MATCHED_REQUIRE_DERIVATIVE_ROOT").as_deref() == Ok("1") {
        assert_eq!(record["qualified"], true, "strict derivative root failed: {}", record["finish_error"]);
    }
    if std::env::var("GXTB_MATCHED_REQUIRE_NEGATIVE_ORBITAL_MODE").as_deref() == Ok("1") {
        assert!(record["all_orbital_stability"].as_array().is_some_and(|rows| {
            rows.iter().any(|row| row["negative_mode_confirmed"] == true)
        }), "no independently confirmed orbital negative mode");
    }
}
