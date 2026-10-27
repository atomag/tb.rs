//! Opt-in fresh native SCF and exact fixed-density residual-source bridge.
//! Inputs contain geometry and optional density probes; target energies are absent.
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array2;
use serde_json::{json, Value};
use std::time::Instant;
use tb::multicharge::EeqbcFragmentSpec;
use tb::xtb::gxtb::CpuDensityRequest;
use tb::xtb::{Gxtb, ScfOptions};

fn options() -> ScfOptions {
    ScfOptions { energy_threshold: 1e-11, density_threshold: 1e-10,
        max_iterations: 250, ..ScfOptions::default() }
}
fn structure(row: &Value) -> Structure {
    let elements = row["atomic_numbers"].as_array().unwrap().iter().map(|z| {
        match z.as_u64().unwrap() {
            1 => Element::H, 3 => Element::Lithium, 6 => Element::C,
            8 => Element::O, _ => panic!("unsupported r3 fixture element"),
        }
    }).collect();
    let positions = row["positions_Bohr"].as_array().unwrap().iter().map(|r| {
        Point3::new(r[0].as_f64().unwrap(), r[1].as_f64().unwrap(), r[2].as_f64().unwrap())
    }).collect();
    let mut s = Structure::new(elements, positions).unwrap();
    s.total_charge = row["charge"].as_f64().unwrap();
    s.num_unpaired = row["unpaired"].as_u64().unwrap() as usize;
    s
}
fn method(row: &Value, s: &Structure) -> Gxtb {
    let labels = row["fragment_labels"].as_array().unwrap().iter()
        .map(|x| x.as_u64().unwrap() as usize).collect();
    let charges = row["fragment_charges"].as_array().unwrap().iter()
        .map(|x| x.as_f64().unwrap()).collect();
    assert_eq!(s.natoms, row["fragment_labels"].as_array().unwrap().len());
    Gxtb::default().with_eeqbc_fragment(EeqbcFragmentSpec::new(labels, charges).unwrap())
}
fn nested(a: &Array2<f64>) -> Vec<Vec<f64>> {
    a.rows().into_iter().map(|r| r.to_vec()).collect()
}
fn matrix(v: &Value, n: usize) -> Array2<f64> {
    assert_eq!(v.as_array().unwrap().len(), n);
    for r in v.as_array().unwrap() { assert_eq!(r.as_array().unwrap().len(), n); }
    Array2::from_shape_fn((n,n), |(i,j)| v[i][j].as_f64().unwrap())
}
#[test]
#[ignore = "explicit r3 fresh-SCF export or fixed-density source probes"]
fn residual_source_bridge() {
    let input = std::path::PathBuf::from(std::env::var("REV_R3_INPUT").expect("explicit input path"));
    let output = std::path::PathBuf::from(std::env::var("REV_R3_OUTPUT").expect("explicit output path"));
    let row: Value = serde_json::from_slice(&std::fs::read(input).unwrap()).unwrap();
    let s = structure(&row);
    let opts = options();
    let started = Instant::now();
    let mut calc = method(&row, &s).prepare(s.clone()).unwrap();
    let prepare_s = started.elapsed().as_secs_f64();
    let result = if row.get("probes").is_some() {
        let n = calc.basis().nao();
        let mut records = Vec::new();
        for probe in row["probes"].as_array().unwrap() {
            let p: Vec<_> = probe["density"].as_array().unwrap().iter().map(|v|matrix(v,n)).collect();
            let tick = Instant::now();
            let value = calc.evaluate_cpu_density(&p, &opts, CpuDensityRequest::EnergyAndFock).unwrap();
            records.push(json!({"id":probe["id"], "energy_Ha":value.total_energy,
                "energy_terms":value.energy_terms,
                "fock":value.fock.unwrap().iter().map(nested).collect::<Vec<_>>(),
                "seconds":tick.elapsed().as_secs_f64()}));
        }
        json!({"system":row["system"],"probes":records,"prepare_s":prepare_s})
    } else {
        let tick = Instant::now();
        let e = calc.energy(&opts).unwrap();
        let scf_s = tick.elapsed().as_secs_f64();
        assert!(e.convergence.converged && e.total.is_finite());
        let b = calc.basis();
        let state = calc.state().unwrap().unwrap();
        let valence: usize = s.elements.iter().map(|e| match e.atomic_number() {
            1|3=>1, 6=>4, 8=>6, _=>unreachable!(),
        }).sum();
        let vacuum = valence as f64 == s.total_charge;
        let densities = if vacuum { vec![Array2::zeros((b.nao(),b.nao()))] }
            else { state.density.clone() };
        let mut shells = Vec::new();
        for sh in 0..b.nsh {
            let cg = b.shell_cgto(sh).unwrap();
            let coefficients: Vec<_> = cg.exponents.iter().zip(&cg.coefficients).map(|(&a,&c)| {
                c / tb::xtb::qvszp::qvszp_primitive_gaussian_normalization(cg.angular,a).unwrap()
            }).collect();
            let ids: Vec<_> = (0..b.nao()).filter(|&i|b.ao2sh[i]==sh).collect();
            shells.push(json!({"atom":b.sh2at[sh],"angular":cg.angular,"ao_indices":ids,
                "exponents":cg.exponents,"coefficients":coefficients}));
        }
        json!({"system":row["system"],"energy_Ha":e.total,"charge":s.total_charge,
            "cycles":e.convergence.iterations,"converged":true,"nao":b.nao(),
            "atomic_numbers":b.atomic_numbers,"positions_Bohr":row["positions_Bohr"],
            "unpaired":s.num_unpaired,"nspin":densities.len(),"zero_valence":vacuum,
            "overlap":nested(calc.overlap().unwrap()),"density":densities.iter().map(nested).collect::<Vec<_>>(),
            "basis_shells":shells,"prepare_s":prepare_s,"scf_s":scf_s,
            "native_geometry_scf_s":prepare_s+scf_s,"fresh_scf":true})
    };
    std::fs::write(&output, serde_json::to_vec(&result).unwrap()).unwrap();
    println!("R3_NATIVE_SOURCE {}",json!({"system":row["system"],
        "wall_s":started.elapsed().as_secs_f64(),"output":output,"target_used":false}));
}
