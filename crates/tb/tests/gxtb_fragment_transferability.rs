//! Audit-only molecular-fragment control for periodic g-xTB battery inference.
//! Frozen idealized graphene PAH geometry, zero electronic temperature.
//! No output is an accepted crystal formation energy or cell voltage.
#![cfg(feature = "gxtb-audit")]

use mctc::io::{Element, Structure};
use nalgebra::Point3;
use serde_json::{json, Value};
use std::{collections::BTreeMap, f64::consts::PI, time::Instant};
use tb::xtb::{Gxtb, ScfOptions};

#[path = "support/gxtb_lowdin_population.rs"]
mod lowdin_population;

const BOHR_ANGSTROM: f64 = 0.529177210544;
const HA_EV: f64 = 27.211386245988;
const CC_ANGSTROM: f64 = 1.40;
const CH_ANGSTROM: f64 = 1.09;

fn ring_centers(rings: usize) -> Vec<(f64, f64)> {
    let spacing = 3.0_f64.sqrt() * CC_ANGSTROM;
    match rings {
        1 => vec![(0.0, 0.0)],
        2 => vec![(0.0, 0.0), (spacing, 0.0)],
        7 => {
            let mut c = vec![(0.0, 0.0)];
            for i in 0..6 {
                let a = PI * i as f64 / 3.0;
                c.push((spacing * a.cos(), spacing * a.sin()));
            }
            c
        }
        _ => panic!("unrecognized PAH geometry"),
    }
}

fn pah(rings: usize) -> Structure {
    let mut carbons: Vec<[f64; 3]> = Vec::new();
    let mut seen = BTreeMap::new();
    for (cx, cy) in ring_centers(rings) {
        for j in 0..6 {
            let theta = PI * (j as f64 / 3.0 + 1.0 / 6.0);
            let xyz = [cx + CC_ANGSTROM * theta.cos(), cy + CC_ANGSTROM * theta.sin(), 0.0];
            let key = ((xyz[0] * 1e7).round() as i64, (xyz[1] * 1e7).round() as i64);
            if seen.insert(key, carbons.len()).is_none() {
                carbons.push(xyz);
            }
        }
    }
    let mut atoms = vec![Element::C; carbons.len()];
    let mut positions = carbons.clone();
    let mut nh = 0;
    for (i, c) in carbons.iter().enumerate() {
        let bonded: Vec<usize> = carbons.iter().enumerate()
            .filter_map(|(j, other)| {
                let dx = c[0] - other[0];
                let dy = c[1] - other[1];
                (i != j && (dx * dx + dy * dy).sqrt() < 1.02 * CC_ANGSTROM).then_some(j)
            })
            .collect();
        assert!(bonded.len() == 2 || bonded.len() == 3, "invalid PAH carbon connectivity");
        if bonded.len() == 2 {
            let dx = 2.0 * c[0] - carbons[bonded[0]][0] - carbons[bonded[1]][0];
            let dy = 2.0 * c[1] - carbons[bonded[0]][1] - carbons[bonded[1]][1];
            let length = dx.hypot(dy);
            assert!(length > 0.0);
            atoms.push(Element::H);
            positions.push([c[0] + CH_ANGSTROM * dx / length,
                            c[1] + CH_ANGSTROM * dy / length, 0.0]);
            nh += 1;
        }
    }
    assert_eq!((carbons.len(), nh), match rings { 1 => (6, 6), 2 => (10, 8), 7 => (24, 12), _ => unreachable!() });
    let pts = positions.iter().map(|p| Point3::new(
        p[0] / BOHR_ANGSTROM, p[1] / BOHR_ANGSTROM, p[2] / BOHR_ANGSTROM,
    )).collect();
    Structure::new(atoms, pts).unwrap()
}

fn lithium(charge: f64) -> Structure {
    let mut s = Structure::new(vec![Element::Lithium], vec![Point3::origin()]).unwrap();
    s.total_charge = charge;
    s.num_unpaired = if charge == 0.0 { 1 } else { 0 };
    s
}

fn lithium_complex(pah: &Structure, charge: f64, height: f64, site: [f64; 2]) -> Structure {
    let mut s = pah.clone();
    s.elements.push(Element::Lithium);
    s.positions.push(Point3::new(site[0] / BOHR_ANGSTROM, site[1] / BOHR_ANGSTROM, height / BOHR_ANGSTROM));
    s.natoms += 1;
    s.total_charge = charge;
    s.num_unpaired = if charge == 0.0 { 1 } else { 0 };
    s
}

fn state_energy(s: Structure, label: &str) -> Value {
    let n_c = s.elements.iter().filter(|e| **e == Element::C).count();
    let n_h = s.elements.iter().filter(|e| **e == Element::H).count();
    let n_li = s.elements.iter().filter(|e| **e == Element::Lithium).count();
    let expected = (4 * n_c + n_h + n_li) as f64 - s.total_charge;
    let expected_unpaired = s.num_unpaired;
    let mut record = json!({"label":label, "C":n_c,"H":n_h,"Li":n_li,
        "total_charge":s.total_charge,"unpaired":s.num_unpaired,
        "expected_valence_electrons":expected,"scf_accepted":false});
    let now = Instant::now();
    let result = Gxtb::default().prepare(s);
    match result {
        Err(e) => record["error"] = json!(format!("prepare: {e}")),
        Ok(mut calc) => {
            let options = ScfOptions {
                energy_threshold: 1e-11,
                density_threshold: 1e-10,
                max_iterations: 200,
                ..ScfOptions::default()
            };
            match calc.energy(&options) {
                Err(e) => record["error"] = json!(format!("SCF: {e}")),
                Ok(e) => {
                    record["energy_Ha"] = json!(e.total);
                    record["scf_iterations"] = json!(e.convergence.iterations);
                    record["converged"] = json!(e.convergence.converged);
                    if let Ok(Some(st)) = calc.state() {
                        let error = (st.nocc - expected).abs();
                        record["electron_error"] = json!(error);
                        record["spin_channels"] = json!(st.nspin);
                        record["electronic_temperature_Ha"] = json!(st.kt);
                        if n_li == 1 {
                            let li_index = saturating_li_index(n_c,n_h,n_li);
                            record["Li_Mulliken_charge"] = json!(st.qat[0][li_index]);
                            if n_c > 0 {
                                if let Ok(overlap)=calc.overlap() {
                                    let report=lowdin_population::report(calc.structure(),st,overlap);
                                    record["Lowdin_status"]=report["status"].clone();
                                    record["Li_Lowdin_charge"]=report["atoms"][li_index]["lowdin_charge"].clone();
                                    record["Lowdin_electron_error"]=report["target_electron_abs_error"].clone();
                                }
                            }
                        }
                        record["scf_accepted"] = json!(e.convergence.converged && e.total.is_finite()
                            && error < 1e-7 && st.kt == 0.0
                            && st.nspin == if expected_unpaired == 0 { 1 } else { 2 });
                    }
                }
            }
        }
    }
    record["seconds"] = json!(now.elapsed().as_secs_f64());
    println!("GXTB_FRAGMENT {record}");
    record
}

// In the combined fragment Li is appended after all C/H atoms.
fn saturating_li_index(n_c: usize, n_h: usize, n_li: usize) -> usize {
    if n_c + n_h == 0 { 0 } else { assert_eq!(n_li, 1); n_c + n_h }
}

fn accepted_energy(r: &Value) -> Option<f64> {
    (r["scf_accepted"] == true).then(|| r["energy_Ha"].as_f64()).flatten()
}

#[test]
#[ignore = "opt-in idealized molecular charge-transfer and atomic ionization study"]
fn molecular_redox_reference_probe() {
    let atom = state_energy(lithium(0.0), "Li_atom");
    let ion = state_energy(lithium(1.0), "Li_cation");
    let ip = accepted_energy(&ion).zip(accepted_energy(&atom))
        .map(|(plus, neutral)| (plus - neutral) * HA_EV);
    println!("GXTB_FRAGMENT_REDOX {}", json!({"system":"Li","vertical_IP_eV":ip,
        "NIST_atom_IP_eV":5.39172,"scope":"isolated atom, same Hamiltonian; no electrode chemical potential"}));
    let mut solved = 0;
    for (rings, name) in [(1,"benzene"), (2,"naphthalene"), (7,"coronene")] {
        let zero = pah(rings);
        let neutral = state_energy(zero.clone(), &format!("{name}_neutral"));
        let mut anion_s = zero.clone();
        anion_s.total_charge = -1.0; anion_s.num_unpaired = 1;
        let anion = state_energy(anion_s, &format!("{name}_anion"));
        let mut cation_s = zero;
        cation_s.total_charge = 1.0; cation_s.num_unpaired = 1;
        let cation = state_energy(cation_s, &format!("{name}_cation"));
        if neutral["scf_accepted"] == true { solved += 1; }
        println!("GXTB_FRAGMENT_REDOX {}",json!({"system":name,
            "vertical_EA_eV":accepted_energy(&neutral).zip(accepted_energy(&anion))
                .map(|(n,a)| (n-a)*HA_EV),
            "vertical_IP_eV":accepted_energy(&cation).zip(accepted_energy(&neutral))
                .map(|(p,n)| (p-n)*HA_EV),
            "frozen_geometry":"ideal planar honeycomb 1.40A C-C and 1.09A C-H",
            "coronene_experimental_adiabatic_EA_eV":if rings==7 {Some(0.47)} else {None},
            "vertical_and_adiabatic_not_equated":true}));
    }
    assert!(solved > 0, "all neutral PAH reference calculations failed");
}

#[test]
#[ignore = "opt-in Li/Li+ vertical adsorption on frozen finite aromatic fragments"]
fn molecular_li_vertical_binding_probe() {
    let name = std::env::var("GXTB_FRAGMENT").unwrap_or_else(|_| "benzene".into());
    let rings = match name.as_str() {
        "benzene" => 1,
        "naphthalene" => 2,
        "coronene" => 7,
        _ => panic!("unsupported PAH fragment"),
    };
    let site_name = std::env::var("GXTB_ADSITE").unwrap_or_else(|_| "central".into());
    let site = match site_name.as_str() {
        "central" => [0.0, 0.0],
        "outer" if rings == 7 => [3.0_f64.sqrt() * CC_ANGSTROM, 0.0],
        _ => panic!("unsupported PAH adsorption-site selection"),
    };
    let host = pah(rings);
    let ehost = state_energy(host.clone(), "bare_PAH");
    let atom = state_energy(lithium(0.0), "Li_atom");
    let ion = state_energy(lithium(1.0), "Li_cation");
    let mut count = 0;
    for height in [1.8, 2.2, 2.8, 3.6] {
        let neutral = state_energy(lithium_complex(&host, 0.0, height, site), "Li_PAH_neutral");
        let ionic = state_energy(lithium_complex(&host, 1.0, height, site), "Li_PAH_cation");
        let neutral_binding = accepted_energy(&neutral)
            .zip(accepted_energy(&ehost)).zip(accepted_energy(&atom))
            .map(|((t,h),l)| (t-h-l)*HA_EV);
        let ionic_binding = accepted_energy(&ionic)
            .zip(accepted_energy(&ehost)).zip(accepted_energy(&ion))
            .map(|((t,h),l)| (t-h-l)*HA_EV);
        if neutral_binding.is_some() || ionic_binding.is_some() { count += 1; }
        println!("GXTB_FRAGMENT_BINDING {}",json!({"fragment":name,"distance_A":height,"site":site_name,
            "Li0_binding_eV":neutral_binding,"Li_plus_binding_eV":ionic_binding,
            "Li0_Mulliken_charge":neutral["Li_Mulliken_charge"],
            "Li_plus_Mulliken_charge":ionic["Li_Mulliken_charge"],
            "neutral_converged":neutral["scf_accepted"],
            "ionic_converged":ionic["scf_accepted"],
            "reference":"separate neutral PAH and isolated Li0 or Li+",
            "fixed_geometry":true,"voltage_admitted":false}));
    }
    assert!(count > 0, "all fragment binding calculations failed or were unqualified");
}
 
#[test]
#[ignore = "opt-in benzene neutral Li lateral registry scan, frozen nuclei"]
fn molecular_li_lateral_registry_probe() {
    let host = pah(1);
    let h = state_energy(host.clone(), "bare_benzene");
    let li = state_energy(lithium(0.0), "Li_atom");
    let mut qualified = 0;
    for x in [0.0, CC_ANGSTROM * 3.0_f64.sqrt() / 4.0,
              CC_ANGSTROM * 3.0_f64.sqrt() / 2.0] {
        for z in [1.6, 2.0, 2.4] {
            let complex = state_energy(lithium_complex(&host, 0.0, z, [x,0.0]), "Li_benzene_registry");
            let binding = accepted_energy(&complex).zip(accepted_energy(&h))
                .zip(accepted_energy(&li))
                .map(|((ec,eh),el)| (ec - eh - el) * HA_EV);
            if binding.is_some() { qualified += 1; }
            println!("GXTB_FRAGMENT_REGISTRY {}",json!({
                "fragment":"benzene", "x_A":x,"z_A":z,
                "Li0_binding_eV":binding,
                "Li_Mulliken_charge":complex["Li_Mulliken_charge"],
                "Li_Lowdin_charge":complex["Li_Lowdin_charge"],
                "lowdin_status":complex["Lowdin_status"],
                "scf_accepted":complex["scf_accepted"],
                "fixed_geometry":true,
                "admitted_voltage_V":null}));
        }
    }
    assert!(qualified > 0, "no qualified neutral Li-benzene registry state");
}

fn benzene_sandwich(distance: f64, li_charge: Option<f64>) -> Structure {
    let mono = pah(1);
    let mut species=mono.elements.clone();
    species.extend(mono.elements.iter().copied());
    let mut pos=mono.positions.clone();
    pos.extend(mono.positions.iter().map(|p|
        Point3::new(p.x, p.y, p.z + distance / BOHR_ANGSTROM)));
    if li_charge.is_some() {
        species.push(Element::Lithium);
        pos.push(Point3::new(0.0,0.0, 0.5*distance / BOHR_ANGSTROM));
    }
    let mut s=Structure::new(species,pos).unwrap();
    let charge=li_charge.unwrap_or(0.0);
    s.total_charge=charge;
    s.num_unpaired=if li_charge==Some(0.0){1}else{0};
    s
}

#[test]
#[ignore = "opt-in finite bilayer Li versus Li+ confinement diagnostic"]
fn molecular_li_benzene_sandwich_probe() {
    let li=state_energy(lithium(0.0), "Li_atom");
    let ion=state_energy(lithium(1.0), "Li_cation");
    let mut qualified=0;
    for d in [3.3,3.7,4.3] {
        let host=state_energy(benzene_sandwich(d,None), "benzene_bilayer");
        let neutral=state_energy(benzene_sandwich(d,Some(0.0)), "Li_benzene_sandwich");
        let ionic=state_energy(benzene_sandwich(d,Some(1.0)), "Li_plus_benzene_sandwich");
        let bind=accepted_energy(&neutral).zip(accepted_energy(&host))
            .zip(accepted_energy(&li))
            .map(|((e,h),l)| (e-h-l)*HA_EV);
        let bind_plus=accepted_energy(&ionic).zip(accepted_energy(&host))
            .zip(accepted_energy(&ion))
            .map(|((e,h),l)| (e-h-l)*HA_EV);
        if bind.is_some() || bind_plus.is_some() {qualified+=1;}
        println!("GXTB_FRAGMENT_SANDWICH {}",json!({
            "benzene_layer_distance_A":d,
            "Li0_binding_eV":bind,"Li_plus_binding_eV":bind_plus,
            "Li0_Mulliken_charge":neutral["Li_Mulliken_charge"],
            "Li0_Lowdin_charge":neutral["Li_Lowdin_charge"],
            "Li_plus_Mulliken_charge":ionic["Li_Mulliken_charge"],
            "Li_plus_Lowdin_charge":ionic["Li_Lowdin_charge"],
            "neutral_accepted":neutral["scf_accepted"],
            "ionic_accepted":ionic["scf_accepted"],
            "fixed_geometry":true,
            "reference":"same eclipsed benzene bilayer plus isolated Li0 or Li+",
            "admitted_voltage_V":null}));
    }
    assert!(qualified>0,"no qualified sandwich reference");
}

fn molecular_energy_owners(s: Structure, label: &str) -> Value {
    use tb::xtb::gxtb::Model;
    let mut calc=Gxtb::default().prepare(s).expect("prepare molecular ledger");
    let opts=ScfOptions {energy_threshold:1e-11,density_threshold:1e-10,
        max_iterations:200,..ScfOptions::default()};
    let e=calc.energy(&opts).expect("SCF molecular ledger");
    assert!(e.convergence.converged,"unconverged molecular ledger: {label}");
    let structure=calc.structure();
    let state=calc.state().unwrap().unwrap();
    let model=Model::from_gxtb_tables(structure).unwrap();
    let prepared=model.prepare_pre_scf_components_with_gxtb_defaults(
        structure,structure.total_charge).unwrap();
    let parts=model.fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
        structure,&prepared.acp_basis,&prepared.scf_integrals,&prepared.state,
        &prepared.one_electron,state).unwrap();
    let rep=model.repulsion_energy_from_pre_scf_state_with_charges(
        &prepared.state,state.qat[0].as_slice().unwrap(),&mut model.new_cache()).unwrap();
    let d4=calc.d4_summary_source(state).unwrap().total_energy;
    let ledger=parts.total_energy+rep+d4+prepared.atomic_increment_energy;
    assert!((ledger-e.total).abs()<1e-7,
        "molecular owner closure for {label}: {:?}",ledger-e.total);
    json!({"label":label,"total_Ha":e.total,
        "components_Ha":{"eht":parts.eeht.energy,"acp":parts.eacp.energy,
        "h1_static":parts.eh1_static.energy,
        "tb1":parts.e1.energy,"tb2":parts.e2.energy,"tb3":parts.e3.energy,
        "tb4":parts.e4.energy,"aes":parts.eaes.energy,"spin":parts.espin.energy,
        "kfock":parts.ekfock.energy,"repulsion":rep,"dispersion":d4,
        "atomic_increment":prepared.atomic_increment_energy},
        "owner_closure_Ha":ledger-e.total,"converged":true,
        "nspin":state.nspin,"eeqbc_charges":prepared.state.eeqbc_charges(),
        "qvszp_charges":prepared.state.qvszp_charges(),
        "qvszp_effective_charges":prepared.state.qvszp_effective_charges(),
        "mulliken_charges":state.qat[0].to_vec()})
}

#[test]
#[ignore="opt-in independent bound-energy component ledger for PAH and Li/Li+"]
fn molecular_li_binding_energy_owner_probe() {
    let name=std::env::var("GXTB_FRAGMENT").unwrap_or_else(|_|"benzene".into());
    let rings=match name.as_str() {"benzene"=>1,"coronene"=>7,
        _=>panic!("only benzene and coronene owner controls")};
    let site=if rings==7 {[3.0_f64.sqrt()*CC_ANGSTROM,0.0]} else {[0.0,0.0]};
    let host=pah(rings);
    let h=molecular_energy_owners(host.clone(),"PAH");
    let atom=molecular_energy_owners(lithium(0.0),"Li_atom");
    let ion=molecular_energy_owners(lithium(1.0),"Li_cation");
    for (name, charge, reference) in [("neutral",0.0,&atom),("cation",1.0,&ion)] {
        let complex=molecular_energy_owners(lithium_complex(&host,charge,2.2,site),"Li_PAH");
        let c=&complex["components_Ha"];let p=&h["components_Ha"];
        let l=&reference["components_Ha"];
        let mut owners=serde_json::Map::new();
        let mut sum=0.0;
        for key in ["eht","acp","h1_static","tb1","tb2","tb3","tb4","aes",
                    "spin","kfock","repulsion","dispersion","atomic_increment"] {
            let d=(c[key].as_f64().unwrap()-p[key].as_f64().unwrap()
                -l[key].as_f64().unwrap())*HA_EV;
            owners.insert(key.into(),json!(d));
            sum+=d;
        }
        let delta=(complex["total_Ha"].as_f64().unwrap()
            -h["total_Ha"].as_f64().unwrap()
            -reference["total_Ha"].as_f64().unwrap())*HA_EV;
        assert!((delta-sum).abs()<3e-6,
            "molecular binding owners do not close for {name}: {delta} vs {sum}");
        println!("GXTB_FRAGMENT_LEDGER {}",json!({
            "fragment":std::env::var("GXTB_FRAGMENT").unwrap_or_else(|_|"benzene".into()),
            "charge_case":name,"distance_A":2.2,
            "binding_eV":delta,"owners_eV":owners,
            "closure_error_eV":sum-delta,
            "frozen_geometry":true,"voltage_admitted":false
        }));
    }
}

#[test]
#[ignore = "opt-in three-point neutral Li-benzene legacy ledger and corrected-charge comparison"]
fn molecular_li_minimal_contact_curve_diagnosis() {
    use tb::multicharge::EeqbcFragmentSpec;

    let host = pah(1);
    let h = molecular_energy_owners(host.clone(), "isolated_benzene");
    let li = molecular_energy_owners(lithium(0.0), "isolated_Li0");
    let host_energy = h["total_Ha"].as_f64().unwrap();
    let li_energy = li["total_Ha"].as_f64().unwrap();
    let opts = ScfOptions {
        energy_threshold: 1e-11, density_threshold: 1e-10,
        max_iterations: 200, ..ScfOptions::default()
    };

    for height in [2.2, 2.8, 3.6] {
        let structure = lithium_complex(&host, 0.0, height, [0.0, 0.0]);
        let legacy = molecular_energy_owners(structure.clone(), "legacy_Li_benzene");
        let old_binding = (legacy["total_Ha"].as_f64().unwrap()
            - host_energy - li_energy) * HA_EV;

        let mut fragment_ids = vec![0; host.natoms];
        fragment_ids.push(1);
        let fragment_spec = EeqbcFragmentSpec::new(fragment_ids, vec![0.0, 0.0]).unwrap();
        let mut calc = Gxtb::default().with_eeqbc_fragment(fragment_spec)
            .prepare(structure).unwrap();
        let res = calc.energy(&opts).unwrap();
        assert!(res.convergence.converged && res.total.is_finite());
        let state = calc.state().unwrap().unwrap();
        assert!((state.nocc - 31.0).abs() < 1e-8 && state.nspin == 2);
        let corrected_binding = (res.total - host_energy - li_energy) * HA_EV;

        let mut owners = serde_json::Map::new();
        let mut sum = 0.0;
        for owner in ["eht", "acp", "h1_static", "tb1", "tb2", "tb3",
                      "tb4", "aes", "spin", "kfock", "repulsion",
                      "dispersion", "atomic_increment"] {
            let delta = (legacy["components_Ha"][owner].as_f64().unwrap()
                - h["components_Ha"][owner].as_f64().unwrap()
                - li["components_Ha"][owner].as_f64().unwrap()) * HA_EV;
            owners.insert(owner.into(), json!(delta));
            sum += delta;
        }
        assert!((old_binding - sum).abs() < 1e-7);
        if height == 2.2 {
            assert!((old_binding - 0.3407190399108684).abs() < 1e-6);
            assert!((corrected_binding - 0.33994379610588893).abs() < 1e-6);
        }
        println!("GXTB_LI_BENZENE_CURVE {}", json!({
            "distance_A": height, "legacy_binding_eV": old_binding,
            "fragment_binding_eV": corrected_binding,
            "fragment_minus_legacy_eV": corrected_binding - old_binding,
            "legacy_owner_binding_eV": owners,
            "legacy_owner_closure_error_eV": sum - old_binding,
            "legacy_Li_Mulliken_e": legacy["mulliken_charges"][host.natoms],
            "fragment_Li_Mulliken_e": state.qat[0][host.natoms],
            "fragment_scf_cycles": res.convergence.iterations,
            "fragment_spin_channels": state.nspin,
            "fixed_geometry": true
        }));
    }
}

#[test]
#[ignore = "opt-in one bounded real-orbital Hessian stability probe for the corrected Li-benzene doublet at 2.8 angstrom"]
fn molecular_li_corrected_2p8_real_stability_probe() {
    use tb::multicharge::EeqbcFragmentSpec;
    use tb::xtb::gxtb::{CpuRealStabilityOptions, CpuRealStabilitySpace, GxtbCpuRootSearch};

    let host = pah(1);
    let structure = lithium_complex(&host, 0.0, 2.8, [0.0, 0.0]);
    let mut labels = vec![0; host.natoms];
    labels.push(1);
    let spec = EeqbcFragmentSpec::new(labels, vec![0.0, 0.0]).unwrap();
    let method = Gxtb::default().with_eeqbc_fragment(spec);
    let opts = ScfOptions {
        energy_threshold: 1e-11, density_threshold: 1e-10,
        max_iterations: 250, ..ScfOptions::default()
    };
    let mut search = GxtbCpuRootSearch::new_coherent(method, structure, opts).unwrap();
    search.qualify_with_polish(250).unwrap();
    let state = search.calculation().state().unwrap().unwrap();
    assert!(state.kt == 0.0 && state.nspin == 2 && (state.nocc - 31.0).abs() < 1e-8);
    let center_energy = search.result().unwrap().total;
    let report = search.probe_real_stability(CpuRealStabilityOptions {
        space: CpuRealStabilitySpace::Unrestricted,
        max_products: 40, ..Default::default()
    }).unwrap();
    assert!(report.dimension > 0 && report.products > 1 && report.products <= 40);
    assert!(report.center_energy.is_finite() && report.lowest_curvature.is_finite());
    assert!((report.center_energy - center_energy).abs() < 1e-9);
    assert!(!report.global_stability_certified);
    println!("GXTB_LI_BENZENE_STABILITY {}", json!({
        "distance_A":2.8,
        "model":"EEQBC-Fragment",
        "doublet":true,
        "energy_Ha":center_energy,
        "status":format!("{:?}",report.status),
        "lowest_curvature_Ha_per_rad2":report.lowest_curvature,
        "ritz_residual":report.residual,
        "ritz_converged":report.ritz_converged,
        "products":report.products,
        "fock_evaluations":report.fock_evaluations,
        "negative_mode_confirmed":report.negative_mode_confirmed,
        "scalar_curvatures":report.scalar_curvatures,
        "spin_mode_overlap":report.spin_mode_overlap,
        "global_stability_certified":report.global_stability_certified
    }));
}

#[test]
#[ignore = "opt-in 160-640 angstrom finite molecular Li0/Li+ EEQBC and full-energy dissociation checks"]
fn molecular_far_fragment_eeqbc_ledger_probe() {
    let name = std::env::var("GXTB_FRAGMENT").unwrap_or_else(|_| "benzene".into());
    let rings = match name.as_str() {
        "benzene" => 1,
        "coronene" => 7,
        _ => panic!("far-fragment owner probe supports benzene or coronene"),
    };
    let host = pah(rings);
    let host_atoms = host.natoms;
    let site = if rings == 7 {
        [3.0_f64.sqrt() * CC_ANGSTROM, 0.0]
    } else {
        [0.0, 0.0]
    };
    let h = molecular_energy_owners(host.clone(), "isolated_host");
    let li = molecular_energy_owners(lithium(0.0), "isolated_Li0");
    let li_plus = molecular_energy_owners(lithium(1.0), "isolated_Li_plus");
    for distance_a in [160.0, 320.0, 640.0] {
    for (case, charge, reference) in [("Li0", 0.0, &li), ("Li_plus", 1.0, &li_plus)] {
        let combined = molecular_energy_owners(
            lithium_complex(&host, charge, distance_a, site), "distant_combined",
        );
        let current = &combined["components_Ha"];
        let host_terms = &h["components_Ha"];
        let atom_terms = &reference["components_Ha"];
        let mut deltas = serde_json::Map::new();
        let mut sum = 0.0;
        for owner in [
            "eht", "acp", "h1_static", "tb1", "tb2", "tb3", "tb4",
            "aes", "spin", "kfock", "repulsion", "dispersion", "atomic_increment",
        ] {
            let difference = (current[owner].as_f64().unwrap()
                - host_terms[owner].as_f64().unwrap()
                - atom_terms[owner].as_f64().unwrap()) * HA_EV;
            assert!(difference.is_finite(), "nonfinite distant owner {owner}");
            deltas.insert(owner.to_owned(), json!(difference));
            sum += difference;
        }
        let residual = (combined["total_Ha"].as_f64().unwrap()
            - h["total_Ha"].as_f64().unwrap()
            - reference["total_Ha"].as_f64().unwrap()) * HA_EV;
        let closure = sum - residual;
        assert!(closure.abs() < 1e-6, "far-fragment owner ledger fails: {closure} eV");
        let measured_eeqbc = combined["eeqbc_charges"][host_atoms].as_f64().unwrap();
        let measured_mulliken = combined["mulliken_charges"][host_atoms].as_f64().unwrap();
        println!("GXTB_FRAGMENT_FAR {}", json!({
            "fragment": name,
            "charge_case": case,
            "Li_vertical_separation_A": distance_a,
            "total_charge": charge,
            "spin_channels": combined["nspin"],
            "reference_spin_channels": reference["nspin"],
            "host_spin_channels": h["nspin"],
            "residual_binding_eV": residual,
            "owner_difference_eV": deltas,
            "owner_closure_error_eV": closure,
            "combined_Li_EEQBC_charge": measured_eeqbc,
            "isolated_Li_EEQBC_charge": reference["eeqbc_charges"][0],
            "combined_Li_qvSZP_input_charge": combined["qvszp_charges"][host_atoms],
            "combined_Li_qvSZP_effective_charge": combined["qvszp_effective_charges"][host_atoms],
            "combined_Li_Mulliken_charge": measured_mulliken,
            "total_eeqbc_charge": combined["eeqbc_charges"].as_array().unwrap()
                .iter().map(|v| v.as_f64().unwrap()).sum::<f64>(),
            "neutral_PA_H_EEQBC_charge_first": h["eeqbc_charges"][0],
            "no_periodic_boundary": true,
            "reference":"separate PAH + atom, same finite g-xTB Hamiltonian, 0 K",
            "voltage_admitted": false
        }));
    }
    }
}

#[test]
#[ignore = "opt-in independent EEQBC two-fragment constraint diagnosis at 160 and 640 angstrom"]
fn eeqbc_global_vs_fragment_constrained_limit() {
    use nalgebra::{DMatrix, DVector};
    use tb::multicharge::eeqbc2025::{Eeqbc2025Cache, Eeqbc2025SolveInput, Eeqbc2025AssemblyInput};
    use tb::xtb::gxtb::Model;

    for (rings, label) in [(1, "benzene"), (7, "coronene")] {
        let host = pah(rings);
        let n_host = host.natoms;
        let host_model = Model::from_gxtb_tables(&host).unwrap();
        let host_prepared = host_model
            .prepare_pre_scf_components_with_gxtb_defaults(&host, 0.0).unwrap();
        let reference_host = host_prepared.state.eeqbc_charges().to_vec();
        let site = if rings == 7 {
            [3.0_f64.sqrt() * CC_ANGSTROM, 0.0]
        } else { [0.0, 0.0] };

        for distance_angstrom in [160.0, 640.0] {
            for charge in [0.0, 1.0] {
                let together = lithium_complex(&host, charge, distance_angstrom, site);
                let n = together.natoms;
                assert_eq!(n, n_host + 1);
                let model = Model::from_gxtb_tables(&together).unwrap();
                let prepared = model.prepare_pre_scf_components_with_gxtb_defaults(
                    &together, charge).unwrap();
                let mut cache = Eeqbc2025Cache::new(n);
                model.eeqbc2025().solve_charges(Eeqbc2025SolveInput {
                    positions: prepared.state.positions(),
                    translations: prepared.state.translations(),
                    external_potential: None,
                    total_charge: charge,
                }, model.eeqbc2025_parameters(), &mut cache).unwrap();

                let old_charge = &cache.charges;
                for (lhs, rhs) in old_charge.iter().zip(prepared.state.eeqbc_charges()) {
                    assert!((lhs-rhs).abs() < 1e-11, "prepared and independent EEQBC disagree");
                }
                let mut block_offdiag = 0.0_f64;
                let mut capacitance_offdiag = 0.0_f64;
                for i in 0..n_host {
                    block_offdiag = block_offdiag.max(cache.amat[[i, n_host]].abs());
                    capacitance_offdiag = capacitance_offdiag.max(cache.cmat[[i, n_host]].abs());
                }
                // Stage 1: hold the fitted EEQBC atomic matrix fixed and replace
                // the global charge constraint with separate host / Li constraints.
                // Stage 2: rebuild only the source local-charge descriptors with
                // the correct per-fragment Q/N shifts (host Q=0, Li Q=charge).
                // Both stages are reference calculations; production is unchanged.
                let two_constraints = |fields: &Eeqbc2025Cache| {
                    let mut a = DMatrix::<f64>::zeros(n + 2, n + 2);
                    let mut rhs = DVector::<f64>::zeros(n + 2);
                    for i in 0..n {
                        rhs[i] = fields.xvec[i];
                        for j in 0..n {
                            a[(i, j)] = fields.amat[[i, j]];
                        }
                        let k = n + usize::from(i == n_host);
                        a[(i, k)] = 1.0;
                        a[(k, i)] = 1.0;
                    }
                    rhs[n] = 0.0;
                    rhs[n + 1] = charge;
                    a.lu().solve(&rhs).expect("two-fragment EEQBC solver")
                };
                let forced = two_constraints(&cache);
                let host_sum = (0..n_host).map(|i| forced[i]).sum::<f64>();
                let host_max = (0..n_host).map(|i| (forced[i]-reference_host[i]).abs())
                    .fold(0.0_f64, f64::max);
                let mut local_fragmented = cache.local_charges.to_vec();
                let uniform_bias = charge / n as f64;
                for local in &mut local_fragmented[..n_host] {
                    *local -= uniform_bias;
                }
                local_fragmented[n_host] += charge - uniform_bias;
                let mut corrected = Eeqbc2025Cache::new(n);
                model.eeqbc2025().assemble(
                    tb::multicharge::eeqbc2025::Eeqbc2025AssemblyInput {
                        positions: prepared.state.positions(),
                        translations: prepared.state.translations(),
                        coordination_numbers: cache.coordination_numbers.as_slice().unwrap(),
                        local_charges: &local_fragmented,
                        external_potential: None,
                        total_charge: charge,
                    },
                    model.eeqbc2025_parameters(),
                    &mut corrected,
                ).unwrap();
                let forced_corrected = two_constraints(&corrected);
                let corrected_host_max = (0..n_host)
                    .map(|i| (forced_corrected[i] - reference_host[i]).abs())
                    .fold(0.0_f64, f64::max);
                let raw_fragment_sum = (0..n_host).map(|i| old_charge[i]).sum::<f64>();
                let qli_raw = old_charge[n_host];
                let qli_forced = forced[n_host];
                let shift = qli_raw-qli_forced;
                let original_last_row = (0..n).map(|i| old_charge[i]).sum::<f64>()-charge;
                assert!(block_offdiag < 1e-12);
                assert!(capacitance_offdiag < 1e-12);
                assert!(host_sum.abs() < 1e-10);
                assert!(corrected_host_max < 1e-9, "fragment-corrected host charges fail isolation: raw {host_max:.6e}, corrected {corrected_host_max:.6e}");
                if charge == 0.0 { assert!(host_max < 1e-9); }
                else { assert!(host_max > 1e-5, "nonlocal Q/N local-charge effect not detected"); }
                assert!((qli_forced-charge).abs() < 1e-10);
                assert!(original_last_row.abs() < 1e-10);
                assert!(shift.abs()>0.04, "global charge transfer unexpectedly vanished");
                println!("GXTB_EEQBC_CONSTRAINT {}", json!({
                    "system":label, "distance_A":distance_angstrom, "total_charge":charge,
                    "cross_A_max":block_offdiag,"cross_C_max":capacitance_offdiag,
                    "global_Li_EEQBC":qli_raw,"forced_Li_EEQBC":qli_forced,
                    "Li_charge_shift_global_minus_forced":shift,
                    "global_host_charge_sum":raw_fragment_sum,
                    "forced_host_charge_sum":host_sum,
                    "forced_host_vs_isolated_max":host_max,
                    "forced_plus_fragment_local_host_vs_isolated_max":corrected_host_max,
                    "global_local_descriptor_bias_Q_over_N":uniform_bias,
                    "original_global_constraint_error":original_last_row,
                    "model_modified":false,"physical_SCf_rerun":false,
                    "voltage_admitted":false
                }));
            }
        }
    }
}

#[test]
#[ignore = "opt-in charge-rebased finite one-electron block isolation for 160-640A disjoint PAH+Li"]
fn eeqbc_fragment_charge_replay_one_electron_blocks() {
    use tb::audit::OneElectronResponseSource;
    use tb::xtb::gxtb::Model;
    use ndarray::Array2;

    fn block_error(full: &Array2<f64>, host: &Array2<f64>, li: &Array2<f64>) -> (f64, f64) {
        let nh = host.nrows();
        let nl = li.nrows();
        assert_eq!(full.dim(), (nh+nl, nh+nl));
        assert_eq!(host.dim(), (nh,nh));
        assert_eq!(li.dim(), (nl,nl));
        let mut same = 0.0_f64;
        let mut cross = 0.0_f64;
        for i in 0..nh {
            for j in 0..nh {
                same = same.max((full[[i,j]] - host[[i,j]]).abs());
            }
        }
        for i in 0..nl {
            for j in 0..nl {
                same = same.max((full[[nh+i,nh+j]] - li[[i,j]]).abs());
            }
        }
        for i in 0..nh {
            for j in 0..nl {
                cross = cross.max(full[[i,nh+j]].abs());
                cross = cross.max(full[[nh+j,i]].abs());
            }
        }
        (same, cross)
    }

    for (rings,name) in [(1,"benzene"),(7,"coronene")] {
        let host=pah(rings);
        let mh=Model::from_gxtb_tables(&host).unwrap();
        let ph=mh.prepare_pre_scf_components_with_gxtb_defaults(&host,0.0).unwrap();
        let site=if rings==7 {[3.0_f64.sqrt()*CC_ANGSTROM,0.0]} else {[0.0,0.0]};
        for distance_a in [160.0,640.0] {
            for charge in [0.0,1.0] {
                let atom=lithium(charge);
                let ma=Model::from_gxtb_tables(&atom).unwrap();
                let pa=ma.prepare_pre_scf_components_with_gxtb_defaults(&atom,charge).unwrap();
                let structure=lithium_complex(&host,charge,distance_a,site);
                let model=Model::from_gxtb_tables(&structure).unwrap();
                let production=model.prepare_pre_scf_components_with_gxtb_defaults(&structure,charge).unwrap();
                let mut q=ph.state.eeqbc_charges().to_vec();
                q.extend_from_slice(pa.state.eeqbc_charges());
                assert_eq!(q.len(),structure.natoms);
                let replay=model.one_electron_response_replay_from_atom_charges(
                    &structure,&production.state,&q,OneElectronResponseSource::PreScfEeqbc
                ).unwrap();
                let standard=[
                    ("h_eht", &production.one_electron.h_eht,
                     &ph.one_electron.h_eht,&pa.one_electron.h_eht,
                     &replay.one_electron.h_eht),
                    ("h_acp", &production.one_electron.h_acp,
                     &ph.one_electron.h_acp,&pa.one_electron.h_acp,
                     &replay.one_electron.h_acp),
                    ("hamiltonian", &production.one_electron.hamiltonian,
                     &ph.one_electron.hamiltonian,&pa.one_electron.hamiltonian,
                     &replay.one_electron.hamiltonian),
                    ("overlap", &production.scf_integrals.overlap,
                     &ph.scf_integrals.overlap,&pa.scf_integrals.overlap,
                     &replay.scf_integrals.overlap),
                ];
                for (part,original,isolated_h,isolated_li,corrected) in standard {
                    let (standard_error, standard_cross)=block_error(original,isolated_h,isolated_li);
                    let (rebased_error, rebased_cross)=block_error(corrected,isolated_h,isolated_li);
                    assert!(standard_error.is_finite() && rebased_error.is_finite());
                    assert!(standard_cross < 1e-10 && rebased_cross < 1e-10,
                        "unexpected cross-fragment one-electron integrals");
                    assert!(rebased_error < 1e-8,
                        "{name} charge-rebased {part} block failed isolation at {distance_a} Angstrom: {rebased_error:e}");
                    println!("GXTB_EEQBC_ONE_ELECTRON {}",json!({
                        "host":name,"charge":charge,"distance_A":distance_a,
                        "owner":part,
                        "unit":if part=="overlap" { "dimensionless" } else { "Ha" },
                        "default_fragment_block_error":standard_error,
                        "charge_rebased_fragment_block_error":rebased_error,
                        "default_cross_block_max":standard_cross,
                        "charge_rebased_cross_block_max":rebased_cross,
                        "unchanged_parameters":true,"scf_rerun":false,"voltage_admitted":false
                    }));
                }
            }
        }
    }
}

