//! Capture periodic ground-state and response boundaries for independent verification.
//! Usage: cargo run -p stda --release --offline --example periodic_boundary -- <output-dir>
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::Matrix3;
use serde_json::json;
use std::{
    fs::{self, File},
    path::PathBuf,
};
use tb::{
    io::molden::write_molden,
    properties::{ExcitationMethod, ExcitationRequest},
    xtb::{Gxtb, ScfOptions},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = PathBuf::from(std::env::args().nth(1).ok_or("missing output directory")?);
    fs::create_dir_all(&directory)?;
    for periodicity in [
        PeriodicBoundary::Chain,
        PeriodicBoundary::Slab,
        PeriodicBoundary::Bulk,
    ] {
        for centered in [false, true] {
            let mut structure = Structure::new(
                vec![Element::O, Element::H, Element::H],
                vec![
                    [0.0, 0.0, 0.0].into(),
                    [0.0, 1.432336, 1.107152].into(),
                    [0.0, -1.432336, 1.107152].into(),
                ],
            )?
            .with_lattice(
                Lattice::new(Matrix3::from_diagonal_element(120.0)),
                periodicity,
            );
            if centered {
                for p in &mut structure.positions {
                    p.x += 30.0;
                    p.y += 30.0;
                    p.z += 30.0;
                }
            }
            let mut session = Gxtb::default().prepare(structure)?;
            let energy = session.energy(&ScfOptions::default())?;
            if !energy.convergence.converged {
                return Err("periodic ground state failed to converge".into());
            }
            let state = session.state()?.ok_or("missing ground state")?;
            let input = stda::prepare_gxtb_response(session.structure(), session.basis(), state)?;
            let spectrum = input.spectrum(
                session.structure(),
                ExcitationRequest {
                    method: ExcitationMethod::StdaGxtb,
                    nstates: 3,
                    include_transition_vectors: true,
                },
            )?;
            let name = format!(
                "{periodicity:?}-{}",
                if centered { "centered" } else { "boundary" }
            );
            let folder = directory.join(&name);
            fs::create_dir_all(&folder)?;
            write_molden(
                File::create(folder.join("molden.input"))?,
                session.structure(),
                session.basis(),
                state,
                "Native periodic ground state; finite-image response verification",
            )?;
            let record = json!({"case":name, "energy_hartree":energy.total,
                "iterations":energy.convergence.iterations,
                "orbital_energies_hartree":state.emo[0].to_vec(),
                "energies_ev":spectrum.states.iter().map(|s|s.energy_ev).collect::<Vec<_>>(),
                "oscillator_strengths":spectrum.states.iter().map(|s|s.oscillator_strength).collect::<Vec<_>>()});
            fs::write(
                folder.join("native.json"),
                serde_json::to_string_pretty(&record)?,
            )?;
            println!("{record}");
        }
    }
    Ok(())
}
