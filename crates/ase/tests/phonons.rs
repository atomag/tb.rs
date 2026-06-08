use ase::build::{bulk, CrystalStructure};
use ase::{Calculation, Calculator, Phonons};
use ndarray::{Array1, Array2};

#[derive(Debug, Clone)]
struct HarmonicSiteCalculator {
    spring: f64,
}

impl Calculator for HarmonicSiteCalculator {
    fn calculate(&mut self, atoms: &ase::Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        let wants_forces = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient"));
        let mut forces = Array2::zeros((atoms.len(), 3));
        let mut energy = 0.0;
        for (iat, position) in atoms.positions().iter().enumerate() {
            energy += 0.5 * self.spring * position.coords.norm_squared();
            forces[[iat, 0]] = -self.spring * position.x;
            forces[[iat, 1]] = -self.spring * position.y;
            forces[[iat, 2]] = -self.spring * position.z;
        }
        Ok(Calculation {
            energy,
            energies: Array1::zeros(atoms.len()),
            classical_energy: energy,
            scf_energy: 0.0,
            gradient: wants_forces.then(|| forces.mapv(|value| -value)),
            forces: wants_forces.then_some(forces),
            stress: None,
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }
}

#[test]
fn phonons_build_supercell_dos_and_crystal_thermo() -> ase::Result<()> {
    let atoms = bulk("He", CrystalStructure::Sc, 4.0)?;
    let phonons = Phonons::new(&atoms)
        .with_supercell([2, 1, 1])
        .with_delta_bohr(1.0e-3);

    let supercell = phonons.supercell(&atoms)?;
    assert_eq!(supercell.len(), 2 * atoms.len());

    let data = phonons.calculate(&atoms, &mut HarmonicSiteCalculator { spring: 1.0 })?;
    assert_eq!(data.energies_hartree().len(), 3 * atoms.len());
    assert!(data
        .energies_hartree()
        .iter()
        .all(|energy| energy.real > 0.0));

    let dos = data.dos(0.0, 0.1, 0.05)?;
    assert_eq!(dos.energies_hartree.len(), 2);
    assert_eq!(dos.weights.iter().sum::<f64>(), 3.0);

    let thermo = data.crystal_thermo(0.0, 1, 0.0, 0.1, 0.05)?.build()?;
    assert!(thermo.helmholtz_energy_hartree(300.0).is_finite());
    Ok(())
}
