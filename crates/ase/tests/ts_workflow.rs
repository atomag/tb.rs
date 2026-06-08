use ase::{
    Atoms, Calculation, Calculator, TransitionStateWorkflow, TransitionStateWorkflowSettings,
};
use ndarray::{Array1, Array2};

#[derive(Debug, Clone)]
struct OneAtomSaddle;

impl Calculator for OneAtomSaddle {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        let p = atoms.positions()[0];
        let energy = -0.5 * p.x * p.x + p.y * p.y + p.z * p.z;
        let wants_forces = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient"));
        let mut forces = Array2::zeros((1, 3));
        forces[[0, 0]] = p.x;
        forces[[0, 1]] = -2.0 * p.y;
        forces[[0, 2]] = -2.0 * p.z;
        Ok(Calculation {
            energy,
            energies: Array1::zeros(1),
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
fn ts_workflow_runs_neb_dimer_and_vibration_check() -> ase::Result<()> {
    let images = vec![
        Atoms::from_symbols_positions_bohr(&["H"], &[[-1.0, 0.0, 0.0]])?,
        Atoms::from_symbols_positions_bohr(&["H"], &[[0.2, 0.1, 0.0]])?,
        Atoms::from_symbols_positions_bohr(&["H"], &[[1.0, 0.0, 0.0]])?,
    ];
    let mut calculators = vec![OneAtomSaddle, OneAtomSaddle, OneAtomSaddle];

    let result = TransitionStateWorkflow::new()
        .with_settings(
            TransitionStateWorkflowSettings::new()
                .with_neb_max_steps(20)
                .with_dimer_max_steps(10)
                .with_fmax(1.0e-4),
        )
        .run(images, &mut calculators)?;

    assert!(result.saddle_image > 0);
    assert!(result.neb.steps <= 20);
    assert!(result.dimer.as_ref().unwrap().steps <= 10);
    assert!(result.vibrations.has_imaginary_mode);
    assert!(result.saddle_quality.imaginary_modes >= 1);
    assert!(result.saddle_atoms.positions()[0].x.abs() < 0.5);
    Ok(())
}
