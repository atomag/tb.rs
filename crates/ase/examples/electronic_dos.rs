use ase::{EigenvalueSpectrum, ElectronicDos};

fn main() -> ase::Result<()> {
    let spectrum = EigenvalueSpectrum::new(
        vec![vec![vec![-1.0, 1.0, 2.5]], vec![vec![-0.5, 1.5, 2.0]]],
        Some(vec![vec![vec![1.0, 0.0, 0.0]], vec![vec![1.0, 0.0, 0.0]]]),
        vec![1.0],
        Some(0.25),
    )?;
    let dos = ElectronicDos::gaussian(&spectrum, 0.2, Some((-2.0, 3.0)), 51)?;

    for index in 0..dos.energies_ev().len() {
        println!(
            "DOS {index} {:.16e} {:.16e} {:.16e} {:.16e} {:.16e}",
            dos.energies_ev()[index],
            dos.spin_dos(0)?[index],
            dos.spin_dos(1)?[index],
            dos.total_dos()[index],
            dos.integrated_total_dos()[index],
        );
    }

    Ok(())
}
