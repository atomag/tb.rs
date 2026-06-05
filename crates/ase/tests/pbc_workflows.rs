use ase::{Atoms, Method, TbCalculator, TbOptimizer};
use mctc::io::{read_poscar, CoordinateUnit, PeriodicBoundary};
use std::io::Cursor;

// Geometry provenance:
// - bulk rutile: ref/ase `ase.spacegroup.crystal(..., spacegroup=136)`
// - slab adsorption: ref/ase `surface(rutile, (1, 1, 0), layers=1)` plus `add_adsorbate(H2O, ...)`
// Runtime backend under test is only Rust `ase::TbCalculator` -> `tblite`.
const RUTILE_TIO2_POSCAR: &str = r#"O  Ti
 1.0000000000000000
     4.5937299999999999    0.0000000000000000    0.0000000000000000
     0.0000000000000000    4.5937299999999999    0.0000000000000000
     0.0000000000000000    0.0000000000000000    2.9581200000000001
 O   Ti
   4   2
Direct
  0.3053000000000000  0.3053000000000000  0.0000000000000000
  0.6947000000000000  0.6947000000000000  0.0000000000000000
  0.1947000000000000  0.8053000000000000  0.4999999999999999
  0.8053000000000000  0.1947000000000000  0.4999999999999999
  0.0000000000000000  0.0000000000000000  0.0000000000000000
  0.5000000000000000  0.5000000000000000  0.4999999999999999
"#;

const WATER_ON_RUTILE_110_POSCAR: &str = r#"H  O  Ti
 1.0000000000000000
     6.4965152678801577    0.0000000000000000    0.0000000000000000
     0.0000000000000000    2.9581200000000001    0.0000000000000000
     0.0000000000000000    0.0000000000000000   11.9833861112838118
 H   O   Ti
   2   5   2
Direct
  0.5000000000000000  0.7015837761821697  0.8216897143965026
  0.5000000000000000  0.7015837761821696  0.6943068540075983
  0.0000000000000000  0.0000000000000000  0.5827556624173285
  0.5000000000000000  0.0000000000000000  0.5227964337022513
  0.1947000000000000  0.4999999999999999  0.4172443375826715
  0.8052999999999999  0.4999999999999999  0.4172443375826715
  0.5000000000000000  0.4999999999999999  0.7579982842020504
  0.0000000000000000  0.0000000000000000  0.4172443375826715
  0.5000000000000000  0.4999999999999999  0.4172443375826715
"#;

fn atoms_from_poscar(poscar: &str, periodic: PeriodicBoundary) -> ase::Result<Atoms> {
    let mut structure = read_poscar(Cursor::new(poscar), CoordinateUnit::Angstrom)?;
    structure.periodic = periodic;
    Ok(Atoms::from_structure(structure))
}

#[test]
fn optimizes_rutile_tio2_bulk_pbc_with_rust_backend() -> ase::Result<()> {
    let mut atoms = atoms_from_poscar(RUTILE_TIO2_POSCAR, PeriodicBoundary::Bulk)?;
    assert_eq!(atoms.len(), 6);
    assert_eq!(atoms.pbc(), PeriodicBoundary::Bulk);

    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;
    let initial = atoms.get_potential_energy(&mut calc)?;
    let forces = atoms.get_forces(&mut calc)?;
    assert!(initial.is_finite());
    assert_eq!(forces.shape(), &[6, 3]);
    assert!(forces.iter().all(|value| value.is_finite()));

    let result = TbOptimizer::lbfgs()
        .with_max_steps(1)
        .with_fmax(1.0e-6)
        .with_optimize_cell(false)
        .run(&mut atoms, &mut calc)?;
    eprintln!(
        "rutile bulk initial={initial:+.12} final={:+.12} steps={} fmax={:.6e} frms={:.6e}",
        result.final_energy, result.steps, result.final_force_max, result.final_force_rms
    );

    assert!(result.final_energy.is_finite());
    assert!(result.final_force_rms.is_finite());
    assert!(result.final_force_max.is_finite());
    assert!(result.steps <= 1);
    assert_eq!(atoms.pbc(), PeriodicBoundary::Bulk);
    Ok(())
}

#[test]
fn optimizes_water_adsorbed_on_rutile_slab_with_rust_backend() -> ase::Result<()> {
    let mut atoms = atoms_from_poscar(WATER_ON_RUTILE_110_POSCAR, PeriodicBoundary::Slab)?;
    assert_eq!(atoms.len(), 9);
    assert_eq!(atoms.pbc(), PeriodicBoundary::Slab);

    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;
    let initial = atoms.get_potential_energy(&mut calc)?;
    let forces = atoms.get_forces(&mut calc)?;
    assert!(initial.is_finite());
    assert_eq!(forces.shape(), &[9, 3]);
    assert!(forces.iter().all(|value| value.is_finite()));

    let result = TbOptimizer::lbfgs()
        .with_max_steps(1)
        .with_fmax(1.0e-6)
        .with_optimize_cell(false)
        .run(&mut atoms, &mut calc)?;
    eprintln!(
        "water/rutile slab initial={initial:+.12} final={:+.12} steps={} fmax={:.6e} frms={:.6e}",
        result.final_energy, result.steps, result.final_force_max, result.final_force_rms
    );

    assert!(result.final_energy.is_finite());
    assert!(result.final_force_rms.is_finite());
    assert!(result.final_force_max.is_finite());
    assert!(result.steps <= 1);
    assert_eq!(atoms.pbc(), PeriodicBoundary::Slab);
    Ok(())
}
