use ase::build::{add_adsorbate, bulk, center, molecule, repeat, surface, wrap, CrystalStructure};
use ase::io::{read, read_from_str, write, write_to_string, Format};
use mctc::env::Real;
use mctc::io::PeriodicBoundary;
use nalgebra::{Matrix3, Vector3};
use std::fs;

const BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;

fn assert_close(left: Real, right: Real, tol: Real) {
    assert!(
        (left - right).abs() < tol,
        "left={left:.16e} right={right:.16e}"
    );
}

fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "ase_rs_{}_{}_{}",
        std::process::id(),
        std::thread::current().name().unwrap_or("test"),
        name
    ))
}

#[test]
fn xyz_read_write_roundtrip_uses_angstrom_public_units() -> ase::Result<()> {
    let atoms = read_from_str(
        "3\nwater\nO 0.000000 0.000000 0.000000\nH 0.957200 0.000000 0.000000\nH -0.239987 0.926627 0.000000\n",
        Format::Xyz,
    )?;

    assert_eq!(atoms.symbols(), vec!["O", "H", "H"]);
    assert_close(atoms.positions()[1].x, 0.9572 * BOHR_PER_ANGSTROM, 1.0e-12);

    let text = write_to_string(&atoms, Format::Xyz)?;
    let parsed = read_from_str(&text, Format::Xyz)?;
    assert_eq!(parsed.symbols(), atoms.symbols());
    assert_close(parsed.positions()[2].y, atoms.positions()[2].y, 1.0e-10);
    Ok(())
}

#[test]
fn extxyz_preserves_lattice_and_pbc() -> ase::Result<()> {
    let atoms = read_from_str(
        "1\nLattice=\"2.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 4.0\" Properties=species:S:1:pos:R:3 pbc=\"T T F\"\nHe 0.25 0.50 0.75\n",
        Format::Extxyz,
    )?;

    assert_eq!(atoms.pbc(), PeriodicBoundary::Slab);
    let cell = atoms.cell().unwrap();
    assert_close(cell[(0, 0)], 2.0 * BOHR_PER_ANGSTROM, 1.0e-12);
    assert_close(cell[(1, 1)], 3.0 * BOHR_PER_ANGSTROM, 1.0e-12);
    assert_close(cell[(2, 2)], 4.0 * BOHR_PER_ANGSTROM, 1.0e-12);

    let text = write_to_string(&atoms, Format::Extxyz)?;
    assert!(text.contains("Lattice=\""));
    assert!(text.contains("Properties=species:S:1:pos:R:3"));
    let parsed = read_from_str(&text, Format::Extxyz)?;
    assert_eq!(parsed.pbc(), PeriodicBoundary::Slab);
    assert_close(parsed.positions()[0].z, atoms.positions()[0].z, 1.0e-10);
    Ok(())
}

#[test]
fn poscar_path_read_write_roundtrip() -> ase::Result<()> {
    let mut atoms = bulk("Cu", CrystalStructure::Fcc, 3.6)?;
    atoms = repeat(&atoms, [2, 1, 1])?;
    let path = temp_path("cu.poscar");

    write(&path, &atoms, Format::Poscar)?;
    let parsed = read(&path)?;
    let _ = fs::remove_file(&path);

    assert_eq!(parsed.len(), atoms.len());
    assert_eq!(parsed.pbc(), PeriodicBoundary::Bulk);
    assert_close(
        parsed.cell().unwrap()[(0, 0)],
        atoms.cell().unwrap()[(0, 0)],
        1.0e-10,
    );
    Ok(())
}

#[test]
fn molecule_bulk_surface_adsorbate_repeat_wrap_center_are_usable() -> ase::Result<()> {
    let water = molecule("H2O")?;
    assert_eq!(water.symbols(), vec!["O", "H", "H"]);
    assert_close(
        (water.positions()[1] - water.positions()[0]).norm(),
        0.9572 * BOHR_PER_ANGSTROM,
        1.0e-4,
    );

    let cu = bulk("Cu", CrystalStructure::Fcc, 3.6)?;
    assert_eq!(cu.pbc(), PeriodicBoundary::Bulk);
    assert_eq!(cu.len(), 4);

    let mut slab = surface("Cu", CrystalStructure::Fcc111, 3.6, [2, 2, 3], 8.0)?;
    let before = slab.len();
    add_adsorbate(&mut slab, &molecule("H")?, 1.8, [0.0, 0.0])?;
    assert_eq!(slab.len(), before + 1);
    assert_eq!(slab.pbc(), PeriodicBoundary::Slab);

    let repeated = repeat(&cu, [2, 2, 1])?;
    assert_eq!(repeated.len(), cu.len() * 4);

    let mut shifted = repeated.clone();
    let shift_cell = *shifted.cell().unwrap();
    shifted.positions_mut()[0] +=
        Vector3::new(1.25 * shift_cell[(0, 0)], -0.50 * shift_cell[(1, 1)], 0.0);
    wrap(&mut shifted)?;
    let reduced = shifted.cell().unwrap().try_inverse().unwrap() * shifted.positions()[0].coords;
    assert!(reduced.x >= -1.0e-12 && reduced.x < 1.0 + 1.0e-12);
    assert!(reduced.y >= -1.0e-12 && reduced.y < 1.0 + 1.0e-12);

    let mut centered = molecule("H2")?;
    center(&mut centered, Some(6.0), [true, true, true])?;
    assert_eq!(centered.pbc(), PeriodicBoundary::None);
    let cell = centered.cell().unwrap();
    assert_close(cell[(0, 0)], 12.0 * BOHR_PER_ANGSTROM, 1.0e-12);
    assert_close(cell[(1, 1)], 12.0 * BOHR_PER_ANGSTROM, 1.0e-12);
    assert_close(cell[(2, 2)], (12.0 + 0.74) * BOHR_PER_ANGSTROM, 1.0e-2);

    centered.set_cell(Matrix3::identity() * 10.0, PeriodicBoundary::Bulk);
    wrap(&mut centered)?;
    Ok(())
}
