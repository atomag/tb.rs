use crate::{Atoms, Error, Result};
use mctc::env::Real;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3, Vector3};

const BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrystalStructure {
    Sc,
    Bcc,
    Fcc,
    Diamond,
    Rocksalt,
    Rutile,
    Fcc111,
}

pub fn molecule(name: &str) -> Result<Atoms> {
    let normalized = name.trim().to_ascii_lowercase();
    let (symbols, positions_angstrom): (Vec<&str>, Vec<[Real; 3]>) = match normalized.as_str() {
        "h" => (vec!["H"], vec![[0.0, 0.0, 0.0]]),
        "h2" => (vec!["H", "H"], vec![[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]]),
        "o2" => (vec!["O", "O"], vec![[0.0, 0.0, -0.604], [0.0, 0.0, 0.604]]),
        "n2" => (vec!["N", "N"], vec![[0.0, 0.0, -0.55], [0.0, 0.0, 0.55]]),
        "co" => (vec!["C", "O"], vec![[0.0, 0.0, -0.565], [0.0, 0.0, 0.565]]),
        "co2" => (
            vec!["O", "C", "O"],
            vec![[0.0, 0.0, -1.16], [0.0, 0.0, 0.0], [0.0, 0.0, 1.16]],
        ),
        "h2o" | "water" => (
            vec!["O", "H", "H"],
            vec![
                [0.0, 0.0, 0.0],
                [0.9572, 0.0, 0.0],
                [-0.239_987_2, 0.926_627_2, 0.0],
            ],
        ),
        "nh3" => (
            vec!["N", "H", "H", "H"],
            vec![
                [0.0, 0.0, 0.116],
                [0.0, 0.939, -0.271],
                [0.813, -0.469, -0.271],
                [-0.813, -0.469, -0.271],
            ],
        ),
        "ch4" => (
            vec!["C", "H", "H", "H", "H"],
            vec![
                [0.0, 0.0, 0.0],
                [0.629, 0.629, 0.629],
                [-0.629, -0.629, 0.629],
                [-0.629, 0.629, -0.629],
                [0.629, -0.629, -0.629],
            ],
        ),
        _ => {
            return Err(Error::InvalidInput(format!(
            "unknown molecule '{name}'. Supported examples: H, H2, H2O, CO, CO2, N2, O2, NH3, CH4"
        )))
        }
    };
    atoms_from_symbols_positions_angstrom(&symbols, &positions_angstrom)
}

pub fn bulk(symbol: &str, crystal: CrystalStructure, a_angstrom: Real) -> Result<Atoms> {
    match crystal {
        CrystalStructure::Sc => conventional_bulk(symbol, a_angstrom, &[[0.0, 0.0, 0.0]]),
        CrystalStructure::Bcc => {
            conventional_bulk(symbol, a_angstrom, &[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
        }
        CrystalStructure::Fcc => conventional_bulk(
            symbol,
            a_angstrom,
            &[
                [0.0, 0.0, 0.0],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [0.5, 0.5, 0.0],
            ],
        ),
        CrystalStructure::Diamond => conventional_bulk(
            symbol,
            a_angstrom,
            &[
                [0.0, 0.0, 0.0],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [0.5, 0.5, 0.0],
                [0.25, 0.25, 0.25],
                [0.25, 0.75, 0.75],
                [0.75, 0.25, 0.75],
                [0.75, 0.75, 0.25],
            ],
        ),
        CrystalStructure::Rocksalt => rocksalt(symbol, a_angstrom),
        CrystalStructure::Rutile => rutile(symbol, a_angstrom, 0.644 * a_angstrom, 0.305),
        CrystalStructure::Fcc111 => Err(Error::InvalidInput(
            "Fcc111 is a surface helper; call surface(...) instead".to_string(),
        )),
    }
}

pub fn rutile(formula: &str, a_angstrom: Real, c_angstrom: Real, u: Real) -> Result<Atoms> {
    let species = formula_species(formula)?;
    if species.len() != 2 || species[0].1 != 1 || species[1].1 != 2 {
        return Err(Error::InvalidInput(format!(
            "rutile expects formula like TiO2, got '{formula}'"
        )));
    }
    let cell = Matrix3::new(
        a_angstrom * BOHR_PER_ANGSTROM,
        0.0,
        0.0,
        0.0,
        a_angstrom * BOHR_PER_ANGSTROM,
        0.0,
        0.0,
        0.0,
        c_angstrom * BOHR_PER_ANGSTROM,
    );
    let symbols = [
        species[0].0.as_str(),
        species[0].0.as_str(),
        species[1].0.as_str(),
        species[1].0.as_str(),
        species[1].0.as_str(),
        species[1].0.as_str(),
    ];
    let frac = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [u, u, 0.0],
        [1.0 - u, 1.0 - u, 0.0],
        [0.5 + u, 0.5 - u, 0.5],
        [0.5 - u, 0.5 + u, 0.5],
    ];
    atoms_from_symbols_frac(&symbols, &frac, cell, PeriodicBoundary::Bulk)
}

pub fn surface(
    symbol: &str,
    crystal: CrystalStructure,
    a_angstrom: Real,
    size: [usize; 3],
    vacuum_angstrom: Real,
) -> Result<Atoms> {
    match crystal {
        CrystalStructure::Fcc111 => fcc111(symbol, a_angstrom, size, vacuum_angstrom),
        _ => Err(Error::InvalidInput(format!(
            "surface helper currently supports Fcc111, got {crystal:?}"
        ))),
    }
}

pub fn add_adsorbate(
    slab: &mut Atoms,
    adsorbate: &Atoms,
    height_angstrom: Real,
    position_angstrom: [Real; 2],
) -> Result<()> {
    if slab.is_empty() || adsorbate.is_empty() {
        return Err(Error::InvalidInput(
            "add_adsorbate requires non-empty slab and adsorbate".to_string(),
        ));
    }
    let top = slab
        .positions()
        .iter()
        .map(|position| position.z)
        .fold(Real::NEG_INFINITY, Real::max);
    let ads_min_z = adsorbate
        .positions()
        .iter()
        .map(|position| position.z)
        .fold(Real::INFINITY, Real::min);
    let target_min_z = top + height_angstrom * BOHR_PER_ANGSTROM;
    let mut shifted = adsorbate.clone();
    let delta = Vector3::new(
        position_angstrom[0] * BOHR_PER_ANGSTROM - shifted.positions()[0].x,
        position_angstrom[1] * BOHR_PER_ANGSTROM - shifted.positions()[0].y,
        target_min_z - ads_min_z,
    );
    for position in shifted.positions_mut() {
        *position += delta;
    }
    slab.extend(&shifted);
    Ok(())
}

pub fn repeat(atoms: &Atoms, repetitions: [usize; 3]) -> Result<Atoms> {
    if repetitions.iter().any(|&rep| rep == 0) {
        return Err(Error::InvalidInput(
            "repeat repetitions must be positive".to_string(),
        ));
    }
    let cell = atoms
        .cell()
        .copied()
        .ok_or_else(|| Error::InvalidInput("repeat requires a cell".to_string()))?;
    let mut elements = Vec::with_capacity(atoms.len() * repetitions.iter().product::<usize>());
    let mut positions = Vec::with_capacity(elements.capacity());
    for ix in 0..repetitions[0] {
        for iy in 0..repetitions[1] {
            for iz in 0..repetitions[2] {
                let shift = cell * Vector3::new(ix as Real, iy as Real, iz as Real);
                for (element, position) in atoms
                    .structure()
                    .elements
                    .iter()
                    .zip(atoms.positions().iter())
                {
                    elements.push(*element);
                    positions.push(Point3::from(position.coords + shift));
                }
            }
        }
    }
    let mut new_cell = cell;
    for axis in 0..3 {
        for row in 0..3 {
            new_cell[(row, axis)] *= repetitions[axis] as Real;
        }
    }
    Ok(Atoms::from_structure(
        Structure::new(elements, positions)?.with_lattice(Lattice::new(new_cell), atoms.pbc()),
    ))
}

pub fn wrap(atoms: &mut Atoms) -> Result<()> {
    let cell = atoms
        .cell()
        .copied()
        .ok_or_else(|| Error::InvalidInput("wrap requires a cell".to_string()))?;
    let inverse = cell
        .try_inverse()
        .ok_or_else(|| Error::InvalidInput("wrap requires a non-singular cell".to_string()))?;
    let periodic = pbc_axes(atoms.pbc());
    for position in atoms.positions_mut() {
        let mut scaled = inverse * position.coords;
        for axis in 0..3 {
            if periodic[axis] {
                scaled[axis] -= scaled[axis].floor();
            }
        }
        *position = Point3::from(cell * scaled);
    }
    Ok(())
}

pub fn center(atoms: &mut Atoms, vacuum_angstrom: Option<Real>, axes: [bool; 3]) -> Result<()> {
    if atoms.is_empty() {
        return Ok(());
    }
    let mut min = atoms.positions()[0].coords;
    let mut max = atoms.positions()[0].coords;
    for position in atoms.positions().iter().skip(1) {
        for axis in 0..3 {
            min[axis] = min[axis].min(position[axis]);
            max[axis] = max[axis].max(position[axis]);
        }
    }
    let span = max - min;
    let vacuum = vacuum_angstrom.unwrap_or(0.0) * BOHR_PER_ANGSTROM;
    let mut cell = atoms.cell().copied().unwrap_or_else(Matrix3::identity);
    for axis in 0..3 {
        if axes[axis] {
            for row in 0..3 {
                cell[(row, axis)] = 0.0;
            }
            cell[(axis, axis)] = span[axis] + 2.0 * vacuum;
        }
    }
    let mut target_center = Vector3::zeros();
    for axis in 0..3 {
        if axes[axis] {
            target_center[axis] = 0.5 * cell[(axis, axis)];
        } else {
            target_center[axis] = 0.5 * (min[axis] + max[axis]);
        }
    }
    let current_center = 0.5 * (min + max);
    let shift = target_center - current_center;
    for position in atoms.positions_mut() {
        *position += shift;
    }
    atoms.set_cell(cell, atoms.pbc());
    Ok(())
}

fn conventional_bulk(symbol: &str, a_angstrom: Real, frac: &[[Real; 3]]) -> Result<Atoms> {
    let symbols = vec![symbol; frac.len()];
    let cell = Matrix3::identity() * a_angstrom * BOHR_PER_ANGSTROM;
    atoms_from_symbols_frac(&symbols, frac, cell, PeriodicBoundary::Bulk)
}

fn rocksalt(formula: &str, a_angstrom: Real) -> Result<Atoms> {
    let species = formula_species(formula)?;
    if species.len() != 2 || species[0].1 != 1 || species[1].1 != 1 {
        return Err(Error::InvalidInput(format!(
            "rocksalt expects formula like NaCl, got '{formula}'"
        )));
    }
    let symbols = [
        species[0].0.as_str(),
        species[0].0.as_str(),
        species[0].0.as_str(),
        species[0].0.as_str(),
        species[1].0.as_str(),
        species[1].0.as_str(),
        species[1].0.as_str(),
        species[1].0.as_str(),
    ];
    let frac = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.5, 0.5, 0.5],
    ];
    let cell = Matrix3::identity() * a_angstrom * BOHR_PER_ANGSTROM;
    atoms_from_symbols_frac(&symbols, &frac, cell, PeriodicBoundary::Bulk)
}

fn fcc111(
    symbol: &str,
    a_angstrom: Real,
    size: [usize; 3],
    vacuum_angstrom: Real,
) -> Result<Atoms> {
    if size.iter().any(|&value| value == 0) {
        return Err(Error::InvalidInput(
            "surface size entries must be positive".to_string(),
        ));
    }
    let a2 = a_angstrom / 2.0_f64.sqrt();
    let z_spacing = a_angstrom / 3.0_f64.sqrt();
    let cell = Matrix3::from_columns(&[
        Vector3::new(size[0] as Real * a2, 0.0, 0.0),
        Vector3::new(
            size[1] as Real * 0.5 * a2,
            size[1] as Real * 0.5 * 3.0_f64.sqrt() * a2,
            0.0,
        ),
        Vector3::new(
            0.0,
            0.0,
            (size[2].saturating_sub(1) as Real * z_spacing + vacuum_angstrom) * BOHR_PER_ANGSTROM,
        ),
    ]);
    let mut symbols = Vec::new();
    let mut positions = Vec::new();
    for layer in 0..size[2] {
        let offset = match layer % 3 {
            0 => [0.0, 0.0],
            1 => [1.0 / 3.0, 1.0 / 3.0],
            _ => [2.0 / 3.0, 2.0 / 3.0],
        };
        for ix in 0..size[0] {
            for iy in 0..size[1] {
                let x = (ix as Real + offset[0]) * a2 + (iy as Real + offset[1]) * 0.5 * a2;
                let y = (iy as Real + offset[1]) * 0.5 * 3.0_f64.sqrt() * a2;
                let z = layer as Real * z_spacing + 0.5 * vacuum_angstrom;
                symbols.push(symbol);
                positions.push([x, y, z]);
            }
        }
    }
    let mut atoms = atoms_from_symbols_positions_angstrom(&symbols, &positions)?;
    atoms.set_cell(cell, PeriodicBoundary::Slab);
    Ok(atoms)
}

fn atoms_from_symbols_positions_angstrom(
    symbols: &[&str],
    positions: &[[Real; 3]],
) -> Result<Atoms> {
    let bohr = positions
        .iter()
        .map(|position| {
            [
                position[0] * BOHR_PER_ANGSTROM,
                position[1] * BOHR_PER_ANGSTROM,
                position[2] * BOHR_PER_ANGSTROM,
            ]
        })
        .collect::<Vec<_>>();
    Atoms::from_symbols_positions_bohr(symbols, &bohr)
}

fn atoms_from_symbols_frac(
    symbols: &[&str],
    frac: &[[Real; 3]],
    cell: Matrix3<Real>,
    pbc: PeriodicBoundary,
) -> Result<Atoms> {
    let elements = symbols
        .iter()
        .map(|symbol| Element::from_symbol(symbol))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let positions = frac
        .iter()
        .map(|scaled| Point3::from(cell * Vector3::new(scaled[0], scaled[1], scaled[2])))
        .collect::<Vec<_>>();
    Ok(Atoms::from_structure(
        Structure::new(elements, positions)?.with_lattice(Lattice::new(cell), pbc),
    ))
}

fn pbc_axes(pbc: PeriodicBoundary) -> [bool; 3] {
    match pbc {
        PeriodicBoundary::None => [false, false, false],
        PeriodicBoundary::Chain => [true, false, false],
        PeriodicBoundary::Slab => [true, true, false],
        PeriodicBoundary::Bulk => [true, true, true],
    }
}

fn formula_species(formula: &str) -> Result<Vec<(String, usize)>> {
    let chars = formula.chars().collect::<Vec<_>>();
    let mut species = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        if !chars[index].is_ascii_uppercase() {
            return Err(Error::InvalidInput(format!("invalid formula '{formula}'")));
        }
        let mut symbol = String::new();
        symbol.push(chars[index]);
        index += 1;
        if index < chars.len() && chars[index].is_ascii_lowercase() {
            symbol.push(chars[index]);
            index += 1;
        }
        Element::from_symbol(&symbol)?;
        let mut count = 0usize;
        while index < chars.len() && chars[index].is_ascii_digit() {
            count = count * 10 + (chars[index] as u8 - b'0') as usize;
            index += 1;
        }
        species.push((symbol, count.max(1)));
    }
    Ok(species)
}
