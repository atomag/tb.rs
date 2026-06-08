use crate::{Atoms, Error, Result};
use mctc::env::Real;
use mctc::io::{
    read_cif, read_poscar, read_structure, read_xyz, write_cif, write_poscar, write_xyz,
    CoordinateUnit, Element, Lattice, PeriodicBoundary, Structure,
};
use nalgebra::{Matrix3, Point3};
use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::Path;

const BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;
const ANGSTROM_PER_BOHR: Real = 1.0 / BOHR_PER_ANGSTROM;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Xyz,
    Extxyz,
    Poscar,
    Cif,
}

pub fn read(path: impl AsRef<Path>) -> Result<Atoms> {
    Ok(Atoms::from_structure(read_structure(
        path.as_ref(),
        None,
        CoordinateUnit::Angstrom,
    )?))
}

pub fn read_with_format(path: impl AsRef<Path>, format: Format) -> Result<Atoms> {
    let file = File::open(path)?;
    read_from_reader(file, format)
}

pub fn read_from_str(text: &str, format: Format) -> Result<Atoms> {
    read_from_reader(text.as_bytes(), format)
}

pub fn read_from_reader<R: Read>(reader: R, format: Format) -> Result<Atoms> {
    let structure = match format {
        Format::Xyz => read_xyz(reader, CoordinateUnit::Angstrom)?,
        Format::Extxyz => read_extxyz(reader)?,
        Format::Poscar => read_poscar(reader, CoordinateUnit::Angstrom)?,
        Format::Cif => read_cif(reader, CoordinateUnit::Angstrom)?,
    };
    Ok(Atoms::from_structure(structure))
}

pub fn write(path: impl AsRef<Path>, atoms: &Atoms, format: Format) -> Result<()> {
    let mut file = File::create(path)?;
    write_to_writer(&mut file, atoms, format)
}

pub fn write_to_string(atoms: &Atoms, format: Format) -> Result<String> {
    let mut bytes = Vec::new();
    write_to_writer(&mut bytes, atoms, format)?;
    String::from_utf8(bytes).map_err(|err| Error::InvalidInput(err.to_string()))
}

pub fn write_to_writer<W: Write>(writer: &mut W, atoms: &Atoms, format: Format) -> Result<()> {
    match format {
        Format::Xyz => write_xyz(writer, atoms.structure(), CoordinateUnit::Angstrom)?,
        Format::Extxyz => write_extxyz(writer, atoms)?,
        Format::Poscar => write_poscar(writer, atoms.structure(), CoordinateUnit::Angstrom)?,
        Format::Cif => write_cif(writer, atoms.structure(), CoordinateUnit::Angstrom)?,
    }
    Ok(())
}

fn read_extxyz<R: Read>(reader: R) -> Result<Structure> {
    let mut text = String::new();
    BufReader::new(reader).read_to_string(&mut text)?;
    let mut lines = text.lines();
    let natoms = lines
        .next()
        .ok_or_else(|| Error::InvalidInput("extxyz input is missing atom count".to_string()))?
        .trim()
        .parse::<usize>()
        .map_err(|err| Error::InvalidInput(format!("invalid extxyz atom count: {err}")))?;
    let comment = lines
        .next()
        .ok_or_else(|| Error::InvalidInput("extxyz input is missing comment line".to_string()))?;

    let lattice = parse_quoted_values(comment, "Lattice")?
        .map(|values| {
            if values.len() != 9 {
                return Err(Error::InvalidInput(format!(
                    "extxyz Lattice requires 9 values, got {}",
                    values.len()
                )));
            }
            Ok(Matrix3::new(
                values[0], values[3], values[6], values[1], values[4], values[7], values[2],
                values[5], values[8],
            ) * BOHR_PER_ANGSTROM)
        })
        .transpose()?;
    let pbc = parse_pbc(comment)?.unwrap_or_else(|| {
        if lattice.is_some() {
            PeriodicBoundary::Bulk
        } else {
            PeriodicBoundary::None
        }
    });

    let mut elements = Vec::with_capacity(natoms);
    let mut positions = Vec::with_capacity(natoms);
    for line_no in 0..natoms {
        let line = lines.next().ok_or_else(|| {
            Error::InvalidInput(format!(
                "extxyz ended after {line_no} atoms, expected {natoms}"
            ))
        })?;
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if fields.len() < 4 {
            return Err(Error::InvalidInput(format!(
                "extxyz atom line {} requires symbol and 3 coordinates",
                line_no + 1
            )));
        }
        elements.push(Element::from_symbol(fields[0])?);
        let x = parse_real(fields[1], "extxyz x coordinate")?;
        let y = parse_real(fields[2], "extxyz y coordinate")?;
        let z = parse_real(fields[3], "extxyz z coordinate")?;
        positions.push(Point3::new(
            x * BOHR_PER_ANGSTROM,
            y * BOHR_PER_ANGSTROM,
            z * BOHR_PER_ANGSTROM,
        ));
    }

    let structure = Structure::new(elements, positions)?;
    Ok(match lattice {
        Some(cell) => structure.with_lattice(Lattice::new(cell), pbc),
        None => structure,
    })
}

fn write_extxyz<W: Write>(writer: &mut W, atoms: &Atoms) -> Result<()> {
    writeln!(writer, "{}", atoms.len())?;
    let mut comment = String::from("Properties=species:S:1:pos:R:3");
    if let Some(cell) = atoms.cell() {
        let values = [
            cell[(0, 0)] * ANGSTROM_PER_BOHR,
            cell[(1, 0)] * ANGSTROM_PER_BOHR,
            cell[(2, 0)] * ANGSTROM_PER_BOHR,
            cell[(0, 1)] * ANGSTROM_PER_BOHR,
            cell[(1, 1)] * ANGSTROM_PER_BOHR,
            cell[(2, 1)] * ANGSTROM_PER_BOHR,
            cell[(0, 2)] * ANGSTROM_PER_BOHR,
            cell[(1, 2)] * ANGSTROM_PER_BOHR,
            cell[(2, 2)] * ANGSTROM_PER_BOHR,
        ];
        comment = format!(
            "Lattice=\"{}\" {comment} pbc=\"{}\"",
            values
                .iter()
                .map(|value| format!("{value:.16}"))
                .collect::<Vec<_>>()
                .join(" "),
            pbc_string(atoms.pbc())
        );
    }
    writeln!(writer, "{comment}")?;
    for (symbol, position) in atoms.symbols().iter().zip(atoms.positions().iter()) {
        writeln!(
            writer,
            "{symbol} {:.16} {:.16} {:.16}",
            position.x * ANGSTROM_PER_BOHR,
            position.y * ANGSTROM_PER_BOHR,
            position.z * ANGSTROM_PER_BOHR
        )?;
    }
    Ok(())
}

fn parse_quoted_values(comment: &str, key: &str) -> Result<Option<Vec<Real>>> {
    let Some(raw) = parse_quoted(comment, key) else {
        return Ok(None);
    };
    raw.split_whitespace()
        .map(|token| parse_real(token, key))
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

fn parse_pbc(comment: &str) -> Result<Option<PeriodicBoundary>> {
    let Some(raw) = parse_quoted(comment, "pbc") else {
        return Ok(None);
    };
    let flags = raw
        .split_whitespace()
        .map(|token| match token {
            "T" | "True" | "true" | "1" => Ok(true),
            "F" | "False" | "false" | "0" => Ok(false),
            _ => Err(Error::InvalidInput(format!(
                "invalid extxyz pbc token: {token}"
            ))),
        })
        .collect::<Result<Vec<_>>>()?;
    if flags.len() != 3 {
        return Err(Error::InvalidInput(format!(
            "extxyz pbc requires 3 flags, got {}",
            flags.len()
        )));
    }
    Ok(Some(pbc_from_flags([flags[0], flags[1], flags[2]])))
}

fn parse_quoted<'a>(comment: &'a str, key: &str) -> Option<&'a str> {
    let pattern = format!("{key}=\"");
    let start = comment.find(&pattern)? + pattern.len();
    let rest = &comment[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn parse_real(token: &str, context: &str) -> Result<Real> {
    token
        .parse::<Real>()
        .map_err(|err| Error::InvalidInput(format!("{context}: {err}")))
}

fn pbc_from_flags(flags: [bool; 3]) -> PeriodicBoundary {
    match flags {
        [true, true, true] => PeriodicBoundary::Bulk,
        [true, true, false] => PeriodicBoundary::Slab,
        [true, false, false] => PeriodicBoundary::Chain,
        [false, false, false] => PeriodicBoundary::None,
        [true, false, true] | [false, true, true] => PeriodicBoundary::Slab,
        [false, true, false] | [false, false, true] => PeriodicBoundary::Chain,
    }
}

fn pbc_string(pbc: PeriodicBoundary) -> &'static str {
    match pbc {
        PeriodicBoundary::None => "F F F",
        PeriodicBoundary::Chain => "T F F",
        PeriodicBoundary::Slab => "T T F",
        PeriodicBoundary::Bulk => "T T T",
    }
}
