use crate::env::{Error, Real, Result};
use nalgebra::{Matrix3, Point3, Vector3};
#[cfg(feature = "qcschema")]
use serde_json::json;
use std::f64::consts::PI;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use super::{CoordinateUnit, Element, FileType, PeriodicBoundary, Structure};

const BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;
const ANGSTROM_PER_BOHR: Real = 1.0 / BOHR_PER_ANGSTROM;

fn bohr_to_unit(value: Real, units: CoordinateUnit) -> Real {
    match units {
        CoordinateUnit::Bohr => value,
        CoordinateUnit::Angstrom => value * ANGSTROM_PER_BOHR,
    }
}

fn to_unit(point: &Point3<Real>, units: CoordinateUnit) -> Point3<Real> {
    Point3::new(
        bohr_to_unit(point.x, units),
        bohr_to_unit(point.y, units),
        bohr_to_unit(point.z, units),
    )
}

fn write_coordinate<W: io::Write>(writer: &mut W, value: Real, scientific: bool) -> Result<()> {
    if scientific {
        write!(writer, "{:>24.14e}", value).map_err(Error::from)?;
    } else {
        write!(writer, "{:>24.14}", value).map_err(Error::from)?;
    }
    Ok(())
}

fn should_use_exponential(points: &[Point3<Real>], units: CoordinateUnit) -> bool {
    points.iter().any(|point| {
        let p = to_unit(point, units);
        p.x.abs() > 1.0e5 || p.y.abs() > 1.0e5 || p.z.abs() > 1.0e5
    })
}

fn validate_optional_int(value: Real, name: &str) -> Result<i32> {
    let rounded = value.round();
    if (rounded - value).abs() > 1.0e-12 {
        return Err(Error::InvalidInput(format!(
            "{name} must be an integer, got {value}"
        )));
    }
    if !(i32::MIN as Real..=i32::MAX as Real).contains(&rounded) {
        return Err(Error::InvalidInput(format!(
            "{name} {value} is out of i32 range"
        )));
    }
    Ok(rounded as i32)
}

/// Write an XYZ molecular structure to an opened text writer.
pub fn write_xyz<W: io::Write>(
    writer: &mut W,
    structure: &Structure,
    units: CoordinateUnit,
) -> Result<()> {
    writeln!(writer, "{}", structure.natoms).map_err(Error::from)?;
    writeln!(writer, "tb.rs molecular structure").map_err(Error::from)?;

    let expo = should_use_exponential(&structure.positions, units);
    for (element, position) in structure.elements.iter().zip(structure.positions.iter()) {
        let pos = to_unit(position, units);
        write!(writer, "{:<4} ", element.symbol()).map_err(Error::from)?;
        write_coordinate(writer, pos.x, expo)?;
        write_coordinate(writer, pos.y, expo)?;
        write_coordinate(writer, pos.z, expo)?;
        writeln!(writer).map_err(Error::from)?;
    }
    Ok(())
}

/// Write a Turbomole-style coordinate block to an opened text writer.
pub fn write_turbomole<W: io::Write>(
    writer: &mut W,
    structure: &Structure,
    units: CoordinateUnit,
) -> Result<()> {
    writeln!(writer, "$coord").map_err(Error::from)?;

    let expo = should_use_exponential(&structure.positions, units);
    for (element, position) in structure.elements.iter().zip(structure.positions.iter()) {
        let pos = to_unit(position, units);
        write_coordinate(writer, pos.x, expo)?;
        write!(writer, " ").map_err(Error::from)?;
        write_coordinate(writer, pos.y, expo)?;
        write!(writer, " ").map_err(Error::from)?;
        write_coordinate(writer, pos.z, expo)?;
        writeln!(writer, "     {}", element.symbol()).map_err(Error::from)?;
    }

    writeln!(writer, "$end").map_err(Error::from)?;
    Ok(())
}

/// Write a Gaussian style structure block to an opened text writer.
pub fn write_gaussian<W: io::Write>(
    writer: &mut W,
    structure: &Structure,
    units: CoordinateUnit,
) -> Result<()> {
    let charge = validate_optional_int(structure.total_charge, "molecular charge")?;
    let multiplicity = validate_optional_int((structure.num_unpaired + 1) as Real, "multiplicity")?;

    writeln!(writer, "tb.rs structure").map_err(Error::from)?;
    writeln!(writer).map_err(Error::from)?;
    writeln!(writer, "{charge} {multiplicity}").map_err(Error::from)?;

    let expo = should_use_exponential(&structure.positions, units);
    for (element, position) in structure.elements.iter().zip(structure.positions.iter()) {
        let pos = to_unit(position, units);
        write!(writer, "{:>10}", element.atomic_number()).map_err(Error::from)?;
        write_coordinate(writer, pos.x, expo)?;
        write_coordinate(writer, pos.y, expo)?;
        write_coordinate(writer, pos.z, expo)?;
        writeln!(writer, "{:>20.12}", 0.0).map_err(Error::from)?;
    }
    Ok(())
}

fn write_pdb_field(line: &mut [u8], start: usize, width: usize, value: &str) -> Result<()> {
    if value.len() > width {
        return Err(Error::InvalidInput(format!(
            "PDB formatted value '{value}' exceeds field width"
        )));
    }
    let end = start + width;
    if end > line.len() {
        return Err(Error::InvalidInput(
            "PDB formatted line is too short for field".to_string(),
        ));
    }

    line[start..end].fill(b' ');
    let left = start + (width - value.len());
    line[left..end].copy_from_slice(&value.as_bytes());
    Ok(())
}

fn format_pdb_coord(value: Real) -> String {
    let abs = value.abs();
    if abs > 1.0e4 || (abs > 0.0 && abs < 1.0e-4) {
        format!("{:>8.3e}", value)
    } else {
        format!("{:>8.6}", value)
    }
}

/// Write a PDB structure to an opened text writer.
pub fn write_pdb<W: io::Write>(
    writer: &mut W,
    structure: &Structure,
    units: CoordinateUnit,
) -> Result<()> {
    for (idx, (element, position)) in structure
        .elements
        .iter()
        .zip(structure.positions.iter())
        .enumerate()
    {
        let pos = to_unit(position, units);
        let mut line = [b' '; 80];
        line[0..6].copy_from_slice(b"HETATM");

        let serial = format!("{}", idx + 1);
        write_pdb_field(&mut line, 6, 5, &serial)?;
        let symbol = element.symbol();
        write_pdb_field(&mut line, 12, 4, symbol)?;

        write_pdb_field(&mut line, 30, 8, &format_pdb_coord(pos.x))?;
        write_pdb_field(&mut line, 38, 8, &format_pdb_coord(pos.y))?;
        write_pdb_field(&mut line, 46, 8, &format_pdb_coord(pos.z))?;
        write_pdb_field(&mut line, 76, 2, symbol)?;

        let s =
            String::from_utf8(line.to_vec()).map_err(|err| Error::InvalidInput(err.to_string()))?;
        writeln!(writer, "{s}").map_err(Error::from)?;
    }
    Ok(())
}

fn lattice_parameters(lattice: &Matrix3<Real>) -> (Real, Real, Real, Real, Real, Real) {
    let a_vec = Vector3::new(lattice[(0, 0)], lattice[(1, 0)], lattice[(2, 0)]);
    let b_vec = Vector3::new(lattice[(0, 1)], lattice[(1, 1)], lattice[(2, 1)]);
    let c_vec = Vector3::new(lattice[(0, 2)], lattice[(1, 2)], lattice[(2, 2)]);

    let a_len = a_vec.norm();
    let b_len = b_vec.norm();
    let c_len = c_vec.norm();
    let alpha = if b_len == 0.0 || c_len == 0.0 {
        90.0
    } else {
        (b_vec.dot(&c_vec) / (b_len * c_len))
            .clamp(-1.0, 1.0)
            .acos()
            * 180.0
            / PI
    };
    let beta = if a_len == 0.0 || c_len == 0.0 {
        90.0
    } else {
        (a_vec.dot(&c_vec) / (a_len * c_len))
            .clamp(-1.0, 1.0)
            .acos()
            * 180.0
            / PI
    };
    let gamma = if a_len == 0.0 || b_len == 0.0 {
        90.0
    } else {
        (a_vec.dot(&b_vec) / (a_len * b_len))
            .clamp(-1.0, 1.0)
            .acos()
            * 180.0
            / PI
    };

    (a_len, b_len, c_len, alpha, beta, gamma)
}

/// Write CIF format structure to an opened text writer.
pub fn write_cif<W: io::Write>(
    writer: &mut W,
    structure: &Structure,
    units: CoordinateUnit,
) -> Result<()> {
    writeln!(writer, "data_tb_rs").map_err(Error::from)?;

    if let Some(lattice) = &structure.lattice {
        let lattice = to_unit_matrix(lattice.vectors, units);
        let (a, b, c, alpha, beta, gamma) = lattice_parameters(&lattice);
        writeln!(writer, "_cell_length_a {a:.10}").map_err(Error::from)?;
        writeln!(writer, "_cell_length_b {b:.10}").map_err(Error::from)?;
        writeln!(writer, "_cell_length_c {c:.10}").map_err(Error::from)?;
        writeln!(writer, "_cell_angle_alpha {alpha:.6}").map_err(Error::from)?;
        writeln!(writer, "_cell_angle_beta {beta:.6}").map_err(Error::from)?;
        writeln!(writer, "_cell_angle_gamma {gamma:.6}").map_err(Error::from)?;
    }

    writeln!(writer, "loop_").map_err(Error::from)?;
    writeln!(writer, "_atom_site_label").map_err(Error::from)?;
    writeln!(writer, "_atom_site_type_symbol").map_err(Error::from)?;
    writeln!(writer, "_atom_site_Cartn_x").map_err(Error::from)?;
    writeln!(writer, "_atom_site_Cartn_y").map_err(Error::from)?;
    writeln!(writer, "_atom_site_Cartn_z").map_err(Error::from)?;

    for (idx, (element, position)) in structure
        .elements
        .iter()
        .zip(structure.positions.iter())
        .enumerate()
    {
        let pos = to_unit(position, units);
        writeln!(
            writer,
            "C{} {} {:.10} {:.10} {:.10}",
            idx + 1,
            element.symbol(),
            pos.x,
            pos.y,
            pos.z
        )
        .map_err(Error::from)?;
    }
    Ok(())
}

fn to_unit_matrix(matrix: Matrix3<Real>, units: CoordinateUnit) -> Matrix3<Real> {
    match units {
        CoordinateUnit::Bohr => matrix,
        CoordinateUnit::Angstrom => matrix * ANGSTROM_PER_BOHR,
    }
}

/// Write VASP POSCAR format to an opened text writer.
pub fn write_poscar<W: io::Write>(
    writer: &mut W,
    structure: &Structure,
    units: CoordinateUnit,
) -> Result<()> {
    if structure.natoms == 0 {
        return Err(Error::InvalidInput(
            "Cannot write POSCAR for empty structure".to_string(),
        ));
    }

    let lattice = structure
        .lattice
        .as_ref()
        .map(|lattice| to_unit_matrix(lattice.vectors, units))
        .unwrap_or_else(|| Matrix3::zeros());
    writeln!(writer, "tb.rs").map_err(Error::from)?;
    writeln!(writer, "1.00000000000000").map_err(Error::from)?;
    for i in 0..3 {
        writeln!(
            writer,
            "{:.16} {:.16} {:.16}",
            lattice[(0, i)],
            lattice[(1, i)],
            lattice[(2, i)]
        )
        .map_err(Error::from)?;
    }

    let mut species: Vec<(Element, usize)> = Vec::new();
    for &element in &structure.elements {
        match species.last_mut() {
            Some((last, count)) if *last == element => {
                *count += 1;
            }
            _ => species.push((element, 1)),
        };
    }

    if species.is_empty() {
        return Err(Error::InvalidInput("No atoms in structure".to_string()));
    }

    for (element, _) in &species {
        write!(writer, " {}", element.symbol()).map_err(Error::from)?;
    }
    writeln!(writer).map_err(Error::from)?;
    for (_, count) in &species {
        write!(writer, " {count}").map_err(Error::from)?;
    }
    writeln!(writer).map_err(Error::from)?;

    writeln!(writer, "Cartesian").map_err(Error::from)?;
    for position in &structure.positions {
        let pos = to_unit(position, units);
        writeln!(writer, "{:.16} {:.16} {:.16}", pos.x, pos.y, pos.z).map_err(Error::from)?;
    }
    Ok(())
}

/// Write an MDL SDF/Molfile structure to an opened text writer.
pub fn write_sdf<W: io::Write>(
    writer: &mut W,
    structure: &Structure,
    units: CoordinateUnit,
) -> Result<()> {
    writeln!(writer, "tb.rs structure").map_err(Error::from)?;
    writeln!(writer, "generated by tb.rs").map_err(Error::from)?;
    writeln!(writer, "{:3}  0  0  0  0  0  0  0  0  0", structure.natoms).map_err(Error::from)?;

    for (element, position) in structure.elements.iter().zip(structure.positions.iter()) {
        let pos = to_unit(position, units);
        writeln!(
            writer,
            "{:.14} {:.14} {:.14} {:<3} 0 0 0 0 0",
            pos.x,
            pos.y,
            pos.z,
            element.symbol()
        )
        .map_err(Error::from)?;
    }

    writeln!(writer, "M  END").map_err(Error::from)?;
    writeln!(writer, "$$$$").map_err(Error::from)?;
    Ok(())
}

/// Write a QCSchema JSON document to an opened text writer.
#[cfg(feature = "qcschema")]
pub fn write_qcschema<W: io::Write>(
    writer: &mut W,
    structure: &Structure,
    units: CoordinateUnit,
) -> Result<()> {
    let symbols = structure
        .elements
        .iter()
        .map(|element| element.symbol())
        .collect::<Vec<_>>();
    let geometry = structure
        .positions
        .iter()
        .flat_map(|point| {
            let pos = to_unit(point, units);
            [pos.x, pos.y, pos.z]
        })
        .collect::<Vec<_>>();

    let mut molecule = serde_json::Map::new();
    molecule.insert("symbols".to_string(), json!(symbols));
    molecule.insert("geometry".to_string(), json!(geometry));
    molecule.insert(
        "geometry_units".to_string(),
        match units {
            CoordinateUnit::Bohr => json!("bohr"),
            CoordinateUnit::Angstrom => json!("angstrom"),
        },
    );
    if structure.total_charge != 0.0 {
        molecule.insert(
            "molecular_charge".to_string(),
            json!(validate_optional_int(
                structure.total_charge,
                "molecular charge"
            )?),
        );
    }
    let multiplicity = structure.num_unpaired.saturating_add(1);
    if multiplicity != 1 {
        molecule.insert(
            "molecular_multiplicity".to_string(),
            json!(validate_optional_int(
                multiplicity as Real,
                "molecular multiplicity"
            )?),
        );
    }

    let mut root = serde_json::Map::new();
    root.insert("schema_name".to_string(), json!("qcschema_molecule"));
    root.insert("schema_version".to_string(), json!(1));
    root.insert("molecule".to_string(), json!(molecule));

    serde_json::to_writer_pretty(writer, &root)
        .map_err(|err| Error::InvalidInput(format!("Failed to serialize QCSchema JSON: {err}")))?;
    Ok(())
}

/// Write a QCSchema JSON document to an opened text writer.
#[cfg(not(feature = "qcschema"))]
pub fn write_qcschema<W: io::Write>(
    _writer: &mut W,
    _structure: &Structure,
    _units: CoordinateUnit,
) -> Result<()> {
    Err(Error::FileFormat(
        "QCSchema support requires the 'qcschema' feature".to_string(),
    ))
}

fn write_structure_from_writer<R: io::Write>(
    writer: &mut R,
    structure: &Structure,
    format: FileType,
    units: CoordinateUnit,
) -> Result<()> {
    match format {
        FileType::Xyz => write_xyz(writer, structure, units),
        FileType::Turbomole => write_turbomole(writer, structure, units),
        FileType::Gaussian => write_gaussian(writer, structure, units),
        FileType::Pdb => write_pdb(writer, structure, units),
        FileType::Cif => write_cif(writer, structure, units),
        FileType::Poscar => write_poscar(writer, structure, units),
        FileType::Sdf => write_sdf(writer, structure, units),
        FileType::Qcschema => write_qcschema(writer, structure, units),
        FileType::Qchem => Err(Error::FileFormat(
            "Writing Q-Chem input is not implemented".to_string(),
        )),
        FileType::Auto => Err(Error::FileFormat(
            "Cannot dispatch auto file type without format".to_string(),
        )),
    }
}

fn choose_file_type(path: &Path, periodic: bool) -> Result<FileType> {
    match FileType::from_path(path) {
        Ok(file_type) => Ok(file_type),
        Err(_) if periodic => Ok(FileType::Poscar),
        Err(_) => Ok(FileType::Xyz),
    }
}

/// Write a molecular structure to an opened path.
pub fn write_structure(
    path: &Path,
    structure: &Structure,
    format: Option<FileType>,
    units: CoordinateUnit,
) -> Result<()> {
    let file_type = match format {
        Some(file_type) => file_type,
        None => choose_file_type(path, structure.periodic != PeriodicBoundary::None)?,
    };

    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    write_structure_from_writer(&mut writer, structure, file_type, units)?;
    writer.flush().map_err(Error::from)
}

/// Write a molecular structure to a text writer.
pub fn write_structure_to_writer<W: io::Write>(
    writer: &mut W,
    structure: &Structure,
    format: FileType,
    units: CoordinateUnit,
) -> Result<()> {
    write_structure_from_writer(writer, structure, format, units)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::read;
    use crate::io::Lattice;
    use nalgebra::{Matrix3, Point3};
    use std::io::Cursor;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn test_temp_dir() -> PathBuf {
        if cfg!(target_arch = "wasm32") {
            PathBuf::from("/tmp")
        } else {
            std::env::temp_dir()
        }
    }

    fn bohr_structure() -> Structure {
        Structure::new(
            vec![Element::H, Element::O, Element::C],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(0.0, 1.0, 0.0),
            ],
        )
        .unwrap()
    }

    fn assert_atoms_match(left: &Structure, right: &Structure, tol: f64) {
        assert_eq!(left.natoms, right.natoms);
        assert_eq!(left.elements.len(), right.elements.len());
        for (a, b) in left.elements.iter().zip(right.elements.iter()) {
            assert_eq!(a.atomic_number(), b.atomic_number());
        }
        for (a, b) in left.positions.iter().zip(right.positions.iter()) {
            assert!((a.x - b.x).abs() < tol);
            assert!((a.y - b.y).abs() < tol);
            assert!((a.z - b.z).abs() < tol);
        }
    }

    #[test]
    fn write_and_read_xyz() {
        let structure = bohr_structure();

        let mut buffer = Vec::new();
        write_xyz(&mut buffer, &structure, CoordinateUnit::Angstrom).unwrap();
        let parsed = read::read_xyz(Cursor::new(buffer), CoordinateUnit::Angstrom).unwrap();

        assert_atoms_match(&structure, &parsed, 1e-9);
    }

    #[test]
    fn write_and_read_turbomole() {
        let structure = bohr_structure();
        let mut buffer = Vec::new();
        write_turbomole(&mut buffer, &structure, CoordinateUnit::Angstrom).unwrap();
        let parsed = read::read_turbomole(Cursor::new(buffer), CoordinateUnit::Angstrom).unwrap();
        assert_atoms_match(&structure, &parsed, 1e-9);
    }

    #[test]
    fn write_and_read_poscar() {
        let mut structure = bohr_structure();
        let lattice = Matrix3::new(
            1.889_726_124_620_440_4,
            0.0,
            0.0,
            0.0,
            1.889_726_124_620_440_4,
            0.0,
            0.0,
            0.0,
            1.889_726_124_620_440_4,
        );
        let lattice = Lattice {
            vectors: lattice,
            reciprocal: Matrix3::identity(),
            volume: lattice.determinant().abs(),
        };
        structure = structure.with_lattice(lattice, PeriodicBoundary::Bulk);

        let mut buffer = Vec::new();
        write_poscar(&mut buffer, &structure, CoordinateUnit::Angstrom).unwrap();
        let parsed = read::read_poscar(Cursor::new(buffer), CoordinateUnit::Angstrom).unwrap();

        assert_eq!(parsed.periodic, PeriodicBoundary::Bulk);
        assert_atoms_match(&structure, &parsed, 1e-9);
    }

    #[test]
    fn write_and_read_poscar_nonorthogonal_lattice() {
        let mut structure = bohr_structure();
        let lattice = Matrix3::new(4.0, 2.0, 0.0, 0.0, 3.464_101_615_1, 0.0, 0.0, 0.0, 6.0);
        let lattice = Lattice {
            vectors: lattice,
            reciprocal: Matrix3::identity(),
            volume: lattice.determinant().abs(),
        };
        structure = structure.with_lattice(lattice, PeriodicBoundary::Bulk);

        let mut buffer = Vec::new();
        write_poscar(&mut buffer, &structure, CoordinateUnit::Bohr).unwrap();
        let parsed = read::read_poscar(Cursor::new(buffer), CoordinateUnit::Bohr).unwrap();

        assert_eq!(parsed.periodic, PeriodicBoundary::Bulk);
        assert_atoms_match(&structure, &parsed, 1e-9);
        let parsed_lattice = parsed.lattice.as_ref().unwrap();
        assert!(
            (parsed_lattice.vectors - structure.lattice.as_ref().unwrap().vectors).amax() < 1e-9
        );
    }

    #[test]
    fn write_and_read_gaussian() {
        let structure = bohr_structure();
        let mut buffer = Vec::new();
        write_gaussian(&mut buffer, &structure, CoordinateUnit::Angstrom).unwrap();
        let parsed = read::read_gaussian(Cursor::new(buffer), CoordinateUnit::Angstrom).unwrap();
        assert_atoms_match(&structure, &parsed, 1e-6);
    }

    #[cfg(feature = "qcschema")]
    #[test]
    fn write_and_read_qcschema() {
        let structure = bohr_structure();
        let mut buffer = Vec::new();
        write_qcschema(&mut buffer, &structure, CoordinateUnit::Angstrom).unwrap();
        let parsed = read::read_qcschema(Cursor::new(buffer), CoordinateUnit::Angstrom).unwrap();
        assert_atoms_match(&structure, &parsed, 1e-6);
    }

    #[test]
    fn write_and_read_pdb() {
        let structure = bohr_structure();
        let mut buffer = Vec::new();
        write_pdb(&mut buffer, &structure, CoordinateUnit::Angstrom).unwrap();
        let parsed = read::read_pdb(Cursor::new(buffer), CoordinateUnit::Angstrom).unwrap();
        assert_atoms_match(&structure, &parsed, 1e-6);
    }

    #[test]
    fn write_and_read_sdf() {
        let structure = bohr_structure();
        let mut buffer = Vec::new();
        write_sdf(&mut buffer, &structure, CoordinateUnit::Angstrom).unwrap();
        let parsed = read::read_sdf(Cursor::new(buffer), CoordinateUnit::Angstrom).unwrap();
        assert_atoms_match(&structure, &parsed, 1e-9);
    }

    #[test]
    fn write_structure_auto_fallback() {
        let structure = bohr_structure();
        let path = test_temp_dir().join(format!(
            "tb-rs-write-nameless-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|t| t.as_nanos())
                .unwrap_or_default()
        ));
        let _ = std::fs::remove_file(&path);
        write_structure(&path, &structure, None, CoordinateUnit::Angstrom).unwrap();

        let contents = std::fs::read_to_string(&path).unwrap();
        assert!(contents.starts_with("3"));
        let _ = std::fs::remove_file(&path);
    }
}
