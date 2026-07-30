use std::fs;
use std::io::{self, BufRead, BufReader, Cursor};
use std::path::Path;

use crate::env::{Error, Real, Result};
use crate::io::{Element, FileType, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3, Vector3};
#[cfg(feature = "qcschema")]
use serde_json::Value;

// Match mctc-lib's `aatoau = 1.0_wp / autoaa` conversion used by tblite.
const BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;

/// Supported coordinate units for structure readers.
#[derive(Clone, Copy)]
pub enum CoordinateUnit {
    /// Input coordinates are in Bohr.
    Bohr,
    /// Input coordinates are in Angstrom.
    Angstrom,
}

impl CoordinateUnit {
    /// Convert a coordinate value to the internal Bohr unit.
    fn to_bohr(self, value: Real) -> Real {
        match self {
            Self::Bohr => value,
            Self::Angstrom => value * BOHR_PER_ANGSTROM,
        }
    }
}

fn matrix_to_bohr(units: CoordinateUnit, matrix: Matrix3<Real>) -> Matrix3<Real> {
    match units {
        CoordinateUnit::Bohr => matrix,
        CoordinateUnit::Angstrom => matrix * BOHR_PER_ANGSTROM,
    }
}

impl Default for CoordinateUnit {
    fn default() -> Self {
        Self::Angstrom
    }
}

fn parse_f64(token: &str, context: &str) -> Result<Real> {
    token
        .parse::<Real>()
        .map_err(|err| Error::InvalidInput(format!("{context}: {err}")))
}

/// Parse a single element token as either atomic number or element symbol.
fn parse_element(token: &str) -> Result<Element> {
    if token.chars().all(|ch| ch.is_ascii_digit()) {
        let z = token.parse::<u8>().map_err(|err| {
            Error::InvalidInput(format!("Invalid atomic number '{}': {}", token, err))
        })?;
        Element::from_atomic_number(z)
    } else {
        Element::from_symbol(token)
    }
}

fn point3_from_fields(fields: &[&str], line_no: usize) -> Result<Point3<Real>> {
    if fields.len() < 3 {
        return Err(Error::InvalidInput(format!(
            "Expected 3 coordinate fields on atom line {line_no}, got {}",
            fields.len()
        )));
    }
    let x = parse_f64(
        fields[0],
        &format!("Invalid x coordinate on atom {line_no}"),
    )?;
    let y = parse_f64(
        fields[1],
        &format!("Invalid y coordinate on atom {line_no}"),
    )?;
    let z = parse_f64(
        fields[2],
        &format!("Invalid z coordinate on atom {line_no}"),
    )?;
    Ok(Point3::new(x, y, z))
}

fn read_points(
    elements: Vec<Element>,
    positions: Vec<Point3<Real>>,
    units: CoordinateUnit,
) -> Result<Structure> {
    let mut converted = positions;
    for p in converted.iter_mut() {
        p.x = units.to_bohr(p.x);
        p.y = units.to_bohr(p.y);
        p.z = units.to_bohr(p.z);
    }
    Structure::new(elements, converted)
}

/// Read a structure from an opened text reader using XYZ format.
pub fn read_xyz<R: io::Read>(reader: R, units: CoordinateUnit) -> Result<Structure> {
    let mut lines = BufReader::new(reader).lines();

    let nat_line = lines
        .next()
        .ok_or_else(|| Error::InvalidInput("XYZ input is missing atom count".to_string()))?
        .map_err(Error::from)?;
    let nat: usize = nat_line
        .split_whitespace()
        .next()
        .ok_or_else(|| Error::InvalidInput("XYZ atom count line is empty".to_string()))?
        .parse::<usize>()
        .map_err(|err| Error::InvalidInput(format!("Invalid XYZ atom count: {err}")))?;

    // XYZ comment line is optional and currently ignored.
    let _comment = lines.next();

    let mut elements = Vec::with_capacity(nat);
    let mut positions = Vec::with_capacity(nat);

    for idx in 0..nat {
        let line = lines
            .next()
            .ok_or_else(|| Error::InvalidInput(format!("XYZ atom line missing for index {idx}")))?
            .map_err(Error::from)?;
        let parts: Vec<_> = line.split_whitespace().collect();

        if parts.len() < 4 {
            return Err(Error::InvalidInput(format!(
                "XYZ atom line {idx} has {0} fields, expected at least 4",
                parts.len()
            )));
        }

        let element = parse_element(parts[0])?;
        let x = parse_f64(parts[1], &format!("Invalid x coordinate on atom {idx}"))?;
        let y = parse_f64(parts[2], &format!("Invalid y coordinate on atom {idx}"))?;
        let z = parse_f64(parts[3], &format!("Invalid z coordinate on atom {idx}"))?;

        elements.push(element);
        positions.push(Point3::new(x, y, z));
    }

    read_points(elements, positions, units)
}

/// Read a structure from an opened text reader using Turbomole-style coord format.
pub fn read_turbomole<R: io::Read>(reader: R, units: CoordinateUnit) -> Result<Structure> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        Coord,
        Lattice,
    }

    let mut section = Section::None;
    let mut elements = Vec::new();
    let mut positions = Vec::new();
    let mut lattice_rows: Vec<[Real; 3]> = Vec::new();
    let mut periodic = PeriodicBoundary::None;

    for line in BufReader::new(reader).lines() {
        let line = line.map_err(Error::from)?;
        let trimmed = line.trim();

        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        if trimmed.starts_with('$') {
            let mut parts = trimmed.split_whitespace();
            let kw = parts.next().unwrap_or("").to_ascii_lowercase();
            match kw.as_str() {
                "$coord" => section = Section::Coord,
                "$lattice" => section = Section::Lattice,
                "$periodic" => {
                    section = Section::None;
                    let dim = parts
                        .next()
                        .ok_or_else(|| {
                            Error::InvalidInput(
                                "Turbomole $periodic block is missing periodicity".to_string(),
                            )
                        })?
                        .parse::<usize>()
                        .map_err(|err| {
                            Error::InvalidInput(format!("Invalid Turbomole $periodic value: {err}"))
                        })?;
                    periodic = match dim {
                        0 => PeriodicBoundary::None,
                        1 => PeriodicBoundary::Chain,
                        2 => PeriodicBoundary::Slab,
                        3 => PeriodicBoundary::Bulk,
                        _ => {
                            return Err(Error::InvalidInput(format!(
                                "Invalid Turbomole $periodic dimension {dim}"
                            )))
                        }
                    };
                }
                "$end" => break,
                _ => section = Section::None,
            }
            continue;
        }

        match section {
            Section::None => continue,
            Section::Coord => {
                let parts: Vec<_> = trimmed.split_whitespace().collect();
                if parts.len() < 4 {
                    return Err(Error::InvalidInput(format!(
                        "Turbomole coord line has too few fields: '{trimmed}'"
                    )));
                }

                let x = parse_f64(parts[0], "Invalid x coordinate in coord file")?;
                let y = parse_f64(parts[1], "Invalid y coordinate in coord file")?;
                let z = parse_f64(parts[2], "Invalid z coordinate in coord file")?;
                let element = parse_element(parts[3])?;

                elements.push(element);
                positions.push(Point3::new(x, y, z));
            }
            Section::Lattice => {
                if lattice_rows.len() >= 3 {
                    return Err(Error::InvalidInput(format!(
                        "Turbomole lattice has more than 3 rows before '{trimmed}'"
                    )));
                }
                let parts: Vec<_> = trimmed.split_whitespace().collect();
                if parts.len() < 3 {
                    return Err(Error::InvalidInput(format!(
                        "Turbomole lattice line has too few fields: '{trimmed}'"
                    )));
                }
                lattice_rows.push([
                    parse_f64(parts[0], "Invalid x component in Turbomole lattice")?,
                    parse_f64(parts[1], "Invalid y component in Turbomole lattice")?,
                    parse_f64(parts[2], "Invalid z component in Turbomole lattice")?,
                ]);
            }
        }
    }

    if elements.is_empty() {
        return Err(Error::InvalidInput(
            "Turbomole input contains no coordinates in $coord block".to_string(),
        ));
    }

    if periodic != PeriodicBoundary::None && lattice_rows.is_empty() {
        return Err(Error::InvalidInput(
            "Turbomole periodic input is missing $lattice block".to_string(),
        ));
    }
    if !lattice_rows.is_empty() && lattice_rows.len() != 3 {
        return Err(Error::InvalidInput(format!(
            "Turbomole lattice has {} rows, expected 3",
            lattice_rows.len()
        )));
    }

    let structure = read_points(elements, positions, units)?;
    if lattice_rows.is_empty() {
        return Ok(structure);
    }

    let lattice = Matrix3::new(
        lattice_rows[0][0],
        lattice_rows[1][0],
        lattice_rows[2][0],
        lattice_rows[0][1],
        lattice_rows[1][1],
        lattice_rows[2][1],
        lattice_rows[0][2],
        lattice_rows[1][2],
        lattice_rows[2][2],
    );
    Ok(structure.with_lattice(
        Lattice::new(matrix_to_bohr(units, lattice)),
        if periodic == PeriodicBoundary::None {
            PeriodicBoundary::Bulk
        } else {
            periodic
        },
    ))
}

/// Read a structure from an opened text reader using Gaussian input format.
pub fn read_gaussian<R: io::Read>(reader: R, units: CoordinateUnit) -> Result<Structure> {
    let lines: Vec<_> = BufReader::new(reader)
        .lines()
        .collect::<std::result::Result<_, _>>()
        .map_err(Error::from)?;

    let mut idx = 0;

    while idx < lines.len() {
        let line = lines[idx].trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with('%') {
            idx += 1;
            continue;
        }
        break;
    }

    if idx >= lines.len() {
        return Err(Error::InvalidInput("Gaussian input is empty".to_string()));
    }

    // Title line
    idx += 1;

    while idx < lines.len() && lines[idx].trim().is_empty() {
        idx += 1;
    }

    if idx >= lines.len() {
        return Err(Error::InvalidInput(
            "Gaussian input missing charge/multiplicity line".to_string(),
        ));
    }

    let charge_line = lines[idx].split_whitespace().collect::<Vec<_>>();
    if charge_line.len() < 2 {
        return Err(Error::InvalidInput(format!(
            "Gaussian charge/multiplicity line is invalid: '{}'",
            lines[idx]
        )));
    }
    charge_line[0]
        .parse::<i32>()
        .map_err(|err| Error::InvalidInput(format!("Invalid Gaussian charge: {err}")))?;
    charge_line[1]
        .parse::<i32>()
        .map_err(|err| Error::InvalidInput(format!("Invalid Gaussian multiplicity: {err}")))?;

    idx += 1;

    let mut elements = Vec::new();
    let mut positions = Vec::new();

    while idx < lines.len() {
        let line = lines[idx].trim();
        idx += 1;

        if line.is_empty() {
            if !elements.is_empty() {
                break;
            }
            continue;
        }

        let lower = line.to_ascii_lowercase();
        if lower == "variables" || lower == "blank" || lower.starts_with("--") {
            if !elements.is_empty() {
                break;
            }
            continue;
        }

        let parts: Vec<_> = line.split_whitespace().collect();
        if parts.len() < 4 {
            if !elements.is_empty() {
                break;
            }
            continue;
        }

        let maybe_element = parse_element(parts[0]);
        if maybe_element.is_err() {
            if !elements.is_empty() {
                break;
            }
            continue;
        }
        let element = maybe_element?;

        let pos = point3_from_fields(&parts[1..4], elements.len())?;
        elements.push(element);
        positions.push(pos);
    }

    if elements.is_empty() {
        return Err(Error::InvalidInput(
            "Gaussian input contains no atom coordinates".to_string(),
        ));
    }

    read_points(elements, positions, units)
}

fn pdb_field(line: &str, start: usize, end: usize) -> Option<&str> {
    let bytes = line.as_bytes();
    if bytes.len() <= start {
        return None;
    }
    let stop = end.min(bytes.len());
    Some(
        std::str::from_utf8(&bytes[start..stop])
            .unwrap_or("")
            .trim(),
    )
}

fn normalize_pdb_symbol(raw: &str) -> String {
    let token = raw.trim().trim_matches('"').trim_matches('\'');
    let token = token.trim_start_matches('0');
    let token = token.trim_start_matches(|c: char| c.is_ascii_digit());
    let token = token.trim_end_matches(|c: char| c.is_ascii_digit());

    if token.len() <= 1 {
        token.to_ascii_uppercase()
    } else {
        let mut chars = token.chars();
        let first = chars
            .next()
            .map(|ch| ch.to_ascii_uppercase())
            .unwrap_or('C');
        format!("{first}{}", chars.as_str().to_ascii_lowercase())
    }
}

/// Read a structure from an opened text reader using PDB format.
pub fn read_pdb<R: io::Read>(reader: R, units: CoordinateUnit) -> Result<Structure> {
    let mut elements = Vec::new();
    let mut positions = Vec::new();

    for line in BufReader::new(reader).lines() {
        let line = line.map_err(Error::from)?;
        let trimmed = line.trim_start();
        if trimmed.is_empty() {
            continue;
        }
        if !(trimmed.starts_with("ATOM") || trimmed.starts_with("HETATM")) {
            continue;
        }

        let x = pdb_field(&line, 30, 38).unwrap_or("");
        let y = pdb_field(&line, 38, 46).unwrap_or("");
        let z = pdb_field(&line, 46, 54).unwrap_or("");
        if x.is_empty() || y.is_empty() || z.is_empty() {
            return Err(Error::InvalidInput(format!(
                "PDB atom line missing coordinates: '{}'",
                line
            )));
        }

        let mut symbol = pdb_field(&line, 76, 78).unwrap_or("").to_string();
        if symbol.is_empty() {
            symbol = pdb_field(&line, 12, 16).unwrap_or("").to_string();
        }
        if symbol.is_empty() {
            return Err(Error::InvalidInput(format!(
                "PDB atom line missing element symbol: '{}'",
                line
            )));
        }

        let element = parse_element(&normalize_pdb_symbol(&symbol))?;
        let pos = point3_from_fields(&[x, y, z], elements.len())?;

        elements.push(element);
        positions.push(pos);
    }

    if elements.is_empty() {
        return Err(Error::InvalidInput(
            "PDB input contains no ATOM/HETATM coordinates".to_string(),
        ));
    }

    read_points(elements, positions, units)
}

fn parse_fractional_to_cartesian(
    frac: &Point3<Real>,
    a: &nalgebra::Vector3<Real>,
    b: &nalgebra::Vector3<Real>,
    c: &nalgebra::Vector3<Real>,
) -> Point3<Real> {
    let x = a.x * frac.x + b.x * frac.y + c.x * frac.z;
    let y = a.y * frac.x + b.y * frac.y + c.y * frac.z;
    let z = a.z * frac.x + b.z * frac.y + c.z * frac.z;
    Point3::new(x, y, z)
}

fn build_cif_cell(vectors: (&Real, &Real, &Real, &Real, &Real, &Real)) -> Matrix3<Real> {
    let (a, b, c, alpha_deg, beta_deg, gamma_deg) = vectors;
    let alpha = alpha_deg.to_radians();
    let beta = beta_deg.to_radians();
    let gamma = gamma_deg.to_radians();

    let ca = alpha.cos();
    let cb = beta.cos();
    let cg = gamma.cos();
    let sg = gamma.sin();

    let v1 = nalgebra::Vector3::new(*a, 0.0, 0.0);
    let v2 = nalgebra::Vector3::new(*b * cg, *b * sg, 0.0);
    let v3x = *c * cb;
    let v3y = *c * (ca - cb * cg) / sg;
    let v3z = *c
        * (1.0 + 2.0 * ca * cb * cg - ca * ca - cb * cb - cg * cg)
            .abs()
            .sqrt()
        / sg;
    let v3 = nalgebra::Vector3::new(v3x, v3y, v3z);

    Matrix3::new(
        v1.x, v2.x, v3.x, //
        v1.y, v2.y, v3.y, //
        v1.z, v2.z, v3.z,
    )
}

fn parse_line_tags(line: &str) -> Vec<String> {
    line.split_whitespace()
        .map(|s| s.to_ascii_lowercase())
        .collect()
}

fn clean_cif_token(token: &str) -> &str {
    token.trim_matches('"').trim_matches('\'')
}

/// Read a structure from an opened text reader using CIF format.
pub fn read_cif<R: io::Read>(reader: R, units: CoordinateUnit) -> Result<Structure> {
    let lines: Vec<String> = BufReader::new(reader)
        .lines()
        .collect::<std::result::Result<_, _>>()
        .map_err(Error::from)?;

    let mut a_len = None;
    let mut b_len = None;
    let mut c_len = None;
    let mut alpha = None;
    let mut beta = None;
    let mut gamma = None;
    let mut tags: Vec<String> = Vec::new();
    let mut in_loop = false;
    let mut atom_loop_started = false;
    let mut elements = Vec::new();
    let mut positions = Vec::new();
    let mut fractional = false;
    let mut lat_vec = None;

    for raw in lines {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        if trimmed.starts_with("_cell_length_a") {
            let mut parts = trimmed.split_whitespace();
            let _ = parts.next();
            if let Some(v) = parts.next() {
                a_len = Some(parse_f64(v, "Invalid _cell_length_a")?);
            }
            continue;
        }
        if trimmed.starts_with("_cell_length_b") {
            let mut parts = trimmed.split_whitespace();
            let _ = parts.next();
            if let Some(v) = parts.next() {
                b_len = Some(parse_f64(v, "Invalid _cell_length_b")?);
            }
            continue;
        }
        if trimmed.starts_with("_cell_length_c") {
            let mut parts = trimmed.split_whitespace();
            let _ = parts.next();
            if let Some(v) = parts.next() {
                c_len = Some(parse_f64(v, "Invalid _cell_length_c")?);
            }
            continue;
        }
        if trimmed.starts_with("_cell_angle_alpha") {
            let mut parts = trimmed.split_whitespace();
            let _ = parts.next();
            if let Some(v) = parts.next() {
                alpha = Some(parse_f64(v, "Invalid _cell_angle_alpha")?);
            }
            continue;
        }
        if trimmed.starts_with("_cell_angle_beta") {
            let mut parts = trimmed.split_whitespace();
            let _ = parts.next();
            if let Some(v) = parts.next() {
                beta = Some(parse_f64(v, "Invalid _cell_angle_beta")?);
            }
            continue;
        }
        if trimmed.starts_with("_cell_angle_gamma") {
            let mut parts = trimmed.split_whitespace();
            let _ = parts.next();
            if let Some(v) = parts.next() {
                gamma = Some(parse_f64(v, "Invalid _cell_angle_gamma")?);
            }
            continue;
        }

        if trimmed.eq_ignore_ascii_case("loop_") {
            in_loop = true;
            tags.clear();
            continue;
        }

        if !in_loop {
            continue;
        }

        if trimmed.starts_with('_') {
            tags.push(trimmed.to_ascii_lowercase());
            continue;
        }

        if trimmed.starts_with("data_") || trimmed.starts_with("stop_") {
            in_loop = false;
            continue;
        }

        if tags.is_empty() {
            continue;
        }

        let type_idx = tags.iter().position(|tag| tag == "_atom_site_type_symbol");
        let label_idx = tags.iter().position(|tag| tag == "_atom_site_label");
        let cart_x_idx = tags.iter().position(|tag| {
            tag == "_atom_site_Cartn_x" || tag == "_atom_site_cartn_x" || tag == "_atom_site.x"
        });
        let cart_y_idx = tags.iter().position(|tag| {
            tag == "_atom_site_Cartn_y" || tag == "_atom_site_cartn_y" || tag == "_atom_site.y"
        });
        let cart_z_idx = tags.iter().position(|tag| {
            tag == "_atom_site_Cartn_z" || tag == "_atom_site_cartn_z" || tag == "_atom_site.z"
        });
        let frac_x_idx = tags.iter().position(|tag| tag == "_atom_site_fract_x");
        let frac_y_idx = tags.iter().position(|tag| tag == "_atom_site_fract_y");
        let frac_z_idx = tags.iter().position(|tag| tag == "_atom_site_fract_z");

        let has_cart = cart_x_idx.is_some() && cart_y_idx.is_some() && cart_z_idx.is_some();
        let has_frac = frac_x_idx.is_some() && frac_y_idx.is_some() && frac_z_idx.is_some();
        if type_idx.is_none() && label_idx.is_none() || !(has_cart || has_frac) {
            in_loop = false;
            continue;
        }

        let fields = parse_line_tags(trimmed);
        if fields.len() != tags.len() {
            continue;
        }

        atom_loop_started = true;
        let raw_symbol = if let Some(idx) = type_idx {
            clean_cif_token(&fields[idx])
        } else {
            clean_cif_token(&fields[label_idx.expect("atom label loop has no label index")])
        };

        let element = if let Some(rest) = raw_symbol.split('.').last() {
            parse_element(rest)?
        } else {
            parse_element(raw_symbol)?
        };

        let idx_x = if has_cart {
            cart_x_idx.unwrap()
        } else {
            frac_x_idx.unwrap()
        };
        let idx_y = if has_cart {
            cart_y_idx.unwrap()
        } else {
            frac_y_idx.unwrap()
        };
        let idx_z = if has_cart {
            cart_z_idx.unwrap()
        } else {
            frac_z_idx.unwrap()
        };
        let coords = point3_from_fields(
            &[&fields[idx_x], &fields[idx_y], &fields[idx_z]],
            elements.len(),
        )?;

        elements.push(element);
        positions.push(coords);
        if !has_cart {
            fractional = true;
        }
        if fractional && lat_vec.is_none() {
            if a_len.is_none() || b_len.is_none() || c_len.is_none() {
                return Err(Error::InvalidInput(
                    "CIF uses fractional coordinates without cell lengths".to_string(),
                ));
            }
            let angles = (
                alpha.unwrap_or(90.0),
                beta.unwrap_or(90.0),
                gamma.unwrap_or(90.0),
            );
            lat_vec = Some(build_cif_cell((
                a_len.as_ref().unwrap(),
                b_len.as_ref().unwrap(),
                c_len.as_ref().unwrap(),
                &angles.0,
                &angles.1,
                &angles.2,
            )));
        }
    }

    if !atom_loop_started {
        return Err(Error::InvalidInput(
            "CIF input contains no atom block in a recognized _atom_site loop".to_string(),
        ));
    }

    if fractional && lat_vec.is_none() {
        return Err(Error::InvalidInput(
            "CIF fractional coordinates require unit cell lengths/angles".to_string(),
        ));
    }

    let mut converted = positions;
    if fractional {
        let lattice = lat_vec.expect("fractional CIF must have lattice vectors");
        let a = nalgebra::Vector3::new(lattice[(0, 0)], lattice[(0, 1)], lattice[(0, 2)]);
        let b = nalgebra::Vector3::new(lattice[(1, 0)], lattice[(1, 1)], lattice[(1, 2)]);
        let c = nalgebra::Vector3::new(lattice[(2, 0)], lattice[(2, 1)], lattice[(2, 2)]);
        for point in &mut converted {
            *point = parse_fractional_to_cartesian(point, &a, &b, &c);
        }
    }

    let mut structure = read_points(elements, converted, units)?;
    if let Some(matrix) = lat_vec {
        let lattice = Lattice::new(matrix_to_bohr(units, matrix));
        structure = structure.with_lattice(lattice, PeriodicBoundary::Bulk);
    }
    Ok(structure)
}

/// Read a structure from an opened text reader using VASP POSCAR format.
pub fn read_poscar<R: io::Read>(reader: R, units: CoordinateUnit) -> Result<Structure> {
    let lines = BufReader::new(reader)
        .lines()
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(Error::from)?;

    if lines.len() < 8 {
        return Err(Error::InvalidInput(
            "POSCAR input is too short for a valid structure".to_string(),
        ));
    }

    let mut line_idx = 1usize;
    while line_idx < lines.len() && lines[line_idx].trim().is_empty() {
        line_idx += 1;
    }
    if line_idx >= lines.len() {
        return Err(Error::InvalidInput(
            "POSCAR input is missing scale line".to_string(),
        ));
    }

    let scale = parse_f64(
        lines[line_idx].trim(),
        "Invalid scale factor in POSCAR line 3",
    )?;
    if scale <= 0.0 {
        return Err(Error::InvalidInput(
            "POSCAR scale factor must be positive".to_string(),
        ));
    }
    line_idx += 1;

    let mut vectors = Vec::with_capacity(3);
    for axis in 0..3 {
        let parts: Vec<_> = lines[line_idx].split_whitespace().collect();
        if parts.len() < 3 {
            return Err(Error::InvalidInput(format!(
                "POSCAR lattice line {axis} has {0} fields, expected 3",
                parts.len()
            )));
        }
        let x = parse_f64(parts[0], &format!("Invalid POSCAR lattice a{axis} x"))?;
        let y = parse_f64(parts[1], &format!("Invalid POSCAR lattice a{axis} y"))?;
        let z = parse_f64(parts[2], &format!("Invalid POSCAR lattice a{axis} z"))?;
        vectors.push(Point3::new(x * scale, y * scale, z * scale));
        line_idx += 1;
    }

    while line_idx < lines.len() && lines[line_idx].trim().is_empty() {
        line_idx += 1;
    }
    if line_idx >= lines.len() {
        return Err(Error::InvalidInput(
            "POSCAR missing atom count line".to_string(),
        ));
    }

    let mut counts: Vec<usize> = Vec::new();
    let mut atom_symbols: Vec<Element> = Vec::new();
    let mut values: Vec<_> = lines[line_idx].split_whitespace().map(str::trim).collect();
    if values.iter().all(|v| v.parse::<usize>().is_ok()) {
        counts.extend(
            values
                .iter()
                .map(|v| {
                    v.parse::<usize>().map_err(|err| {
                        Error::InvalidInput(format!("Invalid POSCAR atom count '{v}': {err}"))
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        );
        line_idx += 1;
    } else {
        atom_symbols.extend(
            values
                .iter()
                .map(|sym| {
                    parse_element(sym).map_err(|err| {
                        Error::InvalidInput(format!("Invalid POSCAR element '{sym}': {err}"))
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        );
        line_idx += 1;
        while line_idx < lines.len() && lines[line_idx].trim().is_empty() {
            line_idx += 1;
        }
        if line_idx >= lines.len() {
            return Err(Error::InvalidInput(
                "POSCAR missing atom count line after symbols line".to_string(),
            ));
        }
        values = lines[line_idx].split_whitespace().map(str::trim).collect();
        if !values.iter().all(|v| v.parse::<usize>().is_ok()) {
            return Err(Error::InvalidInput(
                "POSCAR atom count line is invalid".to_string(),
            ));
        }
        counts.extend(
            values
                .iter()
                .map(|v| {
                    v.parse::<usize>().map_err(|err| {
                        Error::InvalidInput(format!("Invalid POSCAR atom count '{v}': {err}"))
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        );
        line_idx += 1;
    }

    let natoms: usize = counts.iter().sum();
    if natoms == 0 {
        return Err(Error::InvalidInput("POSCAR atom count is zero".to_string()));
    }

    if line_idx < lines.len() && lines[line_idx].trim().starts_with("Selective") {
        line_idx += 1;
    }

    let mut direct = true;
    if line_idx < lines.len() {
        let marker = lines[line_idx].trim().to_ascii_lowercase();
        if marker.starts_with('c') {
            direct = false;
            line_idx += 1;
        } else if marker.starts_with('d') {
            direct = true;
            line_idx += 1;
        } else if marker.starts_with("selective") {
            line_idx += 1;
        }
    }

    let mut elements = Vec::with_capacity(natoms);
    let mut positions = Vec::with_capacity(natoms);
    let basis_a = nalgebra::Vector3::new(vectors[0].x, vectors[0].y, vectors[0].z);
    let basis_b = nalgebra::Vector3::new(vectors[1].x, vectors[1].y, vectors[1].z);
    let basis_c = nalgebra::Vector3::new(vectors[2].x, vectors[2].y, vectors[2].z);
    let mut total_elements: Vec<Element> = Vec::with_capacity(natoms);
    if atom_symbols.is_empty() {
        total_elements.resize(natoms, Element::H);
    } else {
        if atom_symbols.len() != counts.len() {
            return Err(Error::InvalidInput(
                "POSCAR atom symbol count does not match atom count groups".to_string(),
            ));
        }
        let mut counts_iter = counts.into_iter();
        for sym in &atom_symbols {
            let count = counts_iter.next().unwrap_or(0);
            if count > 0 {
                total_elements.extend(std::iter::repeat(*sym).take(count));
            }
        }
        if total_elements.len() != natoms {
            return Err(Error::InvalidInput(format!(
                "POSCAR total elements {} does not match atom count {}",
                total_elements.len(),
                natoms
            )));
        }
    }
    let mut element_idx = 0usize;

    for atom_idx in 0..natoms {
        if line_idx >= lines.len() {
            return Err(Error::InvalidInput(format!(
                "POSCAR missing atom coordinate for atom {atom_idx}"
            )));
        }
        let parts: Vec<_> = lines[line_idx].split_whitespace().collect();
        line_idx += 1;

        if parts.len() < 3 {
            return Err(Error::InvalidInput(format!(
                "POSCAR atom line {atom_idx} has {0} fields, expected 3",
                parts.len()
            )));
        }

        let coord = point3_from_fields(&parts[..3], atom_idx)?;
        let x = if direct {
            parse_fractional_to_cartesian(&coord, &basis_a, &basis_b, &basis_c).x
        } else {
            coord.x
        };
        let y = if direct {
            parse_fractional_to_cartesian(&coord, &basis_a, &basis_b, &basis_c).y
        } else {
            coord.y
        };
        let z = if direct {
            parse_fractional_to_cartesian(&coord, &basis_a, &basis_b, &basis_c).z
        } else {
            coord.z
        };

        elements.push(total_elements[element_idx]);
        element_idx += 1;
        positions.push(Point3::new(x, y, z));
    }

    // POSCAR does not carry element labels in the coordinate block,
    // so default to hydrogen unless symbols are explicitly provided.
    // Keep current compatibility by requiring explicit symbols in parser callers for full correctness.
    let structure = read_points(elements, positions, units)?;
    let lattice = Matrix3::new(
        vectors[0].x,
        vectors[1].x,
        vectors[2].x,
        vectors[0].y,
        vectors[1].y,
        vectors[2].y,
        vectors[0].z,
        vectors[1].z,
        vectors[2].z,
    );
    Ok(structure.with_lattice(
        Lattice::new(matrix_to_bohr(units, lattice)),
        PeriodicBoundary::Bulk,
    ))
}

/// Read a structure from an opened text reader using SDF format.
pub fn read_sdf<R: io::Read>(reader: R, units: CoordinateUnit) -> Result<Structure> {
    let lines: Vec<String> = BufReader::new(reader)
        .lines()
        .collect::<std::result::Result<_, _>>()
        .map_err(Error::from)?;

    if lines.len() < 4 {
        return Err(Error::InvalidInput("SDF input is too short".to_string()));
    }

    let count_idx = (0..lines.len())
        .find(|idx| {
            if *idx < 2 {
                return false;
            }
            let candidate = lines[*idx].split_whitespace().collect::<Vec<_>>();
            if candidate.is_empty() {
                return false;
            }
            candidate[0].parse::<usize>().is_ok()
        })
        .ok_or_else(|| Error::InvalidInput("SDF count line is missing atom count".to_string()))?;

    let counts = lines[count_idx].split_whitespace().collect::<Vec<_>>();
    let start_idx = count_idx + 1;

    let natoms = counts[0]
        .parse::<usize>()
        .map_err(|err| Error::InvalidInput(format!("Invalid SDF atom count: {err}")))?;

    let mut elements = Vec::with_capacity(natoms);
    let mut positions = Vec::with_capacity(natoms);
    let mut line_idx = start_idx;

    for atom_idx in 0..natoms {
        if line_idx >= lines.len() {
            return Err(Error::InvalidInput(format!(
                "SDF missing atom line {atom_idx}"
            )));
        }
        let parts: Vec<_> = lines[line_idx].split_whitespace().collect();
        line_idx += 1;

        if parts.len() < 4 {
            return Err(Error::InvalidInput(format!(
                "SDF atom line {atom_idx} has {0} fields, expected at least 4",
                parts.len()
            )));
        }
        let pos = point3_from_fields(&parts[0..3], atom_idx)?;
        let element = parse_element(parts[3])?;
        elements.push(element);
        positions.push(pos);
    }

    read_points(elements, positions, units)
}

fn parse_qchem_charge_multiplicity(line: &str) -> Result<(i32, usize)> {
    let parts: Vec<_> = line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(Error::InvalidInput(
            "Q-Chem molecule block is missing charge or multiplicity".to_string(),
        ));
    }
    let charge = parts[0]
        .parse::<i32>()
        .map_err(|err| Error::InvalidInput(format!("Invalid Q-Chem charge: {err}")))?;
    let multiplicity = parts[1]
        .parse::<usize>()
        .map_err(|err| Error::InvalidInput(format!("Invalid Q-Chem multiplicity: {err}")))?;
    if multiplicity == 0 {
        return Err(Error::InvalidInput(
            "Q-Chem multiplicity must be positive".to_string(),
        ));
    }
    Ok((charge, multiplicity))
}

fn parse_qchem_cartesian_atom(parts: &[&str], atom_idx: usize) -> Result<(Element, Point3<Real>)> {
    if parts.len() < 4 {
        return Err(Error::InvalidInput(format!(
            "Q-Chem Cartesian atom line {atom_idx} has {} fields, expected at least 4",
            parts.len()
        )));
    }
    let element = parse_element(parts[0])?;
    let pos = point3_from_fields(&parts[1..4], atom_idx)?;
    Ok((element, pos))
}

fn qchem_reference_position(
    positions: &[Point3<Real>],
    reference: usize,
    atom_idx: usize,
) -> Result<Vector3<Real>> {
    if reference == 0 || reference > positions.len() {
        return Err(Error::InvalidInput(format!(
            "Q-Chem z-matrix atom line {atom_idx} references invalid atom index {reference}"
        )));
    }
    Ok(positions[reference - 1].coords)
}

fn normalized_qchem_vector(vector: Vector3<Real>, context: &str) -> Result<Vector3<Real>> {
    let norm = vector.norm();
    if norm <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "Q-Chem z-matrix generated zero-length vector while {context}"
        )));
    }
    Ok(vector / norm)
}

fn parse_qchem_zmatrix_atom(
    parts: &[&str],
    atom_idx: usize,
    positions: &[Point3<Real>],
    zrepeat: usize,
) -> Result<(Element, Point3<Real>)> {
    if parts.is_empty() {
        return Err(Error::InvalidInput(format!(
            "Q-Chem z-matrix atom line {atom_idx} is empty"
        )));
    }
    let element = parse_element(parts[0])?;
    let needed = 1 + 2 * zrepeat;
    if parts.len() < needed {
        return Err(Error::InvalidInput(format!(
            "Q-Chem z-matrix atom line {atom_idx} has {} fields, expected at least {needed}",
            parts.len()
        )));
    }

    let mut refs = [0usize; 3];
    let mut values = [0.0; 3];
    for iz in 0..zrepeat {
        refs[iz] = parts[1 + 2 * iz].parse::<usize>().map_err(|err| {
            Error::InvalidInput(format!(
                "Invalid Q-Chem z-matrix reference on atom line {atom_idx}: {err}"
            ))
        })?;
        values[iz] = parse_f64(
            parts[2 + 2 * iz],
            &format!("Invalid Q-Chem z-matrix value on atom line {atom_idx}"),
        )?;
    }

    for reference in refs.iter().take(zrepeat).copied() {
        qchem_reference_position(positions, reference, atom_idx)?;
    }

    let p1 = qchem_reference_position(positions, refs[0], atom_idx)?;
    let pos = match zrepeat {
        1 => Vector3::new(p1.x + values[0], p1.y, p1.z),
        2 => {
            let sign = (refs[1] as isize - refs[0] as isize) as Real;
            let angle = values[1].to_radians();
            Vector3::new(
                p1.x + values[0] * angle.cos() * sign,
                p1.y + values[0] * angle.sin(),
                p1.z,
            )
        }
        _ => {
            let p2 = qchem_reference_position(positions, refs[1], atom_idx)?;
            let p3 = qchem_reference_position(positions, refs[2], atom_idx)?;
            let a12 = normalized_qchem_vector(p2 - p1, "normalizing first reference axis")?;
            let mut a32 = p2 - p3;
            a32 -= a12 * a32.dot(&a12);
            let a32 = normalized_qchem_vector(a32, "normalizing second reference axis")?;

            let angle = values[1].to_radians();
            let dihedral = values[2].to_radians();
            let mut vec = a32 * dihedral.cos() + a12.cross(&a32) * dihedral.sin();
            vec = a12 * angle.cos() - vec * angle.sin();
            vec = normalized_qchem_vector(vec, "placing atom from references")? * values[0];
            p1 + vec
        }
    };

    Ok((element, Point3::from(pos)))
}

/// Read a structure from an opened text reader using Q-Chem molecule format.
pub fn read_qchem<R: io::Read>(reader: R, units: CoordinateUnit) -> Result<Structure> {
    let lines: Vec<String> = BufReader::new(reader)
        .lines()
        .collect::<std::result::Result<_, _>>()
        .map_err(Error::from)?;

    let molecule_idx = lines
        .iter()
        .position(|line| line.trim().eq_ignore_ascii_case("$molecule"))
        .ok_or_else(|| {
            Error::InvalidInput("Q-Chem input contains no $molecule block".to_string())
        })?;

    let charge_line = lines.get(molecule_idx + 1).ok_or_else(|| {
        Error::InvalidInput("Q-Chem molecule block is missing charge/multiplicity".to_string())
    })?;
    let (charge, multiplicity) = parse_qchem_charge_multiplicity(charge_line)?;

    let mut idx = molecule_idx + 2;
    while idx < lines.len() && lines[idx].trim().is_empty() {
        idx += 1;
    }
    if idx >= lines.len() {
        return Err(Error::InvalidInput(
            "Q-Chem molecule block contains no atoms".to_string(),
        ));
    }

    let first_line = lines[idx].trim();
    if first_line.eq_ignore_ascii_case("$end") {
        return Err(Error::InvalidInput(
            "Q-Chem molecule block contains no atoms".to_string(),
        ));
    }
    let first_parts: Vec<_> = first_line.split_whitespace().collect();

    let mut elements = Vec::new();
    let mut positions = Vec::new();
    let mut saw_end = false;

    if first_parts.len() == 1 {
        let first_element = parse_element(first_parts[0])?;
        elements.push(first_element);
        positions.push(Point3::new(0.0, 0.0, 0.0));
        idx += 1;

        let mut zrepeat = 1usize;
        while idx < lines.len() {
            let line = lines[idx].trim();
            idx += 1;
            if line.eq_ignore_ascii_case("$end") {
                saw_end = true;
                break;
            }
            if line.is_empty() {
                continue;
            }
            let parts: Vec<_> = line.split_whitespace().collect();
            let (element, pos) =
                parse_qchem_zmatrix_atom(&parts, elements.len(), &positions, zrepeat)?;
            elements.push(element);
            positions.push(pos);
            if zrepeat < 3 {
                zrepeat += 1;
            }
        }
    } else {
        while idx < lines.len() {
            let line = lines[idx].trim();
            idx += 1;
            if line.eq_ignore_ascii_case("$end") {
                saw_end = true;
                break;
            }
            if line.is_empty() {
                continue;
            }
            let parts: Vec<_> = line.split_whitespace().collect();
            let (element, pos) = parse_qchem_cartesian_atom(&parts, elements.len())?;
            elements.push(element);
            positions.push(pos);
        }
    }

    if !saw_end {
        return Err(Error::InvalidInput(
            "Q-Chem molecule block is missing $end".to_string(),
        ));
    }
    if elements.is_empty() {
        return Err(Error::InvalidInput(
            "Q-Chem molecule block contains no atoms".to_string(),
        ));
    }

    let mut structure = read_points(elements, positions, units)?;
    structure.total_charge = charge as Real;
    structure.num_unpaired = multiplicity - 1;
    Ok(structure)
}

#[cfg(feature = "qcschema")]
fn parse_qc_array_as_points(values: &[Value]) -> Result<Vec<Real>> {
    let mut flat = Vec::with_capacity(values.len());
    for (idx, entry) in values.iter().enumerate() {
        if let Some(v) = entry.as_f64() {
            flat.push(v);
            continue;
        }
        let nested = entry.as_array().ok_or_else(|| {
            Error::InvalidInput(format!("QCSchema geometry row {idx} is not numeric"))
        })?;
        for (col, val) in nested.iter().enumerate() {
            let v = val.as_f64().ok_or_else(|| {
                Error::InvalidInput(format!(
                    "QCSchema geometry element [{idx}][{col}] is not numeric"
                ))
            })?;
            flat.push(v);
        }
    }
    Ok(flat)
}

#[cfg(feature = "qcschema")]
fn parse_qc_strings(value: &Value) -> Result<Vec<String>> {
    match value {
        Value::Array(values) => values
            .iter()
            .map(|value| {
                value.as_str().map(|v| v.to_string()).ok_or_else(|| {
                    Error::InvalidInput("QCSchema symbols must be a string array".to_string())
                })
            })
            .collect(),
        Value::String(value) => Ok(value.split_whitespace().map(|v| v.to_string()).collect()),
        _ => Err(Error::InvalidInput(
            "QCSchema symbols must be an array or whitespace-separated string".to_string(),
        )),
    }
}

#[cfg(feature = "qcschema")]
fn parse_qc_total_charge(value: &Value) -> Result<Real> {
    value
        .as_f64()
        .ok_or_else(|| Error::InvalidInput("QCSchema molecular charge is not numeric".to_string()))
}

#[cfg(feature = "qcschema")]
fn parse_qc_multiplicity(value: &Value) -> Result<usize> {
    if let Some(v) = value.as_u64() {
        if v > 0 {
            return Ok(v as usize);
        }
        return Err(Error::InvalidInput(
            "QCSchema multiplicity must be positive".to_string(),
        ));
    }

    if let Some(v) = value.as_i64() {
        if v > 0 {
            return Ok(v as usize);
        }
        return Err(Error::InvalidInput(
            "QCSchema multiplicity must be positive".to_string(),
        ));
    }

    Err(Error::InvalidInput(
        "QCSchema multiplicity must be an integer".to_string(),
    ))
}

#[cfg(feature = "qcschema")]
fn parse_qc_unit_name(value: Option<&Value>) -> Option<CoordinateUnit> {
    value.and_then(|value| {
        value.as_str().and_then(|raw| {
            let lower = raw.to_ascii_lowercase();
            if lower.starts_with("bohr") {
                Some(CoordinateUnit::Bohr)
            } else if lower.starts_with("ang") {
                Some(CoordinateUnit::Angstrom)
            } else {
                None
            }
        })
    })
}

/// Read a structure from an opened text reader using QCSchema JSON.
#[cfg(feature = "qcschema")]
pub fn read_qcschema<R: io::Read>(reader: R, units: CoordinateUnit) -> Result<Structure> {
    let root: Value = serde_json::from_reader(reader)
        .map_err(|err| Error::InvalidInput(format!("Invalid QCSchema JSON: {err}")))?;

    let molecule = root.get("molecule").unwrap_or(&root);
    let symbols = molecule
        .get("symbols")
        .or_else(|| root.get("symbols"))
        .ok_or_else(|| Error::InvalidInput("QCSchema input has no symbols field".to_string()))?;
    let geometry = molecule
        .get("geometry")
        .or_else(|| root.get("geometry"))
        .ok_or_else(|| Error::InvalidInput("QCSchema input has no geometry field".to_string()))?;

    let elements_str = parse_qc_strings(symbols)?;
    let coordinates_raw = geometry
        .as_array()
        .ok_or_else(|| Error::InvalidInput("QCSchema geometry must be an array".to_string()))?;
    let coordinates = parse_qc_array_as_points(coordinates_raw)?;
    if coordinates.len() % 3 != 0 {
        return Err(Error::InvalidInput(
            "QCSchema geometry length is not a multiple of 3".to_string(),
        ));
    }
    let natoms = coordinates.len() / 3;
    if natoms != elements_str.len() {
        return Err(Error::InvalidInput(format!(
            "QCSchema element count {} does not match coordinates {}",
            elements_str.len(),
            natoms
        )));
    }

    let schema_unit = parse_qc_unit_name(
        molecule
            .get("geometry_units")
            .or_else(|| root.get("geometry_units")),
    )
    .unwrap_or(units);

    let mut elements = Vec::with_capacity(natoms);
    let mut positions = Vec::with_capacity(natoms);
    for i in 0..natoms {
        elements.push(parse_element(&elements_str[i])?);
        positions.push(Point3::new(
            coordinates[3 * i],
            coordinates[3 * i + 1],
            coordinates[3 * i + 2],
        ));
    }

    let mut structure = read_points(elements, positions, schema_unit)?;
    if let Some(total_charge) = molecule
        .get("molecular_charge")
        .or_else(|| root.get("molecular_charge"))
    {
        structure.total_charge = parse_qc_total_charge(total_charge)?;
    }
    let multiplicity = molecule
        .get("molecular_multiplicity")
        .or_else(|| root.get("molecular_multiplicity"));
    if let Some(mult) = multiplicity {
        structure.num_unpaired = parse_qc_multiplicity(mult)? - 1;
    }
    Ok(structure)
}

/// Read a structure from an opened text reader using QCSchema JSON.
#[cfg(not(feature = "qcschema"))]
pub fn read_qcschema<R: io::Read>(_reader: R, _units: CoordinateUnit) -> Result<Structure> {
    Err(Error::FileFormat(
        "QCSchema support requires the 'qcschema' feature".to_string(),
    ))
}

fn read_structure_from_str_reader<R: io::Read>(
    reader: R,
    format: FileType,
    units: CoordinateUnit,
) -> Result<Structure> {
    match format {
        FileType::Xyz => read_xyz(reader, units),
        FileType::Turbomole => read_turbomole(reader, units),
        FileType::Gaussian => read_gaussian(reader, units),
        FileType::Pdb => read_pdb(reader, units),
        FileType::Cif => read_cif(reader, units),
        FileType::Poscar => read_poscar(reader, units),
        FileType::Sdf => read_sdf(reader, units),
        FileType::Qcschema => read_qcschema(reader, units),
        FileType::Qchem => read_qchem(reader, units),
        FileType::Auto => Err(Error::FileFormat(
            "Cannot dispatch auto file type without extension".to_string(),
        )),
    }
}

/// Read a molecular structure from an in-memory string.
pub fn read_structure_from_str(
    data: &str,
    format: FileType,
    units: CoordinateUnit,
) -> Result<Structure> {
    read_structure_from_str_reader(Cursor::new(data), format, units)
}

/// Read a molecular structure from a file path.
pub fn read_structure(
    path: &Path,
    format: Option<FileType>,
    units: CoordinateUnit,
) -> Result<Structure> {
    let file_type = match format {
        Some(file_type) => file_type,
        None => FileType::from_path(path)?,
    };
    let content = fs::read_to_string(path)?;
    read_structure_from_str(&content, file_type, units)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn test_temp_dir() -> PathBuf {
        if cfg!(target_arch = "wasm32") {
            PathBuf::from("/tmp")
        } else {
            std::env::temp_dir()
        }
    }

    #[test]
    fn parse_xyz_simple() {
        let text = "3\ncomment line\nH 0.000000 0.000000 0.000000\nO 0.757000 0.000000 0.000000\nH 1.514000 0.000000 0.000000\n";
        let structure = read_xyz(Cursor::new(text), CoordinateUnit::Bohr).unwrap();

        assert_eq!(structure.natoms, 3);
        assert_eq!(structure.elements[0].atomic_number(), 1);
        assert_eq!(structure.elements[1].atomic_number(), 8);
        assert_eq!(structure.elements[2].atomic_number(), 1);
        assert!((structure.positions[0].x - 0.0).abs() < 1e-12);
        assert!((structure.positions[1].x - 0.757).abs() < 1e-12);
    }

    #[test]
    fn parse_xyz_atomic_numbers() {
        let text = "2\n\n8 0.0 0.0 0.0\n1 0.96 0.0 0.0\n";
        let structure = read_xyz(Cursor::new(text), CoordinateUnit::Angstrom).unwrap();

        assert_eq!(structure.natoms, 2);
        assert_eq!(structure.elements[0].atomic_number(), 8);
        assert_eq!(structure.elements[1].atomic_number(), 1);
        assert!((structure.positions[1].x - 0.96 * BOHR_PER_ANGSTROM).abs() < 1e-12);
    }

    #[test]
    fn parse_turbomole_block() {
        let text = "$coord\n0.0 0.0 0.0 H\n0.0 0.0 1.0 O\n$end\n";
        let structure = read_turbomole(Cursor::new(text), CoordinateUnit::Bohr).unwrap();

        assert_eq!(structure.natoms, 2);
        assert_eq!(structure.elements[1].atomic_number(), 8);
        assert!((structure.positions[1].z - 1.0).abs() < 1e-12);
    }

    #[test]
    fn parse_turbomole_periodic_lattice() {
        let text = "$coord\n0.0 0.0 0.0 N\n0.0 0.0 1.0 H\n$periodic 3\n$lattice\n2.0 0.0 0.0\n0.0 3.0 0.0\n0.0 0.0 4.0\n$end\n";
        let structure = read_turbomole(Cursor::new(text), CoordinateUnit::Bohr).unwrap();

        assert_eq!(structure.periodic, PeriodicBoundary::Bulk);
        let lattice = structure.lattice.as_ref().unwrap();
        assert!((lattice.vectors[(0, 0)] - 2.0).abs() < 1e-12);
        assert!((lattice.vectors[(1, 1)] - 3.0).abs() < 1e-12);
        assert!((lattice.vectors[(2, 2)] - 4.0).abs() < 1e-12);
    }

    #[test]
    fn parse_gaussian_simple() {
        let text = "%chk=test
#p hf sto-3g
Water
0 1
O 0.000000 0.000000 0.000000
H 0.757000 0.586000 0.000000
H -0.757000 0.586000 0.000000

";
        let structure = read_gaussian(Cursor::new(text), CoordinateUnit::Angstrom).unwrap();

        assert_eq!(structure.natoms, 3);
        assert_eq!(structure.elements[0].atomic_number(), 8);
        assert!((structure.positions[0].x - 0.0).abs() < 1e-12);
    }

    #[test]
    fn parse_pdb_simple() {
        let text = "ATOM      1  O   HOH A   1       0.000   0.000   0.000  1.00  0.00          O
ATOM      2  H1  HOH A   1       0.960   0.000   0.000  1.00  0.00          H
";
        let structure = read_pdb(Cursor::new(text), CoordinateUnit::Angstrom).unwrap();

        assert_eq!(structure.natoms, 2);
        assert_eq!(structure.elements[0].atomic_number(), 8);
        assert_eq!(structure.elements[1].atomic_number(), 1);
        assert!((structure.positions[1].x - 0.96 * 1.889_726_124_620_440_4).abs() < 1e-12);
    }

    #[test]
    fn parse_cif_simple() {
        let text = "data_test
_cell_length_a 10.0
_cell_length_b 10.0
_cell_length_c 10.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_Cartn_x
_atom_site_Cartn_y
_atom_site_Cartn_z
C1 C 0.000 0.000 0.000
H1 H 1.000 0.000 0.000
";
        let structure = read_cif(Cursor::new(text), CoordinateUnit::Angstrom).unwrap();
        let scale = 1.889_726_124_620_440_4;

        assert_eq!(structure.natoms, 2);
        assert_eq!(structure.elements[0].atomic_number(), 6);
        assert_eq!(structure.elements[1].atomic_number(), 1);
        assert!((structure.positions[1].x - scale).abs() < 1e-12);
    }

    #[test]
    fn parse_cif_nonorthogonal_lattice_uses_column_vectors() {
        let text = "data_test
_cell_length_a 4.0
_cell_length_b 5.0
_cell_length_c 6.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 60
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
La1 La 0.0 0.0 0.0
Cl1 Cl 0.5 0.5 0.0
";
        let structure = read_cif(Cursor::new(text), CoordinateUnit::Angstrom).unwrap();
        let lattice = structure.lattice.as_ref().unwrap();
        let scale = 1.889_726_124_620_440_4;

        assert!((lattice.vectors[(0, 0)] - 4.0 * scale).abs() < 1e-12);
        assert!((lattice.vectors[(1, 0)] - 0.0).abs() < 1e-12);
        assert!((lattice.vectors[(0, 1)] - 2.5 * scale).abs() < 1e-12);
        assert!((lattice.vectors[(1, 1)] - (5.0 * (3.0_f64).sqrt() / 2.0) * scale).abs() < 1e-12);
    }

    #[test]
    fn parse_poscar_simple() {
        let text = "Comment
1.0
2.0 0.0 0.0
0.0 2.0 0.0
0.0 0.0 2.0
C H
1 1
direct
0.0 0.0 0.0
0.5 0.0 0.0
";
        let structure = read_poscar(Cursor::new(text), CoordinateUnit::Angstrom).unwrap();
        let scale = 1.889_726_124_620_440_4;

        assert_eq!(structure.natoms, 2);
        assert_eq!(structure.elements[0].atomic_number(), 6);
        assert_eq!(structure.elements[1].atomic_number(), 1);
        assert!((structure.lattice.as_ref().unwrap().vectors[(0, 0)] - 2.0 * scale).abs() < 1e-12);
        assert_eq!(structure.periodic, PeriodicBoundary::Bulk);
        assert!((structure.positions[1].x - scale).abs() < 1e-12);
    }

    #[test]
    fn parse_poscar_nonorthogonal_lattice_uses_column_vectors() {
        let text = "Comment
1.0
4.0 0.0 0.0
2.0 3.4641016151 0.0
0.0 0.0 6.0
La Cl
1 1
direct
0.0 0.0 0.0
0.5 0.5 0.0
";
        let structure = read_poscar(Cursor::new(text), CoordinateUnit::Angstrom).unwrap();
        let lattice = structure.lattice.as_ref().unwrap();
        let scale = 1.889_726_124_620_440_4;

        assert!((lattice.vectors[(0, 0)] - 4.0 * scale).abs() < 1e-12);
        assert!((lattice.vectors[(1, 0)] - 0.0).abs() < 1e-12);
        assert!((lattice.vectors[(0, 1)] - 2.0 * scale).abs() < 1e-12);
        assert!((lattice.vectors[(1, 1)] - 3.4641016151 * scale).abs() < 1e-12);
        assert!((structure.positions[1].x - 3.0 * scale).abs() < 1e-12);
        assert!((structure.positions[1].y - 1.73205080755 * scale).abs() < 1e-12);
    }

    #[test]
    fn parse_sdf_simple() {
        let text = "methane
  test
  2 0 0 0 0 0 0 0 0 0
    0.0000    0.0000    0.0000 C   0  0  0  0  0
    0.0000    0.0000    1.0000 H   0  0  0  0  0
";
        let structure = read_sdf(Cursor::new(text), CoordinateUnit::Angstrom).unwrap();

        assert_eq!(structure.natoms, 2);
        assert_eq!(structure.elements[1].atomic_number(), 1);
    }

    fn unique_species_count(structure: &Structure) -> usize {
        structure
            .elements
            .iter()
            .map(|element| element.atomic_number())
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    }

    #[test]
    fn test_valid1_qchem() {
        let text = "$molecule
   0 1
   8   0.000000   0.000000  -0.212195
   1   1.370265   0.000000   0.848778
   1  -1.370265   0.000000   0.848778
$end
";
        let structure = read_qchem(Cursor::new(text), CoordinateUnit::Angstrom).unwrap();

        assert_eq!(structure.natoms, 3);
        assert_eq!(unique_species_count(&structure), 2);
        assert_eq!(structure.total_charge, 0.0);
        assert_eq!(structure.num_unpaired, 0);
    }

    #[test]
    fn test_valid2_qchem() {
        let text = "
$molecule
   0 1
   O   0.000000   0.000000  -0.212195
   H   1.370265   0.000000   0.848778
   H  -1.370265   0.000000   0.848778
$end
";
        let structure = read_qchem(Cursor::new(text), CoordinateUnit::Angstrom).unwrap();

        assert_eq!(structure.natoms, 3);
        assert_eq!(unique_species_count(&structure), 2);
    }

    #[test]
    fn test_valid3_qchem() {
        let text = "$MOLECULE
0 1
c  1.07317  0.04885 -0.07573
n  2.51365  0.01256 -0.07580
c  3.35199  1.09592 -0.07533
n  4.61898  0.73028 -0.07549
c  4.57907 -0.63144 -0.07531
c  3.30131 -1.10256 -0.07524
c  2.98068 -2.48687 -0.07377
o  1.82530 -2.90038 -0.07577
n  4.11440 -3.30433 -0.06936
c  5.45174 -2.85618 -0.07235
o  6.38934 -3.65965 -0.07232
n  5.66240 -1.47682 -0.07487
c  7.00947 -0.93648 -0.07524
c  3.92063 -4.74093 -0.06158
h  0.73398  1.08786 -0.07503
h  0.71239 -0.45698  0.82335
h  0.71240 -0.45580 -0.97549
h  2.99301  2.11762 -0.07478
h  7.76531 -1.72634 -0.07591
h  7.14864 -0.32182  0.81969
h  7.14802 -0.32076 -0.96953
h  2.86501 -5.02316 -0.05833
h  4.40233 -5.15920  0.82837
h  4.40017 -5.16929 -0.94780
$END
";
        let structure = read_qchem(Cursor::new(text), CoordinateUnit::Angstrom).unwrap();

        assert_eq!(structure.natoms, 24);
        assert_eq!(unique_species_count(&structure), 4);
    }

    #[test]
    fn test_valid4_qchem() {
        let text = "$molecule
0 1
P
H  1 1.407461
H  1 1.407521 2 100.786448
H  1 1.407521 2 100.786448 3 103.310033 0
O  1 1.487800 2 117.174945 3 -128.344983 0
$end
";
        let structure = read_qchem(Cursor::new(text), CoordinateUnit::Angstrom).unwrap();

        assert_eq!(structure.natoms, 5);
        assert_eq!(unique_species_count(&structure), 3);
    }

    #[test]
    fn test_invalid1_qchem() {
        let text = "$molecule
   0 1
C   -0.0090   -0.0157   -0.0000
hh  -0.5203   -0.9011   -0.0000
$end
";
        assert!(read_qchem(Cursor::new(text), CoordinateUnit::Angstrom).is_err());
    }

    #[test]
    fn test_invalid2_qchem() {
        let text = "$molecule
24
c  1.07317  0.04885 -0.07573
$end
";
        assert!(read_qchem(Cursor::new(text), CoordinateUnit::Angstrom).is_err());
    }

    #[test]
    fn test_invalid3_qchem() {
        let text = "$molecule
   0 1
C   -0.0090   -0.0157   -0.0000
C   -0.7131    1.2038   -0.0000
";
        assert!(read_qchem(Cursor::new(text), CoordinateUnit::Angstrom).is_err());
    }

    #[test]
    fn test_invalid4_qchem() {
        let text = "$mol
 0  1
 1 0 0 0
$end
";
        assert!(read_qchem(Cursor::new(text), CoordinateUnit::Angstrom).is_err());
    }

    #[test]
    fn test_invalid5_qchem() {
        let text = "$molecule
   0 1
C    ******    ******    0.0000
$end
";
        assert!(read_qchem(Cursor::new(text), CoordinateUnit::Angstrom).is_err());
    }

    #[test]
    fn test_invalid6_qchem() {
        let text = "$molecule
0 1
P
H
H  1 1.407521 2 100.786448
H  1 1.407521 2 100.786448 3 103.310033 0
O  1 1.487800 2 117.174945 3 -128.344983 0
$end
";
        assert!(read_qchem(Cursor::new(text), CoordinateUnit::Angstrom).is_err());
    }

    #[test]
    fn test_invalid7_qchem() {
        let text = "$molecule
0 1
P
H  1
H  1 1.407521 2 100.786448
H  1 1.407521 2 100.786448 3 103.310033 0
O  1 1.487800 2 117.174945 3 -128.344983 0
$end
";
        assert!(read_qchem(Cursor::new(text), CoordinateUnit::Angstrom).is_err());
    }

    #[test]
    fn test_invalid8_qchem() {
        let text = "$molecule
0 1
P
H  2 1.407461
H  1 1.407521 2 100.786448
H  1 1.407521 2 100.786448 3 103.310033 0
O  1 1.487800 2 117.174945 3 -128.344983 0
$end
";
        assert!(read_qchem(Cursor::new(text), CoordinateUnit::Angstrom).is_err());
    }

    #[test]
    fn test_invalid9_qchem() {
        let text = "$molecule
0 1
P
*
H  1 1.407521 2 100.786448
H  1 1.407521 2 100.786448 3 103.310033 0
O  1 1.487800 2 117.174945 3 -128.344983 0
$end
";
        assert!(read_qchem(Cursor::new(text), CoordinateUnit::Angstrom).is_err());
    }

    #[cfg(feature = "qcschema")]
    #[test]
    fn parse_qcschema_simple() {
        let text = r#"
{
  "molecule": {
    "symbols": ["H", "O"],
    "geometry": [0.0, 0.0, 0.0, 0.0, 0.0, 0.9572],
    "molecular_charge": 0,
    "molecular_multiplicity": 1
  }
}
"#;
        let structure = read_qcschema(Cursor::new(text), CoordinateUnit::Angstrom).unwrap();

        assert_eq!(structure.natoms, 2);
        assert_eq!(structure.elements[0].atomic_number(), 1);
        assert_eq!(structure.total_charge, 0.0);
        assert_eq!(structure.num_unpaired, 0);
    }

    #[test]
    fn parse_structure_dispatch() {
        let text = "2\n\nH 0 0 0\nO 0 0 1\n";
        let structure = read_structure_from_str(text, FileType::Xyz, CoordinateUnit::Bohr).unwrap();
        assert_eq!(structure.natoms, 2);

        let structure =
            read_structure_from_str(text, FileType::Turbomole, CoordinateUnit::Bohr).unwrap_err();
        assert!(matches!(structure, Error::InvalidInput(_)));
    }

    #[test]
    fn read_structure_auto_detect_xyz() {
        let path = test_temp_dir().join(format!(
            "tb-rs-read-xyz-{}.xyz",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|t| t.as_nanos())
                .unwrap_or_default()
        ));
        std::fs::write(&path, "1\n\nH 0 0 0\n").unwrap();
        let structure = read_structure(&path, None, CoordinateUnit::Bohr).unwrap();
        assert_eq!(structure.natoms, 1);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn read_structure_unknown_extension() {
        let path = test_temp_dir().join(format!(
            "tb-rs-read-unknown-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|t| t.as_nanos())
                .unwrap_or_default()
        ));
        std::fs::write(&path, "test").unwrap();
        let error = read_structure(&path, None, CoordinateUnit::Bohr).unwrap_err();
        assert!(matches!(error, Error::FileFormat(_)));

        let _ = std::fs::remove_file(&path);
    }
}
