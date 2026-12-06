//! Gaussian cube I/O uses Bohr coordinates and C-order scalar values.
//! This module has no calculator or linear algebra dependencies.
use std::io::{BufRead, BufReader, Read, Result, Write};

fn invalid(message: impl Into<String>) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, message.into())
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubeAtom {
    pub atomic_number: u8,
    pub charge: f64,
    pub position: [f64; 3],
}

#[derive(Debug, Clone, PartialEq)]
pub struct CubeScalarField {
    pub title: String,
    pub comment: String,
    pub atom_numbers: Vec<u8>,
    pub atom_charges: Vec<f64>,
    pub atom_positions: Vec<[f64; 3]>,
    pub grid: CubeGrid,
    pub values: Vec<f64>,
}
/// Orthogonal or general cube grid in Bohr.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubeGrid {
    pub origin: [f64; 3],
    pub axes: [[f64; 3]; 3],
    pub dims: [usize; 3],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubeGridSettings {
    pub spacing: f64,
    pub padding: f64,
}

impl Default for CubeGridSettings {
    fn default() -> Self {
        Self {
            spacing: 0.4,
            padding: 4.0,
        }
    }
}

impl CubeGridSettings {
    pub fn new(spacing: f64, padding: f64) -> Result<Self> {
        let settings = Self { spacing, padding };
        settings.validate()?;
        Ok(settings)
    }

    pub fn validate(self) -> Result<()> {
        validate_cube_grid_settings(self)
    }
}

/// Construct a finite padded grid or a lattice-aligned one-cell periodic grid.
pub fn automatic_cube_grid(
    positions: &[[f64; 3]],
    cell: Option<[[f64; 3]; 3]>,
    settings: CubeGridSettings,
) -> Result<CubeGrid> {
    validate_cube_grid_settings(settings)?;
    if positions.is_empty() || positions.iter().flatten().any(|x| !x.is_finite()) {
        return Err(invalid("cube grid requires nonempty finite positions"));
    }
    if let Some(lattice) = cell {
        let mut axes = [[0.0; 3]; 3];
        let mut dims = [0usize; 3];
        for axis in 0..3 {
            let vector = [lattice[axis][0], lattice[axis][1], lattice[axis][2]];
            let length = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
            if !length.is_finite() || length <= 0.0 {
                return Err(invalid(format!(
                    "periodic cube lattice vector {axis} is degenerate"
                )));
            }
            dims[axis] = (length / settings.spacing).ceil().max(1.0) as usize;
            for component in 0..3 {
                axes[axis][component] = vector[component] / dims[axis] as f64;
            }
        }
        return Ok(CubeGrid {
            origin: [0.0; 3],
            axes,
            dims,
        });
    }

    let mut minimum = positions[0];
    let mut maximum = minimum;
    for position in &positions[1..] {
        let values = *position;
        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(values[axis]);
            maximum[axis] = maximum[axis].max(values[axis]);
        }
    }
    let mut origin = [0.0; 3];
    let mut dims = [0usize; 3];
    for axis in 0..3 {
        origin[axis] = minimum[axis] - settings.padding;
        let extent = maximum[axis] - minimum[axis] + 2.0 * settings.padding;
        dims[axis] = (extent / settings.spacing).ceil().max(0.0) as usize + 1;
    }
    Ok(CubeGrid {
        origin,
        axes: [
            [settings.spacing, 0.0, 0.0],
            [0.0, settings.spacing, 0.0],
            [0.0, 0.0, settings.spacing],
        ],
        dims,
    })
}

fn validate_cube_grid_settings(settings: CubeGridSettings) -> Result<()> {
    if !settings.spacing.is_finite() || settings.spacing <= 0.0 {
        return Err(invalid(
            "cube spacing must be finite and positive".to_string(),
        ));
    }
    if !settings.padding.is_finite() || settings.padding < 0.0 {
        return Err(invalid(
            "cube padding must be finite and non-negative".to_string(),
        ));
    }
    Ok(())
}

/// Validate metadata before opening or replacing an output file.
pub fn validate_cube_header(
    atoms: &[CubeAtom],
    grid: &CubeGrid,
    title: &str,
    comment: &str,
) -> Result<()> {
    validate_grid(grid)?;
    if title.contains(['\r', '\n']) || comment.contains(['\r', '\n']) {
        return Err(invalid("cube comments must each occupy one line"));
    }
    if atoms
        .iter()
        .any(|atom| !atom.charge.is_finite() || atom.position.iter().any(|x| !x.is_finite()))
    {
        return Err(invalid("cube atom charges and positions must be finite"));
    }
    for &dim in &grid.dims {
        i32::try_from(dim).map_err(|_| invalid("cube grid dimension exceeds i32 range"))?;
    }
    i32::try_from(atoms.len())
        .map_err(|_| invalid("cube atom count exceeds i32 range".to_string()))?;
    Ok(())
}

pub fn write_cube_header<W: Write>(
    writer: &mut W,
    atoms: &[CubeAtom],
    grid: &CubeGrid,
    title: &str,
    comment: &str,
) -> Result<()> {
    validate_cube_header(atoms, grid, title, comment)?;
    let natoms = atoms.len() as i32;

    writeln!(writer, "{title}")?;
    writeln!(writer, "{comment}")?;
    writeln!(
        writer,
        "{natoms:5} {:12.6} {:12.6} {:12.6}",
        grid.origin[0], grid.origin[1], grid.origin[2]
    )?;
    for axis in 0..3 {
        let dim = i32::try_from(grid.dims[axis])
            .map_err(|_| invalid(format!("cube grid dimension {axis} exceeds i32 range")))?;
        writeln!(
            writer,
            "{dim:5} {:12.6} {:12.6} {:12.6}",
            grid.axes[axis][0], grid.axes[axis][1], grid.axes[axis][2]
        )?;
    }

    for atom in atoms {
        let atomic_number = i32::from(atom.atomic_number);
        writeln!(
            writer,
            "{atomic_number:5} {:12.6} {:12.6} {:12.6} {:12.6}",
            atom.charge, atom.position[0], atom.position[1], atom.position[2]
        )?;
    }

    Ok(())
}

fn validate_cube_values(values: &[f64]) -> Result<()> {
    if let Some((idx, value)) = values
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(invalid(format!("cube value {idx} is not finite: {value}")));
    }
    Ok(())
}

/// Write one scalar cube. Values use C order, with the final axis fastest.
pub fn write_cube<W: Write>(
    mut writer: W,
    atoms: &[CubeAtom],
    grid: &CubeGrid,
    values: &[f64],
    title: &str,
    comment: &str,
) -> Result<()> {
    let total = validate_grid(grid)?;
    if values.len() != total {
        return Err(invalid("cube value count does not match grid size"));
    }
    validate_cube_values(values)?;
    write_cube_header(&mut writer, atoms, grid, title, comment)?;
    let mut values_writer = CubeValueWriter::new(writer, total);
    for &value in values {
        values_writer.push(value)?;
    }
    values_writer.finish()
}

/// Buffer six values per write. The expected count detects incomplete streams.
pub struct CubeValueWriter<W: Write> {
    writer: W,
    line: String,
    count: usize,
    total: usize,
    failed: bool,
}

impl<W: Write> CubeValueWriter<W> {
    pub fn new(writer: W, total: usize) -> Self {
        Self {
            writer,
            line: String::with_capacity(86),
            count: 0,
            total,
            failed: false,
        }
    }
    pub fn count(&self) -> usize {
        self.count
    }
    pub fn push(&mut self, value: f64) -> Result<()> {
        if self.failed {
            return Err(std::io::Error::other(
                "cube stream has a previous write failure",
            ));
        }
        format_value(&mut self.line, value, self.count, self.total)?;
        self.count += 1;
        if self.count % 6 == 0 || self.count == self.total {
            if let Err(error) = self.writer.write_all(self.line.as_bytes()) {
                // A partial write cannot be retried without duplicating bytes.
                self.failed = true;
                return Err(error);
            }
            self.line.clear();
        }
        Ok(())
    }
    pub fn finish(self) -> Result<()> {
        if self.failed {
            return Err(std::io::Error::other(
                "cube stream has a previous write failure",
            ));
        }
        if self.count != self.total {
            return Err(invalid("cube value count does not match grid size"));
        }
        Ok(())
    }
}

/// Append a field block to an existing cube string without resetting line breaks.
pub fn append_cube_values(
    output: &mut String,
    values: impl IntoIterator<Item = f64>,
    start: usize,
    total: usize,
) -> Result<()> {
    if start > total {
        return Err(invalid("cube block starts past the grid"));
    }
    for (offset, value) in values.into_iter().enumerate() {
        let index = start
            .checked_add(offset)
            .ok_or_else(|| invalid("cube value index overflows"))?;
        format_value(output, value, index, total)?;
    }
    Ok(())
}

fn format_value(output: &mut String, value: f64, index: usize, total: usize) -> Result<()> {
    use std::fmt::Write as _;
    if index >= total {
        return Err(invalid("cube has more values than grid points"));
    }
    if !value.is_finite() {
        return Err(invalid(format!(
            "cube value {index} is not finite: {value}"
        )));
    }
    write!(output, " {value:13.6E}").expect("writing to String cannot fail");
    if (index + 1) % 6 == 0 || index + 1 == total {
        output.push('\n');
    }
    Ok(())
}
pub fn validate_grid(grid: &CubeGrid) -> Result<usize> {
    let len = grid_len(grid)?;
    ensure_finite("cube origin", &grid.origin)?;
    for (axis, vector) in grid.axes.iter().enumerate() {
        ensure_finite(&format!("cube axis {axis}"), vector)?;
    }
    Ok(len)
}

fn grid_len(grid: &CubeGrid) -> Result<usize> {
    if grid.dims.contains(&0) {
        return Err(invalid("cube grid dimensions must be positive".to_string()));
    }
    grid.dims
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| invalid("cube grid size overflows usize".to_string()))
}

fn ensure_finite(label: &str, values: &[f64; 3]) -> Result<()> {
    if let Some((idx, value)) = values
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(invalid(format!(
            "{label} component {idx} is not finite: {value}"
        )));
    }
    Ok(())
}

impl CubeScalarField {
    pub fn read<R: Read>(reader: R) -> Result<Self> {
        let mut reader = BufReader::new(reader);
        let title = read_required_line(&mut reader, "cube title")?;
        let comment = read_required_line(&mut reader, "cube comment")?;
        let header = read_required_line(&mut reader, "cube atom/origin header")?;
        let header_tokens = header.split_whitespace().collect::<Vec<_>>();
        if header_tokens.len() < 4 {
            return Err(invalid(
                "cube atom/origin header requires natoms and origin".to_string(),
            ));
        }
        let natoms_signed = parse_i32(header_tokens[0], "cube atom count")?;
        let natoms = natoms_signed.unsigned_abs() as usize;
        let origin = [
            parse_real(header_tokens[1], "cube origin x")?,
            parse_real(header_tokens[2], "cube origin y")?,
            parse_real(header_tokens[3], "cube origin z")?,
        ];

        let mut shape = [0usize; 3];
        let mut axes = [[0.0; 3]; 3];
        for axis in 0..3 {
            let line = read_required_line(&mut reader, "cube grid axis")?;
            let tokens = line.split_whitespace().collect::<Vec<_>>();
            if tokens.len() < 4 {
                return Err(invalid(format!(
                    "cube axis {axis} requires dimension and vector"
                )));
            }
            let dim = parse_i32(tokens[0], "cube axis dimension")?;
            if dim < 0 {
                return Err(invalid("Cube files with negative axis counts use an unsupported angstrom-coordinate convention"));
            }
            if dim == 0 {
                return Err(invalid(format!(
                    "cube axis {axis} dimension must be non-zero"
                )));
            }
            shape[axis] = dim.unsigned_abs() as usize;
            axes[axis] = [
                parse_real(tokens[1], "cube axis x")?,
                parse_real(tokens[2], "cube axis y")?,
                parse_real(tokens[3], "cube axis z")?,
            ];
        }

        let mut atom_numbers = Vec::with_capacity(natoms);
        let mut atom_charges = Vec::with_capacity(natoms);
        let mut atom_positions = Vec::with_capacity(natoms);
        for atom in 0..natoms {
            let line = read_required_line(&mut reader, "cube atom line")?;
            let tokens = line.split_whitespace().collect::<Vec<_>>();
            if tokens.len() < 5 {
                return Err(invalid(format!(
                    "cube atom line {atom} requires atomic number, charge, and position"
                )));
            }
            let number = parse_i32(tokens[0], "cube atom number")?;
            if !(0..=u8::MAX as i32).contains(&number) {
                return Err(invalid(format!(
                    "cube atom number {number} cannot be represented as u8"
                )));
            }
            atom_numbers.push(number as u8);
            atom_charges.push(parse_real(tokens[1], "cube atom charge")?);
            atom_positions.push([
                parse_real(tokens[2], "cube atom x")?,
                parse_real(tokens[3], "cube atom y")?,
                parse_real(tokens[4], "cube atom z")?,
            ]);
        }

        let grid = CubeGrid {
            origin,
            axes,
            dims: shape,
        };
        let expected_len = validate_grid(&grid)?;
        let mut rest = String::new();
        reader.read_to_string(&mut rest)?;
        let mut values = Vec::with_capacity(expected_len);
        for (index, token) in rest.split_whitespace().enumerate() {
            values.push(parse_real(token, &format!("cube value {index}"))?);
        }
        if values.len() != expected_len {
            return Err(invalid(format!(
                "cube value count {} does not match grid shape {:?} ({expected_len})",
                values.len(),
                shape
            )));
        }

        Ok(Self {
            title,
            comment,
            atom_numbers,
            atom_charges,
            atom_positions,
            grid,
            values,
        })
    }
}
fn read_required_line<R: BufRead>(reader: &mut R, name: &str) -> Result<String> {
    let mut line = String::new();
    let nread = reader.read_line(&mut line)?;
    if nread == 0 {
        return Err(invalid(format!(
            "unexpected end of file while reading {name}"
        )));
    }
    Ok(line.trim_end_matches(['\r', '\n']).to_string())
}

fn parse_i32(token: &str, name: &str) -> Result<i32> {
    token.parse::<i32>().map_err(|err| {
        invalid(format!(
            "failed to parse {name} as integer from {token:?}: {err}"
        ))
    })
}

fn parse_real(token: &str, name: &str) -> Result<f64> {
    let value = token.parse::<f64>().map_err(|err| {
        invalid(format!(
            "failed to parse {name} as real from {token:?}: {err}"
        ))
    })?;
    if !value.is_finite() {
        return Err(invalid(format!("{name} is not finite: {value}")));
    }
    Ok(value)
}
