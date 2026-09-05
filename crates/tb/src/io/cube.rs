//! Gaussian cube output.

use std::io::Write;

use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::Array2;

use crate::basis::BasisSet;
use crate::error::{Error, Result};
use crate::integral::overlap::{solid_harmonic_values, MSAO};
use crate::electronic::ElectronicState;

/// Orthogonal or general cube grid in Bohr.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubeGrid {
    pub origin: [Real; 3],
    pub axes: [[Real; 3]; 3],
    pub dims: [usize; 3],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubeGridSettings {
    pub spacing: Real,
    pub padding: Real,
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
    pub fn new(spacing: Real, padding: Real) -> Result<Self> {
        let settings = Self { spacing, padding };
        settings.validate()?;
        Ok(settings)
    }

    pub fn validate(self) -> Result<()> {
        validate_cube_grid_settings(self)
    }
}

/// Construct a finite padded grid or a lattice-aligned one-cell periodic grid.
pub fn automatic_cube_grid(structure: &Structure, settings: CubeGridSettings) -> Result<CubeGrid> {
    validate_cube_grid_settings(settings)?;
    validate_structure_atoms(structure)?;
    if structure.periodic != PeriodicBoundary::None {
        let lattice = structure.lattice.as_ref().ok_or_else(|| {
            Error::InvalidInput("periodic cube grid requires lattice vectors".to_string())
        })?;
        let mut axes = [[0.0; 3]; 3];
        let mut dims = [0usize; 3];
        for axis in 0..3 {
            let vector = [
                lattice.vectors[(0, axis)],
                lattice.vectors[(1, axis)],
                lattice.vectors[(2, axis)],
            ];
            let length = vector
                .iter()
                .map(|value| value * value)
                .sum::<Real>()
                .sqrt();
            if !length.is_finite() || length <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "periodic cube lattice vector {axis} is degenerate"
                )));
            }
            dims[axis] = (length / settings.spacing).ceil().max(1.0) as usize;
            for component in 0..3 {
                axes[axis][component] = vector[component] / dims[axis] as Real;
            }
        }
        return Ok(CubeGrid {
            origin: [0.0; 3],
            axes,
            dims,
        });
    }

    let mut minimum = [
        structure.positions[0].x,
        structure.positions[0].y,
        structure.positions[0].z,
    ];
    let mut maximum = minimum;
    for position in &structure.positions[1..] {
        let values = [position.x, position.y, position.z];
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
        return Err(Error::InvalidInput(
            "cube spacing must be finite and positive".to_string(),
        ));
    }
    if !settings.padding.is_finite() || settings.padding < 0.0 {
        return Err(Error::InvalidInput(
            "cube padding must be finite and non-negative".to_string(),
        ));
    }
    Ok(())
}

/// Write scalar grid values in Gaussian cube format.
pub fn write_cube<W: Write>(
    mut writer: W,
    structure: &Structure,
    grid: &CubeGrid,
    values: &[Real],
    title: &str,
    comment: &str,
) -> Result<()> {
    validate_structure_atoms(structure)?;
    let expected_len = validate_grid(grid)?;
    if values.len() != expected_len {
        return Err(Error::InvalidInput(format!(
            "cube value count {} does not match grid size {expected_len}",
            values.len()
        )));
    }
    validate_cube_values(values)?;
    write_cube_header(&mut writer, structure, grid, title, comment)?;
    let mut value_writer = CubeValueWriter::new(&mut writer);
    for (idx, &value) in values.iter().enumerate() {
        value_writer.push_unchecked(value, idx)?;
    }
    value_writer.finish()
}

/// Write total AO density directly to Gaussian cube format.
pub fn write_density_cube<W: Write>(
    mut writer: W,
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
    grid: &CubeGrid,
    title: &str,
    comment: &str,
) -> Result<()> {
    validate_structure_atoms(structure)?;
    let ngrid = validate_grid(grid)?;
    let mut evaluator = DensityCubeEvaluator::new(structure, basis, wfn)?;
    write_cube_header(&mut writer, structure, grid, title, comment)?;
    let mut value_writer = CubeValueWriter::new(&mut writer);
    for_each_grid_point(grid, |idx, point| {
        value_writer.push(evaluator.value_at(point)?, idx)
    })?;
    debug_assert_eq!(value_writer.count(), ngrid);
    value_writer.finish()
}

/// Evaluate total AO density on a cube grid.
pub fn evaluate_density_cube(
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
    grid: &CubeGrid,
) -> Result<Vec<Real>> {
    validate_structure_atoms(structure)?;
    let ngrid = validate_grid(grid)?;
    let mut evaluator = DensityCubeEvaluator::new(structure, basis, wfn)?;
    let mut values = Vec::with_capacity(ngrid);

    for_each_grid_point(grid, |_, point| {
        values.push(evaluator.value_at(point)?);
        Ok(())
    })?;

    Ok(values)
}

/// Evaluate the spin density ρ↑ − ρ↓ on a cube grid. Requires a spin-polarized
/// wavefunction (two density channels); restricted wavefunctions are an error
/// rather than silently returning zeros.
pub fn evaluate_spin_density_cube(
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
    grid: &CubeGrid,
) -> Result<Vec<Real>> {
    validate_structure_atoms(structure)?;
    let ngrid = validate_grid(grid)?;
    if wfn.density.len() < 2 {
        return Err(Error::InvalidInput(
            "spin density requires a spin-polarized wavefunction with two density channels"
                .to_string(),
        ));
    }
    let nao = basis.nao();
    if nao == 0 {
        return Err(Error::InvalidInput(
            "cannot evaluate cube density with an empty basis".to_string(),
        ));
    }
    let packed = pack_density_channels_weighted(&wfn.density, nao, &[1.0, -1.0])?;
    let shells = collect_density_shells(structure, basis)?;
    let mut ao_values = vec![0.0; nao];
    let mut values = Vec::with_capacity(ngrid);
    for_each_grid_point(grid, |_, point| {
        evaluate_ao_values(&shells, point, &mut ao_values)?;
        values.push(density_quadratic_form(&packed, &ao_values, nao));
        Ok(())
    })?;
    Ok(values)
}

/// Evaluate a single molecular orbital ψ = Σ_μ C_μi χ_μ on a cube grid.
/// `spin` selects the coefficient channel (0 for restricted wavefunctions) and
/// `band` the orbital index in energy order.
pub fn evaluate_orbital_cube(
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
    spin: usize,
    band: usize,
    grid: &CubeGrid,
) -> Result<Vec<Real>> {
    validate_structure_atoms(structure)?;
    let ngrid = validate_grid(grid)?;
    let nao = basis.nao();
    if nao == 0 {
        return Err(Error::InvalidInput(
            "cannot evaluate an orbital with an empty basis".to_string(),
        ));
    }
    let coeff = wfn.coeff.get(spin).ok_or_else(|| {
        Error::InvalidInput(format!(
            "orbital spin channel {spin} out of range ({} channels)",
            wfn.coeff.len()
        ))
    })?;
    if coeff.nrows() != nao {
        return Err(Error::InvalidInput(format!(
            "coefficient matrix has {} rows, expected {nao} atomic orbitals",
            coeff.nrows()
        )));
    }
    if band >= coeff.ncols() {
        return Err(Error::InvalidInput(format!(
            "orbital index {band} out of range ({} orbitals)",
            coeff.ncols()
        )));
    }
    let column = (0..nao).map(|ao| coeff[[ao, band]]).collect::<Vec<_>>();
    let shells = collect_density_shells(structure, basis)?;
    let mut ao_values = vec![0.0; nao];
    let mut values = Vec::with_capacity(ngrid);
    for_each_grid_point(grid, |_, point| {
        evaluate_ao_values(&shells, point, &mut ao_values)?;
        let mut psi = 0.0;
        for ao in 0..nao {
            psi += column[ao] * ao_values[ao];
        }
        values.push(psi);
        Ok(())
    })?;
    Ok(values)
}

/// Validate cube structure and basis support without evaluating a grid or
/// opening an output file.
pub fn validate_cube_basis(structure: &Structure, basis: &BasisSet) -> Result<()> {
    validate_structure_atoms(structure)?;
    collect_density_shells(structure, basis).map(|_| ())
}

struct DensityCubeEvaluator<'a> {
    shells: Vec<DensityShell<'a>>,
    packed_density: Vec<Real>,
    ao_values: Vec<Real>,
    nao: usize,
}

impl<'a> DensityCubeEvaluator<'a> {
    fn new(structure: &Structure, basis: &'a BasisSet, wfn: &'a ElectronicState) -> Result<Self> {
        let nao = basis.nao();
        if nao == 0 {
            return Err(Error::InvalidInput(
                "cannot evaluate cube density with an empty basis".to_string(),
            ));
        }
        if wfn.density.is_empty() {
            return Err(Error::InvalidInput(
                "cannot evaluate cube density without density channels".to_string(),
            ));
        }

        Ok(Self {
            shells: collect_density_shells(structure, basis)?,
            packed_density: pack_density_channels(&wfn.density, nao)?,
            ao_values: vec![0.0; nao],
            nao,
        })
    }

    fn value_at(&mut self, point: [Real; 3]) -> Result<Real> {
        evaluate_ao_values(&self.shells, point, &mut self.ao_values)?;
        Ok(density_quadratic_form(
            &self.packed_density,
            &self.ao_values,
            self.nao,
        ))
    }
}

fn for_each_grid_point<F>(grid: &CubeGrid, mut visit: F) -> Result<()>
where
    F: FnMut(usize, [Real; 3]) -> Result<()>,
{
    let [nx, ny, nz] = grid.dims;
    let origin = grid.origin;
    let [a0, a1, a2] = grid.axes;
    let mut idx = 0usize;

    for ix in 0..nx {
        let x_base = origin[0] + ix as Real * a0[0];
        let y_base = origin[1] + ix as Real * a0[1];
        let z_base = origin[2] + ix as Real * a0[2];
        for iy in 0..ny {
            let x_line = x_base + iy as Real * a1[0];
            let y_line = y_base + iy as Real * a1[1];
            let z_line = z_base + iy as Real * a1[2];
            for iz in 0..nz {
                visit(
                    idx,
                    [
                        x_line + iz as Real * a2[0],
                        y_line + iz as Real * a2[1],
                        z_line + iz as Real * a2[2],
                    ],
                )?;
                idx += 1;
            }
        }
    }

    Ok(())
}

fn write_cube_header<W: Write>(
    writer: &mut W,
    structure: &Structure,
    grid: &CubeGrid,
    title: &str,
    comment: &str,
) -> Result<()> {
    let natoms = i32::try_from(structure.natoms)
        .map_err(|_| Error::InvalidInput("cube atom count exceeds i32 range".to_string()))?;

    writeln!(writer, "{title}")?;
    writeln!(writer, "{comment}")?;
    writeln!(
        writer,
        "{natoms:5} {:12.6} {:12.6} {:12.6}",
        grid.origin[0], grid.origin[1], grid.origin[2]
    )?;
    for axis in 0..3 {
        let dim = i32::try_from(grid.dims[axis]).map_err(|_| {
            Error::InvalidInput(format!("cube grid dimension {axis} exceeds i32 range"))
        })?;
        writeln!(
            writer,
            "{dim:5} {:12.6} {:12.6} {:12.6}",
            grid.axes[axis][0], grid.axes[axis][1], grid.axes[axis][2]
        )?;
    }

    for (element, position) in structure.elements.iter().zip(structure.positions.iter()) {
        let atomic_number = i32::from(element.atomic_number());
        writeln!(
            writer,
            "{atomic_number:5} {:12.6} {:12.6} {:12.6} {:12.6}",
            0.0, position.x, position.y, position.z
        )?;
    }

    Ok(())
}

fn validate_cube_values(values: &[Real]) -> Result<()> {
    if let Some((idx, value)) = values
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "cube value {idx} is not finite: {value}"
        )));
    }
    Ok(())
}

struct CubeValueWriter<'a, W: Write> {
    writer: &'a mut W,
    line: String,
    columns: usize,
    count: usize,
}

impl<'a, W: Write> CubeValueWriter<'a, W> {
    fn new(writer: &'a mut W) -> Self {
        Self {
            writer,
            line: String::with_capacity(86),
            columns: 0,
            count: 0,
        }
    }

    fn count(&self) -> usize {
        self.count
    }

    fn push(&mut self, value: Real, idx: usize) -> Result<()> {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "cube value {idx} is not finite: {value}"
            )));
        }
        self.push_unchecked(value, idx)
    }

    fn push_unchecked(&mut self, value: Real, _idx: usize) -> Result<()> {
        use std::fmt::Write as _;

        write!(&mut self.line, " {value:13.6E}")
            .map_err(|_| Error::InvalidInput("failed to format cube value".to_string()))?;
        self.columns += 1;
        self.count += 1;
        if self.columns == 6 {
            self.flush_line()?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        if self.columns != 0 {
            self.flush_line()?;
        }
        Ok(())
    }

    fn flush_line(&mut self) -> Result<()> {
        self.line.push('\n');
        self.writer.write_all(self.line.as_bytes())?;
        self.line.clear();
        self.columns = 0;
        Ok(())
    }
}

struct DensityShell<'a> {
    center: [Real; 3],
    angular: usize,
    ao_offset: usize,
    exponents: &'a [Real],
    coefficients: &'a [Real],
}

fn collect_density_shells<'a>(
    structure: &Structure,
    basis: &'a BasisSet,
) -> Result<Vec<DensityShell<'a>>> {
    let nao = basis.nao();
    let ntypes = basis.nsh_id.len();
    if ntypes == 0 {
        return Err(Error::InvalidInput(
            "basis has no element types for cube density".to_string(),
        ));
    }
    if basis.nsh_at.len() != structure.natoms || basis.ish_at.len() != structure.natoms {
        return Err(Error::InvalidInput(
            "basis atom-shell mapping does not match structure".to_string(),
        ));
    }

    let mut shells = Vec::with_capacity(basis.nsh());
    let mut ao_covered = vec![false; nao];
    for iat in 0..structure.natoms {
        let shell_start = basis.ish_at[iat];
        let atom_shells = basis.nsh_at[iat];
        for local_ish in 0..atom_shells {
            let ish = shell_start + local_ish;
            let shell_type = *basis.sh2type.get(ish).ok_or_else(|| {
                Error::InvalidInput(format!("basis missing shell type for shell {ish}"))
            })?;
            let cgto_index = local_ish
                .checked_mul(ntypes)
                .and_then(|base| base.checked_add(shell_type))
                .ok_or_else(|| {
                    Error::InvalidInput(format!("basis CGTO index overflow for shell {ish}"))
                })?;
            let cgto = basis
                .cgtos
                .get(cgto_index)
                .and_then(|entries| entries.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!("basis missing CGTO data for shell {ish}"))
                })?;
            if cgto.angular > 4 {
                return Err(Error::InvalidInput(format!(
                    "cube density supports spherical shells through g; shell {ish} has l={}",
                    cgto.angular
                )));
            }
            if cgto.exponents.len() < cgto.nprim || cgto.coefficients.len() < cgto.nprim {
                return Err(Error::InvalidInput(format!(
                    "basis CGTO data for shell {ish} is shorter than nprim={}",
                    cgto.nprim
                )));
            }
            let nfunc = *basis.nao_sh.get(ish).ok_or_else(|| {
                Error::InvalidInput(format!("basis missing AO count for shell {ish}"))
            })?;
            if nfunc != MSAO[cgto.angular] {
                return Err(Error::InvalidInput(format!(
                    "basis shell {ish} has {nfunc} AOs, expected {} for l={}",
                    MSAO[cgto.angular], cgto.angular
                )));
            }
            let ao_offset = *basis.iao_sh.get(ish).ok_or_else(|| {
                Error::InvalidInput(format!("basis missing AO offset for shell {ish}"))
            })?;
            if ao_offset + nfunc > nao {
                return Err(Error::InvalidInput(format!(
                    "basis shell {ish} AO range exceeds basis size"
                )));
            }
            for iao in ao_offset..ao_offset + nfunc {
                if ao_covered[iao] {
                    return Err(Error::InvalidInput(format!(
                        "basis shell {ish} overlaps AO index {iao}"
                    )));
                }
                ao_covered[iao] = true;
            }

            shells.push(DensityShell {
                center: [
                    structure.positions[iat].x,
                    structure.positions[iat].y,
                    structure.positions[iat].z,
                ],
                angular: cgto.angular,
                ao_offset,
                exponents: &cgto.exponents[..cgto.nprim],
                coefficients: &cgto.coefficients[..cgto.nprim],
            });
        }
    }
    if shells.len() != basis.nsh() {
        return Err(Error::InvalidInput(format!(
            "collected {} basis shells, expected {}",
            shells.len(),
            basis.nsh()
        )));
    }
    if let Some((iao, _)) = ao_covered
        .iter()
        .enumerate()
        .find(|(_, covered)| !**covered)
    {
        return Err(Error::InvalidInput(format!(
            "basis shell coverage misses AO index {iao}"
        )));
    }
    Ok(shells)
}

fn evaluate_ao_values(
    shells: &[DensityShell<'_>],
    point: [Real; 3],
    ao_values: &mut [Real],
) -> Result<()> {
    for shell in shells {
        let dx = point[0] - shell.center[0];
        let dy = point[1] - shell.center[1];
        let dz = point[2] - shell.center[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        let radial = contracted_radial(shell.exponents, shell.coefficients, r2);
        fill_shell_values(
            shell.angular,
            shell.ao_offset,
            [dx, dy, dz],
            radial,
            ao_values,
        )?;
    }
    Ok(())
}

#[inline]
fn contracted_radial(exponents: &[Real], coefficients: &[Real], r2: Real) -> Real {
    let mut value = 0.0;
    for idx in 0..exponents.len() {
        value += coefficients[idx] * (-exponents[idx] * r2).exp();
    }
    value
}

fn fill_shell_values(
    angular: usize,
    ao_offset: usize,
    delta: [Real; 3],
    radial: Real,
    ao_values: &mut [Real],
) -> Result<()> {
    let count = MSAO
        .get(angular)
        .copied()
        .ok_or_else(|| Error::InvalidInput(format!("unsupported cube shell l={angular}")))?;
    let end = ao_offset
        .checked_add(count)
        .filter(|end| *end <= ao_values.len())
        .ok_or_else(|| Error::InvalidInput("cube shell AO range exceeds output".to_string()))?;
    solid_harmonic_values(angular, delta, radial, &mut ao_values[ao_offset..end])?;
    Ok(())
}

fn pack_density_channels(channels: &[Array2<Real>], nao: usize) -> Result<Vec<Real>> {
    pack_density_channels_weighted(channels, nao, &[])
}

/// Pack spin channels into a symmetric triangular density with per-channel
/// weights (empty weights = all 1.0, i.e. the total density). Weights of
/// [1, -1] yield the spin density matrix ρ↑ − ρ↓.
fn pack_density_channels_weighted(
    channels: &[Array2<Real>],
    nao: usize,
    weights: &[Real],
) -> Result<Vec<Real>> {
    let mut packed = vec![0.0; nao * (nao + 1) / 2];
    for (ispin, density) in channels.iter().enumerate() {
        let weight = weights.get(ispin).copied().unwrap_or(1.0);
        if density.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "density channel {ispin} has shape {:?}, expected ({nao}, {nao})",
                density.dim()
            )));
        }
        let slice = density.as_slice_memory_order().ok_or_else(|| {
            Error::InvalidInput(format!(
                "density channel {ispin} is not contiguous in memory order"
            ))
        })?;
        let mut packed_idx = 0usize;
        for mu in 0..nao {
            let row_mu = &slice[mu * nao..(mu + 1) * nao];
            packed[packed_idx] += weight * row_mu[mu];
            packed_idx += 1;
            for nu in mu + 1..nao {
                packed[packed_idx] += weight * (row_mu[nu] + slice[nu * nao + mu]);
                packed_idx += 1;
            }
        }
    }
    Ok(packed)
}

#[inline]
fn density_quadratic_form(packed_density: &[Real], ao_values: &[Real], nao: usize) -> Real {
    let mut total = 0.0;
    let mut packed_idx = 0usize;
    for mu in 0..nao {
        let phi_mu = ao_values[mu];
        total += packed_density[packed_idx] * phi_mu * phi_mu;
        packed_idx += 1;
        for nu in mu + 1..nao {
            total += packed_density[packed_idx] * phi_mu * ao_values[nu];
            packed_idx += 1;
        }
    }
    total
}

fn validate_structure_atoms(structure: &Structure) -> Result<()> {
    if structure.elements.len() != structure.natoms || structure.positions.len() != structure.natoms
    {
        return Err(Error::InvalidInput(format!(
            "structure atom arrays do not match natoms={}",
            structure.natoms
        )));
    }
    Ok(())
}

fn validate_grid(grid: &CubeGrid) -> Result<usize> {
    let len = grid_len(grid)?;
    ensure_finite("cube origin", &grid.origin)?;
    for (axis, vector) in grid.axes.iter().enumerate() {
        ensure_finite(&format!("cube axis {axis}"), vector)?;
    }
    Ok(len)
}

fn grid_len(grid: &CubeGrid) -> Result<usize> {
    if grid.dims.contains(&0) {
        return Err(Error::InvalidInput(
            "cube grid dimensions must be positive".to_string(),
        ));
    }
    grid.dims
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| Error::InvalidInput("cube grid size overflows usize".to_string()))
}

fn ensure_finite(label: &str, values: &[Real; 3]) -> Result<()> {
    if let Some((idx, value)) = values
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "{label} component {idx} is not finite: {value}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};

    #[test]
    fn automatic_periodic_cube_grid_follows_the_lattice_cell() {
        let lattice = Lattice::new(Matrix3::new(4.0, 1.0, 0.0, 0.0, 5.0, 0.5, 0.0, 0.0, 6.0));
        let structure = Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.2, 0.3, 0.4)])
            .unwrap()
            .with_lattice(lattice.clone(), PeriodicBoundary::Bulk);

        let grid = automatic_cube_grid(
            &structure,
            CubeGridSettings {
                spacing: 1.0,
                padding: 9.0,
            },
        )
        .unwrap();

        assert_eq!(grid.origin, [0.0, 0.0, 0.0]);
        for axis in 0..3 {
            let reconstructed = [
                grid.axes[axis][0] * grid.dims[axis] as Real,
                grid.axes[axis][1] * grid.dims[axis] as Real,
                grid.axes[axis][2] * grid.dims[axis] as Real,
            ];
            assert_eq!(reconstructed[0], lattice.vectors[(0, axis)]);
            assert_eq!(reconstructed[1], lattice.vectors[(1, axis)]);
            assert_eq!(reconstructed[2], lattice.vectors[(2, axis)]);
        }
    }

    #[test]
    fn cube_grid_settings_reject_nonphysical_values() {
        assert!(CubeGridSettings::new(0.0, 1.0).is_err());
        assert!(CubeGridSettings::new(1.0, -1.0).is_err());
        assert_eq!(
            CubeGridSettings::new(0.75, 3.0).unwrap(),
            CubeGridSettings {
                spacing: 0.75,
                padding: 3.0,
            }
        );
    }

    #[test]
    fn cube_writer_formats_header_atoms_and_values() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let grid = CubeGrid {
            origin: [-1.0, -2.0, -3.0],
            axes: [[0.5, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.7]],
            dims: [2, 1, 1],
        };
        let mut bytes = Vec::new();

        write_cube(
            &mut bytes,
            &structure,
            &grid,
            &[1.25, -0.5],
            "density",
            "generated by tb.rs",
        )
        .unwrap();

        let text = String::from_utf8(bytes).unwrap();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines[0], "density");
        assert_eq!(lines[1], "generated by tb.rs");
        assert!(lines[2].contains("    1"));
        assert!(lines[2].contains("-1.000000"));
        assert!(lines[3].contains("    2"));
        assert!(lines[3].contains("0.500000"));
        assert!(lines[6].trim_start().starts_with("1 "));
        assert!(text.contains("1.250000E"));
        assert!(text.contains("-5.000000E"));
    }

    #[test]
    fn density_cube_writer_formats_finite_density_values() {
        use crate::basis::BasisSet;
        use crate::electronic::ElectronicState;

        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        wfn.density[0] = Array2::eye(basis.nao());
        let grid = CubeGrid {
            origin: [0.0, 0.0, 0.0],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dims: [1, 1, 1],
        };
        let mut bytes = Vec::new();

        write_density_cube(
            &mut bytes,
            &structure,
            &basis,
            &wfn,
            &grid,
            "density",
            "generated by tb.rs",
        )
        .unwrap();

        let text = String::from_utf8(bytes).unwrap();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines[0], "density");
        assert_eq!(lines[1], "generated by tb.rs");
        assert!(lines[2].trim_start().starts_with("1 "));
        let values = lines[7..]
            .iter()
            .flat_map(|line| line.split_whitespace())
            .map(|token| token.parse::<Real>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(values.len(), 1);
        assert!(values[0].is_finite());
        assert!(values[0] > 0.0);
    }

    #[test]
    fn density_quadratic_form_preserves_full_matrix_semantics() {
        let matrix = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let packed = pack_density_channels(&[matrix], 2).unwrap();
        let ao_values = [5.0, 7.0];
        let expected = 5.0 * (1.0 * 5.0 + 2.0 * 7.0) + 7.0 * (3.0 * 5.0 + 4.0 * 7.0);

        let actual = density_quadratic_form(&packed, &ao_values, 2);

        assert_eq!(actual, expected);
    }

    #[test]
    fn cube_value_writer_batches_six_values_per_io_write() {
        struct CountingWriter {
            writes: usize,
            bytes: Vec<u8>,
        }

        impl Write for CountingWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.writes += 1;
                self.bytes.extend_from_slice(buf);
                Ok(buf.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let mut writer = CountingWriter {
            writes: 0,
            bytes: Vec::new(),
        };
        {
            let mut values = CubeValueWriter::new(&mut writer);
            for value in 0..12 {
                values.push_unchecked(value as Real, value).unwrap();
            }
            values.finish().unwrap();
        }

        let text = String::from_utf8(writer.bytes).unwrap();
        assert_eq!(writer.writes, 2);
        assert_eq!(text.lines().count(), 2);
    }

    #[test]
    fn shell_values_follow_integral_ao_order() {
        let mut p_values = vec![0.0; 3];
        fill_shell_values(1, 0, [2.0, 3.0, 5.0], 7.0, &mut p_values).unwrap();
        assert_eq!(p_values, vec![21.0, 35.0, 14.0]);

        let mut d_values = vec![0.0; 5];
        fill_shell_values(2, 0, [2.0, 3.0, 5.0], 1.0, &mut d_values).unwrap();
        let sqrt_3 = 1.732_050_807_568_877_2;
        let half_sqrt_3 = 0.866_025_403_784_438_6;
        let expected_d = [
            sqrt_3 * 2.0 * 3.0,
            sqrt_3 * 3.0 * 5.0,
            -0.5 * 4.0 - 0.5 * 9.0 + 25.0,
            sqrt_3 * 2.0 * 5.0,
            half_sqrt_3 * 4.0 - half_sqrt_3 * 9.0,
        ];
        for (actual, expected) in d_values.iter().zip(expected_d) {
            assert!((actual - expected).abs() <= 1.0e-12);
        }

        let mut f_values = vec![0.0; 7];
        fill_shell_values(3, 0, [2.0, 3.0, 5.0], 1.0, &mut f_values).unwrap();
        let sqrt_3_8 = (3.0_f64 / 8.0).sqrt();
        let sqrt_5_8 = (5.0_f64 / 8.0).sqrt();
        let sqrt_6 = 6.0_f64.sqrt();
        let sqrt_15 = 15.0_f64.sqrt();
        let sqrt_15_4 = (15.0_f64 / 4.0).sqrt();
        let sqrt_45_8 = (45.0_f64 / 8.0).sqrt();
        let expected = [
            -sqrt_5_8 * 3.0_f64.powi(3) + sqrt_45_8 * 2.0_f64.powi(2) * 3.0,
            sqrt_15 * 2.0 * 3.0 * 5.0,
            -sqrt_3_8 * 3.0_f64.powi(3) - sqrt_3_8 * 2.0_f64.powi(2) * 3.0
                + sqrt_6 * 3.0 * 5.0_f64.powi(2),
            5.0_f64.powi(3) - 1.5 * 2.0_f64.powi(2) * 5.0 - 1.5 * 3.0_f64.powi(2) * 5.0,
            -sqrt_3_8 * 2.0_f64.powi(3) - sqrt_3_8 * 2.0 * 3.0_f64.powi(2)
                + sqrt_6 * 2.0 * 5.0_f64.powi(2),
            sqrt_15_4 * 2.0_f64.powi(2) * 5.0 - sqrt_15_4 * 3.0_f64.powi(2) * 5.0,
            sqrt_5_8 * 2.0_f64.powi(3) - sqrt_45_8 * 2.0 * 3.0_f64.powi(2),
        ];
        for (actual, expected) in f_values.iter().zip(expected) {
            assert!((actual - expected).abs() <= 1.0e-12);
        }
    }
}
