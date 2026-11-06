//! Stream TB fields with the shared cube serializer.
use crate::error::{Error, Result};
use crate::fields::{validate_structure_atoms, FieldEvaluator, FieldKind};
use atomio::cube::{CubeGrid, CubeGridSettings, CubeValueWriter};
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use std::io::Write;

fn cube_error(error: std::io::Error) -> Error {
    if error.kind() == std::io::ErrorKind::InvalidInput {
        Error::InvalidInput(error.to_string())
    } else {
        Error::Io(error)
    }
}

fn cube_atoms(structure: &Structure) -> Result<Vec<atomio::cube::CubeAtom>> {
    validate_structure_atoms(structure)?;
    Ok(structure
        .elements
        .iter()
        .zip(&structure.positions)
        .map(|(element, p)| atomio::cube::CubeAtom {
            atomic_number: element.atomic_number(),
            charge: 0.0,
            position: [p.x, p.y, p.z],
        })
        .collect())
}

pub fn automatic_cube_grid(structure: &Structure, settings: CubeGridSettings) -> Result<CubeGrid> {
    validate_structure_atoms(structure)?;
    let positions = structure
        .positions
        .iter()
        .map(|p| [p.x, p.y, p.z])
        .collect::<Vec<_>>();
    let cell = if structure.periodic != PeriodicBoundary::None {
        let lattice = structure.lattice.as_ref().ok_or_else(|| {
            Error::InvalidInput("periodic cube grid requires lattice vectors".into())
        })?;
        Some(std::array::from_fn(|axis| {
            std::array::from_fn(|component| lattice.vectors[(component, axis)])
        }))
    } else {
        None
    };
    atomio::cube::automatic_cube_grid(&positions, cell, settings).map_err(cube_error)
}

fn validate_grid(grid: &CubeGrid) -> Result<usize> {
    atomio::cube::validate_grid(grid).map_err(cube_error)
}
/// Write a selected field without retaining a complete scalar grid.
pub fn write_field_cube<W: Write>(
    mut writer: W,
    evaluator: &mut FieldEvaluator<'_>,
    grid: &CubeGrid,
    kind: FieldKind,
    title: &str,
    comment: &str,
) -> Result<()> {
    let atoms = cube_atoms(evaluator.structure())?;
    let ngrid = validate_grid(grid)?;
    evaluator.evaluate_points(&[kind], &[])?;
    atomio::cube::write_cube_header(&mut writer, &atoms, grid, title, comment)
        .map_err(cube_error)?;
    let mut value_writer = CubeValueWriter::new(&mut writer, ngrid);
    evaluator.visit_grid(kind, grid, |_, value| {
        value_writer.push(value).map_err(cube_error)
    })?;
    debug_assert_eq!(value_writer.count(), ngrid);
    value_writer.finish().map_err(cube_error)
}

impl FieldEvaluator<'_> {
    fn visit_grid(
        &mut self,
        kind: FieldKind,
        grid: &CubeGrid,
        mut visit: impl FnMut(usize, Real) -> Result<()>,
    ) -> Result<()> {
        const BLOCK: usize = 4096;
        let n = validate_grid(grid)?;
        let mut points = Vec::with_capacity(BLOCK.min(n));
        let mut emitted = 0;
        for_each_grid_point(grid, |index, point| {
            points.push(point);
            if points.len() == BLOCK || index + 1 == n {
                for value in self.evaluate_points(&[kind], &points)?.remove(0) {
                    visit(emitted, value)?;
                    emitted += 1;
                }
                points.clear();
            }
            Ok(())
        })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::electronic::ElectronicState;
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};
    use ndarray::Array2;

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

        atomio::cube::write_cube(
            &mut bytes,
            &cube_atoms(&structure).unwrap(),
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

        write_field_cube(
            &mut bytes,
            &mut FieldEvaluator::new(&structure, &basis, &wfn).unwrap(),
            &grid,
            FieldKind::Density,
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
    fn streamed_density_preserves_skew_grid_order_across_blocks() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.2, -0.3, 0.4)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut state = ElectronicState::new(&basis, &structure).unwrap();
        state.density[0] = Array2::eye(basis.nao());
        let grid = CubeGrid {
            origin: [-2.0, -3.0, -1.0],
            axes: [[0.2, 0.01, 0.0], [0.0, 0.3, 0.02], [0.01, 0.0, 0.25]],
            dims: [17, 17, 15],
        };
        let mut points = Vec::new();
        for ix in 0..grid.dims[0] {
            for iy in 0..grid.dims[1] {
                for iz in 0..grid.dims[2] {
                    points.push(std::array::from_fn(|axis| {
                        grid.origin[axis]
                            + ix as Real * grid.axes[0][axis]
                            + iy as Real * grid.axes[1][axis]
                            + iz as Real * grid.axes[2][axis]
                    }));
                }
            }
        }
        let expected =
            crate::fields::evaluate_density_points(&structure, &basis, &state, &points, false)
                .unwrap();
        let mut bytes = Vec::new();
        write_field_cube(
            &mut bytes,
            &mut FieldEvaluator::new(&structure, &basis, &state).unwrap(),
            &grid,
            FieldKind::Density,
            "density",
            "Bohr",
        )
        .unwrap();
        let parsed = atomio::cube::CubeScalarField::read(bytes.as_slice()).unwrap();
        assert_eq!(parsed.grid, grid);
        assert_eq!(parsed.values.len(), expected.len());
        for (actual, expected) in parsed.values.iter().zip(expected) {
            // Cube output retains seven significant decimal digits.
            assert!((actual - expected).abs() <= 5.1e-7 * expected.abs().max(1.0e-30));
        }
    }
}
