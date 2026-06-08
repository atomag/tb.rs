use crate::{Atoms, ElectrostaticPotential, Error, RegularGrid, Result, TbCalculator};
use mctc::env::Real;
use tblite::properties::ExcitedState;

pub trait RealSpaceCalculator {
    fn get_density_grid(&mut self, atoms: &Atoms, grid: &RegularGrid) -> Result<RegularGrid>;

    fn get_electrostatic_potential_grid(
        &mut self,
        atoms: &Atoms,
        grid: &RegularGrid,
        min_distance_bohr: Real,
    ) -> Result<RegularGrid>;

    fn get_electrostatic_potential_grid_with_density_grid(
        &mut self,
        atoms: &Atoms,
        output_grid: &RegularGrid,
        density_grid: &RegularGrid,
        min_distance_bohr: Real,
    ) -> Result<RegularGrid>;

    fn get_transition_density_grid(
        &mut self,
        _atoms: &Atoms,
        _state: &ExcitedState,
        _grid: &RegularGrid,
    ) -> Result<RegularGrid> {
        Err(Error::MissingProperty(
            "transition density grid".to_string(),
        ))
    }
}

impl RealSpaceCalculator for TbCalculator {
    fn get_density_grid(&mut self, atoms: &Atoms, grid: &RegularGrid) -> Result<RegularGrid> {
        TbCalculator::get_density_grid(self, atoms, grid)
    }

    fn get_electrostatic_potential_grid(
        &mut self,
        atoms: &Atoms,
        grid: &RegularGrid,
        min_distance_bohr: Real,
    ) -> Result<RegularGrid> {
        let density_grid = molecular_density_integration_grid(atoms, grid)?;
        self.get_electrostatic_potential_grid_with_density_grid(
            atoms,
            grid,
            &density_grid,
            min_distance_bohr,
        )
    }

    fn get_electrostatic_potential_grid_with_density_grid(
        &mut self,
        atoms: &Atoms,
        output_grid: &RegularGrid,
        density_grid: &RegularGrid,
        min_distance_bohr: Real,
    ) -> Result<RegularGrid> {
        let density = TbCalculator::get_density_grid(self, atoms, density_grid)?;
        ElectrostaticPotential::from_density_and_nuclei(
            output_grid,
            atoms,
            &density,
            None,
            min_distance_bohr,
        )
    }
}

fn molecular_density_integration_grid(
    atoms: &Atoms,
    output_grid: &RegularGrid,
) -> Result<RegularGrid> {
    let spacing = output_grid
        .axes()
        .iter()
        .map(|axis| (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt())
        .filter(|value| *value > 0.0 && value.is_finite())
        .fold(0.5, Real::min)
        .clamp(0.4, 1.0);
    let padding = 6.0;
    let mut min = [Real::INFINITY; 3];
    let mut max = [Real::NEG_INFINITY; 3];
    for position in atoms.positions() {
        update_bounds([position.x, position.y, position.z], &mut min, &mut max);
    }
    for index in 0..output_grid.len() {
        update_bounds(output_grid.point_flat(index)?, &mut min, &mut max);
    }
    for axis in 0..3 {
        min[axis] -= padding;
        max[axis] += padding;
    }

    let mut shape = [0usize; 3];
    for axis in 0..3 {
        shape[axis] = ((max[axis] - min[axis]) / spacing).ceil() as usize + 1;
    }
    let npoints = shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| {
            Error::InvalidInput("automatic ESP density grid is too large".to_string())
        })?;
    if npoints > 1_000_000 {
        return Err(Error::InvalidInput(format!(
            "automatic ESP density grid has {npoints} points; provide an explicit density grid"
        )));
    }

    RegularGrid::new(
        min,
        [
            [spacing, 0.0, 0.0],
            [0.0, spacing, 0.0],
            [0.0, 0.0, spacing],
        ],
        shape,
        vec![0.0; npoints],
    )
}

fn update_bounds(point: [Real; 3], min: &mut [Real; 3], max: &mut [Real; 3]) {
    for axis in 0..3 {
        min[axis] = min[axis].min(point[axis]);
        max[axis] = max[axis].max(point[axis]);
    }
}
