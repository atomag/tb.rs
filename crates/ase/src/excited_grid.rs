use crate::{Error, RegularGrid, Result};
use mctc::env::Real;
use nalgebra::Vector3;
use tblite::properties::ExcitedState;

#[derive(Debug, Clone, PartialEq)]
pub struct ExcitedStateRealSpace {
    pub hole_density: RegularGrid,
    pub electron_density: RegularGrid,
    pub difference_density: RegularGrid,
    pub transition_density: Option<RegularGrid>,
    pub charge_transfer_distance_bohr: Option<Real>,
}

impl ExcitedStateRealSpace {
    pub fn from_orbital_density_grids(
        state: &ExcitedState,
        orbital_density_grids: &[RegularGrid],
    ) -> Result<Self> {
        if state.dominant_transitions.is_empty() {
            return Err(Error::InvalidInput(
                "excited-state real-space analysis requires transition vectors".to_string(),
            ));
        }
        if orbital_density_grids.is_empty() {
            return Err(Error::InvalidInput(
                "excited-state real-space analysis requires orbital density grids".to_string(),
            ));
        }
        let template = &orbital_density_grids[0];
        for grid in orbital_density_grids.iter().skip(1) {
            template.ensure_compatible(grid)?;
        }

        let mut hole = vec![0.0; template.len()];
        let mut electron = vec![0.0; template.len()];
        let mut norm = 0.0;
        for transition in &state.dominant_transitions {
            if transition.occupied >= orbital_density_grids.len()
                || transition.virtual_orbital >= orbital_density_grids.len()
            {
                return Err(Error::InvalidInput(format!(
                    "transition orbital index out of bounds: occupied={}, virtual={}, grid count={}",
                    transition.occupied,
                    transition.virtual_orbital,
                    orbital_density_grids.len()
                )));
            }
            let weight = transition.weight * transition.weight;
            if weight <= 0.0 {
                continue;
            }
            let occupied = &orbital_density_grids[transition.occupied];
            let virtual_orbital = &orbital_density_grids[transition.virtual_orbital];
            for index in 0..template.len() {
                hole[index] += weight * occupied.values()[index];
                electron[index] += weight * virtual_orbital.values()[index];
            }
            norm += weight;
        }
        if norm <= 0.0 {
            return Err(Error::InvalidInput(
                "excited-state transition weights are all zero".to_string(),
            ));
        }
        let inv_norm = 1.0 / norm;
        for value in &mut hole {
            *value *= inv_norm;
        }
        for value in &mut electron {
            *value *= inv_norm;
        }

        let hole_density =
            RegularGrid::new(template.origin(), template.axes(), template.shape(), hole)?;
        let electron_density = RegularGrid::new(
            template.origin(),
            template.axes(),
            template.shape(),
            electron,
        )?;
        let difference_density = electron_density.sub(&hole_density)?;
        let charge_transfer_distance_bohr =
            charge_transfer_distance(&hole_density, &electron_density)?;

        Ok(Self {
            hole_density,
            electron_density,
            difference_density,
            transition_density: None,
            charge_transfer_distance_bohr,
        })
    }

    pub fn from_orbital_value_grids(
        state: &ExcitedState,
        orbital_value_grids: &[RegularGrid],
    ) -> Result<Self> {
        if state.dominant_transitions.is_empty() {
            return Err(Error::InvalidInput(
                "excited-state real-space analysis requires transition vectors".to_string(),
            ));
        }
        if orbital_value_grids.is_empty() {
            return Err(Error::InvalidInput(
                "excited-state real-space analysis requires orbital value grids".to_string(),
            ));
        }
        let template = &orbital_value_grids[0];
        for grid in orbital_value_grids.iter().skip(1) {
            template.ensure_compatible(grid)?;
        }

        let mut hole = vec![0.0; template.len()];
        let mut electron = vec![0.0; template.len()];
        let mut transition_density = vec![0.0; template.len()];
        let mut probability_norm = 0.0;
        for transition in &state.dominant_transitions {
            if transition.occupied >= orbital_value_grids.len()
                || transition.virtual_orbital >= orbital_value_grids.len()
            {
                return Err(Error::InvalidInput(format!(
                    "transition orbital index out of bounds: occupied={}, virtual={}, grid count={}",
                    transition.occupied,
                    transition.virtual_orbital,
                    orbital_value_grids.len()
                )));
            }
            let probability_weight = transition.weight * transition.weight;
            if probability_weight <= 0.0 {
                continue;
            }
            let occupied = &orbital_value_grids[transition.occupied];
            let virtual_orbital = &orbital_value_grids[transition.virtual_orbital];
            for index in 0..template.len() {
                let occupied_value = occupied.values()[index];
                let virtual_value = virtual_orbital.values()[index];
                hole[index] += probability_weight * occupied_value * occupied_value;
                electron[index] += probability_weight * virtual_value * virtual_value;
                transition_density[index] += transition.weight * occupied_value * virtual_value;
            }
            probability_norm += probability_weight;
        }
        if probability_norm <= 0.0 {
            return Err(Error::InvalidInput(
                "excited-state transition weights are all zero".to_string(),
            ));
        }

        let inv_probability_norm = 1.0 / probability_norm;
        for value in &mut hole {
            *value *= inv_probability_norm;
        }
        for value in &mut electron {
            *value *= inv_probability_norm;
        }
        let inv_amplitude_norm = 1.0 / probability_norm.sqrt();
        for value in &mut transition_density {
            *value *= inv_amplitude_norm;
        }

        let hole_density =
            RegularGrid::new(template.origin(), template.axes(), template.shape(), hole)?;
        let electron_density = RegularGrid::new(
            template.origin(),
            template.axes(),
            template.shape(),
            electron,
        )?;
        let transition_density = RegularGrid::new(
            template.origin(),
            template.axes(),
            template.shape(),
            transition_density,
        )?;
        let difference_density = electron_density.sub(&hole_density)?;
        let charge_transfer_distance_bohr =
            charge_transfer_distance(&hole_density, &electron_density)?;

        Ok(Self {
            hole_density,
            electron_density,
            difference_density,
            transition_density: Some(transition_density),
            charge_transfer_distance_bohr,
        })
    }
}

fn charge_transfer_distance(
    hole_density: &RegularGrid,
    electron_density: &RegularGrid,
) -> Result<Option<Real>> {
    let hole = density_center(hole_density)?;
    let electron = density_center(electron_density)?;
    Ok(hole
        .zip(electron)
        .map(|(hole, electron)| (electron - hole).norm()))
}

fn density_center(grid: &RegularGrid) -> Result<Option<Vector3<Real>>> {
    let mut center = Vector3::zeros();
    let mut weight_sum = 0.0;
    let voxel = grid.voxel_volume();
    for (index, &value) in grid.values().iter().enumerate() {
        let weight = value * voxel;
        if weight <= 0.0 {
            continue;
        }
        let point = grid.point_flat(index)?;
        center.x += weight * point[0];
        center.y += weight * point[1];
        center.z += weight * point[2];
        weight_sum += weight;
    }
    if weight_sum <= 0.0 {
        Ok(None)
    } else {
        Ok(Some(center / weight_sum))
    }
}
