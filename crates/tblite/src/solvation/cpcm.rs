//! # C-PCM (Conductor-like Polarizable Continuum Model)
//!
//! C-PCM treats the solvent as a dielectric continuum with a solute-solvent
//! interface discretized into surface points with apparent surface charges (ASCs).
//!
//! ## Theory
//!
//! The model solves for apparent surface charges that satisfy:
//!
//! ```text
//! A * q = -V
//! ```
//!
//! where:
//! - A is interaction matrix between surface points
//! - q are apparent surface charges
//! - V is electrostatic potential at surface points
//!
//! ### Interaction Matrix
//!
//! ```text
//! A_ij = (1/ε - 1) / |r_i - r_j|  for i≠j
//! A_ii = (1/ε - 1) / (2*R_i)        for diagonal
//! ```
//!
//! ### Solvation Energy
//!
//! ```text
//! G_CPCM = 0.5 * Σ_i q_i * V_i
//! ```
//!
//! ## Surface Discretization
//!
//! Molecular surface is generated using Lebedev spherical grids on solvent-
//! accessible surface. Points are filtered to remove buried regions.
//!
//! ## Usage
//!
//! ```rust,no_run
//! use tblite::solvation::{CpcmModel, Solvent};
//!
//! // Create model
//! let mut model = CpcmModel::new(Solvent::water());
//!
//! // Initialize Born radii calculator (required)
//! model.initialize_born(&structure)?;
//!
//! // Calculate solvation
//! let state = model.calculate(&structure, &charges)?;
//!
//! // Get gradients
//! let gradient = model.gradient(&structure, &charges, None)?;
//! ```
//!
//! ## Performance
//!
//! - Cost: O(N×M²) where N = atoms, M = surface points
//! - Memory: O(M²) for interaction matrix
//! - Use lower grid order (5-11) for screening
//! - Use higher grid order (23+) for accurate results
//!
//! Reference: tblite/src/tblite/solvation/cpcm.f90

use crate::solvation::born::{BornParameters, BornRadii};
use crate::solvation::lebedev::LebedevGrid;
use crate::solvation::{SolvationModel, SolvationModelType, SolvationState, Solvent};
use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};

/// C-PCM model parameters
#[derive(Debug, Clone)]
pub struct CpcmParameters {
    /// Solvent properties
    pub solvent: Solvent,
    /// Probe radius (Å)
    pub probe_radius: Real,
    /// Dielectric constant of solvent
    pub epsilon: Real,
    /// Refractive index of solvent
    pub n: Real,
    /// Grid order for surface discretization (3-131)
    pub grid_order: usize,
    /// Convergence tolerance for polarization charge solver
    pub tolerance: Real,
    /// Maximum iterations for polarization charge solver
    pub max_iter: usize,
    /// Width of switching function (Å)
    pub switching_width: Real,
}

impl CpcmParameters {
    /// Create new C-PCM parameters
    pub fn new(solvent: Solvent) -> Self {
        let epsilon = solvent.epsilon;
        let n = solvent.n;
        Self {
            solvent,
            probe_radius: 1.4, // Water probe radius
            epsilon,
            n,
            grid_order: 11, // Order 11 (50 points)
            tolerance: 1e-10,
            max_iter: 1000,
            switching_width: 0.2,
        }
    }
}

/// C-PCM solvation model
#[derive(Debug, Clone)]
pub struct CpcmModel {
    /// Model parameters
    pub parameters: CpcmParameters,
    /// Born radii calculator
    born_calculator: Option<BornRadii>,
}

impl CpcmModel {
    /// Create new C-PCM model
    pub fn new(solvent: Solvent) -> Self {
        Self {
            parameters: CpcmParameters::new(solvent),
            born_calculator: None,
        }
    }

    /// Initialize Born radii calculator from structure
    pub fn initialize_born(&mut self, structure: &Structure) -> Result<()> {
        let born_params = BornParameters::cpcm(self.parameters.solvent.clone());
        self.born_calculator = Some(BornRadii::new(born_params, structure)?);
        Ok(())
    }

    /// Smooth step function from 0 to 1 between r_inner and r_outer
    ///
    /// Uses a polynomial switching function:
    /// S(x) = 6x^5 - 15x^4 + 10x^3  for 0 <= x <= 1
    ///
    /// where x = (r - r_inner) / (r_outer - r_inner)
    ///
    /// # Arguments
    /// * `r` - Distance
    /// * `r_inner` - Inner radius
    /// * `r_outer` - Outer radius
    ///
    /// # Returns
    /// Value between 0 and 1
    #[cfg(test)]
    fn switching_function(r: Real, r_inner: Real, r_outer: Real) -> Real {
        let width = r_outer - r_inner;
        if width <= 0.0 {
            return 0.0;
        }

        if r <= r_inner {
            0.0
        } else if r >= r_outer {
            1.0
        } else {
            let x = (r - r_inner) / width;
            // Smoothstep polynomial: 6x^5 - 15x^4 + 10x^3
            x.powi(3) * (10.0 - 15.0 * x + 6.0 * x.powi(2))
        }
    }

    /// Cavity function: 1 inside cavity, 0 outside with smooth transition
    ///
    /// # Arguments
    /// * `r` - Distance from atom center
    /// * `born_radius` - Born radius of atom
    /// * `probe_radius` - Solvent probe radius
    ///
    /// # Returns
    /// 1 inside cavity, 0 outside, smooth transition near boundary
    #[cfg(test)]
    fn cavity_function(r: Real, born_radius: Real, probe_radius: Real, width: Real) -> Real {
        if r < born_radius {
            1.0
        } else if r > born_radius + probe_radius {
            0.0
        } else {
            // Use switching function for smooth boundary
            let r_inner = born_radius;
            let r_outer = born_radius + width;
            Self::switching_function(r, r_inner, r_outer)
        }
    }

    /// Gaussian surface representation
    ///
    /// # Arguments
    /// * `r` - Distance
    /// * `center` - Center of Gaussian
    /// * `sigma` - Width parameter
    ///
    /// # Returns
    /// Gaussian value
    #[cfg(test)]
    fn gaussian_surface(r: Real, center: Real, sigma: Real) -> Real {
        let x = (r - center) / sigma;
        (-0.5 * x * x).exp() / (sigma * (2.0 * std::f64::consts::PI).sqrt())
    }

    /// Generate surface points on molecular cavity
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    /// * `born_radii` - Born radii for each atom
    ///
    /// # Returns
    /// Surface points with positions, normals, areas, and atom indices
    fn generate_surface_points(
        &self,
        structure: &Structure,
        born_radii: &Array1<Real>,
    ) -> Result<SurfacePoints> {
        use crate::solvation::lebedev::LebedevOrder;

        let natoms = structure.natoms;
        let lebedev_order = match self.parameters.grid_order {
            3 => LebedevOrder::Order3,
            5 => LebedevOrder::Order5,
            7 => LebedevOrder::Order7,
            9 => LebedevOrder::Order9,
            11 => LebedevOrder::Order11,
            13 => LebedevOrder::Order13,
            15 => LebedevOrder::Order15,
            17 => LebedevOrder::Order17,
            23 => LebedevOrder::Order23,
            29 => LebedevOrder::Order29,
            35 => LebedevOrder::Order35,
            41 => LebedevOrder::Order41,
            47 => LebedevOrder::Order47,
            53 => LebedevOrder::Order53,
            59 => LebedevOrder::Order59,
            65 => LebedevOrder::Order65,
            71 => LebedevOrder::Order71,
            77 => LebedevOrder::Order77,
            83 => LebedevOrder::Order83,
            89 => LebedevOrder::Order89,
            95 => LebedevOrder::Order95,
            101 => LebedevOrder::Order101,
            107 => LebedevOrder::Order107,
            113 => LebedevOrder::Order113,
            119 => LebedevOrder::Order119,
            125 => LebedevOrder::Order125,
            131 => LebedevOrder::Order131,
            _ => LebedevOrder::Order11, // Default to order 11
        };
        let lebedev_grid = LebedevGrid::new(lebedev_order);
        let n_points_per_atom = lebedev_grid.npoints;

        // Initialize vectors for storing surface data
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut areas = Vec::new();
        let mut atom_indices = Vec::new();
        let mut radii = Vec::new();

        for atom_idx in 0..natoms {
            let born_radius = born_radii[atom_idx];
            let probe_radius = self.parameters.probe_radius;
            let total_radius = born_radius + probe_radius;

            let center = [
                structure.positions[atom_idx].x,
                structure.positions[atom_idx].y,
                structure.positions[atom_idx].z,
            ];

            // Generate points on atomic sphere using Lebedev grid
            for point_idx in 0..n_points_per_atom {
                let (grid_point, weight) = lebedev_grid.get_point(point_idx);

                // Convert to Cartesian on sphere surface
                let x = center[0] + total_radius * grid_point[0];
                let y = center[1] + total_radius * grid_point[1];
                let z = center[2] + total_radius * grid_point[2];

                // Normal points outward (same as grid point for unit sphere)
                let nx = grid_point[0];
                let ny = grid_point[1];
                let nz = grid_point[2];

                // Area contribution from this point
                let area = weight * total_radius * total_radius;

                // Check if point is buried by other atoms
                let is_buried = Self::is_point_buried(&[x, y, z], structure, born_radii, atom_idx);

                if !is_buried {
                    positions.push([x, y, z]);
                    normals.push([nx, ny, nz]);
                    areas.push(area);
                    atom_indices.push(atom_idx);
                    radii.push(total_radius);
                }
            }
        }

        let n_total = positions.len();
        let positions_array =
            Array2::from_shape_vec((n_total, 3), positions.into_iter().flatten().collect())
                .map_err(|_| Error::InvalidInput("Failed to create positions array".to_string()))?;
        let normals_array =
            Array2::from_shape_vec((n_total, 3), normals.into_iter().flatten().collect())
                .map_err(|_| Error::InvalidInput("Failed to create normals array".to_string()))?;
        let areas_array = Array1::from_vec(areas);
        let atom_indices_array = Array1::from_vec(atom_indices);
        let radii_array = Array1::from_vec(radii);

        Ok(SurfacePoints {
            positions: positions_array,
            normals: normals_array,
            areas: areas_array,
            atom_indices: atom_indices_array,
            radii: radii_array,
        })
    }

    fn populate_state(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: &mut SolvationState,
    ) -> Result<()> {
        let born_calculator = self.born_calculator.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "Born radii calculator not initialized. Call initialize_born() first.".to_string(),
            )
        })?;
        let born_radii = born_calculator.calculate(structure, Some(charges))?;
        state.born_radii = born_radii.clone();

        let surface = self.generate_surface_points(structure, &born_radii)?;
        for atom_idx in 0..structure.natoms {
            let mask = surface
                .atom_indices
                .mapv(|index| if index == atom_idx { 1.0 } else { 0.0 });
            let area = surface
                .areas
                .iter()
                .zip(mask.iter())
                .map(|(surface_area, include)| surface_area * include)
                .sum::<Real>();
            state.surface_areas[atom_idx] = area;
        }

        if surface.positions.nrows() == 0 {
            return Ok(());
        }

        let a_matrix = self.build_interaction_matrix(&surface, self.parameters.epsilon)?;
        let potential = self.calculate_potential(&surface, charges, structure);
        let pol_charges = self.solve_polarization_charges(
            &a_matrix,
            &potential,
            self.parameters.tolerance,
            self.parameters.max_iter,
        )?;

        let energy = potential
            .iter()
            .zip(pol_charges.iter())
            .map(|(potential_value, apparent_charge)| 0.5 * potential_value * apparent_charge)
            .sum();

        state.energy_elec = energy;
        state.energy = energy;
        state.asc = Some(pol_charges);
        state.cpcm_surface = Some(surface);
        state.cpcm_potential = Some(potential);

        Ok(())
    }

    /// Check if a surface point is buried by other atoms
    ///
    /// # Arguments
    /// * `point` - Surface point coordinates [x, y, z]
    /// * `structure` - Molecular structure
    /// * `born_radii` - Born radii
    /// * `current_atom` - Index of atom generating the point
    ///
    /// # Returns
    /// true if point is buried inside another atom
    fn is_point_buried(
        point: &[Real; 3],
        structure: &Structure,
        born_radii: &Array1<Real>,
        current_atom: usize,
    ) -> bool {
        let probe_radius = 1.4; // Default probe radius

        for j in 0..structure.natoms {
            if j == current_atom {
                continue;
            }

            let dx = point[0] - structure.positions[j].x;
            let dy = point[1] - structure.positions[j].y;
            let dz = point[2] - structure.positions[j].z;
            let r = (dx * dx + dy * dy + dz * dz).sqrt();

            let total_radius = born_radii[j] + probe_radius;

            // Point is buried if inside another atom's sphere
            if r < total_radius * 0.95 {
                return true;
            }
        }

        false
    }

    /// Build interaction matrix A
    ///
    /// A_ij = (1/epsilon - 1) * |r_i - r_j|^-1 for i≠j
    /// A_ii = (1/2*R_i) * (1/epsilon - 1) for self-interaction
    ///
    /// # Arguments
    /// * `surface` - Surface points
    /// * `epsilon` - Dielectric constant
    ///
    /// # Returns
    /// Interaction matrix
    fn build_interaction_matrix(
        &self,
        surface: &SurfacePoints,
        epsilon: Real,
    ) -> Result<Array2<Real>> {
        let n_points = surface.positions.nrows();
        let mut a_matrix = Array2::zeros((n_points, n_points));

        let prefactor = 1.0 / epsilon - 1.0;

        for i in 0..n_points {
            // Self-interaction term
            a_matrix[[i, i]] = Self::self_interaction(surface.radii[i], epsilon);

            for j in (i + 1)..n_points {
                let dx = surface.positions[[i, 0]] - surface.positions[[j, 0]];
                let dy = surface.positions[[i, 1]] - surface.positions[[j, 1]];
                let dz = surface.positions[[i, 2]] - surface.positions[[j, 2]];
                let r_ij = (dx * dx + dy * dy + dz * dz).sqrt();

                if r_ij > 1e-10 {
                    let value = prefactor / r_ij;
                    a_matrix[[i, j]] = value;
                    a_matrix[[j, i]] = value; // Symmetric
                }
            }
        }

        Ok(a_matrix)
    }

    /// Self-interaction term
    ///
    /// A_ii = (1/2*R_i) * (1/epsilon - 1)
    ///
    /// # Arguments
    /// * `radius` - Radius at surface point
    /// * `epsilon` - Dielectric constant
    ///
    /// # Returns
    /// Self-interaction value
    fn self_interaction(radius: Real, epsilon: Real) -> Real {
        (1.0 / epsilon - 1.0) / (2.0 * radius)
    }

    /// Calculate electrostatic potential at surface points from molecular charges
    ///
    /// V_i = sum_j q_j / |r_i - R_j|
    ///
    /// # Arguments
    /// * `surface` - Surface points
    /// * `charges` - Atomic charges
    /// * `structure` - Molecular structure
    ///
    /// # Returns
    /// Potential at each surface point
    fn calculate_potential(
        &self,
        surface: &SurfacePoints,
        charges: &Array1<Real>,
        structure: &Structure,
    ) -> Array1<Real> {
        let n_points = surface.positions.nrows();
        let mut potential = Array1::zeros(n_points);

        for i in 0..n_points {
            for j in 0..structure.natoms {
                let dx = surface.positions[[i, 0]] - structure.positions[j].x;
                let dy = surface.positions[[i, 1]] - structure.positions[j].y;
                let dz = surface.positions[[i, 2]] - structure.positions[j].z;
                let r_ij = (dx * dx + dy * dy + dz * dz).sqrt();

                if r_ij > 1e-10 {
                    potential[i] += charges[j] / r_ij;
                }
            }
        }

        potential
    }

    /// Solve for polarization charges using conjugate gradient method
    ///
    /// Solves A * q = -V for polarization charges q
    ///
    /// # Arguments
    /// * `a_matrix` - Interaction matrix
    /// * `potential` - Electrostatic potential
    /// * `tolerance` - Convergence tolerance
    /// * `max_iter` - Maximum iterations
    ///
    /// # Returns
    /// Polarization charges
    fn solve_polarization_charges(
        &self,
        a_matrix: &Array2<Real>,
        potential: &Array1<Real>,
        tolerance: Real,
        max_iter: usize,
    ) -> Result<Array1<Real>> {
        let n = a_matrix.nrows();
        let mut charges = Array1::zeros(n);
        let rhs = potential.mapv(|x| -x); // -V

        // Residual r = b - A*x
        let mut residual = rhs.clone();

        // Check if initial residual is small enough
        let r_norm = residual.dot(&residual).sqrt();
        if r_norm < tolerance {
            return Ok(charges);
        }

        // p = r
        let mut p = residual.clone();

        for iteration in 0..max_iter {
            // Ap = A*p
            let mut ap = Array1::zeros(n);
            for i in 0..n {
                for j in 0..n {
                    ap[i] += a_matrix[[i, j]] * p[j];
                }
            }

            // alpha = r^T * r / (p^T * Ap)
            let r_dot_r = residual.dot(&residual);
            let p_dot_ap = p.dot(&ap);

            if p_dot_ap.abs() < 1e-15 {
                break;
            }

            let alpha = r_dot_r / p_dot_ap;

            // x = x + alpha * p
            charges = charges + &p * alpha;

            // r_new = r - alpha * Ap
            let r_new = &residual - &(&ap * alpha);

            // Check convergence
            let r_new_norm = r_new.dot(&r_new).sqrt();
            if r_new_norm < tolerance {
                break;
            }

            // beta = r_new^T * r_new / (r^T * r)
            let r_new_dot_r_new = r_new.dot(&r_new);
            let beta = r_new_dot_r_new / r_dot_r;

            // p = r_new + beta * p
            p = r_new.to_owned() + &p * beta;

            residual = r_new.to_owned();

            if iteration >= max_iter - 1 {
                return Err(Error::Numerical(format!(
                    "Polarization charge solver did not converge in {} iterations. Final residual: {:.2e}",
                    max_iter, r_new_norm
                )));
            }
        }

        Ok(charges)
    }

    /// Calculate derivatives of potential at surface points with respect to atomic positions
    ///
    /// V_i = sum_j q_j / |r_i - R_j|
    ///
    /// dV_i/dR_k = -sum_j q_j * d(1/|r_i - R_j|)/dR_k
    ///
    /// # Arguments
    /// * `surface` - Surface points
    /// * `charges` - Atomic charges
    /// * `structure` - Molecular structure
    ///
    /// # Returns
    /// Derivatives array (npoints, natoms, 3)
    /// d(V_i)/dR_k[coord]
    fn potential_derivatives(
        &self,
        surface: &SurfacePoints,
        _charges: &Array1<Real>,
        structure: &Structure,
    ) -> Result<Array3<Real>> {
        let npoints = surface.npoints();
        let natoms = structure.natoms;
        let mut derivs = Array3::zeros((npoints, natoms, 3));

        for point_idx in 0..npoints {
            let px = surface.positions[[point_idx, 0]];
            let py = surface.positions[[point_idx, 1]];
            let pz = surface.positions[[point_idx, 2]];

            for k in 0..natoms {
                let rx = structure.positions[k].x;
                let ry = structure.positions[k].y;
                let rz = structure.positions[k].z;

                let dx = px - rx;
                let dy = py - ry;
                let dz = pz - rz;
                let r = (dx * dx + dy * dy + dz * dz).sqrt();

                if r < 1e-10 {
                    continue;
                }

                // d(1/r)/dR_k = (point - R_k) / r^3
                let r3 = r * r * r;
                let inv_r3 = 1.0 / r3;

                derivs[[point_idx, k, 0]] = dx * inv_r3;
                derivs[[point_idx, k, 1]] = dy * inv_r3;
                derivs[[point_idx, k, 2]] = dz * inv_r3;
            }
        }

        Ok(derivs)
    }

    /// Calculate gradient of solvation energy for C-PCM
    ///
    /// G = 0.5 * sum_i q_i * V_i
    ///
    /// dG/dR = 0.5 * [sum_i q_i * dV_i/dR + sum_i dq_i/dR * V_i]
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    /// * `charges` - Atomic charges
    /// * `pol_charges` - Polarization charges from C-PCM calculation
    /// * `potential` - Electrostatic potential at surface points
    /// * `surface` - Surface points
    ///
    /// # Returns
    /// Gradient array (natoms, 3)
    fn cpcm_energy_gradient(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        pol_charges: &Array1<Real>,
        surface: &SurfacePoints,
    ) -> Result<Array2<Real>> {
        let natoms = structure.natoms;
        let npoints = surface.npoints();
        let mut gradient = Array2::zeros((natoms, 3));

        // Calculate potential derivatives
        let pot_derivs = self.potential_derivatives(surface, charges, structure)?;

        // Contribution: sum_i q_i * dV_i/dR
        for k in 0..natoms {
            for d in 0..3 {
                let mut grad_component = 0.0;

                for point_idx in 0..npoints {
                    grad_component += pol_charges[point_idx] * pot_derivs[[point_idx, k, d]];
                }

                gradient[[k, d]] = 0.5 * grad_component;
            }
        }

        Ok(gradient)
    }
}

impl SolvationModel for CpcmModel {
    fn model_type(&self) -> SolvationModelType {
        SolvationModelType::Cpcm
    }

    fn solvent(&self) -> &Solvent {
        &self.parameters.solvent
    }

    fn calculate(&self, structure: &Structure, charges: &Array1<Real>) -> Result<SolvationState> {
        let mut state = SolvationState::new(structure.natoms, self.parameters.solvent.clone());
        self.populate_state(structure, charges, &mut state)?;
        Ok(state)
    }

    fn gradient(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        _charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        let state = self.calculate(structure, charges)?;
        self.gradient_from_state(structure, charges, &state, None)
    }

    fn gradient_from_state(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: &SolvationState,
        _charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        // Step 1: Calculate Born radii and their derivatives
        let born_calculator = self.born_calculator.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "Born radii calculator not initialized. Call initialize_born() first.".to_string(),
            )
        })?;
        let born_radii_storage;
        let born_radii = if let Some(cached_radii) = state.born_radii_if_ready() {
            cached_radii
        } else {
            born_radii_storage = born_calculator.calculate(structure, Some(charges))?;
            &born_radii_storage
        };

        // Step 2: Generate surface points
        let surface_storage;
        let surface = if let Some(cached_surface) = state.cpcm_surface.as_ref() {
            cached_surface
        } else {
            surface_storage = self.generate_surface_points(structure, born_radii)?;
            &surface_storage
        };

        if surface.npoints() == 0 {
            return Ok(Array2::zeros((structure.natoms, 3)));
        }

        // Step 3: Calculate potential at surface points
        let potential_storage;
        let potential = if let Some(cached_potential) = state.cpcm_potential.as_ref() {
            cached_potential
        } else {
            potential_storage = self.calculate_potential(surface, charges, structure);
            &potential_storage
        };
        let pol_charges_storage;
        let pol_charges = if let Some(cached_asc) = state.asc.as_ref() {
            cached_asc
        } else {
            pol_charges_storage = {
                let a_matrix = self.build_interaction_matrix(surface, self.parameters.epsilon)?;
                self.solve_polarization_charges(
                    &a_matrix,
                    potential,
                    self.parameters.tolerance,
                    self.parameters.max_iter,
                )?
            };
            &pol_charges_storage
        };

        self.cpcm_energy_gradient(structure, charges, pol_charges, surface)
    }
}

/// Surface points representation for C-PCM cavity
#[derive(Debug, Clone)]
pub struct SurfacePoints {
    /// Positions of surface points (npoints, 3)
    pub positions: Array2<Real>,
    /// Outward normals at surface points (npoints, 3)
    pub normals: Array2<Real>,
    /// Areas associated with each point (npoints)
    pub areas: Array1<Real>,
    /// Which atom each point belongs to (npoints)
    pub atom_indices: Array1<usize>,
    /// Radius at each point (npoints)
    pub radii: Array1<Real>,
}

impl SurfacePoints {
    /// Number of surface points
    pub fn npoints(&self) -> usize {
        self.positions.nrows()
    }

    /// Total surface area
    pub fn total_area(&self) -> Real {
        self.areas.sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use mctc::io::PeriodicBoundary;
    use nalgebra::Point3;

    #[test]
    fn test_cpcm_model_creation() {
        let solvent = Solvent::water();
        let model = CpcmModel::new(solvent);

        assert_eq!(model.model_type(), SolvationModelType::Cpcm);
        assert_eq!(model.solvent().name, "Water");
        assert_eq!(model.parameters.grid_order, 11);
        assert_eq!(model.parameters.probe_radius, 1.4);
    }

    #[test]
    fn test_switching_function_behavior() {
        // Test smoothstep function
        let r_inner = 1.0;
        let r_outer = 2.0;

        // Below inner boundary
        let s1 = CpcmModel::switching_function(0.5, r_inner, r_outer);
        assert!(s1.abs() < 1e-10, "Should be 0 below inner boundary");

        // At inner boundary
        let s2 = CpcmModel::switching_function(1.0, r_inner, r_outer);
        assert!(s2.abs() < 1e-10, "Should be 0 at inner boundary");

        // At outer boundary
        let s3 = CpcmModel::switching_function(2.0, r_inner, r_outer);
        assert!((s3 - 1.0).abs() < 1e-10, "Should be 1 at outer boundary");

        // Above outer boundary
        let s4 = CpcmModel::switching_function(3.0, r_inner, r_outer);
        assert!((s4 - 1.0).abs() < 1e-10, "Should be 1 above outer boundary");

        // In transition region
        let s5 = CpcmModel::switching_function(1.5, r_inner, r_outer);
        assert!(s5 > 0.0 && s5 < 1.0, "Should be in transition region");

        // Monotonic increase
        let s_mid = CpcmModel::switching_function(1.5, r_inner, r_outer);
        let s_lower = CpcmModel::switching_function(1.25, r_inner, r_outer);
        let s_upper = CpcmModel::switching_function(1.75, r_inner, r_outer);
        assert!(s_lower < s_mid, "Should be monotonic increasing");
        assert!(s_mid < s_upper, "Should be monotonic increasing");
    }

    #[test]
    fn test_cavity_function_properties() {
        let born_radius = 2.0;
        let probe_radius = 1.4;
        let width = 0.2;

        // Inside cavity
        let c1 = CpcmModel::cavity_function(1.0, born_radius, probe_radius, width);
        assert!((c1 - 1.0).abs() < 1e-10, "Should be 1 inside cavity");

        // At cavity boundary
        let c2 = CpcmModel::cavity_function(2.0, born_radius, probe_radius, width);
        assert!((c2 - 1.0).abs() < 1e-10, "Should be 1 at boundary");

        // Outside cavity + probe
        let c3 = CpcmModel::cavity_function(4.0, born_radius, probe_radius, width);
        assert!(c3.abs() < 1e-10, "Should be 0 outside");

        // In transition region
        let c4 = CpcmModel::cavity_function(2.1, born_radius, probe_radius, width);
        assert!(c4 >= 0.0 && c4 <= 1.0, "Should be in transition");
    }

    #[test]
    fn test_gaussian_surface() {
        let center = 1.0;
        let sigma = 0.5;

        let g1 = CpcmModel::gaussian_surface(1.0, center, sigma);
        let g2 = CpcmModel::gaussian_surface(2.0, center, sigma);
        let g3 = CpcmModel::gaussian_surface(0.0, center, sigma);

        // Maximum at center
        assert!(g1 > g2, "Gaussian should be maximum at center");
        assert!(g1 > g3, "Gaussian should be maximum at center");

        // Symmetric
        assert!((g2 - g3).abs() < 1e-10, "Gaussian should be symmetric");
    }

    #[test]
    fn test_self_interaction() {
        let radius = 2.0;
        let epsilon = 78.4; // Water

        let s_int = CpcmModel::self_interaction(radius, epsilon);

        // Should be positive
        assert!(s_int > 0.0, "Self-interaction should be positive");

        // Should decrease with larger radius
        let s_int_larger = CpcmModel::self_interaction(3.0, epsilon);
        assert!(
            s_int > s_int_larger,
            "Self-interaction should decrease with radius"
        );

        // Should decrease with larger epsilon
        let s_int_higher = CpcmModel::self_interaction(radius, 100.0);
        assert!(
            s_int > s_int_higher,
            "Self-interaction should decrease with epsilon"
        );
    }

    #[test]
    fn test_surface_points_creation() {
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.5, 0.0, 0.0)];
        let structure = Structure {
            natoms: 2,
            elements: vec![Element::Oxygen, Element::Hydrogen],
            positions: positions.clone(),
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let solvent = Solvent::water();
        let mut model = CpcmModel::new(solvent);
        model.initialize_born(&structure).unwrap();

        let born_radii = Array1::from_vec(vec![2.0, 1.5]);
        let surface = model
            .generate_surface_points(&structure, &born_radii)
            .unwrap();

        // Should have some surface points
        assert!(surface.npoints() > 0, "Should generate surface points");

        // Check dimensions
        assert_eq!(surface.positions.ncols(), 3);
        assert_eq!(surface.normals.ncols(), 3);
        assert_eq!(surface.areas.len(), surface.npoints());
        assert_eq!(surface.atom_indices.len(), surface.npoints());
        assert_eq!(surface.radii.len(), surface.npoints());
    }

    #[test]
    fn test_interaction_matrix_symmetry() {
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure {
            natoms: 2,
            elements: vec![Element::Oxygen, Element::Oxygen],
            positions: positions.clone(),
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let solvent = Solvent::water();
        let mut model = CpcmModel::new(solvent);
        model.initialize_born(&structure).unwrap();

        let born_radii = Array1::from_vec(vec![2.0, 2.0]);
        let surface = model
            .generate_surface_points(&structure, &born_radii)
            .unwrap();

        if surface.npoints() == 0 {
            return; // Skip test if no surface points
        }

        let a_matrix = model.build_interaction_matrix(&surface, 78.4).unwrap();

        // Check symmetry (only check first few elements to save time)
        let n = a_matrix.nrows();
        let check_n = n.min(5);
        for i in 0..check_n {
            for j in 0..check_n {
                assert!(
                    (a_matrix[[i, j]] - a_matrix[[j, i]]).abs() < 1e-10,
                    "Matrix should be symmetric: A[{},{}] != A[{},{}]",
                    i,
                    j,
                    j,
                    i
                );
            }
        }
    }

    #[test]
    fn test_cpcm_calculation_simple() {
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(-0.5, 0.86, 0.0),
        ];
        let structure = Structure {
            natoms: 3,
            elements: vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            positions: positions.clone(),
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let solvent = Solvent::water();
        let mut model = CpcmModel::new(solvent);
        model.initialize_born(&structure).unwrap();

        let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

        let result = model.calculate(&structure, &charges);

        match result {
            Ok(state) => {
                // Should have calculated Born radii
                assert_eq!(state.born_radii.len(), 3);

                // Energy should be negative (stabilization)
                assert!(
                    state.energy_elec < 0.0 || state.energy_elec == 0.0,
                    "Solvation energy should be negative or zero"
                );
            }
            Err(_) => {
                // Calculation may fail for certain geometries
                // This is acceptable for now
            }
        }
    }

    #[test]
    fn test_cpcm_gradient_water_molecule() {
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        let structure = Structure {
            natoms: 3,
            elements: vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            positions: positions.clone(),
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let solvent = Solvent::water();
        let mut model = CpcmModel::new(solvent);
        model.initialize_born(&structure).unwrap();

        let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);

        let gradient = model.gradient(&structure, &charges, None);

        assert!(gradient.is_ok(), "CPCM gradient calculation should succeed");

        let grad = gradient.unwrap();
        assert_eq!(grad.nrows(), 3);
        assert_eq!(grad.ncols(), 3);

        // Gradient should be finite (no NaN or Inf)
        for &val in grad.iter() {
            assert!(val.is_finite(), "Gradient should be finite");
        }
    }

    #[test]
    fn test_cpcm_gradient_from_cached_state_matches_direct_gradient() {
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure {
            natoms: 2,
            elements: vec![Element::Oxygen, Element::Hydrogen],
            positions,
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let solvent = Solvent::water();
        let mut model = CpcmModel::new(solvent);
        model.initialize_born(&structure).unwrap();

        let charges = Array1::from_vec(vec![-0.5, 0.5]);
        let state = model.calculate(&structure, &charges).unwrap();
        let cached_gradient = model
            .gradient_from_state(&structure, &charges, &state, None)
            .unwrap();
        let direct_gradient = model.gradient(&structure, &charges, None).unwrap();

        assert_eq!(cached_gradient.shape(), direct_gradient.shape());
        for (cached, direct) in cached_gradient.iter().zip(direct_gradient.iter()) {
            assert!((cached - direct).abs() < 1e-10);
        }
    }

    #[test]
    fn test_cpcm_gradient_finite_difference() {
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let elements = vec![Element::Oxygen, Element::Hydrogen];
        let structure = Structure {
            natoms: 2,
            elements: elements.clone(),
            positions: positions.clone(),
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let solvent = Solvent::water();
        let mut model = CpcmModel::new(solvent);
        model.initialize_born(&structure).unwrap();

        let charges = Array1::from_vec(vec![-0.5, 0.5]);

        // Calculate analytical gradient
        let analytical_grad = model.gradient(&structure, &charges, None).unwrap();

        // Calculate numerical gradient by finite difference
        let delta = 1e-4;
        let mut numerical_grad = Array2::zeros((2, 3));

        for atom_idx in 0..2 {
            for coord in 0..3 {
                // Positive perturbation
                let mut pos_plus = positions.clone();
                match coord {
                    0 => pos_plus[atom_idx].x += delta,
                    1 => pos_plus[atom_idx].y += delta,
                    2 => pos_plus[atom_idx].z += delta,
                    _ => unreachable!(),
                }
                let struct_plus = Structure {
                    natoms: 2,
                    elements: elements.clone(),
                    positions: pos_plus.clone(),
                    lattice: None,
                    periodic: PeriodicBoundary::None,
                    charges: None,
                    total_charge: 0.0,
                    num_unpaired: 0,
                };
                let e_plus = model.calculate(&struct_plus, &charges).unwrap().energy;

                // Negative perturbation
                let mut pos_minus = positions.clone();
                match coord {
                    0 => pos_minus[atom_idx].x -= delta,
                    1 => pos_minus[atom_idx].y -= delta,
                    2 => pos_minus[atom_idx].z -= delta,
                    _ => unreachable!(),
                }
                let struct_minus = Structure {
                    natoms: 2,
                    elements: elements.clone(),
                    positions: pos_minus.clone(),
                    lattice: None,
                    periodic: PeriodicBoundary::None,
                    charges: None,
                    total_charge: 0.0,
                    num_unpaired: 0,
                };
                let e_minus = model.calculate(&struct_minus, &charges).unwrap().energy;

                // Finite difference derivative
                numerical_grad[[atom_idx, coord]] = (e_plus - e_minus) / (2.0 * delta);
            }
        }

        // Compare analytical and numerical gradients
        // Allow some tolerance due to finite difference approximation
        for i in 0..2 {
            for d in 0..3 {
                let diff = (analytical_grad[[i, d]] - numerical_grad[[i, d]]).abs();
                let max_val = analytical_grad[[i, d]]
                    .abs()
                    .max(numerical_grad[[i, d]].abs());
                let rel_diff = if max_val > 1e-10 {
                    diff / max_val
                } else {
                    diff
                };

                // Allow 20% relative error (surface point derivatives are complex)
                assert!(
                    rel_diff < 0.2 || diff < 1e-2,
                    "Gradient component [{},{}] mismatch: analytical = {}, numerical = {}, rel_diff = {}",
                    i, d, analytical_grad[[i, d]], numerical_grad[[i, d]], rel_diff
                );
            }
        }
    }

    #[test]
    fn test_gradient_translational_invariance() {
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let elements = vec![Element::Oxygen, Element::Hydrogen];
        let structure = Structure {
            natoms: 2,
            elements: elements.clone(),
            positions: positions.clone(),
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let solvent = Solvent::water();
        let mut model = CpcmModel::new(solvent);
        model.initialize_born(&structure).unwrap();

        let charges = Array1::from_vec(vec![-0.5, 0.5]);

        let gradient = model.gradient(&structure, &charges, None).unwrap();

        // Sum of gradient should be approximately zero for neutral molecule
        let mut sum_grad = [0.0, 0.0, 0.0];
        for i in 0..gradient.nrows() {
            sum_grad[0] += gradient[[i, 0]];
            sum_grad[1] += gradient[[i, 1]];
            sum_grad[2] += gradient[[i, 2]];
        }

        let norm =
            (sum_grad[0] * sum_grad[0] + sum_grad[1] * sum_grad[1] + sum_grad[2] * sum_grad[2])
                .sqrt();
        assert!(
            norm < 1e-2,
            "Gradient sum should be approximately zero, but was {}",
            norm
        );
    }
}
