//! Surface area calculations for implicit solvation
//!
//! This module implements methods to compute solvent-accessible surface areas (SASA)
//! and related properties for implicit solvation models.
//!
//! Reference: tblite/src/tblite/solvation/surface.f90

use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};

use super::data::get_vdw_rad_d3;
use super::lebedev::{list_bisection, LebedevGrid, LebedevOrder};
use super::Solvent;
use crate::adjlist::AdjacencyList;

const BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;

/// Tolerance for surface area calculations
const TOLSESP: Real = 1.0e-6;

/// Default offset for surface integration cutoff (in a.u.)
const DEFAULT_OFFSET: Real = 2.0 * BOHR_PER_ANGSTROM;

/// Default smoothing parameter (in a.u.)
const DEFAULT_SMOOTHING: Real = 0.3 * BOHR_PER_ANGSTROM;

/// Surface integrator for solvent accessible surface area
#[derive(Debug, Clone)]
pub struct SurfaceIntegrator {
    /// Number of angular grid points
    pub nang: usize,
    /// Angular grid coordinates (3, nang)
    pub ang_grid: Array2<Real>,
    /// Angular grid weights
    pub ang_weight: Array1<Real>,
    /// Cut-off radius for the nearest neighbour list
    pub srcut: Real,
    /// Van-der-Waals radii including probe radius for each atom
    pub vdwsa: Array1<Real>,
    /// Radial weights for the numerical integration
    pub wrp: Array1<Real>,
    /// Radial smoothing function bounds (2, nat)
    pub trj2: Array2<Real>,
    /// Smoothing polynomial coefficients
    pub ah0: Real,
    pub ah1: Real,
    pub ah3: Real,
}

impl SurfaceIntegrator {
    /// Create new surface integrator
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    /// * `rad` - Van-der-Waals radii for each element type
    /// * `probe` - Probe radius of the solvent
    /// * `nang` - Number of angular grid points for integration (grid order, 1-32)
    /// * `offset` - Offset for surface integration cutoff (optional)
    /// * `smoothing` - Smoothing function parameter (optional)
    pub fn new(
        structure: &Structure,
        rad: &[Real],
        probe: Real,
        nang: usize,
        offset: Option<Real>,
        smoothing: Option<Real>,
    ) -> Result<Self> {
        let nat = structure.natoms;

        let w = smoothing.unwrap_or(DEFAULT_SMOOTHING);
        let w3 = w * w * w;

        let ah0 = 0.5;
        let ah1 = 3.0 / (4.0 * w);
        let ah3 = -1.0 / (4.0 * w3);

        let mut vdwsa = Array1::zeros(nat);
        let mut trj2 = Array2::zeros((2, nat));
        let mut wrp = Array1::zeros(nat);

        for iat in 0..nat {
            let izp = structure.elements[iat].atomic_number() as usize;
            let rad_izp = if izp < rad.len() { rad[izp] } else { rad[0] };
            vdwsa[iat] = rad_izp + probe;

            trj2[[0, iat]] = (vdwsa[iat] - w) * (vdwsa[iat] - w);
            trj2[[1, iat]] = (vdwsa[iat] + w) * (vdwsa[iat] + w);

            let r_plus = vdwsa[iat] + w;
            let term_plus = (0.25 / w
                + 3.0
                    * ah3
                    * (0.2 * r_plus * r_plus - 0.5 * r_plus * vdwsa[iat]
                        + vdwsa[iat] * vdwsa[iat] / 3.0))
                * r_plus
                * r_plus
                * r_plus;

            let r_minus = vdwsa[iat] - w;
            let term_minus = (0.25 / w
                + 3.0
                    * ah3
                    * (0.2 * r_minus * r_minus - 0.5 * r_minus * vdwsa[iat]
                        + vdwsa[iat] * vdwsa[iat] / 3.0))
                * r_minus
                * r_minus
                * r_minus;

            wrp[iat] = term_plus - term_minus;
        }

        let mut srcut = 2.0 * (w + vdwsa.fold(0.0 as Real, |max, &x| max.max(x)));
        if let Some(off) = offset {
            srcut += off;
        } else {
            srcut += DEFAULT_OFFSET;
        }

        // Get Lebedev grid
        let iang = list_bisection(nang);
        let order = LebedevOrder::from_grid_index(iang).map_err(Error::InvalidInput)?;
        let grid = LebedevGrid::new(order);

        let n_points = grid.npoints;
        let mut ang_grid = Array2::zeros((3, n_points));
        let mut ang_weight = Array1::zeros(n_points);

        for i in 0..n_points {
            ang_grid[[0, i]] = grid.points[[i, 0]];
            ang_grid[[1, i]] = grid.points[[i, 1]];
            ang_grid[[2, i]] = grid.points[[i, 2]];
            ang_weight[i] = grid.weights[i];
        }

        Ok(Self {
            nang: n_points,
            ang_grid,
            ang_weight,
            srcut,
            vdwsa,
            wrp,
            trj2,
            ah0,
            ah1,
            ah3,
        })
    }

    /// Calculate solvent-accessible surface area (SASA)
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    ///
    /// # Returns
    /// Surface area for each atom
    pub fn calculate(&self, structure: &Structure) -> Result<Array1<Real>> {
        let natoms = structure.natoms;
        let mut surface = Array1::zeros(natoms);

        let trans = Array2::zeros((3, 1));
        let list = AdjacencyList::from_structure_with_cartesian_translations(
            structure, &trans, self.srcut, true,
        );

        // Compute surface
        self.compute_surface(structure, &list, &mut surface);

        Ok(surface)
    }

    /// Calculate solvent-accessible surface area and its atom-resolved derivatives.
    ///
    /// Returns `(surface, dsdr)` where `dsdr[(axis, atom, surface_atom)]`
    /// stores the derivative of `surface[surface_atom]` with respect to
    /// coordinate `axis` of `atom`.
    pub fn calculate_with_derivatives(
        &self,
        structure: &Structure,
    ) -> Result<(Array1<Real>, Array3<Real>)> {
        let natoms = structure.natoms;
        let trans = Array2::zeros((3, 1));
        let list = AdjacencyList::from_structure_with_cartesian_translations(
            structure, &trans, self.srcut, true,
        );
        let mut surface = Array1::zeros(natoms);
        let mut dsdr = Array3::zeros((3, natoms, natoms));
        self.compute_numsa(structure, &list, &mut surface, &mut dsdr);
        Ok((surface, dsdr))
    }

    /// Calculate gradient of surface areas
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    ///
    /// # Returns
    /// Gradient of surface area w.r.t. cartesian coordinates (natoms, 3)
    pub fn gradient(&self, structure: &Structure) -> Result<Array2<Real>> {
        let natoms = structure.natoms;
        let mut surface = Array1::zeros(natoms);
        let mut dsdr = Array3::zeros((3, natoms, natoms));

        let trans = Array2::zeros((3, 1));
        let list = AdjacencyList::from_structure_with_cartesian_translations(
            structure, &trans, self.srcut, true,
        );

        // Compute surface and gradients
        self.compute_numsa(structure, &list, &mut surface, &mut dsdr);

        // Convert from (3, natoms, natoms) to (natoms, 3) by summing over last dimension
        let mut grad = Array2::zeros((natoms, 3));
        for iat in 0..natoms {
            for jat in 0..natoms {
                grad[[iat, 0]] += dsdr[[0, iat, jat]];
                grad[[iat, 1]] += dsdr[[1, iat, jat]];
                grad[[iat, 2]] += dsdr[[2, iat, jat]];
            }
        }

        Ok(grad)
    }

    /// Calculate surface areas (without gradients)
    fn compute_surface(
        &self,
        structure: &Structure,
        list: &AdjacencyList,
        surface: &mut Array1<Real>,
    ) {
        let nat = structure.natoms;
        let xyz = &structure.positions;

        surface.fill(0.0);

        for iat in 0..nat {
            let rsas = self.vdwsa[iat];
            let _inl = list.inl()[iat];
            let _nno = list.num_neighbors(iat);

            let mut sasai = 0.0;
            let xyza = [xyz[iat].x, xyz[iat].y, xyz[iat].z];
            let wr = self.wrp[iat];

            // Get neighbor list
            let neighbors = if let Some(n) = list.neighbors(iat) {
                n
            } else {
                &[]
            };

            // Loop over grid points
            for ip in 0..self.nang {
                // Grid point position
                let xyzp = [
                    xyza[0] + rsas * self.ang_grid[[0, ip]],
                    xyza[1] + rsas * self.ang_grid[[1, ip]],
                    xyza[2] + rsas * self.ang_grid[[2, ip]],
                ];

                // Atomic surface function at the grid point
                let sasap = self.compute_w_sp(nat, neighbors, &self.trj2, &self.vdwsa, xyz, &xyzp);

                if sasap > TOLSESP {
                    // Numerical quadrature weight
                    let wsa = self.ang_weight[ip] * wr * sasap;
                    // Accumulate the surface area
                    sasai += wsa;
                }
            }

            surface[iat] = sasai;
        }
    }

    /// Calculate surface areas with gradients
    fn compute_numsa(
        &self,
        structure: &Structure,
        list: &AdjacencyList,
        surface: &mut Array1<Real>,
        dsdr: &mut Array3<Real>,
    ) {
        let nat = structure.natoms;
        let xyz = &structure.positions;

        surface.fill(0.0);
        dsdr.fill(0.0);

        for iat in 0..nat {
            let rsas = self.vdwsa[iat];
            let _inl = list.inl()[iat];
            let _nno = list.num_neighbors(iat);

            let mut sasai = 0.0;
            let xyza = [xyz[iat].x, xyz[iat].y, xyz[iat].z];
            let wr = self.wrp[iat];

            // Get neighbor list
            let neighbors = if let Some(n) = list.neighbors(iat) {
                n
            } else {
                &[]
            };

            // Temporary storage for gradients for this atom
            let mut grads = Array2::zeros((3, nat));

            // Loop over grid points
            for ip in 0..self.nang {
                // Grid point position
                let xyzp = [
                    xyza[0] + rsas * self.ang_grid[[0, ip]],
                    xyza[1] + rsas * self.ang_grid[[1, ip]],
                    xyza[2] + rsas * self.ang_grid[[2, ip]],
                ];

                // Atomic surface function at the grid point with gradients
                let (sasap, grds, grdi, nni) =
                    self.compute_w_spg(nat, neighbors, &self.trj2, &self.vdwsa, xyz, &xyzp);

                if sasap > TOLSESP {
                    // Numerical quadrature weight
                    let wsa = self.ang_weight[ip] * wr * sasap;
                    // Accumulate the surface area
                    sasai += wsa;
                    // Accumulate the surface gradient
                    for jj in 0..nni {
                        let jat = grdi[jj];
                        let drjj = [
                            wsa * grds[[0, jj]],
                            wsa * grds[[1, jj]],
                            wsa * grds[[2, jj]],
                        ];
                        grads[[0, iat]] += drjj[0];
                        grads[[1, iat]] += drjj[1];
                        grads[[2, iat]] += drjj[2];
                        grads[[0, jat]] -= drjj[0];
                        grads[[1, jat]] -= drjj[1];
                        grads[[2, jat]] -= drjj[2];
                    }
                }
            }

            surface[iat] = sasai;
            for jat in 0..nat {
                dsdr[[0, jat, iat]] = grads[[0, jat]];
                dsdr[[1, jat, iat]] = grads[[1, jat]];
                dsdr[[2, jat, iat]] = grads[[2, jat]];
            }
        }
    }

    /// Compute atomic surface function
    fn compute_w_sp(
        &self,
        _nat: usize,
        nnlists: &[usize],
        trj2: &Array2<Real>,
        vdwsa: &Array1<Real>,
        xyza: &[nalgebra::Point3<Real>],
        xyzp: &[Real; 3],
    ) -> Real {
        let mut sasap = 1.0;

        for &jat in nnlists {
            // Compute the distance to the atom
            let tj = [
                xyzp[0] - xyza[jat].x,
                xyzp[1] - xyza[jat].y,
                xyzp[2] - xyza[jat].z,
            ];
            let tj2 = tj[0] * tj[0] + tj[1] * tj[1] + tj[2] * tj[2];

            // If within the outer cut-off compute
            if tj2 < trj2[[1, jat]] {
                if tj2 <= trj2[[0, jat]] {
                    return 0.0;
                } else {
                    let sqtj = tj2.sqrt();
                    let uj = sqtj - vdwsa[jat];
                    let ah3uj2 = self.ah3 * uj * uj;
                    let _dsasaij = self.ah1 + 3.0 * ah3uj2;
                    let sasaij = self.ah0 + (self.ah1 + ah3uj2) * uj;

                    // Accumulate the molecular surface
                    sasap *= sasaij;
                }
            }
        }

        sasap
    }

    /// Compute atomic surface function with gradients
    fn compute_w_spg(
        &self,
        _nat: usize,
        nnlists: &[usize],
        trj2: &Array2<Real>,
        vdwsa: &Array1<Real>,
        xyza: &[nalgebra::Point3<Real>],
        xyzp: &[Real; 3],
    ) -> (Real, Array2<Real>, Vec<usize>, usize) {
        let mut sasap = 1.0;
        let mut grds = Array2::zeros((3, nnlists.len()));
        let mut grdi = Vec::with_capacity(nnlists.len());
        let mut nni = 0;

        for &jat in nnlists {
            // Compute the distance to the atom
            let tj = [
                xyzp[0] - xyza[jat].x,
                xyzp[1] - xyza[jat].y,
                xyzp[2] - xyza[jat].z,
            ];
            let tj2 = tj[0] * tj[0] + tj[1] * tj[1] + tj[2] * tj[2];

            // If within the outer cut-off compute
            if tj2 < trj2[[1, jat]] {
                if tj2 <= trj2[[0, jat]] {
                    return (0.0, grds, grdi, 0);
                } else {
                    let sqtj = tj2.sqrt();
                    let uj = sqtj - vdwsa[jat];
                    let ah3uj2 = self.ah3 * uj * uj;
                    let mut dsasaij = self.ah1 + 3.0 * ah3uj2;
                    let sasaij = self.ah0 + (self.ah1 + ah3uj2) * uj;

                    // Accumulate the molecular surface
                    sasap *= sasaij;
                    // Compute the gradient wrt the neighbor
                    dsasaij /= sasaij * sqtj;
                    grdi.push(jat);
                    grds[[0, nni]] = dsasaij * tj[0];
                    grds[[1, nni]] = dsasaij * tj[1];
                    grds[[2, nni]] = dsasaij * tj[2];
                    nni += 1;
                }
            }
        }

        (sasap, grds, grdi, nni)
    }
}

/// Surface area calculator (legacy wrapper)
#[derive(Debug, Clone)]
pub struct SurfaceArea {
    /// Parameters for surface area calculation
    pub parameters: SurfaceParameters,
    /// Underlying surface integrator
    integrator: Option<SurfaceIntegrator>,
    /// Angular grid selector, interpreted as requested grid size.
    grid_order: usize,
}

/// Surface area calculation parameters
#[derive(Debug, Clone)]
pub struct SurfaceParameters {
    /// Solvent properties
    pub solvent: Solvent,
    /// Probe radius (Å) - converted to Bohr internally
    pub probe_radius: Real,
    /// Scaling factor for covalent radii
    pub radius_scaling: Real,
    /// Cutoff for pairwise interactions (Å)
    pub cutoff: Real,
}

impl SurfaceParameters {
    /// Create new surface area parameters
    pub fn new(solvent: Solvent) -> Self {
        Self {
            solvent,
            probe_radius: 1.4, // Water probe radius in Å
            radius_scaling: 1.0,
            cutoff: 20.0,
        }
    }
}

impl SurfaceArea {
    /// Create new surface area calculator with default CDS-style angular grid size.
    pub fn new(solvent: Solvent) -> Self {
        Self::with_grid_order(solvent, 230)
    }

    /// Create new surface area calculator with specified requested grid size.
    pub fn with_grid_order(solvent: Solvent, grid_order: usize) -> Self {
        Self {
            parameters: SurfaceParameters::new(solvent),
            integrator: None,
            grid_order: grid_order.max(1),
        }
    }

    /// Initialize the surface integrator for a given structure
    ///
    /// This must be called before calculate() or gradient()
    pub fn initialize(&mut self, structure: &Structure) -> Result<()> {
        // Get van der Waals radii indexed by atomic number
        let max_z = structure
            .elements
            .iter()
            .map(|e| e.atomic_number() as usize)
            .max()
            .unwrap_or(1);
        let mut rad = vec![0.0; max_z + 1]; // rad[0] unused, rad[1] = H, etc.

        for izp in 1..=max_z {
            let radius = get_vdw_rad_d3(izp);
            if radius <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "Missing D3 van der Waals radius for atomic number {}",
                    izp
                )));
            }
            rad[izp] = radius * self.parameters.radius_scaling;
        }

        // Convert probe radius from Å to Bohr (1 Å = 1.889726 Bohr)
        let probe_bohr = self.parameters.probe_radius * 1.889726;

        // Create the integrator
        let integrator =
            SurfaceIntegrator::new(structure, &rad, probe_bohr, self.grid_order, None, None)?;

        self.integrator = Some(integrator);
        Ok(())
    }

    /// Calculate solvent-accessible surface area (SASA)
    ///
    /// Returns surface area for each atom in Bohr²
    pub fn calculate(&self, structure: &Structure) -> Result<Array1<Real>> {
        match &self.integrator {
            Some(integrator) => integrator.calculate(structure),
            None => {
                // Auto-initialize if not already initialized
                let mut calc = self.clone();
                calc.initialize(structure)?;
                calc.integrator.as_ref().unwrap().calculate(structure)
            }
        }
    }

    /// Calculate gradient of surface areas
    ///
    /// Returns gradient of surface area w.r.t. cartesian coordinates (natoms, 3)
    /// in Bohr²/Bohr
    pub fn gradient(&self, structure: &Structure) -> Result<Array2<Real>> {
        match &self.integrator {
            Some(integrator) => integrator.gradient(structure),
            None => {
                // Auto-initialize if not already initialized
                let mut calc = self.clone();
                calc.initialize(structure)?;
                calc.integrator.as_ref().unwrap().gradient(structure)
            }
        }
    }

    /// Calculate solvent-accessible surface area together with atom-resolved derivatives.
    pub fn calculate_with_derivatives(
        &self,
        structure: &Structure,
    ) -> Result<(Array1<Real>, Array3<Real>)> {
        match &self.integrator {
            Some(integrator) => integrator.calculate_with_derivatives(structure),
            None => {
                let mut calc = self.clone();
                calc.initialize(structure)?;
                calc.integrator
                    .as_ref()
                    .unwrap()
                    .calculate_with_derivatives(structure)
            }
        }
    }
}

/// Calculate atomic volumes from radii
pub fn atomic_volumes(radii: &Array1<Real>, structure: &Structure) -> Result<Array1<Real>> {
    let natoms = structure.natoms;
    let mut volumes = Array1::zeros(natoms);

    for i in 0..natoms {
        let r = radii[i];
        volumes[i] = (4.0 / 3.0) * std::f64::consts::PI * r.powi(3);
    }

    Ok(volumes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, PeriodicBoundary};
    use nalgebra::Point3;

    #[test]
    fn test_surface_area_creation() {
        let solvent = Solvent::water();
        let surface = SurfaceArea::new(solvent);

        assert_eq!(surface.parameters.probe_radius, 1.4);
        assert_eq!(surface.parameters.radius_scaling, 1.0);
    }

    #[test]
    fn test_surface_area_calculate() {
        // Create a simple H2 molecule structure
        let structure = Structure {
            natoms: 2,
            elements: vec![Element::Hydrogen, Element::Hydrogen],
            positions: vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.5, 0.0, 0.0), // Far enough apart to not overlap much
            ],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let solvent = Solvent::water();
        let mut surface = SurfaceArea::new(solvent);

        // Initialize and calculate
        surface.initialize(&structure).unwrap();
        let areas = surface.calculate(&structure).unwrap();

        assert_eq!(areas.len(), 2);
        // Both H atoms should have positive surface area
        assert!(areas[0] > 0.0, "H1 should have positive surface area");
        assert!(areas[1] > 0.0, "H2 should have positive surface area");
        // Areas should be similar for identical atoms at same distance
        assert!((areas[0] - areas[1]).abs() < 1.0, "Areas should be similar");
    }

    #[test]
    fn test_surface_area_auto_initialize() {
        // Create a single atom structure
        let structure = Structure {
            natoms: 1,
            elements: vec![Element::Carbon],
            positions: vec![Point3::new(0.0, 0.0, 0.0)],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let solvent = Solvent::water();
        let surface = SurfaceArea::new(solvent);

        // Calculate without explicit initialize - should auto-initialize
        let areas = surface.calculate(&structure).unwrap();

        assert_eq!(areas.len(), 1);
        assert!(areas[0] > 0.0, "C should have positive surface area");
    }

    #[test]
    fn test_surface_area_gradient() {
        // Create a simple H2 molecule structure
        let structure = Structure {
            natoms: 2,
            elements: vec![Element::Hydrogen, Element::Hydrogen],
            positions: vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let solvent = Solvent::water();
        let mut surface = SurfaceArea::with_grid_order(solvent, 5); // Lower order for speed

        surface.initialize(&structure).unwrap();
        let grad = surface.gradient(&structure).unwrap();

        assert_eq!(grad.shape(), &[2, 3]);
        // Gradient should be finite
        for i in 0..2 {
            for j in 0..3 {
                assert!(grad[[i, j]].is_finite(), "Gradient should be finite");
            }
        }
    }

    #[test]
    fn test_surface_area_single_atom_high_grid_matches_integrator_weight() {
        let structure = Structure {
            natoms: 1,
            elements: vec![Element::Carbon],
            positions: vec![Point3::new(0.0, 0.0, 0.0)],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let solvent = Solvent::water();
        let mut surface = SurfaceArea::with_grid_order(solvent, 590);

        surface.initialize(&structure).unwrap();
        let areas = surface.calculate(&structure).unwrap();
        let integrator = surface.integrator.as_ref().unwrap();
        let expected = 4.0 * std::f64::consts::PI * integrator.wrp[0];

        assert_eq!(integrator.nang, 590);
        assert!(
            (areas[0] - expected).abs() < 1e-10,
            "single-atom SASA should match the radial weight times 4π: got {}, expected {}",
            areas[0],
            expected
        );
    }

    #[test]
    fn test_surface_area_supports_next_high_grid_selector() {
        let structure = Structure {
            natoms: 1,
            elements: vec![Element::Carbon],
            positions: vec![Point3::new(0.0, 0.0, 0.0)],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let solvent = Solvent::water();
        let mut surface = SurfaceArea::with_grid_order(solvent, 1730);
        surface.initialize(&structure).unwrap();

        let integrator = surface.integrator.as_ref().unwrap();
        assert_eq!(integrator.nang, 1730);
    }

    #[test]
    fn test_surface_area_missing_d3_radius_errors_explicitly() {
        let structure = Structure {
            natoms: 1,
            elements: vec![Element::from_symbol("Am").unwrap()],
            positions: vec![Point3::new(0.0, 0.0, 0.0)],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let mut surface = SurfaceArea::new(Solvent::water());
        let err = surface.initialize(&structure).unwrap_err();
        let message = format!("{err}");
        assert!(message.contains("Missing D3 van der Waals radius"));
    }

    #[test]
    fn test_atomic_volumes() {
        let radii = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let dummy_structure = Structure {
            natoms: 3,
            elements: vec![Element::Hydrogen, Element::Helium, Element::Lithium],
            positions: vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(0.0, 1.0, 0.0),
            ],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let volumes = atomic_volumes(&radii, &dummy_structure).unwrap();
        assert!((volumes[0] - 4.1887902).abs() < 1e-6); // 4/3 * pi * 1^3
        assert!((volumes[1] - 33.5103216).abs() < 1e-6); // 4/3 * pi * 2^3
        assert!((volumes[2] - 113.097336).abs() < 1e-6); // 4/3 * pi * 3^3
    }
}
