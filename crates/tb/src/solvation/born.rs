//! # Born Radii Calculation
//!
//! Born radii represent the effective distance from each atom to the
//! solvent continuum. They are a fundamental quantity in continuum
//! solvation models (ALPB, C-PCM).
//!
//! ## Theory
//!
//! For a spherical ion of charge q in a solvent with dielectric constant ε,
//! the Born solvation energy is:
//!
//! ```text
//! G_Born = -(1 - 1/ε) * q² / (2R)
//! ```
//!
//! where R is the Born radius. In molecules, Born radii are modified by
//! neighboring atoms through a descreening function.
//!
//! ## Pairwise Formula
//!
//! Born radii are computed from pairwise distances:
//!
//! ```text
//! 1/R_i = Σ_{j≠i} (1/r_ij) * S_ij
//! ```
//!
//! where:
//! - r_ij is distance between atoms i and j
//! - S_ij is the descreening function
//!
//! ## Descreening Functions
//!
//! ### OBC (Onufriev-Bashford-Case)
//!
//! The OBC descreening function accounts for shielding by nearby atoms:
//!
//! ```text
//! S_ij = (r_ij/R_i)⁶ / (1 + (r_ij/R_i)⁶) * (1 - r_ij/(2R_i))²
//! ```
//!
//! This function varies smoothly from 0 (when atoms overlap) to 1
//! (when atoms are well-separated).
//!
//! ## Usage
//!
//! ```rust,no_run
//! use mctc::io::{Element, Structure};
//! use nalgebra::Point3;
//! use ndarray::Array1;
//! use tb::solvation::{BornParameters, BornRadii, Solvent};
//!
//! # fn demo() -> Result<(), Box<dyn std::error::Error>> {
//!
//! // Create Born radii calculator
//! let structure = Structure::new(
//!     vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
//!     vec![
//!         Point3::new(0.0, 0.0, 0.0),
//!         Point3::new(1.8, 0.0, 0.0),
//!         Point3::new(-0.9, 1.56, 0.0),
//!     ],
//! )?;
//! let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);
//! let params = BornParameters::alpb(Solvent::water());
//! let born = BornRadii::new(params, &structure)?;
//!
//! // Calculate Born radii
//! let radii = born.calculate(&structure, Some(&charges))?;
//!
//! // Born radii for each atom
//! println!("Born radii: {:?}", radii);
//! # Ok(()) }
//! ```
//!
//! Reference: tblite/src/tblite/solvation/born.f90

use crate::solvation::Solvent;
use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};

use super::data::{get_vdw_rad_bondi, get_vdw_rad_cosmo, get_vdw_rad_d3};

#[cfg(test)]
const BOHR_PER_ANGSTROM: Real = solvation::radii::TBLITE_ANGSTROM_TO_BOHR;

/// Default cutoff for Born radius calculation (35 Å in bohr)
const LRCUT_DEFAULT: Real = solvation::born::DEFAULT_BORN_CUTOFF_BOHR;

/// Default scaling factor for Born radii
const BORN_SCALE_DEFAULT: Real = 1.0;

/// Default offset for Born radii
const BORN_OFFSET_DEFAULT: Real = 0.0;

/// Default descreening parameter
const DESCREENING_DEFAULT: Real = solvation::born::DEFAULT_DESCREENING;

/// Default OBC parameters (GBOBCII)
const OBC_DEFAULT: [Real; 3] = solvation::born::DEFAULT_OBC_COEFFS;

/// Radius source used by the canonical Born/surface parity path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadiusSource {
    D3,
    Bondi,
    Cosmo,
}

/// Born radii parameters
#[derive(Debug, Clone)]
pub struct BornParameters {
    /// Solvent properties
    pub solvent: Solvent,
    /// Source of tabulated radii for the canonical path.
    pub radius_source: RadiusSource,
    /// Descreening parameters for each element
    pub descreening: Option<Array1<Real>>,
    /// Born scale
    pub born_scale: Real,
    /// Born offset
    pub born_offset: Real,
    /// OBC parameters
    pub obc: [Real; 3],
    /// Real-space cutoff
    pub rcutoff: Real,
}

impl Default for BornParameters {
    fn default() -> Self {
        Self {
            solvent: Solvent::water(),
            radius_source: RadiusSource::Cosmo,
            descreening: None,
            born_scale: BORN_SCALE_DEFAULT,
            born_offset: BORN_OFFSET_DEFAULT,
            obc: OBC_DEFAULT,
            rcutoff: LRCUT_DEFAULT,
        }
    }
}

impl BornParameters {
    /// Create new Born parameters
    pub fn new(solvent: Solvent) -> Self {
        Self {
            solvent,
            ..Default::default()
        }
    }

    /// Create parameters for ALPB model
    pub fn alpb(solvent: Solvent) -> Self {
        Self::new(solvent)
    }

    /// Create parameters for C-PCM model
    pub fn cpcm(solvent: Solvent) -> Self {
        Self::new(solvent)
    }
}

/// Born radii calculator
///
/// Implementation of GBOBC integrator from the Fortran reference
#[derive(Debug, Clone)]
pub struct BornRadii {
    /// Parameters for Born radii calculation
    pub parameters: BornParameters,
    /// Van-der-Waals radii of the particles
    pub vdwr: Array1<Real>,
    /// Pair descreening approximation radii
    pub rho: Array1<Real>,
    /// Offset van der Waals radii
    pub svdw: Array1<Real>,
    /// Cut-off radius for the Born radius NN list
    pub lrcut: Real,
    /// Scaling factor for Born radii
    pub born_scale: Real,
    /// Volume polynome correction, default parameters correspond to GBOBCII
    pub obc: [Real; 3],
}

impl BornRadii {
    fn species_layout(structure: &Structure) -> (Vec<usize>, Vec<usize>) {
        let mut atom_to_species = Vec::with_capacity(structure.natoms);
        let mut species_atomic_numbers = Vec::new();

        for element in &structure.elements {
            let atomic_number = element.atomic_number() as usize;
            if let Some(index) = species_atomic_numbers
                .iter()
                .position(|&num| num == atomic_number)
            {
                atom_to_species.push(index);
            } else {
                let index = species_atomic_numbers.len();
                species_atomic_numbers.push(atomic_number);
                atom_to_species.push(index);
            }
        }

        (atom_to_species, species_atomic_numbers)
    }

    /// Create new Born radii calculator
    pub fn new(parameters: BornParameters, structure: &Structure) -> Result<Self> {
        let nat = structure.natoms;

        // Extract all needed fields from parameters first
        let radius_source = parameters.radius_source;
        let born_offset = parameters.born_offset;
        let rcutoff = parameters.rcutoff;
        let born_scale = parameters.born_scale;
        let obc = parameters.obc;
        let descreening = parameters.descreening.clone();

        let (atom_to_species, species_atomic_numbers) = Self::species_layout(structure);

        // Get van der Waals radii following tblite's species-indexed path:
        // build per-species radii first, then map to atoms through species ids.
        let mut species_vdwr = Vec::with_capacity(species_atomic_numbers.len());
        for &atomic_number in &species_atomic_numbers {
            species_vdwr.push(Self::lookup_radius(atomic_number, radius_source)?);
        }

        let mut vdwr = Array1::zeros(nat);
        for iat in 0..nat {
            vdwr[iat] = species_vdwr[atom_to_species[iat]];
        }

        // Get descreening parameters through the same species-indexed mapping.
        let descreening_param = if let Some(ref descr) = descreening {
            let mut species_descreening = Vec::with_capacity(species_atomic_numbers.len());
            for &atomic_number in &species_atomic_numbers {
                let descr_izp = if atomic_number > 0 && atomic_number <= descr.len() {
                    descr[atomic_number - 1]
                } else {
                    DESCREENING_DEFAULT
                };
                species_descreening.push(descr_izp);
            }

            let mut rho = Array1::zeros(nat);
            for iat in 0..nat {
                rho[iat] = vdwr[iat] * species_descreening[atom_to_species[iat]];
            }
            rho
        } else {
            vdwr.mapv(|r| r * DESCREENING_DEFAULT)
        };

        // Offset van der Waals radii
        let svdw = vdwr.mapv(|r| r - born_offset);

        Ok(Self {
            parameters,
            vdwr,
            rho: descreening_param,
            svdw,
            lrcut: rcutoff,
            born_scale,
            obc,
        })
    }

    fn lookup_radius(atomic_number: usize, source: RadiusSource) -> Result<Real> {
        let radius = match source {
            RadiusSource::D3 => get_vdw_rad_d3(atomic_number),
            RadiusSource::Bondi => get_vdw_rad_bondi(atomic_number),
            RadiusSource::Cosmo => get_vdw_rad_cosmo(atomic_number),
        };
        if radius > 0.0 {
            Ok(radius)
        } else {
            Err(Error::InvalidInput(format!(
                "Missing {:?} radius for atomic number {}",
                source, atomic_number
            )))
        }
    }

    fn prepare_leaf(&self, structure: &Structure) -> Result<solvation::born::BornRadii> {
        let positions: Vec<[f64; 3]> = structure
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        let vdwr = self
            .vdwr
            .as_slice()
            .ok_or_else(|| Error::InvalidInput("BornRadii vdwr array is not contiguous".into()))?;
        let rho = self
            .rho
            .as_slice()
            .ok_or_else(|| Error::InvalidInput("BornRadii rho array is not contiguous".into()))?;
        let svdw = self
            .svdw
            .as_slice()
            .ok_or_else(|| Error::InvalidInput("BornRadii svdw array is not contiguous".into()))?;
        solvation::born::BornRadii::prepare_resolved(
            &positions,
            vdwr,
            rho,
            svdw,
            self.born_scale,
            self.obc,
            self.lrcut,
        )
        .map_err(|err| Error::InvalidInput(err.to_string()))
    }

    /// Calculate Born radii for all atoms
    ///
    /// Formula: 1/R_i = sum_j (1/r_ij) * S_ij
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    /// * `charges` - Atomic charges (affects descreening, optional)
    ///
    /// # Returns
    /// Born radii for all atoms
    pub fn calculate(
        &self,
        structure: &Structure,
        _charges: Option<&Array1<Real>>,
    ) -> Result<Array1<Real>> {
        if structure.natoms == 0 {
            return Ok(Array1::zeros(0));
        }
        let leaf = self.prepare_leaf(structure)?;
        Ok(Array1::from_vec(leaf.radii().to_vec()))
    }

    /// Calculate gradient of Born radii
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    ///
    /// # Returns
    /// Gradient of Born radii w.r.t. cartesian coordinates (natoms, 3)
    pub fn gradient(&self, structure: &Structure) -> Result<Array2<Real>> {
        let nat = structure.natoms;
        if nat == 0 {
            return Ok(Array2::zeros((0, 3)));
        }
        let leaf = self.prepare_leaf(structure)?;
        let weights = vec![1.0; nat];
        let mut raw = vec![[0.0; 3]; nat];
        leaf.accumulate_weighted_gradient(&weights, &mut raw)
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
        let mut grad = Array2::zeros((nat, 3));
        for iat in 0..nat {
            grad[[iat, 0]] = raw[iat][0];
            grad[[iat, 1]] = raw[iat][1];
            grad[[iat, 2]] = raw[iat][2];
        }
        Ok(grad)
    }

    /// Calculate Born radii and their derivatives
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    ///
    /// # Returns
    /// Tuple of (Born radii, derivatives)
    /// derivatives has shape (3, natoms, natoms) where deriv[:, i, j] is dR_i/dr_j
    pub fn calculate_with_gradient(
        &self,
        structure: &Structure,
    ) -> Result<(Array1<Real>, Array3<Real>)> {
        let nat = structure.natoms;
        if nat == 0 {
            return Ok((Array1::zeros(0), Array3::zeros((3, 0, 0))));
        }
        let leaf = self.prepare_leaf(structure)?;
        let radii = Array1::from_vec(leaf.radii().to_vec());
        let brdr = Array3::from_shape_vec((3, nat, nat), leaf.derivatives_tensor())
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
        Ok((radii, brdr))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    fn single_atom_structure(element: Element) -> Structure {
        Structure::new(vec![element], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap()
    }

    #[test]
    fn test_born_parameters_default() {
        let solvent = Solvent::water();
        let params = BornParameters::new(solvent);
        assert_eq!(params.radius_source, RadiusSource::Cosmo);
        assert_eq!(params.born_scale, 1.0);
        assert_eq!(params.born_offset, 0.0);
        assert_eq!(params.obc, OBC_DEFAULT);
    }

    #[test]
    fn test_born_parameters_alpb() {
        let solvent = Solvent::water();
        let params = BornParameters::alpb(solvent);
        assert!((params.born_scale - 1.0).abs() < 1e-10);
        assert_eq!(params.radius_source, RadiusSource::Cosmo);
        assert!((params.rcutoff - 35.0 * BOHR_PER_ANGSTROM).abs() < 1.0e-10);
    }

    #[test]
    fn test_born_radii_uses_configured_radius_source() {
        let structure = single_atom_structure(Element::Hydrogen);

        let mut d3_params = BornParameters::alpb(Solvent::water());
        d3_params.radius_source = RadiusSource::D3;
        let d3 = BornRadii::new(d3_params, &structure).unwrap();

        let cosmo = BornRadii::new(BornParameters::alpb(Solvent::water()), &structure).unwrap();

        assert!((d3.vdwr[0] - get_vdw_rad_d3(1)).abs() < 1.0e-12);
        assert!((cosmo.vdwr[0] - get_vdw_rad_cosmo(1)).abs() < 1.0e-12);
        assert!((d3.vdwr[0] - cosmo.vdwr[0]).abs() > 1.0e-6);
    }

    #[test]
    fn test_born_radii_uses_bondi_radius_source() {
        let structure = single_atom_structure(Element::Hydrogen);
        let mut params = BornParameters::alpb(Solvent::water());
        params.radius_source = RadiusSource::Bondi;

        let born = BornRadii::new(params, &structure).unwrap();

        assert!((born.vdwr[0] - get_vdw_rad_bondi(1)).abs() < 1.0e-12);
    }

    #[test]
    fn test_born_radii_uses_first_descreening_entry_for_hydrogen() {
        let structure = single_atom_structure(Element::Hydrogen);
        let mut params = BornParameters::alpb(Solvent::water());
        params.descreening = Some(Array1::from_vec(vec![0.25, 9.99]));

        let born = BornRadii::new(params, &structure).unwrap();
        assert!((born.rho[0] - born.vdwr[0] * 0.25).abs() < 1.0e-12);
    }

    #[test]
    fn test_born_radii_follow_species_indexed_mapping() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Oxygen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.0, 0.0, 1.0),
                Point3::new(1.0, 0.0, 0.0),
            ],
        )
        .unwrap();
        let mut params = BornParameters::alpb(Solvent::water());
        params.descreening = Some(Array1::from_vec(
            (1..=94).map(|x| x as Real * 0.01).collect(),
        ));

        let born = BornRadii::new(params, &structure).unwrap();
        assert!((born.vdwr[0] - born.vdwr[2]).abs() < 1.0e-12);
        assert!((born.rho[0] - born.rho[2]).abs() < 1.0e-12);
        assert!((born.rho[0] - born.vdwr[0] * 0.01).abs() < 1.0e-12);
        assert!((born.rho[1] - born.vdwr[1] * 0.08).abs() < 1.0e-12);
    }
}
