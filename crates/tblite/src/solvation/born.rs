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
//! use tblite::solvation::{BornRadii, BornParameters, Solvent};
//!
//! // Create Born radii calculator
//! let params = BornParameters::alpb(Solvent::water());
//! let born = BornRadii::new(params, &structure)?;
//!
//! // Calculate Born radii
//! let radii = born.calculate(&structure, Some(&charges))?;
//!
//! // Born radii for each atom
//! println!("Born radii: {:?}", radii);
//! ```
//!
//! Reference: tblite/src/tblite/solvation/born.f90

use crate::adjlist::AdjacencyList;
use crate::solvation::Solvent;
use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};

use super::data::{get_vdw_rad_bondi, get_vdw_rad_cosmo, get_vdw_rad_d3};

/// Default cutoff for Born radius calculation (35 a.u.)
const LRCUT_DEFAULT: Real = 35.0;

/// Default scaling factor for Born radii
const BORN_SCALE_DEFAULT: Real = 1.0;

/// Default offset for Born radii
const BORN_OFFSET_DEFAULT: Real = 0.0;

/// Default descreening parameter
const DESCREENING_DEFAULT: Real = 0.8;

/// Default OBC parameters (GBOBCII)
const OBC_DEFAULT: [Real; 3] = [1.0, 0.8, 4.85];

/// Radius source used by the canonical Born/surface parity path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadiusSource {
    Element,
    D3,
    Cosmo,
    Bondi,
}

/// Born radii parameters
#[derive(Debug, Clone)]
pub struct BornParameters {
    /// Solvent properties
    pub solvent: Solvent,
    /// Probe radius (Å)
    pub probe_radius: Real,
    /// Scaling factor for Born radii
    pub scale_factor: Real,
    /// Offset for Born radii
    pub offset: Real,
    /// Whether to use OBC descreening
    pub use_obc: bool,
    /// Whether to use volume-scaled descreening
    pub use_volume_scaled: bool,
    /// Cutoff for pair interactions (Å)
    pub cutoff: Real,
    /// Scaling factor for covalent radii
    pub radius_scaling: Real,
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
            probe_radius: 1.4, // Water probe radius
            scale_factor: 1.0,
            offset: 0.0,
            use_obc: true,
            use_volume_scaled: true,
            cutoff: 50.0, // Angstroms
            radius_scaling: 1.1,
            radius_source: RadiusSource::Element,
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
        Self {
            scale_factor: 0.91, // Common scaling for ALPB
            use_obc: true,
            use_volume_scaled: true,
            radius_scaling: 1.0,
            radius_source: RadiusSource::D3,
            ..Self::new(solvent)
        }
    }

    /// Create parameters for C-PCM model
    pub fn cpcm(solvent: Solvent) -> Self {
        Self {
            scale_factor: 1.0,
            use_obc: false, // C-PCM uses different approach
            use_volume_scaled: false,
            radius_scaling: 1.0,
            radius_source: RadiusSource::Cosmo,
            ..Self::new(solvent)
        }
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
    /// Atomic radii (van der Waals or other) - kept for backward compatibility
    pub atomic_radii: Array1<Real>,
}

impl BornRadii {
    /// Create new Born radii calculator
    pub fn new(parameters: BornParameters, structure: &Structure) -> Result<Self> {
        let nat = structure.natoms;

        // Extract all needed fields from parameters first
        let radius_scaling = parameters.radius_scaling;
        let radius_source = parameters.radius_source;
        let born_offset = parameters.born_offset;
        let rcutoff = parameters.rcutoff;
        let born_scale = parameters.born_scale;
        let obc = parameters.obc;
        let descreening = parameters.descreening.clone();

        // Get van der Waals radii
        let mut vdwr = Array1::zeros(nat);
        for (iat, elem) in structure.elements.iter().enumerate() {
            vdwr[iat] = Self::lookup_radius(
                elem.atomic_number() as usize,
                elem.vdw_radius(),
                radius_source,
            )? * radius_scaling;
        }

        // Get descreening parameters
        let descreening_param = if let Some(ref descr) = descreening {
            let mut rho = Array1::zeros(nat);
            for iat in 0..nat {
                let izp = structure.elements[iat].atomic_number() as usize;
                let descr_izp = if izp > 0 && izp <= descr.len() {
                    descr[izp - 1]
                } else {
                    DESCREENING_DEFAULT
                };
                rho[iat] = vdwr[iat] * descr_izp;
            }
            rho
        } else {
            vdwr.mapv(|r| r * DESCREENING_DEFAULT)
        };

        // Offset van der Waals radii
        let svdw = vdwr.mapv(|r| r - born_offset);

        // Backward compatibility fields
        let atomic_radii = Self::get_atomic_radii(structure, radius_scaling, radius_source)?;
        Ok(Self {
            parameters,
            vdwr,
            rho: descreening_param,
            svdw,
            lrcut: rcutoff,
            born_scale,
            obc,
            atomic_radii,
        })
    }

    /// Get atomic radii
    pub fn atomic_radii(&self) -> &Array1<Real> {
        &self.atomic_radii
    }

    fn lookup_radius(
        atomic_number: usize,
        element_radius: Real,
        source: RadiusSource,
    ) -> Result<Real> {
        let radius = match source {
            RadiusSource::Element => element_radius,
            RadiusSource::D3 => get_vdw_rad_d3(atomic_number),
            RadiusSource::Cosmo => get_vdw_rad_cosmo(atomic_number),
            RadiusSource::Bondi => get_vdw_rad_bondi(atomic_number),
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
        let nat = structure.natoms;
        let mut radii = Array1::zeros(nat);

        // Create adjacency list
        let list = AdjacencyList::from_structure(structure, self.lrcut);

        // Temporary storage for derivatives (not used here)
        let mut brdr = Array3::zeros((3, nat, nat));

        // Compute Born radii
        self.compute_bornr(structure, &list, &mut radii, &mut brdr);

        Ok(radii)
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
        let mut radii = Array1::zeros(nat);
        let mut brdr = Array3::zeros((3, nat, nat));

        // Create adjacency list
        let list = AdjacencyList::from_structure(structure, self.lrcut);

        // Compute Born radii and derivatives
        self.compute_bornr(structure, &list, &mut radii, &mut brdr);

        // Convert from (3, nat, nat) to (nat, 3) by summing over last dimension
        let mut grad = Array2::zeros((nat, 3));
        for iat in 0..nat {
            for jat in 0..nat {
                grad[[iat, 0]] += brdr[[0, iat, jat]];
                grad[[iat, 1]] += brdr[[1, iat, jat]];
                grad[[iat, 2]] += brdr[[2, iat, jat]];
            }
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
        let mut radii = Array1::zeros(nat);
        let mut brdr = Array3::zeros((3, nat, nat));

        // Create adjacency list
        let list = AdjacencyList::from_structure(structure, self.lrcut);

        // Compute Born radii and derivatives
        self.compute_bornr(structure, &list, &mut radii, &mut brdr);

        Ok((radii, brdr))
    }

    /// Compute Born radii and their derivatives
    fn compute_bornr(
        &self,
        structure: &Structure,
        list: &AdjacencyList,
        brad: &mut Array1<Real>,
        brdr: &mut Array3<Real>,
    ) {
        let nat = structure.natoms;

        // First compute psi and its derivatives
        self.compute_psi(structure, list, brad, brdr);

        for iat in 0..nat {
            let mut br = brad[iat];

            let svdwi = self.svdw[iat];
            let vdwri = self.vdwr[iat];
            let s1 = 1.0 / svdwi;
            let v1 = 1.0 / vdwri;
            let s2 = 0.5 * svdwi;

            br *= s2;

            let arg2 = br * (self.obc[2] * br - self.obc[1]);
            let arg = br * (self.obc[0] + arg2);
            let arg2_val = 2.0 * arg2 + self.obc[0] + self.obc[2] * br * br;

            let th = arg.tanh();
            let ch = arg.cosh();

            br = 1.0 / (s1 - v1 * th);
            // Include GBMV2-like scaling
            br *= self.born_scale;

            let mut dpsi = ch * (s1 - v1 * th);
            dpsi = s2 * v1 * arg2_val / (dpsi * dpsi);
            dpsi *= self.born_scale;

            brad[iat] = br;
            for jat in 0..nat {
                brdr[[0, jat, iat]] *= dpsi;
                brdr[[1, jat, iat]] *= dpsi;
                brdr[[2, jat, iat]] *= dpsi;
            }
        }
    }

    /// Compute the Psi integral and its derivatives
    fn compute_psi(
        &self,
        structure: &Structure,
        list: &AdjacencyList,
        psi: &mut Array1<Real>,
        dpsidr: &mut Array3<Real>,
    ) {
        let nat = structure.natoms;
        let xyz = &structure.positions;

        let mut dpsitr = Array2::zeros((3, nat));
        psi.fill(0.0);
        dpsidr.fill(0.0);
        dpsitr.fill(0.0);

        for iat in 0..nat {
            let _inl = list.inl()[iat];
            let neighbors = if let Some(n) = list.neighbors(iat) {
                n
            } else {
                &[]
            };

            for &jat in neighbors {
                // Vector from iat to jat
                let vec = [
                    xyz[iat].x - xyz[jat].x,
                    xyz[iat].y - xyz[jat].y,
                    xyz[iat].z - xyz[jat].z,
                ];
                let r = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();

                let rhoi = self.rho[iat];
                let rhoj = self.rho[jat];
                let rvdwi = self.vdwr[iat];
                let rvdwj = self.vdwr[jat];

                let ijov = r < (rvdwi + rhoj);
                let jiov = r < (rhoi + rvdwj);

                if !ijov && !jiov {
                    // Non-overlapping spheres
                    if (rhoi - rhoj).abs() < 1.0e-8 {
                        // Equal reduced radii
                        let r1 = 1.0 / r;
                        let ap = r + rhoj;
                        let am = r - rhoj;
                        let ab = ap * am;
                        let rhab = rhoj / ab;
                        let lnab = 0.5 * (am / ap).ln() * r1;
                        let gi = rhab + lnab;
                        let dgi = -2.0 * rhab / ab + (rhab - lnab) * r1 * r1;

                        // Accumulate psi
                        psi[iat] += gi;
                        psi[jat] += gi;

                        // Accumulate psi gradient
                        let drjj = [dgi * vec[0], dgi * vec[1], dgi * vec[2]];
                        dpsitr[[0, iat]] += drjj[0];
                        dpsitr[[1, iat]] += drjj[1];
                        dpsitr[[2, iat]] += drjj[2];
                        dpsidr[[0, jat, iat]] -= drjj[0];
                        dpsidr[[1, jat, iat]] -= drjj[1];
                        dpsidr[[2, jat, iat]] -= drjj[2];
                        dpsitr[[0, jat]] -= drjj[0];
                        dpsitr[[1, jat]] -= drjj[1];
                        dpsitr[[2, jat]] -= drjj[2];
                        dpsidr[[0, iat, jat]] += drjj[0];
                        dpsidr[[1, iat, jat]] += drjj[1];
                        dpsidr[[2, iat, jat]] += drjj[2];
                    } else {
                        // Unequal reduced radii
                        // ij contribution
                        let r1 = 1.0 / r;
                        let ap = r + rhoj;
                        let am = r - rhoj;
                        let ab = ap * am;
                        let rhab = rhoj / ab;
                        let lnab = 0.5 * (am / ap).ln() * r1;
                        let gi = rhab + lnab;
                        let dgi = -2.0 * rhab / ab + (rhab - lnab) * r1 * r1;

                        // ji contribution
                        let ap_ji = r + rhoi;
                        let am_ji = r - rhoi;
                        let ab_ji = ap_ji * am_ji;
                        let rhab_ji = rhoi / ab_ji;
                        let lnab_ji = 0.5 * (am_ji / ap_ji).ln() * r1;
                        let gj = rhab_ji + lnab_ji;
                        let dgj = -2.0 * rhab_ji / ab_ji + (rhab_ji - lnab_ji) * r1 * r1;

                        // Accumulate psi
                        psi[iat] += gi;
                        psi[jat] += gj;

                        // Accumulate psi gradient
                        let drjj_gi = [dgi * vec[0], dgi * vec[1], dgi * vec[2]];
                        dpsitr[[0, iat]] += drjj_gi[0];
                        dpsitr[[1, iat]] += drjj_gi[1];
                        dpsitr[[2, iat]] += drjj_gi[2];
                        dpsidr[[0, jat, iat]] -= drjj_gi[0];
                        dpsidr[[1, jat, iat]] -= drjj_gi[1];
                        dpsidr[[2, jat, iat]] -= drjj_gi[2];

                        let drjj_gj = [dgj * vec[0], dgj * vec[1], dgj * vec[2]];
                        dpsitr[[0, jat]] -= drjj_gj[0];
                        dpsitr[[1, jat]] -= drjj_gj[1];
                        dpsitr[[2, jat]] -= drjj_gj[2];
                        dpsidr[[0, iat, jat]] += drjj_gj[0];
                        dpsidr[[1, iat, jat]] += drjj_gj[1];
                        dpsidr[[2, iat, jat]] += drjj_gj[2];
                    }
                } else if !ijov && jiov {
                    // ij contribution
                    let r1 = 1.0 / r;
                    let ap = r + rhoj;
                    let am = r - rhoj;
                    let ab = ap * am;
                    let rhab = rhoj / ab;
                    let lnab = 0.5 * (am / ap).ln() * r1;
                    let gi = rhab + lnab;
                    let dgi = -2.0 * rhab / ab + (rhab - lnab) * r1 * r1;

                    // Accumulate psi
                    psi[iat] += gi;

                    // Accumulate psi gradient
                    let drjj = [dgi * vec[0], dgi * vec[1], dgi * vec[2]];
                    dpsitr[[0, iat]] += drjj[0];
                    dpsitr[[1, iat]] += drjj[1];
                    dpsitr[[2, iat]] += drjj[2];
                    dpsidr[[0, jat, iat]] -= drjj[0];
                    dpsidr[[1, jat, iat]] -= drjj[1];
                    dpsidr[[2, jat, iat]] -= drjj[2];

                    if (r + rhoi) > rvdwj {
                        // ji contribution
                        let r1 = 1.0 / r;
                        let r12 = 0.5 * r1;
                        let r24 = r12 * r12;

                        let ap = r + rhoi;
                        let am = r - rhoi;
                        let rh1 = 1.0 / rvdwj;
                        let rhr1 = 1.0 / ap;
                        let aprh1 = ap * rh1;
                        let lnab = aprh1.ln();

                        let gj = rh1 - rhr1 + r12 * (0.5 * am * (rhr1 - rh1 * aprh1) - lnab);

                        let dgj = rhr1 * rhr1 * (1.0 - 0.25 * am * r1 * (1.0 + aprh1 * aprh1))
                            + rhoi * r24 * (rhr1 - rh1 * aprh1)
                            + r12 * (r1 * lnab - rhr1);
                        let dgj = dgj * r1;

                        // Accumulate psi
                        psi[jat] += gj;

                        // Accumulate psi gradient
                        let drjj = [dgj * vec[0], dgj * vec[1], dgj * vec[2]];
                        dpsitr[[0, jat]] -= drjj[0];
                        dpsitr[[1, jat]] -= drjj[1];
                        dpsitr[[2, jat]] -= drjj[2];
                        dpsidr[[0, iat, jat]] += drjj[0];
                        dpsidr[[1, iat, jat]] += drjj[1];
                        dpsidr[[2, iat, jat]] += drjj[2];
                    }
                } else if ijov && !jiov {
                    if (r + rhoj) > rvdwi {
                        // ij contribution
                        let r1 = 1.0 / r;
                        let r12 = 0.5 * r1;
                        let r24 = r12 * r12;

                        let ap = r + rhoj;
                        let am = r - rhoj;
                        let rh1 = 1.0 / rvdwi;
                        let rhr1 = 1.0 / ap;
                        let aprh1 = ap * rh1;
                        let lnab = aprh1.ln();

                        let gi = rh1 - rhr1 + r12 * (0.5 * am * (rhr1 - rh1 * aprh1) - lnab);

                        let dgi = rhr1 * rhr1 * (1.0 - 0.25 * am * r1 * (1.0 + aprh1 * aprh1))
                            + rhoj * r24 * (rhr1 - rh1 * aprh1)
                            + r12 * (r1 * lnab - rhr1);
                        let dgi = dgi * r1;

                        // Accumulate psi
                        psi[iat] += gi;

                        // Accumulate psi gradient
                        let drjj = [dgi * vec[0], dgi * vec[1], dgi * vec[2]];
                        dpsitr[[0, iat]] += drjj[0];
                        dpsitr[[1, iat]] += drjj[1];
                        dpsitr[[2, iat]] += drjj[2];
                        dpsidr[[0, jat, iat]] -= drjj[0];
                        dpsidr[[1, jat, iat]] -= drjj[1];
                        dpsidr[[2, jat, iat]] -= drjj[2];
                    }

                    // ji contribution
                    let ap = r + rhoi;
                    let am = r - rhoi;
                    let ab = ap * am;
                    let rhab = rhoi / ab;
                    let r1 = 1.0 / r;
                    let lnab = 0.5 * (am / ap).ln() * r1;
                    let gj = rhab + lnab;
                    let dgj = -2.0 * rhab / ab + (rhab - lnab) * r1 * r1;

                    // Accumulate psi
                    psi[jat] += gj;

                    // Accumulate psi gradient
                    let drjj = [dgj * vec[0], dgj * vec[1], dgj * vec[2]];
                    dpsitr[[0, jat]] -= drjj[0];
                    dpsitr[[1, jat]] -= drjj[1];
                    dpsitr[[2, jat]] -= drjj[2];
                    dpsidr[[0, iat, jat]] += drjj[0];
                    dpsidr[[1, iat, jat]] += drjj[1];
                    dpsidr[[2, iat, jat]] += drjj[2];
                } else if ijov && jiov {
                    // Overlapping spheres
                    if (r + rhoj) > rvdwi {
                        // ij contribution
                        let r1 = 1.0 / r;
                        let r12 = 0.5 * r1;
                        let r24 = r12 * r12;

                        let ap = r + rhoj;
                        let am = r - rhoj;
                        let rh1 = 1.0 / rvdwi;
                        let rhr1 = 1.0 / ap;
                        let aprh1 = ap * rh1;
                        let lnab = aprh1.ln();

                        let gi = rh1 - rhr1 + r12 * (0.5 * am * (rhr1 - rh1 * aprh1) - lnab);

                        let dgi = rhr1 * rhr1 * (1.0 - 0.25 * am * r1 * (1.0 + aprh1 * aprh1))
                            + rhoj * r24 * (rhr1 - rh1 * aprh1)
                            + r12 * (r1 * lnab - rhr1);
                        let dgi = dgi * r1;

                        // Accumulate psi
                        psi[iat] += gi;

                        // Accumulate psi gradient
                        let drjj = [dgi * vec[0], dgi * vec[1], dgi * vec[2]];
                        dpsitr[[0, iat]] += drjj[0];
                        dpsitr[[1, iat]] += drjj[1];
                        dpsitr[[2, iat]] += drjj[2];
                        dpsidr[[0, jat, iat]] -= drjj[0];
                        dpsidr[[1, jat, iat]] -= drjj[1];
                        dpsidr[[2, jat, iat]] -= drjj[2];
                    }

                    if (r + rhoi) > rvdwj {
                        // ji contribution
                        let r1 = 1.0 / r;
                        let r12 = 0.5 * r1;
                        let r24 = r12 * r12;

                        let ap = r + rhoi;
                        let am = r - rhoi;
                        let rh1 = 1.0 / rvdwj;
                        let rhr1 = 1.0 / ap;
                        let aprh1 = ap * rh1;
                        let lnab = aprh1.ln();

                        let gj = rh1 - rhr1 + r12 * (0.5 * am * (rhr1 - rh1 * aprh1) - lnab);

                        let dgj = rhr1 * rhr1 * (1.0 - 0.25 * am * r1 * (1.0 + aprh1 * aprh1))
                            + rhoi * r24 * (rhr1 - rh1 * aprh1)
                            + r12 * (r1 * lnab - rhr1);
                        let dgj = dgj * r1;

                        // Accumulate psi
                        psi[jat] += gj;

                        // Accumulate psi gradient
                        let drjj = [dgj * vec[0], dgj * vec[1], dgj * vec[2]];
                        dpsitr[[0, jat]] -= drjj[0];
                        dpsitr[[1, jat]] -= drjj[1];
                        dpsitr[[2, jat]] -= drjj[2];
                        dpsidr[[0, iat, jat]] += drjj[0];
                        dpsidr[[1, iat, jat]] += drjj[1];
                        dpsidr[[2, iat, jat]] += drjj[2];
                    }
                }
            }
        }

        // Save one-center terms
        for iat in 0..nat {
            dpsidr[[0, iat, iat]] = dpsitr[[0, iat]];
            dpsidr[[1, iat, iat]] = dpsitr[[1, iat]];
            dpsidr[[2, iat, iat]] = dpsitr[[2, iat]];
        }
    }

    /// Get atomic radii
    fn get_atomic_radii(
        structure: &Structure,
        scaling: Real,
        radius_source: RadiusSource,
    ) -> Result<Array1<Real>> {
        structure
            .elements
            .iter()
            .map(|element| {
                Self::lookup_radius(
                    element.atomic_number() as usize,
                    element.vdw_radius(),
                    radius_source,
                )
                .map(|radius| radius * scaling)
            })
            .collect()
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
        assert_eq!(params.probe_radius, 1.4);
        assert_eq!(params.scale_factor, 1.0);
        assert_eq!(params.offset, 0.0);
        assert!(params.use_obc);
        assert!(params.use_volume_scaled);
    }

    #[test]
    fn test_born_parameters_alpb() {
        let solvent = Solvent::water();
        let params = BornParameters::alpb(solvent);
        assert!((params.scale_factor - 0.91).abs() < 1e-10);
        assert!(params.use_obc);
        assert_eq!(params.radius_source, RadiusSource::D3);
    }

    #[test]
    fn test_born_radii_uses_configured_radius_source() {
        let structure = single_atom_structure(Element::Hydrogen);

        let mut d3_params = BornParameters::alpb(Solvent::water());
        d3_params.radius_source = RadiusSource::D3;
        let d3 = BornRadii::new(d3_params, &structure).unwrap();

        let mut element_params = BornParameters::alpb(Solvent::water());
        element_params.radius_source = RadiusSource::Element;
        let element = BornRadii::new(element_params, &structure).unwrap();

        assert!((d3.vdwr[0] - get_vdw_rad_d3(1)).abs() < 1.0e-12);
        assert!((element.vdwr[0] - Element::Hydrogen.vdw_radius()).abs() < 1.0e-12);
        assert!((d3.vdwr[0] - element.vdwr[0]).abs() > 1.0e-6);
    }

    #[test]
    fn test_born_radii_missing_radius_source_errors() {
        let structure = single_atom_structure(Element::Scandium);
        let mut params = BornParameters::alpb(Solvent::water());
        params.radius_source = RadiusSource::Bondi;

        let error = BornRadii::new(params, &structure).unwrap_err();
        assert!(error
            .to_string()
            .contains("Missing Bondi radius for atomic number 21"));
    }

    #[test]
    fn test_born_radii_uses_first_descreening_entry_for_hydrogen() {
        let structure = single_atom_structure(Element::Hydrogen);
        let mut params = BornParameters::alpb(Solvent::water());
        params.descreening = Some(Array1::from_vec(vec![0.25, 9.99]));

        let born = BornRadii::new(params, &structure).unwrap();
        assert!((born.rho[0] - born.vdwr[0] * 0.25).abs() < 1.0e-12);
    }
}
