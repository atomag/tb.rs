//! CEH Calculator implementation
//!
//! Reference: tblite/src/tblite/ceh/ceh.f90::new_ceh_calculator
//!
//! This module implements the assembly of CEH calculator components:
//! - Basis set (add_ceh_basis)
//! - Coordination number (add_ncoord, add_ncoord_en)
//! - Hamiltonian (add_hamiltonian)
//! - Coulomb interactions (add_coulomb)

use crate::basis::BasisSet;
use crate::calculator::{Calculator, SinglePointResult};
use crate::ceh::basis::build_ceh_basis;
use crate::ceh::ceh_data;
use crate::ceh::hamiltonian::CehHamiltonian;
use crate::ceh::singlepoint::ceh_singlepoint;
use crate::coulomb::charge::ChargeCoulomb;
use crate::coulomb::effective::EffectiveCoulomb;
use crate::coulomb::thirdorder::ThirdOrderInteraction;
use crate::error::Result;
use crate::results::Results;
use crate::wavefunction::Wavefunction;
use mctc::data::COVALENT_RADII_FULL;
use mctc::data::PAULING_EN_FULL;
use mctc::env::Real;
use mctc::io::Structure;
use mctc::ncoord::erf::cn_erf;
use ndarray::Array1;

/// CEH Calculator containing all components for calculation
///
/// This is the main calculator structure that holds:
/// - Basis set information
/// - CEH Hamiltonian parameters
/// - Coordination numbers (regular and EN-weighted)
/// - Coulomb interaction
#[derive(Debug, Clone)]
pub struct CehCalculator {
    /// Method name (CEH)
    pub method: String,

    /// Basis set
    pub basis: BasisSet,

    /// CEH Hamiltonian
    pub h0: CehHamiltonian,

    /// Coulomb interaction
    pub coulomb: EffectiveCoulomb,

    /// Third-order interaction
    pub thirdorder: ThirdOrderInteraction,

    /// Coordination numbers (regular)
    pub cn: Array1<Real>,

    /// Electronegativity-weighted coordination numbers
    pub cn_en: Array1<Real>,

    /// Number of atoms
    pub natoms: usize,

    /// Atomic numbers
    pub atomic_numbers: Vec<usize>,

    /// Maximum SCF iterations
    pub max_iter: usize,

    /// Mixer damping parameter
    pub mixer_damping: Real,
}

impl CehCalculator {
    /// Create a new CEH calculator for a structure
    ///
    /// This implements the Fortran `new_ceh_calculator` subroutine which:
    /// 1. Adds CEH basis (add_ceh_basis)
    /// 2. Adds coordination number (add_ncoord with cn_count%erf)
    /// 3. Adds EN-weighted coordination number (add_ncoord_en with cn_count%erf_en)
    /// 4. Adds Hamiltonian (add_hamiltonian)
    /// 5. Adds Coulomb (add_coulomb with effective_coulomb and arithmetic_average)
    ///
    /// Reference: tblite/src/tblite/ceh/ceh.f90::new_ceh_calculator
    pub fn new(structure: &Structure) -> Result<Self> {
        // Check element support
        for element in &structure.elements {
            let z = element.atomic_number() as usize;
            if z == 0 || z > ceh_data::CEH_MAX_ELEM {
                return Err(crate::error::Error::InvalidInput(format!(
                    "Element Z={} not supported by CEH",
                    z
                )));
            }
        }

        // Step 1: Add CEH basis
        let basis = build_ceh_basis(structure)?;

        // Step 2 & 3: Calculate coordination numbers
        let (cn, cn_en) = calculate_ceh_coordination_numbers(structure)?;

        // Step 4: Create CEH Hamiltonian
        let h0 = CehHamiltonian::new(structure, &basis)?;

        // Step 5: Create Coulomb interactions
        let (coulomb, thirdorder) = build_ceh_coulomb(structure, &basis)?;

        let atomic_numbers: Vec<usize> = structure
            .elements
            .iter()
            .map(|e| e.atomic_number() as usize)
            .collect();

        Ok(Self {
            method: "CEH".to_string(),
            basis,
            h0,
            coulomb,
            thirdorder,
            cn,
            cn_en,
            natoms: structure.natoms,
            atomic_numbers,
            max_iter: 100,
            mixer_damping: 0.4,
        })
    }

    /// Get number of atomic orbitals
    pub fn nao(&self) -> usize {
        self.basis.nao
    }

    /// Get number of shells
    pub fn nsh(&self) -> usize {
        self.basis.nsh
    }

    /// Get total number of valence electrons
    ///
    /// CEH uses a minimal basis with only valence orbitals,
    /// so we count valence electrons, not core electrons.
    pub fn count_electrons(&self, charge: Real) -> Real {
        let mut nel = -charge;
        for &z in &self.atomic_numbers {
            // Count valence electrons based on element group
            // H, He: 1-2 valence electrons
            // Main group: group number (1-8) valence electrons
            // Transition metals: 2 valence electrons (s-shell only in CEH)
            let valence = if z <= 2 {
                z as Real
            } else if z <= 18 {
                // Main group elements: use group number
                let group: Real = match z {
                    3 | 11 | 19 | 37 | 55 | 87 => 1.0,
                    4 | 12 | 20 | 38 | 56 | 88 => 2.0,
                    5..=10 => (z - 2) as Real,   // B to Ne
                    13..=18 => (z - 12) as Real, // Al to Ar
                    _ => 1.0,
                };
                group
            } else {
                // For transition metals and beyond, use reference occupation from CEH data
                let nshell = ceh_data::CEH_NSHELL.get(z - 1).copied().unwrap_or(1);
                let mut val = 0.0;
                for ish in 0..nshell {
                    val += ceh_data::CEH_REFERENCE_OCC[z - 1][ish];
                }
                val
            };
            nel += valence;
        }
        nel
    }
}

/// Calculate CEH coordination numbers
///
/// CEH uses two coordination numbers:
/// 1. Regular CN using erf counting function (kcn=3.15)
/// 2. Electronegativity-weighted CN using erf_en counting function (kcn=2.65)
///
/// Reference: tblite/src/tblite/ceh/ceh.f90::add_ncoord, add_ncoord_en
/// mctc-lib/src/mctc/ncoord/erf.f90, mctc-lib/src/mctc/ncoord/erf/en.f90
///
/// NOTE: The Fortran tests use standard Pyykko covalent radii and Pauling EN values
/// (not the CEH-specific parametrization values) for CN calculation.
/// This matches the test suite behavior in test_ceh.f90::test_scaled_selfenergy_mol
fn calculate_ceh_coordination_numbers(
    structure: &Structure,
) -> Result<(Array1<Real>, Array1<Real>)> {
    let nat = structure.natoms;
    let mut cn = Array1::zeros(nat);
    let mut cn_en = Array1::zeros(nat);

    // Get covalent radii for all atoms
    // Use D3-scaled covalent radii (same as Fortran tests)
    // Fortran get_covalent_rad returns covalent_rad_d3 = 4/3 * covalent_rad_2009
    let rcov: Vec<Real> = structure
        .elements
        .iter()
        .map(|e| {
            let z = e.atomic_number() as usize;
            if z > 0 && z <= COVALENT_RADII_FULL.len() {
                // Apply D3 scaling factor (4/3) to match Fortran
                COVALENT_RADII_FULL[z - 1] * 4.0 / 3.0
            } else {
                2.0 // Default fallback
            }
        })
        .collect();

    // Get electronegativities for all atoms
    // Use standard Pauling EN values (same as Fortran tests)
    let en: Vec<Real> = structure
        .elements
        .iter()
        .map(|e| {
            let z = e.atomic_number() as usize;
            if z > 0 && z <= PAULING_EN_FULL.len() {
                PAULING_EN_FULL[z - 1]
            } else {
                1.0 // Default fallback
            }
        })
        .collect();

    // Calculate coordination numbers
    // Following the Fortran implementation in mctc-lib:
    // - Regular ERF CN uses kcn=3.15, directed_factor=1.0 (both atoms get +countf)
    // - ERF_EN CN uses kcn=2.65, directed_factor=-1.0 (asymmetric contribution)
    for i in 0..nat {
        for j in 0..nat {
            if i == j {
                continue;
            }

            // Calculate distance between atoms i and j
            let r_ij = structure.positions[i] - structure.positions[j];
            let r = r_ij.norm();

            // Sum of covalent radii
            let rc = rcov[i] + rcov[j];

            // Regular CN using erf counting function with kcn=3.15
            // Reference: cn_count%erf in Fortran, default_kcn = 3.15
            let cn_contrib = cn_erf(r, rc, 3.15);
            cn[i] += cn_contrib;

            // EN-weighted CN using erf_en counting function with kcn=2.65
            // Reference: cn_count%erf_en in Fortran, default_kcn = 2.65
            // The EN weighting factor is (en(j) - en(i))
            // With directed_factor=-1.0:
            //   - Atom i gets +countf * (en(j) - en(i))
            //   - Atom j gets -countf * (en(j) - en(i)) = countf * (en(i) - en(j))
            let cn_contrib_en = cn_erf(r, rc, 2.65);
            let en_factor = en[j] - en[i];
            cn_en[i] += cn_contrib_en * en_factor;
        }
    }

    Ok((cn, cn_en))
}

/// Build CEH Coulomb interactions
///
/// CEH uses:
/// 1. Effective Coulomb with arithmetic average for second-order
/// 2. Third-order onsite correction
/// 3. Mataga-Nishimoto kernel (gexp=1.0)
///
/// Reference: tblite/src/tblite/ceh/ceh.f90::add_coulomb
fn build_ceh_coulomb(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<(EffectiveCoulomb, ThirdOrderInteraction)> {
    // Get atomic hardness parameters for Coulomb
    // CEH uses atom-resolved Hubbard parameters (one per element type)
    let hardness = get_atomic_hardness(structure, basis);

    // Create charge Coulomb with CEH parameters
    // Reference: new_effective_coulomb with arithmetic_average
    // CEH uses gexp=1.0 (Mataga-Nishimoto kernel)
    let mut charge_coulomb = ChargeCoulomb {
        cutoff: 40.0, // Bohr
        damp: 2.0,
        qref: 0.0,
        rcut: 10.0, // Long-range cutoff
        // CEH uses Mataga-Nishimoto kernel (gexp=1.0)
        // Formula: gamma = 1 / (r + 1/gam)
        gexp: 1.0,
        hubbard_screening: None,
        hubbard: None, // Will be populated from hardness
        atom_types: None,
    };

    // Set up Hubbard parameters for atom-resolved Coulomb
    // CEH uses atom-resolved hardness: shape [1, 1, ntyp, ntyp]
    // where hardness[0][0][i][j] = arithmetic_average(hubbard[i], hubbard[j])
    let ntyp = basis.nsh_id.len();
    let mut hubbard_4d = vec![vec![vec![vec![0.0; ntyp]; ntyp]; 1]; 1];
    for i in 0..ntyp {
        for j in 0..ntyp {
            // Arithmetic average of Hubbard parameters
            hubbard_4d[0][0][i][j] = 0.5 * (hardness[i] + hardness[j]);
        }
    }
    charge_coulomb.set_hubbard_parameters(hubbard_4d);
    charge_coulomb.set_atom_types(basis.atom_types.clone());

    // Build effective Coulomb
    let coulomb = EffectiveCoulomb {
        charge: charge_coulomb,
        multipole: None, // CEH doesn't use multipole Coulomb
        uses_multipole_channels: false,
        multipole_cutoff: 20.0,
        ewald: None, // Will be enabled for periodic systems
        wignerseitz: None,
    };

    // Get Hubbard derivatives for third-order
    let hubbard_derivs = get_hubbard_derivs(structure, basis);

    // Create third-order interaction
    // Reference: new_onsite_thirdorder in Fortran
    let thirdorder = ThirdOrderInteraction::new(structure, hubbard_derivs, None);

    Ok((coulomb, thirdorder))
}

/// Get atomic hardness parameters for Coulomb
///
/// Reference: tblite/src/tblite/ceh/ceh.f90::get_atomic_hardness
/// CEH uses atom-resolved Hubbard parameters (one value per element type).
fn get_atomic_hardness(structure: &Structure, basis: &BasisSet) -> Vec<Real> {
    // Build unique element type mapping in the same order as the basis
    // The basis.atom_types maps each atom to its type index
    // We need to build hardness array indexed by type
    let ntyp = basis.nsh_id.len();
    let mut hardness = vec![0.0; ntyp];
    let mut seen = std::collections::HashSet::new();

    for iat in 0..structure.natoms {
        let z = structure.elements[iat].atomic_number() as usize;
        let typ = basis.atom_types[iat];

        if seen.insert(z) {
            // Get Hubbard parameter from CEH data
            let hubbard = if z > 0 && z <= ceh_data::CEH_MAX_ELEM {
                ceh_data::CEH_HUBBARD[z - 1]
            } else {
                0.5 // Default fallback
            };
            hardness[typ] = hubbard;
        }
    }

    hardness
}

/// Get Hubbard derivatives for third-order
///
/// Reference: tblite/src/tblite/ceh/ceh.f90::get_hubbard_derivs
/// CEH uses atom-resolved Hubbard derivatives (one value per element type).
fn get_hubbard_derivs(structure: &Structure, basis: &BasisSet) -> Vec<Vec<Real>> {
    let ntyp = basis.nsh_id.len();
    let mut derivs = vec![Vec::new(); ntyp];
    let mut seen = std::collections::HashSet::new();

    for iat in 0..structure.natoms {
        let z = structure.elements[iat].atomic_number() as usize;
        let typ = basis.atom_types[iat];

        if seen.insert(z) {
            // Get Hubbard derivative from CEH data
            let deriv = if z > 0 && z <= ceh_data::CEH_MAX_ELEM {
                ceh_data::CEH_HUBBARD_DERIVS[z - 1]
            } else {
                0.0 // Default fallback
            };
            // Store as atom-resolved (one value per element)
            derivs[typ] = vec![deriv];
        }
    }

    derivs
}

impl Calculator for CehCalculator {
    fn single_point(
        &self,
        structure: &Structure,
        _wfn: Option<&Wavefunction>,
    ) -> Result<SinglePointResult> {
        // Run CEH singlepoint calculation
        let ceh_result = ceh_singlepoint(self, structure, 1.0)?;

        // Create Results structure
        let mut results = Results::new(structure.natoms);
        results.energy = ceh_result.energy;
        results.gradient = None; // CEH doesn't compute gradients yet
        results.stress = None;
        results.converged = true; // CEH is non-iterative
        results.scf_iterations = 1;
        results.density = ceh_result.wavefunction.density.first().cloned();

        // Create SinglePointResult
        Ok(SinglePointResult {
            energy: ceh_result.energy,
            classical_energy: 0.0, // CEH has no classical pre-SCF energy
            scf_energy: ceh_result.energy,
            wfn: ceh_result.wavefunction,
            results,
            converged: true,
            iterations: 1,
        })
    }

    fn compute_classical_energy(&self, _structure: &Structure) -> Result<Real> {
        // CEH has no classical pre-SCF energy components
        Ok(0.0)
    }

    fn method_name(&self) -> &str {
        &self.method
    }

    fn nao(&self) -> usize {
        self.basis.nao
    }

    fn nsh(&self) -> usize {
        self.basis.nsh
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_ceh_calculator_creation() {
        let elements = vec![Element::H, Element::H, Element::O];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.75, 0.0, 0.0),
            Point3::new(0.5, 0.5, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = CehCalculator::new(&structure).unwrap();
        assert_eq!(calc.nao(), 6); // H:1, H:1, O:4
        assert_eq!(calc.nsh(), 4); // H:1, H:1, O:2
        assert_eq!(calc.natoms, 3);
        let calculator: &dyn Calculator = &calc;
        assert!(calculator.as_xtb().is_none());
    }

    #[test]
    fn test_ceh_calculator_methane() {
        let elements = vec![Element::C, Element::H, Element::H, Element::H, Element::H];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.63, 0.63, 0.63),
            Point3::new(-0.63, -0.63, 0.63),
            Point3::new(-0.63, 0.63, -0.63),
            Point3::new(0.63, -0.63, -0.63),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = CehCalculator::new(&structure).unwrap();
        assert_eq!(calc.nao(), 8); // C:4, 4xH:1
        assert_eq!(calc.nsh(), 6); // C:2, 4xH:1
    }

    #[test]
    fn test_coordination_numbers() {
        let elements = vec![Element::H, Element::H, Element::O];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.75, 0.0, 0.0),
            Point3::new(0.5, 0.5, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let (cn, cn_en) = calculate_ceh_coordination_numbers(&structure).unwrap();

        assert_eq!(cn.len(), 3);
        assert_eq!(cn_en.len(), 3);

        // CN should be positive for bonded atoms
        assert!(cn[0] > 0.0);
        assert!(cn[1] > 0.0);
        assert!(cn[2] > 0.0);
    }

    #[test]
    fn test_unsupported_element() {
        let elements = vec![Element::from_atomic_number(104).unwrap()]; // Rutherfordium
        let positions = vec![Point3::new(0.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let result = CehCalculator::new(&structure);
        assert!(result.is_err());
    }
}
