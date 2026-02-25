//! xTB Calculator implementation
//!
//! Reference: tblite/src/tblite/xtb/calculator.f90

use crate::basis::BasisSet;
use mctc::env::Real;
use crate::error::{Error, Result};
use crate::wavefunction::Wavefunction;
use crate::xtb::h0::CoreHamiltonian;
use mctc::io::Structure;
use crate::calculator::{Calculator, SinglePointResult};
use crate::coulomb::charge::ChargeCoulomb;
use crate::repulsion::effective::EffectiveRepulsion;
use crate::disp::r#type::DispersionType;
use crate::disp::d4::D4Dispersion;
use crate::disp::none::NoDispersion;
use crate::classical::halogen::HalogenCorrection;
use crate::xtb::gfn2::Gfn2Parameters;

/// xTB Calculator containing all components for calculation
///
/// This is the main calculator structure that holds:
/// - Basis set information
/// - Core Hamiltonian parameters
/// - Interaction terms (dispersion, repulsion, coulomb)
/// - SCF settings
pub struct XtbCalculator {
    /// Method name (GFN2, GFN1, IPEA1)
    pub method: String,

    /// Basis set
    pub basis: BasisSet,

    /// Core Hamiltonian
    pub h0: CoreHamiltonian,

    /// Coulomb interaction
    pub coulomb: ChargeCoulomb,

    /// Repulsion interaction
    pub repulsion: EffectiveRepulsion,

    /// Dispersion interaction
    pub dispersion: Box<dyn DispersionType>,

    /// Halogen bonding correction
    pub halogen: Option<HalogenCorrection>,

    /// Maximum SCF iterations
    pub max_iter: usize,

    /// Mixer damping parameter
    pub mixer_damping: Real,

    /// Save integrals flag
    pub save_integrals: bool,
}

impl XtbCalculator {
    /// Create a new GFN2-xTB calculator
    pub fn new_gfn2(structure: &Structure) -> Result<Self> {
        let basis = BasisSet::new_gfn2(structure)?;
        let h0 = CoreHamiltonian::new_gfn2(structure, &basis)?;

        // Initialize interaction components
        let coulomb = ChargeCoulomb::from_gfn2();
        let params = Gfn2Parameters::default();
        let repulsion = EffectiveRepulsion::from_gfn2_params(&params, &structure.elements);
        let dispersion: Box<dyn DispersionType> = Box::new(D4Dispersion::from_gfn2(&params));
        let halogen = None; // Halogen correction not yet implemented

        Ok(Self {
            method: "GFN2-xTB".to_string(),
            basis,
            h0,
            coulomb,
            repulsion,
            dispersion,
            halogen,
            max_iter: 250,
            mixer_damping: 0.4,
            save_integrals: false,
        })
    }

    /// Create a new GFN1-xTB calculator
    pub fn new_gfn1(structure: &Structure) -> Result<Self> {
        let basis = BasisSet::new_gfn1(structure)?;
        let h0 = CoreHamiltonian::new_gfn1(structure, &basis)?;

        // Initialize interaction components
        let coulomb = ChargeCoulomb::from_gfn2(); // Use same Coulomb for now
        let params = Gfn2Parameters::default(); // TODO: Use GFN1 params
        let repulsion = EffectiveRepulsion::from_gfn2_params(&params, &structure.elements);
        let dispersion: Box<dyn DispersionType> = Box::new(NoDispersion::new());
        let halogen = None;

        Ok(Self {
            method: "GFN1-xTB".to_string(),
            basis,
            h0,
            coulomb,
            repulsion,
            dispersion,
            halogen,
            max_iter: 250,
            mixer_damping: 0.4,
            save_integrals: false,
        })
    }

    /// Set maximum SCF iterations
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set mixer damping
    pub fn with_mixer_damping(mut self, damping: Real) -> Self {
        self.mixer_damping = damping;
        self
    }

    /// Get number of basis functions
    pub fn nao(&self) -> usize {
        self.basis.nao()
    }

    /// Get number of shells
    pub fn nsh(&self) -> usize {
        self.basis.nsh()
    }
}

impl Calculator for XtbCalculator {
    fn single_point(
        &self,
        structure: &Structure,
        wfn: Option<&Wavefunction>,
    ) -> Result<SinglePointResult> {
        use crate::scf::iterator::scf_iterate;
        use crate::scf::iterator::ScfSettings;
        use crate::results::Results;

        // Initialize wavefunction
        let mut wfn = match wfn {
            Some(w) => w.clone(),
            None => Wavefunction::new(&self.basis, structure)?,
        };

        // Run SCF calculation
        let scf_settings = ScfSettings::default();
        let scf_result = scf_iterate(
            structure,
            &self.basis,
            &self.h0,
            &scf_settings,
        )?;

        // Compute classical energy
        let classical_energy = self.compute_classical_energy(structure)?;

        // Total energy is SCF energy + classical energy
        let total_energy = scf_result.energy + classical_energy;

        // Create results
        let mut results = Results::new(structure.natoms);
        results.energy = total_energy;
        results.converged = scf_result.status.is_fully_converged();
        results.scf_iterations = scf_result.iterations;
        results.density = Some(scf_result.wavefunction.density[0].clone());

        Ok(SinglePointResult {
            energy: total_energy,
            classical_energy,
            scf_energy: scf_result.energy,
            wfn: scf_result.wavefunction,
            results,
            converged: scf_result.status.is_fully_converged(),
            iterations: scf_result.iterations,
        })
    }

    fn compute_classical_energy(&self, structure: &Structure) -> Result<Real> {
        // Compute repulsion energy using the RepulsionType trait
        use crate::repulsion::r#type::RepulsionType;
        let repulsion_energy = self.repulsion.get_energy(structure);

        // For now, skip dispersion and halogen bonding as they need proper trait implementation
        // TODO: Implement dispersion energy calculation
        let _dispersion_energy = 0.0;
        let _halogen_energy = 0.0;

        Ok(repulsion_energy)
    }

    fn method_name(&self) -> &str {
        &self.method
    }

    fn nao(&self) -> usize {
        self.basis.nao()
    }

    fn nsh(&self) -> usize {
        self.basis.nsh()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Calculator for a single calculation context
///
/// This wraps the calculator with calculation-specific data
pub struct Calculation {
    /// The calculator
    pub calc: XtbCalculator,
    /// The molecular structure
    pub structure: Structure,
    /// The wavefunction
    pub wfn: Wavefunction,
}

impl Calculation {
    /// Create a new calculation
    pub fn new(calc: XtbCalculator, structure: Structure) -> Result<Self> {
        let wfn = Wavefunction::new(&calc.basis,&structure)?;

        Ok(Self {
            calc,
            structure,
            wfn,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;
    use crate::calculator::CalculatorBuilder;

    #[test]
    fn test_xtb_calculator_h2o() {
        let elements = vec![
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Oxygen,
        ];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = CalculatorBuilder::gfn2(&structure).unwrap();
        let wfn = Wavefunction::new(&calc.basis, &structure).unwrap();

        let result = calc.single_point(&structure, Some(&wfn)).unwrap();

        assert!(result.converged);
        assert!(result.energy < 0.0); // Should be negative for bound molecule
        assert!(result.iterations > 0);
        assert!(result.classical_energy > 0.0); // Classical energy should be positive (repulsion)
    }
}
