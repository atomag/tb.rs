//! xTB Calculator implementation
//!
//! Reference: tblite/src/tblite/xtb/calculator.f90

use crate::basis::BasisSet;
use crate::calculator::{Calculator, SinglePointResult};
use crate::classical::halogen::HalogenCorrection;
use crate::context::Context;
use crate::coulomb::charge::ChargeCoulomb;
use crate::disp::d4::D4Dispersion;
use crate::disp::r#type::DispersionType;
use crate::error::Result;
use crate::repulsion::effective::EffectiveRepulsion;
use crate::wavefunction::Wavefunction;
use crate::xtb::h0::CoreHamiltonian;
use crate::xtb::{Gfn1Parameters, Ipea1Parameters};
use mctc::env::Real;
use mctc::io::Structure;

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
        let repulsion = EffectiveRepulsion::from_gfn2(structure);
        let dispersion: Box<dyn DispersionType> = Box::new(D4Dispersion::from_gfn2(structure));
        let halogen = Some(HalogenCorrection::new(
            structure,
            1.0,
            1.0,
            vec![0.0; structure.natoms],
            None,
            None,
        ));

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
        let coulomb = ChargeCoulomb::from_gfn1();
        let gfn1_params = Gfn1Parameters::default();
        let repulsion = EffectiveRepulsion::from_gfn1_structure(&gfn1_params, structure);
        let dispersion: Box<dyn DispersionType> = Box::new(D4Dispersion::from_gfn1(structure));
        let halogen = Some(Self::build_gfn1_halogen(structure, &gfn1_params));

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

    /// Create a new IPEA1-xTB calculator
    pub fn new_ipea1(structure: &Structure) -> Result<Self> {
        let basis = BasisSet::new_gfn1(structure)?;
        let h0 = CoreHamiltonian::new_ipea1(structure, &basis)?;

        // Initialize interaction components
        let coulomb = ChargeCoulomb::from_ipea1();
        let ipea1_params = Ipea1Parameters::default();
        let repulsion = EffectiveRepulsion::from_ipea1_structure(&ipea1_params, structure);
        let dispersion: Box<dyn DispersionType> = Box::new(D4Dispersion::from_gfn1(structure));
        let halogen = Some(Self::build_ipea1_halogen(structure, &ipea1_params));

        Ok(Self {
            method: "IPEA1-xTB".to_string(),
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

    fn build_gfn1_halogen(structure: &Structure, params: &Gfn1Parameters) -> HalogenCorrection {
        let bond_strength = structure
            .elements
            .iter()
            .map(|&element| params.get_halogen_bond(element))
            .collect::<Vec<_>>();

        HalogenCorrection::new(
            structure,
            params.halogen_damping,
            params.halogen_radscale,
            bond_strength,
            None,
            None,
        )
    }

    fn build_ipea1_halogen(structure: &Structure, params: &Ipea1Parameters) -> HalogenCorrection {
        let bond_strength = structure
            .elements
            .iter()
            .map(|&element| params.get_halogen_bond(element))
            .collect::<Vec<_>>();

        HalogenCorrection::new(
            structure,
            params.halogen_damping,
            params.halogen_radscale,
            bond_strength,
            None,
            None,
        )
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
        use crate::results::Results;
        use crate::xtb::singlepoint::{xtb_singlepoint, AccuracySettings};

        // Keep API semantics (`Option<&Wavefunction>`) while following the
        // central xtb_singlepoint orchestration path.
        let mut working_wfn = match wfn {
            Some(w) => w.clone(),
            None => Wavefunction::new(&self.basis, structure)?,
        };

        let accuracy = AccuracySettings {
            max_iterations: self.max_iter,
            ..AccuracySettings::default()
        };
        let sp = xtb_singlepoint(structure, self, &mut working_wfn, accuracy)?;

        // Create results
        let mut results = Results::new(structure.natoms);
        results.energy = sp.energy;
        results.gradient = sp.gradient.clone();
        results.stress = sp.stress.clone();
        results.converged = sp.converged;
        results.scf_iterations = sp.iterations;
        results.density = working_wfn.density.first().cloned();

        Ok(SinglePointResult {
            energy: sp.energy,
            classical_energy: sp.classical_energy,
            scf_energy: sp.scf_energy,
            wfn: working_wfn,
            results,
            converged: sp.converged,
            iterations: sp.iterations,
        })
    }

    fn compute_classical_energy(&self, structure: &Structure) -> Result<Real> {
        // Compute repulsion energy using the RepulsionType trait
        use crate::repulsion::r#type::RepulsionType;
        let repulsion_energy = self.repulsion.get_energy(structure);

        let ctx = Context::default();
        let wfn = Wavefunction::default();
        let dispersion_energy = self.dispersion.get_energy(&ctx, structure, &wfn)?;
        let halogen_energy = self
            .halogen
            .as_ref()
            .map_or(0.0, |halogen| halogen.get_energy(structure));

        Ok(repulsion_energy + dispersion_energy + halogen_energy)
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
        let wfn = Wavefunction::new(&calc.basis, &structure)?;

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
    use crate::calculator::CalculatorBuilder;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;

    #[test]
    fn test_xtb_calculator_h2o() {
        let bohr = 1.8897259886;
        let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96 * bohr, 0.0, 0.0),
            Point3::new(-0.24 * bohr, 0.93 * bohr, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = CalculatorBuilder::gfn2(&structure).unwrap();
        let result = calc.single_point(&structure, None).unwrap();
        assert!(result.converged);
        assert!(result.energy.is_finite());
        assert!(result.iterations > 0);
    }

    #[test]
    fn test_xtb_calculator_ch4() {
        let bohr = 1.8897259886;
        let elements = vec![
            Element::Carbon,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
        ];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.629118 * bohr, 0.629118 * bohr, 0.629118 * bohr),
            Point3::new(-0.629118 * bohr, -0.629118 * bohr, 0.629118 * bohr),
            Point3::new(-0.629118 * bohr, 0.629118 * bohr, -0.629118 * bohr),
            Point3::new(0.629118 * bohr, -0.629118 * bohr, -0.629118 * bohr),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = CalculatorBuilder::gfn2(&structure).unwrap();
        let result = calc.single_point(&structure, None).unwrap();
        assert!(result.converged);
        assert!(result.energy.is_finite());
        assert!(result.iterations > 0);
    }

    #[test]
    fn test_xtb_calculator_gfn1_and_ipea1_have_halogen() {
        let bohr = 1.8897259886;
        let elements = vec![Element::Iodine, Element::Carbon, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.0 * bohr, 0.0, 0.0),
            Point3::new(-3.5 * bohr, 0.0, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc_gfn1 = XtbCalculator::new_gfn1(&structure).unwrap();
        let halogen_gfn1 = calc_gfn1.halogen.as_ref().unwrap();
        assert_eq!(calc_gfn1.method, "GFN1-xTB");
        assert!(halogen_gfn1.get_energy(&structure).is_finite());

        let calc_ipea1 = XtbCalculator::new_ipea1(&structure).unwrap();
        let halogen_ipea1 = calc_ipea1.halogen.as_ref().unwrap();
        assert_eq!(calc_ipea1.method, "IPEA1-xTB");
        assert!(halogen_ipea1.get_energy(&structure).is_finite());
    }

    #[test]
    fn test_xtb_calculator_single_point_respects_max_iter_from_calculator() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_max_iter(1);
        let result = calc.single_point(&structure, None).unwrap();

        assert_eq!(result.iterations, 1);
    }
}
