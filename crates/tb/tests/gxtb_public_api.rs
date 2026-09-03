use std::mem::size_of;

use ndarray::Array2;
use tb::error::Result;
use tb::xtb::gxtb::charge::{
    Energy as ChargeEnergy, Expansion, FirstOrder, FourthOrder, SecondOrder, ThirdOrder,
};
use tb::xtb::gxtb::environment::{AtomicEnvironment, CoordinationChannels, CoordinationView};
use tb::xtb::gxtb::exchange::{self, mulliken, onsite};
use tb::xtb::gxtb::multipole::Electrostatics;
use tb::xtb::gxtb::one_electron::Hamiltonian;
use tb::xtb::gxtb::scf::RuntimeCache;
use tb::xtb::gxtb::spin::Polarization;
use tb::xtb::gxtb::{
    EnergyBreakdown, GeometryInput, Model, Parameters, PrepareOptions, PreparedSystem,
    ResponseLevel,
};

#[test]
fn gxtb_public_facade_exposes_supported_types() {
    let parameters = Parameters::builtin();
    assert_eq!(parameters, Parameters::default());

    let breakdown = EnergyBreakdown::default();
    assert_eq!(breakdown, EnergyBreakdown::default());

    let response = ResponseLevel::for_nuclear_derivatives(false);
    assert_eq!(response, ResponseLevel::Energy);
    assert_eq!(response, ResponseLevel::EnergyOnly);
    assert_eq!(PrepareOptions::default().response, ResponseLevel::Gradient);

    let prepare: for<'a> fn(&Model, GeometryInput<'a>, PrepareOptions) -> Result<PreparedSystem> =
        Model::prepare;
    let _ = prepare;

    let eeqbc = [1.0];
    let qvszp = [2.0];
    let internal = [3.0];
    let d4s_rev = [4.0];
    let channels = CoordinationView {
        eeqbc: &eeqbc,
        qvszp: &qvszp,
        internal: &internal,
        d4s_rev: &d4s_rev,
    };
    assert_eq!(channels.charge_equilibration(), &eeqbc);
    assert_eq!(channels.basis(), &qvszp);
    assert_eq!(channels.hamiltonian(), &internal);
    assert_eq!(channels.dispersion(), &d4s_rev);

    let one_electron = Hamiltonian {
        h_eht: Array2::zeros((1, 1)),
        h_h1_anisotropy: Array2::zeros((1, 1)),
        h_acp: Array2::zeros((1, 1)),
        hamiltonian: Array2::zeros((1, 1)),
    };
    assert_eq!(one_electron.h1_correction().dim(), (1, 1));

    assert!(size_of::<Model>() > 0);
    assert!(size_of::<PreparedSystem>() > 0);
    assert!(size_of::<AtomicEnvironment>() > 0);
    assert!(size_of::<CoordinationChannels>() > 0);
    assert!(size_of::<GeometryInput<'static>>() > 0);
    assert!(size_of::<RuntimeCache>() > 0);
    assert!(size_of::<Expansion>() > 0);
    assert!(size_of::<ChargeEnergy>() > 0);
    assert!(size_of::<FirstOrder>() > 0);
    assert!(size_of::<SecondOrder>() > 0);
    assert!(size_of::<ThirdOrder>() > 0);
    assert!(size_of::<FourthOrder>() > 0);
    assert!(size_of::<Electrostatics>() > 0);
    assert!(size_of::<Polarization>() > 0);
    assert!(size_of::<exchange::Fock>() > 0);
    assert!(size_of::<mulliken::Kernel>() > 0);
    assert!(size_of::<mulliken::Fock>() > 0);
    assert!(size_of::<onsite::Fock>() > 0);
    assert!(size_of::<tb::electronic::HamiltonianIntegrals>() > 0);
    assert_eq!(tb::xtb::gfn2::gfn2_rep_alpha().len(), 86);
    assert_eq!(tb::xtb::gfn2::gfn2_rep_zeff().len(), 86);

    let _: Option<tb::electronic::Wavefunction> = None::<tb::wavefunction::Wavefunction>;
    let _: Option<tb::electronic::Potential> = None::<tb::scf::potential::Potential>;
    let _: Option<tb::xtb::GxtbModel> = None::<Model>;
    let _: Option<tb::xtb::GxtbPreparedPreScfComponents> = None::<PreparedSystem>;
    let _: Option<tb::xtb::GxtbDerivativeCapability> = None::<ResponseLevel>;
    let _: Option<tb::xtb::GxtbShellTbRuntime> = None::<Expansion>;
    let _: Option<tb::xtb::GxtbAnisotropicElectrostatics> = None::<Electrostatics>;
    let _: Option<tb::xtb::GxtbSpinPolarization> = None::<Polarization>;
    let _: Option<tb::xtb::GxtbMfxOfxDenseFock> = None::<exchange::Fock>;
}

#[test]
fn canonical_facade_exposes_maintained_calculation_types() {
    use tb::calculation::{
        CalculationOptions, CalculationRequest, CalculationResult, CalculatorBuilder,
    };
    use tb::method::{XtbCalculator, XtbMethod};

    let options = CalculationOptions::default();
    assert!(options.max_iterations > 0);
    let request = CalculationRequest::default();
    assert!(!request.retain_electronic_state);
    assert!(request.initial_electronic_state.is_none());
    let result = CalculationResult::default();
    assert!(result.electronic_state().is_none());
    assert_eq!(XtbMethod::Gfn2.name(), "GFN2-xTB");
    assert_eq!(XtbMethod::Gxtb.name(), "g-xTB");

    let _gfn2_builder: fn(&mctc::io::Structure) -> tb::Result<Box<dyn tb::Calculator>> =
        CalculatorBuilder::gfn2;
    let _gxtb_constructor: fn(&mctc::io::Structure) -> tb::Result<XtbCalculator> =
        XtbCalculator::gxtb;
}
