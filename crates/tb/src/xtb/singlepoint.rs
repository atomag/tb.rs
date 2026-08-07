//! Single-point energy calculation
//!
//! Reference: tblite/src/tblite/xtb/singlepoint.f90

use crate::adjlist::AdjacencyList;
use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::calculator::Calculator;
use crate::container::ContainerCache;
use crate::context::Context;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::coulomb::shell::shell_coulomb_gradient_sigma_into_with_cache_and_scratch;
use crate::cutoff::lattice_points_for_structure_cutoff;
use crate::disp::d4::D4Dispersion;
use crate::error::{Error, Result};
use crate::integral::multipole::{
    compute_multipole_fused_local_centered_vector_field_adjoint, multipole_cgto_into,
    shift_operator_values, MultipoleCgtoWorkspace,
};
use crate::multicharge::eeqbc2025::{Eeqbc2025PeriodicSolveInput, Eeqbc2025SolveInput};
use crate::ncoord::{Gfn1NCoord, Gfn2NCoord, NCoordType};
use crate::repulsion::r#type::RepulsionType;
use crate::scf::build_integral_bundle_for_structure;
use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
use crate::scf::driver::run_prepared_coulomb_scf;
use crate::scf::fock::{
    build_final_fock_matrices_from_scratch_integrals_cached,
    build_restricted_fock_upper_from_scratch_integrals_cached,
};
use crate::scf::guess::{
    reference_electron_occupation, validate_atom_resolved_initial_magnetic_moments,
};
use crate::scf::potential::{
    finalize_scf_potential_from_scratch, FinalizedScfPotential, Potential, ScfPotentialScratch,
};
use crate::scf::runtime::{PreparedSinglepointScfState, ScfScratch};
use crate::scf::scc_potential::update_scc_potential_for_fock;
use crate::scf::types::{
    InitialGuess, MixerSettings, ScfAutoTrahSettings, ScfKdiisSettings, ScfProgressCallback,
    ScfTrahSettings,
};
use crate::scf::ScfEigensolver;
use crate::spin::SpinPolarization;
use crate::wavefunction::Wavefunction;
use crate::xtb::acp::{AcpModel, AcpParameters};
use crate::xtb::calculator::XtbCalculator;
use crate::xtb::gxtb::{
    gxtb_h0_shell_selfenergy_from_internal_cn, gxtb_internal_coordination_numbers_with_derivatives,
    gxtb_lattice_matrix, gxtb_periodic_flags, GxtbCoordinationNumberInput,
    GxtbDerivativeCapability, GxtbFixedDensityAoComponent, GxtbModel, GxtbModelCache,
    GxtbPreparedPreScfComponents, GxtbPrescfInput, GxtbRepulsionInput,
};
use crate::xtb::gxtb_aes::{gxtb_aes_dipole_response_scale_cn_derivatives, GxtbAesRankDerivatives};
use crate::xtb::gxtb_exchange::{fixed_basis_overlap_derivative_pair_matrix, GxtbMfxOfxDenseFock};
use crate::xtb::gxtb_shell_tb::GxtbShellTbRuntime;
use crate::xtb::gxtb_spin::GxtbSpinPolarization;
use crate::xtb::h0::{
    apply_gxtb_h0_local_centered_anisotropy_field, build_hamiltonian_derivative_context,
    gxtb_h0_anisotropy_field_gradient, gxtb_h0_binary_anisotropy_field,
    gxtb_h0_local_centered_anisotropy_field_adjoint,
    gxtb_h0_local_centered_anisotropy_fixed_field_derivative,
    gxtb_h0_qvszp_basis_derivative_adjoint, gxtb_h0_qvszp_basis_derivative_hamiltonian,
    gxtb_h0_qvszp_normal_effective_charge_adjoint, CoreHamiltonian,
    GxtbCartesianDerivativeComponent, HamiltonianDerivativeContext, HamiltonianGradientWorkspace,
    HamiltonianIntegrals, HamiltonianMatrixInput, HamiltonianSpinInputs, SparseIntegralKernelCache,
};
use crate::xtb::qvszp::{
    gxtb_h0_qvszp_effective_charge_parameters, gxtb_qvszp_basis_table,
    gxtb_qvszp_effective_charge_parameters, qvszp_coordination_numbers_with_derivatives,
    qvszp_descriptor_derivative_cgtos, qvszp_effective_charge_derivatives,
};
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayView3};
use std::borrow::Cow;
use std::sync::Arc;
use std::time::Duration;

use crate::time::Instant;

const DEFAULT_ELECTRONIC_TEMPERATURE_AU: f64 = 300.0 * 3.166_808_578_545_117e-6;
const GXTB_ELECTRONIC_TEMPERATURE_AU: f64 = 0.0;
/// Opt-in gate for the WIP hard-PBC AutoTRAH policy.
///
/// Set this to a truthy value such as `1`, `true`, or `on` to allow the
/// spin-polarized GFN2 periodic hard-metal policy to promote standard SCF into
/// AutoTRAH. The gate is intentionally separate from manual API settings:
/// callers that set `ScfAutoTrahSettings::enabled` or `ScfTrahSettings::enabled`
/// have already opted into the experimental TRAH path.
const TB_ENABLE_WIP_TRAH: &str = "TB_ENABLE_WIP_TRAH";
/// Override that disables the hard-PBC AutoTRAH policy even when the WIP gate is set.
const TB_DISABLE_HARD_PBC_TRAH_POLICY: &str = "TB_DISABLE_HARD_PBC_TRAH_POLICY";

/// Perform a single-point energy calculation
///
/// # Arguments
/// * `mol` - Molecular structure
/// * `calc` - Calculator with method parameters
/// * `wfn` - Wavefunction (input/output, may be initialized)
/// * `accuracy` - Calculation accuracy settings
///
/// # Returns
/// * Total energy
/// * Optional gradient
/// * Optional sigma (stress tensor)
/// * Optional results container
///
/// Reference: tblite/src/tblite/xtb/singlepoint.f90
pub fn xtb_singlepoint(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: AccuracySettings,
) -> Result<SinglepointResult> {
    let mut runtime = SinglepointRuntime::default();
    xtb_singlepoint_with_runtime(mol, calc, wfn, accuracy, &mut runtime)
}

/// Perform a single-point calculation and return the exact SCF overlap matrix
/// already built for that calculation.
///
/// The ordinary `xtb_singlepoint` path drops its local runtime as before. This
/// variant is for callers that need to cache electronic-spectrum inputs: it
/// moves the overlap out of the completed runtime instead of rebuilding or
/// cloning the dense matrix.
pub fn xtb_singlepoint_with_overlap(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: AccuracySettings,
) -> Result<(SinglepointResult, Array2<Real>)> {
    let (result, matrices) =
        xtb_singlepoint_with_electronic_matrices(mol, calc, wfn, accuracy, false)?;
    Ok((result, matrices.overlap))
}

pub fn xtb_singlepoint_with_electronic_matrices(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: AccuracySettings,
    include_hamiltonian: bool,
) -> Result<(SinglepointResult, ElectronicMatrices)> {
    let mut runtime = SinglepointRuntime::default();
    let (result, matrices) = xtb_singlepoint_with_runtime_impl(
        mol,
        calc,
        wfn,
        accuracy,
        &mut runtime,
        Some(include_hamiltonian),
    )?;
    let matrices = matrices
        .ok_or_else(|| Error::InvalidInput("missing requested electronic matrices".to_string()))?;
    Ok((result, matrices))
}

/// Build the g-xTB Fock matrices at an already supplied density without
/// performing an SCF macro-iteration.
///
/// This is a parity/recovery boundary for binary restart fixtures. It follows
/// the same prepared periodic/unrestricted g-xTB component path as the SCF
/// driver: pre-SCF component preparation, SCC potential construction,
/// spin-resolved charge/magnetization Fock build, and dense MFX/OFX injection.
/// The input wavefunction is treated as immutable fixed-density state.
pub fn xtb_gxtb_fixed_density_electronic_matrices(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
    accuracy: AccuracySettings,
) -> Result<ElectronicMatrices> {
    Ok(xtb_gxtb_fixed_density_electronic_ledger(mol, calc, wfn, accuracy)?.matrices)
}

/// Production-path checkpoints for one fixed-density g-xTB Fock build.
///
/// The checkpoints are cumulative and immutable: `fock_before_dense_exchange`
/// contains H0 plus all scalar/spin/AES SCC sources, while `matrices` contains
/// the final matrix after the exclusive dense-exchange owner. The raw SCC
/// source is retained so an AO mismatch can first be classified by atom,
/// shell, dipole, or quadrupole channel.
pub struct GxtbFixedDensityElectronicLedger {
    pub runtime_owners: &'static [GxtbFixedDensityRuntimeOwner],
    pub one_electron_hamiltonian: Array2<Real>,
    pub scc_potential: ScfPotentialScratch,
    pub fock_before_dense_exchange: Vec<Array2<Real>>,
    pub matrices: ElectronicMatrices,
}

/// Finite fixed-density electronic owner represented in the normal g-xTB
/// runtime inventory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbFixedDensityOwnerComponent {
    H0Acp,
    Tb1,
    Tb2,
    Tb3,
    Tb4,
    Aes,
    ReleasedExchange,
    Spin,
}

impl GxtbFixedDensityOwnerComponent {
    const COUNT: usize = 8;

    fn index(self) -> usize {
        match self {
            Self::H0Acp => 0,
            Self::Tb1 => 1,
            Self::Tb2 => 2,
            Self::Tb3 => 3,
            Self::Tb4 => 4,
            Self::Aes => 5,
            Self::ReleasedExchange => 6,
            Self::Spin => 7,
        }
    }
}

/// Exactly-one production ownership record for one fixed-density electronic
/// family.
///
/// `ReleasedExchange` deliberately owns both its scalar-overlap response and
/// dense KFOCK cache through one energy/Fock producer. Treating those two
/// writeback channels as independent energy owners would double-count the
/// released `get_kfock` surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbFixedDensityRuntimeOwner {
    pub component: GxtbFixedDensityOwnerComponent,
    pub energy_producer: &'static str,
    pub fock_producer: &'static str,
    pub normal_runtime_route: &'static str,
    pub runtime_weight: Real,
    pub fock_channels: &'static [&'static str],
    pub diagnostic_only_routes: &'static [&'static str],
    pub diagnostic_fallback_enabled: bool,
}

const GXTB_FIXED_DENSITY_RUNTIME_OWNER_INVENTORY: [GxtbFixedDensityRuntimeOwner;
    GxtbFixedDensityOwnerComponent::COUNT] = [
    GxtbFixedDensityRuntimeOwner {
        component: GxtbFixedDensityOwnerComponent::H0Acp,
        energy_producer: "GxtbOneElectronHamiltonian::h0_acp_energy_for_density_channels",
        fock_producer: "GxtbOneElectronHamiltonian::h0_acp_density_derivative_focks",
        normal_runtime_route: "geometry.h0_matrix",
        runtime_weight: 1.0,
        fock_channels: &["one_electron_eht_plus_static_h1_plus_acp"],
        diagnostic_only_routes: &["H0 fixture addition", "molden diagonal repair"],
        diagnostic_fallback_enabled: false,
    },
    GxtbFixedDensityRuntimeOwner {
        component: GxtbFixedDensityOwnerComponent::Tb1,
        energy_producer: "GxtbShellTbRuntime::energy::first_order_onsite",
        fock_producer: "GxtbShellTbRuntime::accumulate_potential_into::first_order_onsite",
        normal_runtime_route: "update_scc_potential_for_fock::gxtb_shell_tb_runtime",
        runtime_weight: 1.0,
        fock_channels: &["atom_scalar_onsite", "shell_scalar_onsite"],
        diagnostic_only_routes: &["paper full-discontinuity TB1 constructor"],
        diagnostic_fallback_enabled: false,
    },
    GxtbFixedDensityRuntimeOwner {
        component: GxtbFixedDensityOwnerComponent::Tb2,
        energy_producer: "GxtbShellTbRuntime::energy::first_order_offsite_plus_second_order",
        fock_producer:
            "GxtbShellTbRuntime::accumulate_potential_into::first_order_offsite_plus_second_order",
        normal_runtime_route: "update_scc_potential_for_fock::gxtb_shell_tb_runtime",
        runtime_weight: 1.0,
        fock_channels: &["shell_scalar_fixed_reference_plus_charge_response"],
        diagnostic_only_routes: &[],
        diagnostic_fallback_enabled: false,
    },
    GxtbFixedDensityRuntimeOwner {
        component: GxtbFixedDensityOwnerComponent::Tb3,
        energy_producer: "GxtbShellTbRuntime::energy::third_order",
        fock_producer: "GxtbShellTbRuntime::accumulate_potential_into::third_order",
        normal_runtime_route: "update_scc_potential_for_fock::gxtb_shell_tb_runtime",
        runtime_weight: 1.0,
        fock_channels: &["shell_scalar"],
        diagnostic_only_routes: &["printed SI Eq. 133 parameter assignment"],
        diagnostic_fallback_enabled: false,
    },
    GxtbFixedDensityRuntimeOwner {
        component: GxtbFixedDensityOwnerComponent::Tb4,
        energy_producer: "GxtbShellTbRuntime::energy::fourth_order",
        fock_producer: "GxtbShellTbRuntime::accumulate_potential_into::fourth_order",
        normal_runtime_route: "update_scc_potential_for_fock::gxtb_shell_tb_runtime",
        runtime_weight: 1.0,
        fock_channels: &["shell_scalar"],
        diagnostic_only_routes: &["paper atom-resolved TB4 constructor"],
        diagnostic_fallback_enabled: false,
    },
    GxtbFixedDensityRuntimeOwner {
        component: GxtbFixedDensityOwnerComponent::Aes,
        energy_producer: "compute_gxtb_aes_energy",
        fock_producer: "add_gxtb_aes_potential_terms",
        normal_runtime_route: "update_scc_potential_for_fock::gxtb_aes",
        runtime_weight: 1.0,
        fock_channels: &["atom_scalar", "dipole", "quadrupole"],
        diagnostic_only_routes: &[],
        diagnostic_fallback_enabled: false,
    },
    GxtbFixedDensityRuntimeOwner {
        component: GxtbFixedDensityOwnerComponent::ReleasedExchange,
        energy_producer: "GxtbMfxOfxDenseFock::energy::released_kfock",
        fock_producer: "GxtbMfxOfxDenseFock::add_fock::released_kfock",
        normal_runtime_route: "ScfRuntime::dense_fock_auto_gxtb",
        runtime_weight: 1.0,
        fock_channels: &["scalar_overlap_response", "dense_kfock_cache"],
        diagnostic_only_routes: &["paper MFX plus OFX owner"],
        diagnostic_fallback_enabled: false,
    },
    GxtbFixedDensityRuntimeOwner {
        component: GxtbFixedDensityOwnerComponent::Spin,
        energy_producer: "GxtbSpinPolarization::energy",
        fock_producer: "GxtbSpinPolarization::add_potential_into",
        normal_runtime_route: "update_scc_potential_for_fock::gxtb_spin_polarization",
        runtime_weight: 1.0,
        fock_channels: &["magnetization_shell_scalar"],
        diagnostic_only_routes: &["direct fixed-density spin constructor"],
        diagnostic_fallback_enabled: false,
    },
];

/// Validate an O8 runtime owner inventory.
pub fn validate_gxtb_fixed_density_runtime_owner_inventory(
    owners: &[GxtbFixedDensityRuntimeOwner],
) -> Result<()> {
    if owners.len() != GxtbFixedDensityOwnerComponent::COUNT {
        return Err(Error::InvalidInput(format!(
            "g-xTB fixed-density runtime owner inventory has {} rows, expected {}",
            owners.len(),
            GxtbFixedDensityOwnerComponent::COUNT
        )));
    }
    let mut seen = [false; GxtbFixedDensityOwnerComponent::COUNT];
    for (position, owner) in owners.iter().enumerate() {
        let index = owner.component.index();
        if std::mem::replace(&mut seen[index], true) {
            return Err(Error::InvalidInput(format!(
                "duplicate g-xTB fixed-density runtime owner row for {:?}",
                owner.component
            )));
        }
        if owner.energy_producer.trim().is_empty()
            || owner.fock_producer.trim().is_empty()
            || owner.normal_runtime_route.trim().is_empty()
        {
            return Err(Error::InvalidInput(format!(
                "unnamed g-xTB fixed-density runtime producer for {:?}",
                owner.component
            )));
        }
        if let Some(previous) = owners[..position].iter().find(|previous| {
            previous.energy_producer == owner.energy_producer
                || previous.fock_producer == owner.fock_producer
        }) {
            return Err(Error::InvalidInput(format!(
                "duplicate g-xTB fixed-density runtime producer between {:?} and {:?}",
                previous.component, owner.component
            )));
        }
        if !owner.runtime_weight.is_finite() || owner.runtime_weight == 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB fixed-density runtime owner {:?} has invalid weight {}",
                owner.component, owner.runtime_weight
            )));
        }
        if owner.fock_channels.is_empty()
            || owner
                .fock_channels
                .iter()
                .any(|channel| channel.trim().is_empty())
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB fixed-density runtime owner {:?} has no named Fock channel",
                owner.component
            )));
        }
        if owner.diagnostic_fallback_enabled {
            return Err(Error::InvalidInput(format!(
                "g-xTB fixed-density runtime owner {:?} enables a diagnostic fallback",
                owner.component
            )));
        }
    }
    if let Some(index) = seen.iter().position(|present| !present) {
        return Err(Error::InvalidInput(format!(
            "missing g-xTB fixed-density runtime owner row {index}"
        )));
    }
    Ok(())
}

/// Return the complete validated O8 fixed-density runtime owner inventory.
pub fn gxtb_fixed_density_runtime_owner_inventory(
) -> Result<&'static [GxtbFixedDensityRuntimeOwner]> {
    validate_gxtb_fixed_density_runtime_owner_inventory(
        &GXTB_FIXED_DENSITY_RUNTIME_OWNER_INVENTORY,
    )?;
    Ok(&GXTB_FIXED_DENSITY_RUNTIME_OWNER_INVENTORY)
}

/// Finite-molecule coordinate-derivative owner in the g-xTB runtime.
///
/// The order is the O11 implementation order. Electronic rows map back to the
/// already validated O8 fixed-density owner inventory; geometry, classical,
/// and final Lagrangian rows are explicit additions rather than anonymous
/// branches in the final gradient routine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbFiniteDerivativeOwnerComponent {
    EeqbcQvszpGeometry,
    AtomicIncrement,
    H0Acp,
    Tb1,
    Tb2,
    Tb3,
    Tb4,
    Aes,
    ReleasedExchange,
    Spin,
    D4SRevPair,
    D4SRevAtm,
    ChargeDependentRepulsion,
    FinalOverlapLagrangian,
}

impl GxtbFiniteDerivativeOwnerComponent {
    pub const COUNT: usize = 14;

    const fn index(self) -> usize {
        match self {
            Self::EeqbcQvszpGeometry => 0,
            Self::AtomicIncrement => 1,
            Self::H0Acp => 2,
            Self::Tb1 => 3,
            Self::Tb2 => 4,
            Self::Tb3 => 5,
            Self::Tb4 => 6,
            Self::Aes => 7,
            Self::ReleasedExchange => 8,
            Self::Spin => 9,
            Self::D4SRevPair => 10,
            Self::D4SRevAtm => 11,
            Self::ChargeDependentRepulsion => 12,
            Self::FinalOverlapLagrangian => 13,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::EeqbcQvszpGeometry => "eeqbc_qvszp_geometry",
            Self::AtomicIncrement => "atomic_increment",
            Self::H0Acp => "h0_acp",
            Self::Tb1 => "tb1",
            Self::Tb2 => "tb2",
            Self::Tb3 => "tb3",
            Self::Tb4 => "tb4",
            Self::Aes => "aes",
            Self::ReleasedExchange => "released_exchange",
            Self::Spin => "spin",
            Self::D4SRevPair => "d4srev_pair",
            Self::D4SRevAtm => "d4srev_atm",
            Self::ChargeDependentRepulsion => "charge_dependent_repulsion",
            Self::FinalOverlapLagrangian => "final_overlap_lagrangian",
        }
    }
}

/// Current O11 closure state for one derivative owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbDerivativeReadiness {
    /// The energy is element/state-label only and has an exact zero Cartesian
    /// derivative in the finite runtime.
    AnalyticZero,
    /// A named route exists, but its owner-panel component central-difference
    /// gate has not yet passed.
    RoutePresentNeedsComponentGate,
    /// The current route is known to omit or use a stale primitive and must be
    /// repaired before its component gate can be accepted.
    KnownIncomplete,
    /// The named owner-panel component gate passed at the O11 tolerance.
    ComponentParityPassed,
}

/// Executable O11 ownership row for one active finite derivative.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbFiniteDerivativeOwner {
    pub component: GxtbFiniteDerivativeOwnerComponent,
    pub fixed_density_owner: Option<GxtbFixedDensityOwnerComponent>,
    pub derivative_producer: &'static str,
    pub normal_runtime_route: &'static str,
    pub component_gate: &'static str,
    pub readiness: GxtbDerivativeReadiness,
    pub open_obligation: &'static str,
    pub active_in_normal_runtime: bool,
}

const GXTB_FINITE_DERIVATIVE_OWNER_INVENTORY: [GxtbFiniteDerivativeOwner;
    GxtbFiniteDerivativeOwnerComponent::COUNT] = [
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::EeqbcQvszpGeometry,
        fixed_density_owner: None,
        derivative_producer: "finalized-potential q-vSZP adjoint + recovered KFOCK overlap correction + EEQBC/CN chain rule",
        normal_runtime_route: "compute_final_derivatives::qvszp_response+cn_chain",
        component_gate: "o11_2_eeqbc_qvszp_geometry_matches_central_difference + o11_6_runtime_qvszp_adjoint_vectors_match_x86_water_writer_sequence",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::AtomicIncrement,
        fixed_density_owner: None,
        derivative_producer: "analytic zero for element-only atomic increment",
        normal_runtime_route: "prepare_classical_prescf::atomic_increment",
        component_gate: "o11_2_atomic_increment_coordinate_derivative_is_exact_zero",
        readiness: GxtbDerivativeReadiness::AnalyticZero,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::H0Acp,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::H0Acp),
        derivative_producer: "gxtb_h0_acp_fixed_density_response + CoreHamiltonian::get_hamiltonian_gradient_into + gxtb_h0_anisotropy_fixed_density_field_response",
        normal_runtime_route: "compute_final_derivatives::acp_then_h0_then_static_anisotropy",
        component_gate: "o11_2_h0_acp_matches_component_central_difference + o11_2_h0_anisotropy_field_writer_matches_central_difference + o11_6_h0_anisotropy_fixed_field_integral_writer_matches_central_difference",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::Tb1,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::Tb1),
        derivative_producer: "GxtbShellTbRuntime::fixed_charge_explicit_gradient::tb1",
        normal_runtime_route: "compute_final_derivatives::gxtb_tb_aes::tb1",
        component_gate: "o11_3_tb_aes_owners_match_component_central_difference::tb1",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::Tb2,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::Tb2),
        derivative_producer: "GxtbShellTbRuntime::fixed_charge_explicit_gradient::tb2",
        normal_runtime_route: "compute_final_derivatives::gxtb_tb_aes::tb2",
        component_gate: "o11_3_tb_aes_owners_match_component_central_difference::tb2",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::Tb3,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::Tb3),
        derivative_producer: "GxtbShellTbRuntime::fixed_charge_explicit_gradient::tb3",
        normal_runtime_route: "compute_final_derivatives::gxtb_tb_aes::tb3",
        component_gate: "o11_3_tb_aes_owners_match_component_central_difference::tb3",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::Tb4,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::Tb4),
        derivative_producer: "GxtbShellTbRuntime::fixed_charge_explicit_gradient::tb4",
        normal_runtime_route: "compute_final_derivatives::gxtb_tb_aes::tb4",
        component_gate: "o11_3_tb_aes_owners_match_component_central_difference::tb4",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::Aes,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::Aes),
        derivative_producer: "GxtbAnisotropicElectrostatics::gradient_sigma_into + dipole_response_scale_energy_adjoint",
        normal_runtime_route: "compute_final_derivatives::gxtb_tb_aes::five_rank_aes",
        component_gate: "o11_3_tb_aes_owners_match_component_central_difference::aes",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::ReleasedExchange,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::ReleasedExchange),
        derivative_producer: "released get_kgrad explicit/overlap destinations + KFOCK shell-potential H0 handoff",
        normal_runtime_route: "compute_final_derivatives::dense_exchange",
        component_gate: "o11_3_released_exchange_matches_component_central_difference",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::Spin,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::Spin),
        derivative_producer: "final-potential Lagrangian spin overlap/Pulay channel",
        normal_runtime_route: "build_h0_derivative_inputs::final_potential",
        component_gate: "o11_3_spin_matches_component_central_difference",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::D4SRevPair,
        fixed_density_owner: None,
        derivative_producer: "D4Dispersion::get_gradient_sigma_into::two_body_pair",
        normal_runtime_route: "compute_final_derivatives::dispersion",
        component_gate: "o11_4_d4srev_pair_matches_component_central_difference",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::D4SRevAtm,
        fixed_density_owner: None,
        derivative_producer: "D4Dispersion::compute_nonsc_gradient_sigma::atm",
        normal_runtime_route: "prepare_classical_prescf::dispersion_gradient",
        component_gate: "o11_4_d4srev_atm_matches_component_central_difference",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::ChargeDependentRepulsion,
        fixed_density_owner: None,
        derivative_producer: "GxtbModel::repulsion_gradient_sigma_from_pre_scf_state_fixed_charges",
        normal_runtime_route: "compute_final_derivatives::route_b_repulsion",
        component_gate: "o11_4_charge_repulsion_matches_component_central_difference",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::FinalOverlapLagrangian,
        fixed_density_owner: None,
        derivative_producer: "CoreHamiltonian::get_hamiltonian_gradient_into::energy_weighted_overlap",
        normal_runtime_route: "compute_final_derivatives::hamiltonian",
        component_gate: "o11_5_final_overlap_lagrangian_matches_central_difference",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
];

const fn expected_fixed_density_owner(
    component: GxtbFiniteDerivativeOwnerComponent,
) -> Option<GxtbFixedDensityOwnerComponent> {
    match component {
        GxtbFiniteDerivativeOwnerComponent::H0Acp => Some(GxtbFixedDensityOwnerComponent::H0Acp),
        GxtbFiniteDerivativeOwnerComponent::Tb1 => Some(GxtbFixedDensityOwnerComponent::Tb1),
        GxtbFiniteDerivativeOwnerComponent::Tb2 => Some(GxtbFixedDensityOwnerComponent::Tb2),
        GxtbFiniteDerivativeOwnerComponent::Tb3 => Some(GxtbFixedDensityOwnerComponent::Tb3),
        GxtbFiniteDerivativeOwnerComponent::Tb4 => Some(GxtbFixedDensityOwnerComponent::Tb4),
        GxtbFiniteDerivativeOwnerComponent::Aes => Some(GxtbFixedDensityOwnerComponent::Aes),
        GxtbFiniteDerivativeOwnerComponent::ReleasedExchange => {
            Some(GxtbFixedDensityOwnerComponent::ReleasedExchange)
        }
        GxtbFiniteDerivativeOwnerComponent::Spin => Some(GxtbFixedDensityOwnerComponent::Spin),
        _ => None,
    }
}

/// Validate O11 inventory coverage and ownership, without claiming numerical
/// derivative parity for rows still marked pending or incomplete.
pub fn validate_gxtb_finite_derivative_owner_inventory(
    owners: &[GxtbFiniteDerivativeOwner],
) -> Result<()> {
    if owners.len() != GxtbFiniteDerivativeOwnerComponent::COUNT {
        return Err(Error::InvalidInput(format!(
            "g-xTB finite derivative inventory has {} rows, expected {}",
            owners.len(),
            GxtbFiniteDerivativeOwnerComponent::COUNT
        )));
    }

    let mut seen = [false; GxtbFiniteDerivativeOwnerComponent::COUNT];
    let mut seen_fixed = [false; GxtbFixedDensityOwnerComponent::COUNT];
    for owner in owners {
        let index = owner.component.index();
        if std::mem::replace(&mut seen[index], true) {
            return Err(Error::InvalidInput(format!(
                "duplicate g-xTB finite derivative owner row for {}",
                owner.component.label()
            )));
        }
        if !owner.active_in_normal_runtime {
            return Err(Error::InvalidInput(format!(
                "inactive g-xTB derivative owner {} appears in the normal-runtime inventory",
                owner.component.label()
            )));
        }
        if owner.derivative_producer.trim().is_empty()
            || owner.normal_runtime_route.trim().is_empty()
            || owner.component_gate.trim().is_empty()
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB derivative owner {} lacks a named producer, route, or component gate",
                owner.component.label()
            )));
        }
        if owner.fixed_density_owner != expected_fixed_density_owner(owner.component) {
            return Err(Error::InvalidInput(format!(
                "g-xTB derivative owner {} maps to the wrong fixed-density owner",
                owner.component.label()
            )));
        }
        if let Some(fixed) = owner.fixed_density_owner {
            let fixed_index = fixed.index();
            if std::mem::replace(&mut seen_fixed[fixed_index], true) {
                return Err(Error::InvalidInput(format!(
                    "duplicate O8-to-O11 derivative mapping for {:?}",
                    fixed
                )));
            }
        }
        match owner.readiness {
            GxtbDerivativeReadiness::AnalyticZero
            | GxtbDerivativeReadiness::ComponentParityPassed
                if !owner.open_obligation.trim().is_empty() =>
            {
                return Err(Error::InvalidInput(format!(
                    "closed g-xTB derivative owner {} still has an open obligation",
                    owner.component.label()
                )));
            }
            GxtbDerivativeReadiness::RoutePresentNeedsComponentGate
            | GxtbDerivativeReadiness::KnownIncomplete
                if owner.open_obligation.trim().is_empty() =>
            {
                return Err(Error::InvalidInput(format!(
                    "open g-xTB derivative owner {} lacks a sharp obligation",
                    owner.component.label()
                )));
            }
            _ => {}
        }
    }

    if let Some(index) = seen.iter().position(|present| !present) {
        return Err(Error::InvalidInput(format!(
            "missing g-xTB finite derivative owner row {index}"
        )));
    }
    if let Some(index) = seen_fixed.iter().position(|present| !present) {
        return Err(Error::InvalidInput(format!(
            "missing O8 fixed-density owner mapping in O11 row {index}"
        )));
    }
    Ok(())
}

/// Require numerical component parity for every active O11 row.
pub fn validate_gxtb_finite_derivative_owner_parity(
    owners: &[GxtbFiniteDerivativeOwner],
) -> Result<()> {
    validate_gxtb_finite_derivative_owner_inventory(owners)?;
    let open: Vec<_> = owners
        .iter()
        .filter(|owner| {
            !matches!(
                owner.readiness,
                GxtbDerivativeReadiness::AnalyticZero
                    | GxtbDerivativeReadiness::ComponentParityPassed
            )
        })
        .map(|owner| owner.component.label())
        .collect();
    if open.is_empty() {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "g-xTB finite derivative parity remains open for: {}",
            open.join(", ")
        )))
    }
}

/// Return the frozen O11 finite derivative owner inventory.
pub fn gxtb_finite_derivative_owner_inventory() -> &'static [GxtbFiniteDerivativeOwner] {
    &GXTB_FINITE_DERIVATIVE_OWNER_INVENTORY
}

pub fn xtb_gxtb_fixed_density_electronic_ledger(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
    accuracy: AccuracySettings,
) -> Result<GxtbFixedDensityElectronicLedger> {
    xtb_gxtb_fixed_density_ledger_impl(mol, calc, wfn, accuracy, false)
}

/// Build the complete normal-runtime fixed-density g-xTB Fock ledger.
///
/// Unlike the electronic-only recovery surface, this explicitly includes the
/// classical atom-potential tail that participates in the released SCF Fock.
/// The choice is an API boundary rather than an environment-selected route.
pub fn xtb_gxtb_fixed_density_full_ledger(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
    accuracy: AccuracySettings,
) -> Result<GxtbFixedDensityElectronicLedger> {
    xtb_gxtb_fixed_density_ledger_impl(mol, calc, wfn, accuracy, true)
}

/// Rebuild every density-derived g-xTB source and evaluate the complete
/// normal-runtime fixed-density Fock for an explicit restricted AO density.
///
/// This is the response-oracle boundary: unlike passing a cloned wavefunction
/// with only `density[0]` changed, it recomputes shell/atom charges and atomic
/// multipoles from the same normal q-vSZP overlap/multipole integrals before
/// invoking the released Fock owners. No SCF macro-iteration or TRAH machinery
/// is entered.
pub fn xtb_gxtb_fixed_density_full_ledger_from_density(
    mol: &Structure,
    calc: &XtbCalculator,
    density: ArrayView2<'_, Real>,
    accuracy: AccuracySettings,
) -> Result<GxtbFixedDensityElectronicLedger> {
    if !calc.h0.is_gxtb() || calc.method != "g-xTB" {
        return Err(Error::UnsupportedProperty(format!(
            "fixed-density g-xTB response requires an exact g-xTB calculator, got {}",
            calc.method
        )));
    }
    let prepared = calc
        .prepared_gxtb_components_for_structure(mol)?
        .ok_or_else(|| {
            Error::InvalidInput(
                "fixed-density g-xTB response requires calculator pre-SCF components for the same structure"
                    .to_string(),
            )
        })?;
    let model = GxtbModel::from_gxtb_tables(mol)?;
    let density_channels = [density.to_owned()];
    let wfn = model.fixed_density_wavefunction_from_density_channels(
        mol,
        &calc.basis,
        &prepared.scf_integrals,
        &density_channels,
    )?;
    xtb_gxtb_fixed_density_full_ledger(mol, calc, &wfn, accuracy)
}

fn xtb_gxtb_fixed_density_ledger_impl(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
    accuracy: AccuracySettings,
    include_classical_dynamic_hooks: bool,
) -> Result<GxtbFixedDensityElectronicLedger> {
    let runtime_owners = gxtb_fixed_density_runtime_owner_inventory()?;
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;
    if !xtb_calc.h0.is_gxtb() {
        return Err(Error::InvalidInput(
            "fixed-density electronic matrices are currently recovered only for g-xTB".to_string(),
        ));
    }
    if !wavefunction_matches_system(wfn, &xtb_calc.basis, mol) {
        return Err(Error::InvalidInput(
            "fixed-density wavefunction does not match calculator basis/system".to_string(),
        ));
    }

    let mut runtime = SinglepointRuntime::default();
    prepare_singlepoint_runtime(&mut runtime, mol, xtb_calc, false, accuracy.integral_cutoff)?;

    let mut coulomb_model = xtb_calc.coulomb.clone();
    if mol.periodic != mctc::io::PeriodicBoundary::None {
        coulomb_model.enable_periodic(mol, 1.0e-6)?;
    }

    // The fixed-density parity matrix is an *electronic* dynamic-Fock boundary.
    // It must reconstruct
    //
    //   F_dynamic = F_shell + F_AES + F_exchange + F_spin
    //
    // and therefore excludes calculator-owned classical atom-potential hooks
    // (charge-dependent repulsion, D4S-rev potential, stabilizers/interactions,
    // and external-field archaeology) unless the recovery switch below is set.
    // Keeping the old full-live source mix available is useful for binary
    // archaeology, but it is not the SI Eq. 15 electronic comparison surface.
    let mut dispersion_cache = std::mem::take(&mut runtime.dispersion_cache);
    let mut interaction_cache = std::mem::take(&mut runtime.interaction_cache);
    {
        let (
            cn,
            _shell_selfenergy,
            multipole,
            third_order,
            geometry_cache,
            mut shell_cache,
            gxtb_aes,
            mut shell_tb_runtime,
            gxtb_spin_polarization,
            gxtb_pre_scf_components,
            gxtb_model,
            mut gxtb_model_cache,
            mut dense_fock,
            gxtb_dispersion,
            _gxtb_dispersion_cache,
        ) = runtime.scf.borrow_parts();

        let geometry = geometry_cache.ok_or_else(|| {
            Error::InvalidInput("fixed-density g-xTB Fock build missing geometry cache".to_string())
        })?;
        let nspin = wfn.nspin.max(1);
        let nao = xtb_calc.basis.nao();
        let mut scratch = ScfScratch::new(mol, &xtb_calc.basis, nao, nspin);

        update_scc_potential_for_fock(
            &xtb_calc.h0,
            wfn,
            mol,
            &xtb_calc.basis,
            Some(&coulomb_model),
            shell_cache.as_deref_mut(),
            None,
            gxtb_spin_polarization,
            gxtb_aes,
            if include_classical_dynamic_hooks {
                gxtb_pre_scf_components
            } else {
                None
            },
            if include_classical_dynamic_hooks {
                gxtb_model
            } else {
                None
            },
            if include_classical_dynamic_hooks {
                gxtb_model_cache.as_deref_mut()
            } else {
                None
            },
            shell_tb_runtime.as_deref_mut(),
            cn,
            third_order,
            multipole,
            if include_classical_dynamic_hooks {
                Some(&xtb_calc.interactions)
            } else {
                None
            },
            include_classical_dynamic_hooks && accuracy.include_stabilizers,
            if include_classical_dynamic_hooks {
                gxtb_dispersion
            } else {
                None
            },
            if include_classical_dynamic_hooks {
                accuracy.external_electric_field
            } else {
                None
            },
            if include_classical_dynamic_hooks {
                Some(&mut dispersion_cache)
            } else {
                None
            },
            if include_classical_dynamic_hooks {
                Some(&mut interaction_cache)
            } else {
                None
            },
            &mut scratch,
        )?;

        let mut fock = if nspin == 2 {
            build_final_fock_matrices_from_scratch_integrals_cached(
                nspin,
                &geometry.h0_matrix,
                &geometry.integrals.overlap,
                &scratch.scc_potential,
                &xtb_calc.basis,
                &geometry.integrals,
                &geometry.sparse_kernel_cache,
            )?
        } else {
            let mut fock = Array2::<Real>::zeros((nao, nao));
            build_restricted_fock_upper_from_scratch_integrals_cached(
                &mut fock,
                &geometry.h0_matrix,
                &geometry.integrals.overlap,
                &scratch.scc_potential,
                &xtb_calc.basis,
                0,
                1.0,
                &geometry.integrals,
                &geometry.sparse_kernel_cache,
            );
            vec![fock]
        };

        let mut fock_before_dense_exchange = fock.clone();
        for matrix in &mut fock_before_dense_exchange {
            mirror_upper_to_lower_local(matrix);
        }

        if let Some(contribution) = dense_fock.as_mut() {
            (*contribution).add_fock(
                DenseFockInput {
                    structure: mol,
                    basis: &xtb_calc.basis,
                    overlap: &geometry.integrals.overlap,
                    density: &wfn.density,
                    nspin,
                    charge_shell_charges: wfn.qsh.first().map(|charges| charges.view()),
                },
                &mut fock[..nspin],
            )?;
        }

        for matrix in &mut fock {
            mirror_upper_to_lower_local(matrix);
        }

        let overlap = geometry.integrals.overlap.clone();
        runtime.dispersion_cache = dispersion_cache;
        runtime.interaction_cache = interaction_cache;
        return Ok(GxtbFixedDensityElectronicLedger {
            runtime_owners,
            one_electron_hamiltonian: (*geometry.h0_matrix).clone(),
            scc_potential: scratch.scc_potential.clone(),
            fock_before_dense_exchange,
            matrices: ElectronicMatrices {
                overlap,
                hamiltonian: Some(fock),
            },
        });
    }
}

fn mirror_upper_to_lower_local(matrix: &mut Array2<Real>) {
    let n = matrix.nrows().min(matrix.ncols());
    for row in 0..n {
        for col in row + 1..n {
            matrix[[col, row]] = matrix[[row, col]];
        }
    }
}

pub(crate) fn xtb_singlepoint_with_runtime(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: AccuracySettings,
    runtime: &mut SinglepointRuntime,
) -> Result<SinglepointResult> {
    let (result, _) = xtb_singlepoint_with_runtime_impl(mol, calc, wfn, accuracy, runtime, None)?;
    Ok(result)
}

fn xtb_singlepoint_with_runtime_impl(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: AccuracySettings,
    runtime: &mut SinglepointRuntime,
    collect_electronic_matrices: Option<bool>,
) -> Result<(SinglepointResult, Option<ElectronicMatrices>)> {
    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_SINGLEPOINT_TIMING").is_some();
    let total_started = collect_timing.then(Instant::now);
    let mut stage_started = collect_timing.then(Instant::now);
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;
    // `tblite_api_structure` canonicalizes coordinates on both construction
    // and geometry update. Mirror that checked-in source boundary here so all
    // g-xTB runtime components see the same periodic image. The returned
    // gradient still maps one-to-one to the caller's atom order because an
    // integer lattice translation has an identity Cartesian derivative.
    let canonical_mol = xtb_calc
        .h0
        .is_gxtb()
        .then(|| mol.central_cell_canonicalized())
        .transpose()?;
    let mol = canonical_mol.as_ref().unwrap_or(mol);
    let target_occupation = reference_electron_occupation(&xtb_calc.h0, &xtb_calc.basis, mol);
    let target_electrons = target_occupation.round().max(0.0) as usize;
    if accuracy.initial_magnetic_moments.is_some() && !xtb_calc.h0.is_gxtb() {
        return Err(Error::InvalidInput(
            "atom-resolved initial magnetic moments are supported only for g-xTB".to_string(),
        ));
    }
    let calculator_unrestricted = calculator_spin_polarized(calc);
    let baseline_spin =
        validate_spin_occupation_runtime(mol, target_electrons, calculator_unrestricted)?;
    let moment_unrestricted = accuracy
        .initial_magnetic_moments
        .as_deref()
        .map(|moments| {
            validate_atom_resolved_initial_magnetic_moments(mol, baseline_spin.nuhf, moments)
        })
        .transpose()?
        .unwrap_or(false);
    let spin = validate_spin_occupation_runtime(
        mol,
        target_electrons,
        calculator_unrestricted || moment_unrestricted,
    )?;

    // 1. Initialize wavefunction if needed.
    let can_reuse_restart = wavefunction_matches_system(wfn, &xtb_calc.basis, mol);
    if !can_reuse_restart {
        *wfn = Wavefunction::new(&xtb_calc.basis, mol)?;
    }
    if can_reuse_restart {
        configure_wavefunction_spin_occupation(wfn, target_occupation, spin);
    }
    if let Some(started) = stage_started.replace(Instant::now()) {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=initialize total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    // 2. Evaluate pre-SCF classical terms (Fortran get_engrad stage).
    prepare_singlepoint_runtime(
        runtime,
        mol,
        xtb_calc,
        accuracy.compute_gradient,
        accuracy.integral_cutoff,
    )?;
    if let Some(started) = stage_started.replace(Instant::now()) {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=prepare_runtime total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    if debug_exit_after_stage("runtime") {
        return Ok((debug_stage_result(), None));
    }
    let classical_energy =
        prepare_classical_prescf(mol, xtb_calc, accuracy.compute_gradient, runtime)?;
    if let Some(started) = stage_started.replace(Instant::now()) {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=classical_prescf total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    if debug_exit_after_stage("classical") {
        return Ok((debug_stage_result(), None));
    }

    // 3. Setup and run SCF (including SC-coupled D4 potential + energy).
    let scf_result = run_scf_with_temperature_annealing(mol, calc, wfn, &accuracy, runtime)?;
    if let Some(started) = stage_started.replace(Instant::now()) {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=scf total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    // 4. Compute total energy
    // Follow Fortran tblite directly: no additional post-SCF atomic shift is applied.
    let scf_energy = scf_result.energy;
    let total_energy = classical_energy + scf_energy;
    let energies = if accuracy.atom_energy_mode == AtomEnergyMode::Atomwise {
        compute_singlepoint_energies_fortran(
            mol,
            xtb_calc,
            wfn,
            wfn.kt,
            scf_result.include_stabilizers,
            runtime,
        )?
    } else {
        Array1::zeros(0)
    };
    if let Some(started) = stage_started.replace(Instant::now()) {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=atomwise_energy total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    // 5. Aggregate interaction-owned solvation reporting data.
    let solvation_summary = summarize_solvation_interactions(mol, xtb_calc, wfn, runtime)?;
    if let Some(started) = stage_started.replace(Instant::now()) {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=solvation_summary total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    // 6. Optionally compute gradient and stress.
    // Fortran path computes these together in post-SCF when both outputs are requested.
    let (gradient, stress) = if accuracy.compute_gradient {
        wfn.ensure_derivative_buffers();
        let derivs = compute_final_derivatives(
            mol,
            calc,
            wfn,
            H0FinalPotentialRef::Scratch(&scf_result.final_potential),
            &accuracy,
            runtime,
            false,
            None,
        )?;
        (Some(derivs.gradient), Some(derivs.sigma))
    } else {
        (None, None)
    };
    if let Some(started) = stage_started.replace(Instant::now()) {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=final_derivatives total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    let result = SinglepointResult {
        energy: total_energy,
        energies,
        classical_energy,
        scf_energy,
        gradient,
        stress,
        converged: scf_result.converged,
        iterations: scf_result.iterations,
        scf_trah_steps: scf_result.trah_steps,
        scf_trah_accepted_steps: scf_result.trah_accepted_steps,
        solvation_energy: solvation_summary.energy,
        solvation_model: solvation_summary.model,
        solvation_energy_elec: solvation_summary.energy_elec,
        solvation_energy_cds: solvation_summary.energy_cds,
        solvation_energy_cm5: solvation_summary.energy_cm5,
        solvation_energy_shift: solvation_summary.energy_shift,
    };
    let electronic_matrices = collect_electronic_matrices
        .map(|include_hamiltonian| {
            take_electronic_matrices(
                runtime,
                &xtb_calc.basis,
                wfn,
                &scf_result.final_potential,
                include_hamiltonian,
            )
        })
        .transpose()?;

    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=finalize_result total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    if let Some(started) = total_started {
        eprintln!(
            "DBG_SINGLEPOINT_TIMING total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    Ok((result, electronic_matrices))
}

fn debug_exit_after_stage(stage: &str) -> bool {
    diagnostic_env_var_os!("TB_DEBUG_EXIT_AFTER_STAGE")
        .map(|value| value == stage)
        .unwrap_or(false)
}

fn debug_stage_result() -> SinglepointResult {
    SinglepointResult {
        energy: 0.0,
        energies: Array1::zeros(0),
        classical_energy: 0.0,
        scf_energy: 0.0,
        gradient: None,
        stress: None,
        converged: false,
        iterations: 0,
        scf_trah_steps: 0,
        scf_trah_accepted_steps: 0,
        solvation_energy: None,
        solvation_model: None,
        solvation_energy_elec: None,
        solvation_energy_cds: None,
        solvation_energy_cm5: None,
        solvation_energy_shift: None,
    }
}

fn take_electronic_matrices(
    runtime: &mut SinglepointRuntime,
    basis: &BasisSet,
    wfn: &Wavefunction,
    final_potential: &ScfPotentialScratch,
    include_hamiltonian: bool,
) -> Result<ElectronicMatrices> {
    let geometry = runtime
        .scf
        .take_geometry_cache()
        .ok_or_else(|| Error::InvalidInput("missing prepared SCF geometry cache".to_string()))?;
    let hamiltonian = if include_hamiltonian {
        Some(build_final_fock_matrices_from_scratch_integrals_cached(
            wfn.nspin,
            &geometry.h0_matrix,
            &geometry.integrals.overlap,
            final_potential,
            basis,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
        )?)
    } else {
        None
    };
    Ok(ElectronicMatrices {
        overlap: geometry.integrals.overlap.clone(),
        hamiltonian,
    })
}

/// SCF result structure
pub struct ScfResult {
    pub converged: bool,
    pub iterations: usize,
    pub energy: Real,
    pub final_potential: ScfPotentialScratch,
    pub include_stabilizers: bool,
    pub trah_steps: usize,
    pub trah_accepted_steps: usize,
}

#[derive(Debug, Clone)]
pub struct ElectronicMatrices {
    pub overlap: Array2<Real>,
    pub hamiltonian: Option<Vec<Array2<Real>>>,
}

/// Single-point result structure
#[derive(Debug, Clone)]
pub struct SinglepointResult {
    pub energy: Real,
    pub energies: Array1<Real>,
    pub classical_energy: Real,
    pub scf_energy: Real,
    pub gradient: Option<ndarray::Array2<Real>>,
    pub stress: Option<ndarray::Array2<Real>>,
    pub converged: bool,
    pub iterations: usize,
    /// Number of TRAH trust-region trial records observed during SCF.
    pub scf_trah_steps: usize,
    /// Number of accepted TRAH trust-region trials observed during SCF.
    pub scf_trah_accepted_steps: usize,
    /// Solvation energy contribution (Hartree)
    pub solvation_energy: Option<Real>,
    /// Solvation model name
    pub solvation_model: Option<String>,
    /// Solvation state (electrostatic contribution)
    pub solvation_energy_elec: Option<Real>,
    /// Solvation state (CDS contribution)
    pub solvation_energy_cds: Option<Real>,
    /// Solvation state (CM5 contribution)
    pub solvation_energy_cm5: Option<Real>,
    /// Solvation state (shift contribution)
    pub solvation_energy_shift: Option<Real>,
}

fn summarize_solvation_interactions(
    mol: &Structure,
    calc: &XtbCalculator,
    wfn: &Wavefunction,
    runtime: &mut SinglepointRuntime,
) -> Result<SolvationSummary> {
    if calc.interactions.is_empty() {
        return Ok(SolvationSummary::default());
    }

    let ctx = Context::default();
    let results = calc
        .interactions
        .get_results(&ctx, mol, &mut runtime.interaction_cache, wfn)?;

    let mut summary = SolvationSummary {
        model: calc.solvation_model_label.clone(),
        ..SolvationSummary::default()
    };
    let mut has_solvation = false;

    for result in results {
        if let Some(value) = result.solvation_energy {
            summary.energy = Some(summary.energy.unwrap_or(0.0) + value);
            has_solvation = true;
        }
        if let Some(value) = result.solvation_energy_elec {
            summary.energy_elec = Some(summary.energy_elec.unwrap_or(0.0) + value);
            has_solvation = true;
        }
        if let Some(value) = result.solvation_energy_cds {
            summary.energy_cds = Some(summary.energy_cds.unwrap_or(0.0) + value);
            has_solvation = true;
        }
        if let Some(value) = result.solvation_energy_cm5 {
            summary.energy_cm5 = Some(summary.energy_cm5.unwrap_or(0.0) + value);
            has_solvation = true;
        }
        if let Some(value) = result.solvation_energy_shift {
            summary.energy_shift = Some(summary.energy_shift.unwrap_or(0.0) + value);
            has_solvation = true;
        }
    }

    if summary.energy.is_none() {
        let total = summary.energy_elec.unwrap_or(0.0)
            + summary.energy_cds.unwrap_or(0.0)
            + summary.energy_cm5.unwrap_or(0.0)
            + summary.energy_shift.unwrap_or(0.0);
        if has_solvation || total.abs() > 0.0 {
            summary.energy = Some(total);
        }
    }

    if !has_solvation && summary.energy.is_none() {
        summary.model = None;
    } else {
        summary.energy_elec.get_or_insert(0.0);
        summary.energy_cds.get_or_insert(0.0);
        summary.energy_cm5.get_or_insert(0.0);
        summary.energy_shift.get_or_insert(0.0);
    }

    Ok(summary)
}

/// Controls whether atom-resolved energy decomposition is evaluated after SCF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomEnergyMode {
    /// Skip the atomwise reporting pass. Scalar energy and derivatives are unchanged.
    Off,
    /// Evaluate atomwise energy decomposition for reporting/parity fixtures.
    Atomwise,
}

/// Default high electronic temperature for staged SCF annealing.
///
/// The value is in Hartree and corresponds to about 1579 K. It is deliberately
/// above the ordinary 300 K Fermi smearing, but still small on the scale of
/// valence-level splittings.
pub const SCF_ANNEAL_DEFAULT_START_TEMPERATURE_AU: Real = 0.005;

/// Default maximum number of SCF cycles for each non-final annealing stage.
pub const SCF_ANNEAL_DEFAULT_STAGE_ITERATIONS: usize = 250;

/// Non-final annealing stages are only electronic warm-starts for the final
/// target-temperature SCF. Stop them once they are stable enough to seed the
/// final physical stage instead of spending iterations on production-level
/// convergence at the wrong electronic temperature.
pub const SCF_ANNEAL_BOOTSTRAP_ENERGY_THRESHOLD: Real = 1.0e-5;

/// Loose density threshold paired with `SCF_ANNEAL_BOOTSTRAP_ENERGY_THRESHOLD`.
///
/// The final stage still uses `AccuracySettings::density_threshold`; this value
/// is only for non-final bootstrap stages that are discarded except for their
/// wavefunction.
pub const SCF_ANNEAL_BOOTSTRAP_DENSITY_THRESHOLD: Real = 1.0e-3;

/// Compact grammar advertised by the CLI for electronic-temperature annealing.
pub const SCF_TEMPERATURE_ANNEAL_SPEC: &str = "auto, fallback, off, START_HA[:STAGES[:STAGE_ITERATIONS]], T1_HA,T2_HA,...,TARGET_HA, or a fallback: prefix";

/// Source of the final SCF electronic temperature.
///
/// Method defaults retain the released zero-temperature g-xTB occupation and
/// the ordinary 300 K GFN2 occupation. Explicit values are honored by both
/// methods, including when they happen to equal another method's default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ElectronicTemperature {
    MethodDefault,
    Explicit(Real),
}

impl Default for ElectronicTemperature {
    fn default() -> Self {
        Self::MethodDefault
    }
}

impl ElectronicTemperature {
    pub fn explicit(value: Real) -> Result<Self> {
        validate_electronic_temperature(value)?;
        Ok(Self::Explicit(value))
    }

    pub fn resolve(self, calculator: &XtbCalculator) -> Result<Real> {
        let value = match self {
            Self::MethodDefault if calculator.h0.is_gxtb() => GXTB_ELECTRONIC_TEMPERATURE_AU,
            Self::MethodDefault => DEFAULT_ELECTRONIC_TEMPERATURE_AU,
            Self::Explicit(value) => value,
        };
        validate_electronic_temperature(value)?;
        Ok(value)
    }
}

fn validate_electronic_temperature(value: Real) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(Error::InvalidInput(format!(
            "electronic temperature must be finite and non-negative, got {value}"
        )));
    }
    Ok(())
}

/// Execution policy for staged electronic-temperature annealing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScfTemperatureAnnealMode {
    /// Always perform non-final annealing stages before the final target-temperature stage.
    Always,
    /// First try the target-temperature SCF. Anneal only if that stage fails
    /// to converge within the requested iteration budget.
    Fallback,
}

/// Staged electronic-temperature annealing settings for SCF warm-starts.
///
/// `stages` is the number of high-temperature non-final stages before the final
/// target-temperature stage. For example, `stages = 1` yields
/// `[start_temperature, target_temperature]`, while `stages = 3` yields two
/// additional geometrically spaced intermediate temperatures before the target.
/// The final stage always uses `AccuracySettings::max_iterations`; only
/// non-final stages are limited by `stage_iterations`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScfTemperatureAnneal {
    /// First elevated electronic temperature in Hartree.
    pub start_temperature: Real,
    /// Number of non-final annealing stages.
    pub stages: usize,
    /// Maximum iterations for every non-final annealing stage.
    pub stage_iterations: usize,
    /// Whether to always anneal or only anneal after target-SCF failure.
    pub mode: ScfTemperatureAnnealMode,
    explicit_schedule: Option<Vec<Real>>,
}

impl ScfTemperatureAnneal {
    /// Conservative default staged anneal.
    pub fn auto() -> Self {
        Self {
            start_temperature: SCF_ANNEAL_DEFAULT_START_TEMPERATURE_AU,
            stages: 1,
            stage_iterations: SCF_ANNEAL_DEFAULT_STAGE_ITERATIONS,
            mode: ScfTemperatureAnnealMode::Always,
            explicit_schedule: None,
        }
    }

    /// Default fallback policy that tries the target SCF before annealing.
    pub fn fallback() -> Self {
        Self {
            mode: ScfTemperatureAnnealMode::Fallback,
            ..Self::auto()
        }
    }

    /// Construct and validate custom annealing settings.
    pub fn new(start_temperature: Real, stages: usize, stage_iterations: usize) -> Result<Self> {
        Self::new_with_mode(
            start_temperature,
            stages,
            stage_iterations,
            ScfTemperatureAnnealMode::Always,
        )
    }

    /// Construct and validate custom annealing settings with an explicit policy.
    pub fn new_with_mode(
        start_temperature: Real,
        stages: usize,
        stage_iterations: usize,
        mode: ScfTemperatureAnnealMode,
    ) -> Result<Self> {
        if !start_temperature.is_finite() || start_temperature <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "temperature anneal start must be a finite positive Hartree value, got {start_temperature}"
            )));
        }
        if stages == 0 {
            return Err(Error::InvalidInput(
                "temperature anneal stages must be at least 1".to_string(),
            ));
        }
        if stage_iterations == 0 {
            return Err(Error::InvalidInput(
                "temperature anneal stage iterations must be at least 1".to_string(),
            ));
        }
        Ok(Self {
            start_temperature,
            stages,
            stage_iterations,
            mode,
            explicit_schedule: None,
        })
    }

    /// Construct an exact temperature sequence in Hartree.
    pub fn explicit(temperatures: Vec<Real>, stage_iterations: usize) -> Result<Self> {
        Self::explicit_with_mode(
            temperatures,
            stage_iterations,
            ScfTemperatureAnnealMode::Always,
        )
    }

    /// Construct an exact temperature sequence with an explicit execution policy.
    pub fn explicit_with_mode(
        temperatures: Vec<Real>,
        stage_iterations: usize,
        mode: ScfTemperatureAnnealMode,
    ) -> Result<Self> {
        if stage_iterations == 0 {
            return Err(Error::InvalidInput(
                "temperature anneal stage iterations must be at least 1".to_string(),
            ));
        }
        if temperatures.len() < 2 {
            return Err(Error::InvalidInput(
                "explicit temperature schedule must contain a bootstrap and final stage"
                    .to_string(),
            ));
        }
        for &temperature in &temperatures {
            if !temperature.is_finite() || temperature < 0.0 {
                return Err(Error::InvalidInput(format!(
                    "explicit temperature schedule entries must be finite and non-negative, got {temperature}"
                )));
            }
        }
        for pair in temperatures.windows(2) {
            if pair[0] <= pair[1] {
                return Err(Error::InvalidInput(format!(
                    "explicit temperature schedule must be strictly decreasing, got {} then {}",
                    pair[0], pair[1]
                )));
            }
        }

        Ok(Self {
            start_temperature: temperatures[0],
            stages: temperatures.len() - 1,
            stage_iterations,
            mode,
            explicit_schedule: Some(temperatures),
        })
    }

    /// Parse an optional CLI-style annealing specification.
    pub fn from_optional_spec(
        spec: Option<&str>,
        target_temperature: Real,
    ) -> Result<Option<Self>> {
        match spec {
            Some(spec) => Self::from_spec(spec, target_temperature),
            None => Ok(None),
        }
    }

    /// Parse a CLI-style annealing specification.
    ///
    /// `off`/`none` return `Ok(None)`, `auto` returns the conservative default,
    /// and explicit specs use Hartree units.
    pub fn from_spec(spec: &str, target_temperature: Real) -> Result<Option<Self>> {
        let spec = spec.trim();
        if spec.is_empty() || spec.eq_ignore_ascii_case("off") || spec.eq_ignore_ascii_case("none")
        {
            return Ok(None);
        }
        let settings = if spec.eq_ignore_ascii_case("auto") {
            Self::auto()
        } else if spec.eq_ignore_ascii_case("fallback") || spec.eq_ignore_ascii_case("adaptive") {
            Self::fallback()
        } else {
            let lower = spec.to_ascii_lowercase();
            let (mode, body) = if lower.starts_with("fallback:") {
                (
                    ScfTemperatureAnnealMode::Fallback,
                    &spec["fallback:".len()..],
                )
            } else if lower.starts_with("adaptive:") {
                (
                    ScfTemperatureAnnealMode::Fallback,
                    &spec["adaptive:".len()..],
                )
            } else {
                (ScfTemperatureAnnealMode::Always, spec)
            };
            if body.contains(',') {
                let temperatures = body
                    .split(',')
                    .map(|field| {
                        let field = field.trim();
                        field.parse::<Real>().map_err(|err| {
                            Error::InvalidInput(format!(
                                "invalid explicit temperature anneal entry '{field}': {err}"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Self::explicit_with_mode(temperatures, SCF_ANNEAL_DEFAULT_STAGE_ITERATIONS, mode)?
            } else {
                let fields: Vec<&str> = body.split(':').collect();
                if fields.is_empty() || fields.len() > 3 || fields[0].trim().is_empty() {
                    return Err(Error::InvalidInput(format!(
                        "invalid temperature anneal specification; use {SCF_TEMPERATURE_ANNEAL_SPEC}"
                    )));
                }
                let start_temperature = fields[0].trim().parse::<Real>().map_err(|err| {
                    Error::InvalidInput(format!(
                        "invalid temperature anneal start '{}': {err}",
                        fields[0]
                    ))
                })?;
                let stages = if fields.len() >= 2 && !fields[1].trim().is_empty() {
                    fields[1].trim().parse::<usize>().map_err(|err| {
                        Error::InvalidInput(format!(
                            "invalid temperature anneal stages '{}': {err}",
                            fields[1]
                        ))
                    })?
                } else {
                    1
                };
                let stage_iterations = if fields.len() >= 3 && !fields[2].trim().is_empty() {
                    fields[2].trim().parse::<usize>().map_err(|err| {
                        Error::InvalidInput(format!(
                            "invalid temperature anneal stage iterations '{}': {err}",
                            fields[2]
                        ))
                    })?
                } else {
                    SCF_ANNEAL_DEFAULT_STAGE_ITERATIONS
                };
                Self::new_with_mode(start_temperature, stages, stage_iterations, mode)?
            }
        };

        settings.validate_for_target(target_temperature)?;
        Ok(Some(settings))
    }

    fn validate_for_target(&self, target_temperature: Real) -> Result<()> {
        if !target_temperature.is_finite() || target_temperature < 0.0 {
            return Err(Error::InvalidInput(format!(
                "final electronic temperature must be finite and non-negative, got {target_temperature}"
            )));
        }
        if self.start_temperature <= target_temperature {
            return Err(Error::InvalidInput(format!(
                "temperature anneal start ({}) must exceed the final electronic temperature ({target_temperature})",
                self.start_temperature
            )));
        }
        if let Some(temperatures) = self.explicit_schedule.as_ref() {
            let final_temperature = temperatures
                .last()
                .copied()
                .expect("explicit schedules are validated as non-empty");
            if final_temperature != target_temperature {
                return Err(Error::InvalidInput(format!(
                    "explicit temperature schedule ends at {final_temperature}, but the final electronic temperature is {target_temperature}"
                )));
            }
        }
        Ok(())
    }

    /// Temperature schedule ending exactly at `target_temperature`.
    pub fn schedule(&self, target_temperature: Real) -> Result<Vec<Real>> {
        self.validate_for_target(target_temperature)?;
        if let Some(temperatures) = self.explicit_schedule.as_ref() {
            return Ok(temperatures.clone());
        }
        let target_floor = if target_temperature > 0.0 {
            target_temperature
        } else {
            1.0e-12
        };
        let ratio = (target_floor / self.start_temperature).powf(1.0 / self.stages as Real);

        let mut temperatures = Vec::with_capacity(self.stages + 1);
        let mut temperature = self.start_temperature;
        for _ in 0..self.stages {
            temperatures.push(temperature);
            temperature *= ratio;
        }
        temperatures.push(target_temperature);
        Ok(temperatures)
    }
}

/// Accuracy settings for single-point calculation
#[derive(Debug, Clone)]
pub struct AccuracySettings {
    /// SCF energy convergence threshold
    pub energy_threshold: Real,
    /// SCF density convergence threshold
    pub density_threshold: Real,
    /// Maximum SCF iterations
    pub max_iterations: usize,
    /// Compute gradient
    pub compute_gradient: bool,
    /// Integral cutoff
    pub integral_cutoff: Real,
    /// Optional explicit SCF initial guess override
    pub initial_guess: Option<InitialGuess>,
    /// Optional atom-resolved physical spin populations for a cold g-xTB guess.
    pub initial_magnetic_moments: Option<Vec<Real>>,
    /// Generalized eigensolver used during SCF.
    pub eigensolver: ScfEigensolver,
    /// Method-default or explicit electronic temperature in Hartree.
    pub electronic_temperature: ElectronicTemperature,
    /// Optional staged electronic-temperature annealing before the final target-temperature SCF.
    pub temperature_anneal: Option<ScfTemperatureAnneal>,
    /// Include SCF-only stabilizer interactions in this SCF run.
    pub include_stabilizers: bool,
    /// Optional override for the xTB SCF mixer damping.
    pub mixer_damping: Option<Real>,
    /// Optional explicit SCF mixer settings. `None` preserves native tblite Broyden defaults.
    pub mixer: Option<MixerSettings>,
    /// Atomwise energy reporting mode.
    pub atom_energy_mode: AtomEnergyMode,
    /// Optional Cartesian electric field in atomic units.
    pub external_electric_field: Option<[Real; 3]>,
    /// Project equivalent disconnected AO-block state variables during SCF.
    ///
    /// Default is `false`; the legacy `TB_SCF_SYMMETRIZE_BLOCKS=1` env opt-in is still honored
    /// by the SCF driver.
    pub symmetrize_blocks: bool,
    /// DIIS acceleration in occupied-virtual orbital-rotation space.
    pub kdiis: ScfKdiisSettings,
    /// WIP automatic switch monitor for trust-region augmented-Hessian SCF.
    ///
    /// This remains disabled by default. The hard-PBC GFN2 policy will not
    /// auto-enable it unless `TB_ENABLE_WIP_TRAH` is set to a truthy value.
    pub auto_trah: ScfAutoTrahSettings,
    /// WIP trust-region augmented-Hessian orbital-rotation SCF controls.
    ///
    /// Direct enablement is treated as an explicit experimental opt-in by the
    /// caller.
    pub trah: ScfTrahSettings,
    /// Optional per-iteration SCF progress callback.
    pub scf_progress: Option<ScfProgressCallback>,
}

impl Default for AccuracySettings {
    fn default() -> Self {
        Self {
            energy_threshold: 1e-6,
            density_threshold: 2e-5,
            max_iterations: 250,
            compute_gradient: false,
            integral_cutoff: 1e-10,
            initial_guess: None,
            initial_magnetic_moments: None,
            eigensolver: ScfEigensolver::default(),
            electronic_temperature: ElectronicTemperature::MethodDefault,
            temperature_anneal: None,
            include_stabilizers: false,
            mixer_damping: None,
            mixer: None,
            atom_energy_mode: AtomEnergyMode::Off,
            external_electric_field: None,
            symmetrize_blocks: false,
            kdiis: ScfKdiisSettings::default(),
            auto_trah: ScfAutoTrahSettings::default(),
            trah: ScfTrahSettings::default(),
            scf_progress: None,
        }
    }
}

/// Run SCF iterations, optionally with staged electronic-temperature annealing.
///
/// The annealing path reuses the wavefunction from each non-final stage as the
/// restart wavefunction for the next stage, while constructing a fresh SCF mixer
/// for each stage. The returned energy and final potential always come from the
/// final target-temperature stage.
fn run_scf_with_temperature_annealing(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: &AccuracySettings,
    runtime: &mut SinglepointRuntime,
) -> Result<ScfResult> {
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;
    let target_temperature = accuracy.electronic_temperature.resolve(xtb_calc)?;
    let Some(anneal) = accuracy.temperature_anneal.as_ref() else {
        return run_scf(mol, calc, wfn, accuracy, runtime);
    };

    let mut total_iterations = 0usize;
    if anneal.mode == ScfTemperatureAnnealMode::Fallback {
        let probe_accuracy = scf_accuracy_for_temperature(
            accuracy,
            target_temperature,
            accuracy.max_iterations,
            accuracy.compute_gradient,
            false,
            false,
        );
        let probe_result = run_scf(mol, calc, wfn, &probe_accuracy, runtime)?;
        if probe_result.converged {
            return Ok(probe_result);
        }
        total_iterations = total_iterations.saturating_add(probe_result.iterations);
    }

    let temperatures = anneal.schedule(target_temperature)?;
    let Some((&target_temperature, stage_temperatures)) = temperatures.split_last() else {
        return Err(Error::InvalidInput(
            "empty temperature anneal schedule".to_string(),
        ));
    };

    for temperature in stage_temperatures.iter().copied() {
        let stage_accuracy = scf_accuracy_for_temperature(
            accuracy,
            temperature,
            anneal.stage_iterations,
            false,
            true,
            true,
        );
        let stage_result = run_scf(mol, calc, wfn, &stage_accuracy, runtime)?;
        total_iterations = total_iterations.saturating_add(stage_result.iterations);
    }

    let final_accuracy = scf_accuracy_for_temperature(
        accuracy,
        target_temperature,
        accuracy.max_iterations,
        accuracy.compute_gradient,
        false,
        false,
    );
    let mut final_result = run_scf(mol, calc, wfn, &final_accuracy, runtime)?;
    final_result.iterations = total_iterations.saturating_add(final_result.iterations);
    Ok(final_result)
}

fn scf_accuracy_for_temperature(
    accuracy: &AccuracySettings,
    electronic_temperature: Real,
    max_iterations: usize,
    compute_gradient: bool,
    bootstrap_stage: bool,
    include_stabilizers: bool,
) -> AccuracySettings {
    let mut stage_accuracy = accuracy.clone();
    stage_accuracy.temperature_anneal = None;
    stage_accuracy.electronic_temperature = ElectronicTemperature::Explicit(electronic_temperature);
    stage_accuracy.max_iterations = max_iterations;
    stage_accuracy.compute_gradient = compute_gradient;
    stage_accuracy.include_stabilizers = include_stabilizers;
    if bootstrap_stage {
        stage_accuracy.energy_threshold = stage_accuracy
            .energy_threshold
            .max(SCF_ANNEAL_BOOTSTRAP_ENERGY_THRESHOLD);
        stage_accuracy.density_threshold = stage_accuracy
            .density_threshold
            .max(SCF_ANNEAL_BOOTSTRAP_DENSITY_THRESHOLD);
    }
    stage_accuracy
}

/// Run SCF iterations
fn run_scf(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: &AccuracySettings,
    runtime: &mut SinglepointRuntime,
) -> Result<ScfResult> {
    use crate::scf::types::ScfSettings;

    // Create SCF settings from accuracy
    // For XtbCalculator, we need to downcast to access xTB-specific setup.
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<crate::xtb::calculator::XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;

    let mut scf_settings = ScfSettings {
        convergence: crate::scf::convergence::ConvergenceCriteria {
            max_iter: accuracy.max_iterations,
            energy: accuracy.energy_threshold,
            density: accuracy.density_threshold,
            diis_error: 1e-3,
        },
        ..ScfSettings::default()
    };
    scf_settings.mixer = accuracy
        .mixer
        .clone()
        .unwrap_or_else(|| MixerSettings::Auto {
            memory: accuracy.max_iterations,
            damping: accuracy.mixer_damping.unwrap_or(xtb_calc.mixer_damping),
        });
    let mut fallback_wfn = Some(std::mem::take(wfn));
    if fallback_wfn
        .as_ref()
        .map(|owned| owned.is_initialized())
        .unwrap_or(false)
    {
        scf_settings.restart_wfn = fallback_wfn.take();
    }
    if let Some(initial_guess) = accuracy.initial_guess.as_ref() {
        scf_settings.initial_guess = initial_guess.clone();
    }
    scf_settings.initial_magnetic_moments = accuracy.initial_magnetic_moments.clone();
    let electronic_temperature = effective_electronic_temperature(xtb_calc, accuracy)?;
    scf_settings.temperature = electronic_temperature;
    scf_settings.eigensolver = accuracy.eigensolver;
    scf_settings.build_xmat = accuracy.compute_gradient;
    scf_settings.collect_info = false;
    scf_settings.external_electric_field = accuracy.external_electric_field;
    scf_settings.symmetrize_blocks = accuracy.symmetrize_blocks;
    scf_settings.include_stabilizers = accuracy.include_stabilizers;
    scf_settings.kdiis = accuracy.kdiis.clone();
    scf_settings.auto_trah = accuracy.auto_trah;
    scf_settings.trah = accuracy.trah;
    apply_hard_pbc_trah_policy(mol, xtb_calc, &mut scf_settings);
    scf_settings.progress_callback = accuracy.scf_progress.clone();
    let mut dispersion_cache = std::mem::take(&mut runtime.dispersion_cache);
    let mut interaction_cache = std::mem::take(&mut runtime.interaction_cache);

    let mut coulomb_model = xtb_calc.coulomb.clone();
    if mol.periodic != mctc::io::PeriodicBoundary::None {
        coulomb_model.enable_periodic(mol, 1.0e-6)?;
    }

    // g-xTB runtime preparation installs the binary-wired D4 object. Reuse the
    // single runtime-owned cache already populated by the classical pre-SCF
    // evaluation instead of retaining the same O(N²) D4 state twice.
    let (scf_dispersion, scf_dispersion_cache) = if xtb_calc.h0.is_gxtb() {
        (None, Some(&mut dispersion_cache))
    } else {
        (
            Some(xtb_calc.dispersion.as_ref()),
            Some(&mut dispersion_cache),
        )
    };
    let moment_spin_polarization = accuracy
        .initial_magnetic_moments
        .as_ref()
        .filter(|moments| moments.iter().any(|moment| moment.abs() > 1.0e-14))
        .map(|_| SpinPolarization::new(mol, &xtb_calc.basis));
    let scf_spin_polarization = xtb_calc
        .spin_polarization
        .as_ref()
        .or(moment_spin_polarization.as_ref());
    let scf_result = run_prepared_coulomb_scf(
        mol,
        &xtb_calc.basis,
        &xtb_calc.h0,
        Some(&coulomb_model),
        scf_spin_polarization,
        &mut scf_settings,
        &mut runtime.scf,
        Some(&xtb_calc.interactions),
        scf_dispersion,
        scf_dispersion_cache,
        Some(&mut interaction_cache),
    );

    runtime.dispersion_cache = dispersion_cache;
    runtime.interaction_cache = interaction_cache;

    match scf_result {
        Ok(scf_result) => {
            let trah_steps = scf_result.info.trah_step_history.len();
            let trah_accepted_steps = scf_result
                .info
                .trah_step_history
                .iter()
                .filter(|record| record.accepted)
                .count();
            *wfn = scf_result.wavefunction;
            wfn.kt = electronic_temperature;
            Ok(ScfResult {
                converged: scf_result.status.is_fully_converged(),
                iterations: scf_result.iterations,
                energy: scf_result.energy,
                final_potential: scf_result.final_potential,
                include_stabilizers: accuracy.include_stabilizers,
                trah_steps,
                trah_accepted_steps,
            })
        }
        Err(err) => {
            if let Some(restored) = scf_settings
                .restart_wfn
                .take()
                .or_else(|| fallback_wfn.take())
            {
                *wfn = restored;
            }
            Err(err)
        }
    }
}

fn effective_electronic_temperature(
    xtb_calc: &XtbCalculator,
    accuracy: &AccuracySettings,
) -> Result<Real> {
    accuracy.electronic_temperature.resolve(xtb_calc)
}

fn apply_hard_pbc_trah_policy(
    mol: &Structure,
    xtb_calc: &XtbCalculator,
    settings: &mut crate::scf::types::ScfSettings,
) {
    if std::env::var_os(TB_DISABLE_HARD_PBC_TRAH_POLICY).is_some() {
        return;
    }
    if !hard_pbc_gfn2_trah_policy_applies(mol, xtb_calc) {
        return;
    }

    let explicitly_requested = settings.auto_trah.enabled || settings.trah.enabled;
    if !explicitly_requested && !wip_trah_policy_enabled() {
        return;
    }

    if !explicitly_requested {
        settings.auto_trah.enabled = true;
        settings.auto_trah.min_iterations = 5;
        settings.auto_trah.interpolation_points = 3;
        settings.auto_trah.trigger_decades = 100.0;
        settings.trah.pseudo_random = true;
    }

    let defaults = ScfTrahSettings::default();
    if (settings.trah.trust_radius - defaults.trust_radius).abs() <= f64::EPSILON {
        settings.trah.trust_radius = 0.10;
    }
    settings.trah.max_reduced_dimension = settings.trah.max_reduced_dimension.max(32);
    settings.trah.nstart = settings.trah.nstart.max(4);
    settings.trah.tol_fac_micro = settings.trah.tol_fac_micro.min(0.05);
    settings.trah.min_tol_micro = settings.trah.min_tol_micro.min(1.0e-6);
}

/// Return whether the WIP TRAH auto-promotion policy may run.
///
/// The current hard-PBC AutoTRAH implementation is kept behind this gate
/// because convergence analysis on Fe3O4, Ce2O3, and MnO2 PBC systems showed
/// false-convergence risk: accepted orbital rotations can be followed by exact
/// zero density and energy deltas without an independent standard-SCF restart
/// remaining at the same state.
fn wip_trah_policy_enabled() -> bool {
    std::env::var(TB_ENABLE_WIP_TRAH)
        .map(|value| {
            let value = value.trim().to_ascii_lowercase();
            !(value.is_empty()
                || value == "0"
                || value == "false"
                || value == "off"
                || value == "no")
        })
        .unwrap_or(false)
}

fn hard_pbc_gfn2_trah_policy_applies(mol: &Structure, xtb_calc: &XtbCalculator) -> bool {
    xtb_calc.h0.is_gfn2()
        && mol.periodic != PeriodicBoundary::None
        && xtb_calc.is_spin_polarized()
        && structure_contains_hard_scf_metal(mol)
}

fn structure_contains_hard_scf_metal(mol: &Structure) -> bool {
    mol.elements
        .iter()
        .any(|element| hard_scf_metal_atomic_number(element.atomic_number() as usize))
}

fn hard_scf_metal_atomic_number(z: usize) -> bool {
    (21..=30).contains(&z)
        || (39..=48).contains(&z)
        || (57..=80).contains(&z)
        || (89..=103).contains(&z)
}

#[derive(Debug, Clone, Copy)]
struct SpinOccupation {
    nspin: usize,
    nuhf: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    nalpha: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    nbeta: usize,
}

fn calculator_spin_polarized(calc: &dyn Calculator) -> bool {
    calc.as_any()
        .downcast_ref::<XtbCalculator>()
        .map(|xtb_calc| xtb_calc.is_spin_polarized())
        .unwrap_or(false)
}

fn validate_spin_occupation_runtime(
    mol: &Structure,
    total_electrons: usize,
    spin_polarized: bool,
) -> Result<SpinOccupation> {
    let requested_unpaired = mol.num_unpaired;

    let nuhf = if requested_unpaired % 2 == total_electrons % 2 {
        requested_unpaired
    } else if requested_unpaired != 0 {
        return Err(Error::InvalidInput(format!(
            "electron/spin parity mismatch: nelectrons={} num_unpaired={} (requires matching nelectrons/num_unpaired parity for alpha/beta split)",
            total_electrons, requested_unpaired
        )));
    } else {
        total_electrons % 2
    };

    let diff = nuhf.min(total_electrons);
    let ntmp = total_electrons - diff;
    let nalpha = ntmp / 2 + diff;
    let nbeta = ntmp / 2;
    let nspin = if spin_polarized { 2 } else { 1 };

    Ok(SpinOccupation {
        nspin,
        nuhf,
        nalpha,
        nbeta,
    })
}

fn configure_wavefunction_spin_occupation(
    wfn: &mut Wavefunction,
    total_electrons: Real,
    spin: SpinOccupation,
) {
    wfn.nuhf = spin.nuhf as f64;
    let raw_spin_channels = spin.nspin.max(2);
    let compatible = wfn.nspin == spin.nspin
        && wfn.density.len() == spin.nspin
        && wfn.coeff.len() == spin.nspin
        && wfn.emo.len() == spin.nspin
        && wfn.focc.len() == raw_spin_channels
        && wfn.qat.len() == spin.nspin
        && wfn.qsh.len() == spin.nspin
        && wfn.dpat.len() == spin.nspin
        && wfn.qpat.len() == spin.nspin
        && wfn.xmat.len() == spin.nspin;
    if compatible {
        wfn.nspin = spin.nspin;
    } else {
        wfn.initialize_occupation(total_electrons.round().max(0.0) as usize, spin.nspin);
    }
    wfn.set_fractional_electron_occupation(total_electrons);
}

fn wavefunction_matches_system(wfn: &Wavefunction, basis: &BasisSet, mol: &Structure) -> bool {
    let nao = basis.nao();
    let nsh = basis.nsh();
    let nat = mol.natoms;
    wfn.is_initialized()
        && wfn.density.first().map(|density| density.nrows()) == Some(nao)
        && wfn.density.first().map(|density| density.ncols()) == Some(nao)
        && wfn.coeff.first().map(|coeff| coeff.nrows()) == Some(nao)
        && wfn.coeff.first().map(|coeff| coeff.ncols()) == Some(nao)
        && wfn.emo.first().map(|emo| emo.len()) == Some(nao)
        && wfn.focc.first().map(|focc| focc.len()) == Some(nao)
        && wfn.qat.first().map(|qat| qat.len()) == Some(nat)
        && wfn.qsh.first().map(|qsh| qsh.len()) == Some(nsh)
        && wfn.dpat.first().map(|dpat| dpat.nrows()) == Some(3)
        && wfn.dpat.first().map(|dpat| dpat.ncols()) == Some(nat)
        && wfn.qpat.first().map(|qpat| qpat.nrows()) == Some(6)
        && wfn.qpat.first().map(|qpat| qpat.ncols()) == Some(nat)
}

#[derive(Debug)]
struct FinalDerivativeResult {
    gradient: Array2<Real>,
    sigma: Array2<Real>,
    periodic_trace: Vec<GxtbPeriodicDerivativeBoundary>,
}

#[derive(Debug)]
struct CoordinationDerivatives {
    dcndr: Array3<Real>,
    dcnd_l: Array3<Real>,
}

struct ClassicalPrescfResult {
    energy: Real,
    energies: Array1<Real>,
    gradient: Option<Array2<Real>>,
    sigma: Option<Array2<Real>>,
}

#[derive(Debug, Default)]
pub(crate) struct FinalDerivativeScratch {
    multipole_input: MultipoleInputScratch,
    gradient: Array2<Real>,
    sigma: Array2<Real>,
    d_edcn: Array1<Real>,
    shell_dadr: Array3<Real>,
    shell_dad_l: Array3<Real>,
    lazy_zero_xmat: Array2<Real>,
    final_potential_vao: Array2<Real>,
}

impl FinalDerivativeScratch {
    fn take_gradient_sigma(&mut self, nat: usize) -> (Array2<Real>, Array2<Real>) {
        let mut gradient = std::mem::take(&mut self.gradient);
        if gradient.dim() != (nat, 3) {
            gradient = Array2::zeros((nat, 3));
        } else {
            gradient.fill(0.0);
        }

        let mut sigma = std::mem::take(&mut self.sigma);
        if sigma.dim() != (3, 3) {
            sigma = Array2::zeros((3, 3));
        } else {
            sigma.fill(0.0);
        }

        (gradient, sigma)
    }

    fn take_d_edcn(&mut self, nat: usize) -> Array1<Real> {
        let mut d_edcn = std::mem::take(&mut self.d_edcn);
        if d_edcn.len() != nat {
            d_edcn = Array1::zeros(nat);
        } else {
            d_edcn.fill(0.0);
        }
        d_edcn
    }

    fn cache_d_edcn(&mut self, d_edcn: &Array1<Real>) {
        if self.d_edcn.len() != d_edcn.len() {
            self.d_edcn = Array1::zeros(d_edcn.len());
        }
        self.d_edcn.assign(d_edcn);
    }

    fn cache_gradient_sigma(&mut self, gradient: &Array2<Real>, sigma: &Array2<Real>) {
        if self.gradient.dim() != gradient.dim() {
            self.gradient = Array2::zeros(gradient.dim());
        }
        self.gradient.assign(gradient);

        if self.sigma.dim() != sigma.dim() {
            self.sigma = Array2::zeros(sigma.dim());
        }
        self.sigma.assign(sigma);
    }

    fn prepare_shell_coulomb_derivs(&mut self, nat: usize, nsh: usize) {
        if self.shell_dadr.dim() != (3, nat, nsh) {
            self.shell_dadr = Array3::zeros((3, nat, nsh));
        } else {
            self.shell_dadr.fill(0.0);
        }
        if self.shell_dad_l.dim() != (3, 3, nsh) {
            self.shell_dad_l = Array3::zeros((3, 3, nsh));
        } else {
            self.shell_dad_l.fill(0.0);
        }
    }
}

#[derive(Debug, Default, Clone)]
struct FinalDerivativeTimingSummary {
    total_time: Duration,
    shell_coulomb_time: Duration,
    multipole_coulomb_time: Duration,
    gxtb_aes_time: Duration,
    dispersion_time: Duration,
    interactions_time: Duration,
    dense_exchange_time: Duration,
    route_b_repulsion_time: Duration,
    interaction_list_time: Duration,
    hamiltonian_time: Duration,
    hamiltonian_context_time: Duration,
    acp_time: Duration,
    fused_h0_time: Duration,
    fixed_field_time: Duration,
    anisotropy_time: Duration,
    tb_writer_time: Duration,
    qvszp_time: Duration,
    cn_chain_time: Duration,
}

impl FinalDerivativeTimingSummary {
    fn from_env() -> Option<Self> {
        diagnostic_env_var_os!("TB_DEBUG_FINAL_DERIV_TIMING").map(|_| Self::default())
    }

    fn emit(&self) {
        eprintln!(
            "DBG_FINAL_DERIV_TIMING total_ms={:.3}",
            1_000.0 * self.total_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=shell_coulomb total_ms={:.3}",
            1_000.0 * self.shell_coulomb_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=multipole_coulomb total_ms={:.3}",
            1_000.0 * self.multipole_coulomb_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=gxtb_aes_explicit total_ms={:.3}",
            1_000.0 * self.gxtb_aes_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=dispersion total_ms={:.3}",
            1_000.0 * self.dispersion_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=interactions total_ms={:.3}",
            1_000.0 * self.interactions_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=hamiltonian total_ms={:.3}",
            1_000.0 * self.hamiltonian_time.as_secs_f64()
        );
        for (name, duration) in [
            ("interactions.dense_exchange", self.dense_exchange_time),
            (
                "interactions.route_b_repulsion",
                self.route_b_repulsion_time,
            ),
            ("interactions.list", self.interaction_list_time),
        ] {
            eprintln!(
                "DBG_FINAL_DERIV_BUCKET name={name} total_ms={:.3}",
                1_000.0 * duration.as_secs_f64()
            );
        }
        for (name, duration) in [
            ("hamiltonian.context", self.hamiltonian_context_time),
            ("hamiltonian.acp", self.acp_time),
            ("hamiltonian.fused_h0", self.fused_h0_time),
            ("hamiltonian.fixed_field", self.fixed_field_time),
            ("hamiltonian.anisotropy", self.anisotropy_time),
            ("hamiltonian.tb_writer", self.tb_writer_time),
            ("hamiltonian.qvszp", self.qvszp_time),
        ] {
            eprintln!(
                "DBG_FINAL_DERIV_BUCKET name={name} total_ms={:.3}",
                1_000.0 * duration.as_secs_f64()
            );
        }
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=cn_chain total_ms={:.3}",
            1_000.0 * self.cn_chain_time.as_secs_f64()
        );
    }
}

pub(crate) struct SinglepointRuntime {
    scf: PreparedSinglepointScfState,
    coord: Option<CoordinationDerivatives>,
    derivative_context: Option<HamiltonianDerivativeContext>,
    hamiltonian_workspace: HamiltonianGradientWorkspace,
    classical_prescf: Option<ClassicalPrescfResult>,
    dispersion_cache: ContainerCache,
    interaction_cache: ContainerCache,
    final_derivative_scratch: FinalDerivativeScratch,
}

impl Default for SinglepointRuntime {
    fn default() -> Self {
        Self {
            scf: PreparedSinglepointScfState::default(),
            coord: None,
            derivative_context: None,
            hamiltonian_workspace: HamiltonianGradientWorkspace::default(),
            classical_prescf: None,
            dispersion_cache: ContainerCache::new(),
            interaction_cache: ContainerCache::new(),
            final_derivative_scratch: FinalDerivativeScratch::default(),
        }
    }
}

#[derive(Debug, Default, Clone)]
struct SolvationSummary {
    model: Option<String>,
    energy: Option<Real>,
    energy_elec: Option<Real>,
    energy_cds: Option<Real>,
    energy_cm5: Option<Real>,
    energy_shift: Option<Real>,
}

#[cfg(test)]
fn zero_final_potential(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
) -> Result<Potential> {
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;
    Ok(Potential::new(
        mol,
        &xtb_calc.basis,
        wfn.nspin.max(1),
        false,
    ))
}

#[cfg(test)]
fn build_singlepoint_runtime(
    mol: &Structure,
    calc: &XtbCalculator,
    compute_derivatives: bool,
    integral_cutoff: Real,
) -> Result<SinglepointRuntime> {
    let mut runtime = SinglepointRuntime::default();
    prepare_singlepoint_runtime(
        &mut runtime,
        mol,
        calc,
        compute_derivatives,
        integral_cutoff,
    )?;
    Ok(runtime)
}

fn prepare_singlepoint_runtime(
    runtime: &mut SinglepointRuntime,
    mol: &Structure,
    calc: &XtbCalculator,
    compute_derivatives: bool,
    _integral_cutoff: Real,
) -> Result<()> {
    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_RUNTIME_TIMING").is_some();
    let total_started = collect_timing.then(Instant::now);
    let mut stage_started = collect_timing.then(Instant::now);
    runtime.scf.set_gxtb_pre_scf_components(None);
    if matches!(calc.method.as_str(), "g-xTB" | "gxtb") {
        let requested = GxtbDerivativeCapability::for_nuclear_derivatives(compute_derivatives);
        let components = if let Some(prepared) =
            calc.prepared_gxtb_components_for_structure_and_capability(mol, requested)?
        {
            prepared
        } else {
            Arc::new(gxtb_runtime_pre_scf_components(mol, requested)?)
        };
        if let Some(started) = stage_started.replace(Instant::now()) {
            eprintln!(
                "DBG_RUNTIME_TIMING name=gxtb_components total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        runtime.scf.set_cn(Some(
            components.state.coordination_numbers().internal().to_vec(),
        ));
        if compute_derivatives {
            components
                .internal_coordination_derivatives
                .as_ref()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "derivative-capable g-xTB runtime is missing its prepared internal-CN derivative bundle"
                            .to_string(),
                    )
                })?;
        }
        // Generic GFN coordination derivatives remain runtime-owned. g-xTB
        // keeps its values and both derivative tensors in the shared prepared
        // component graph so every post-SCF writer borrows the same bundle.
        runtime.coord = None;
        if let Some(started) = stage_started.replace(Instant::now()) {
            eprintln!(
                "DBG_RUNTIME_TIMING name=coordination_derivatives total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        runtime.scf.set_gxtb_pre_scf_components(Some(components));
    } else if compute_derivatives {
        let (cn, coord) = compute_coordination_derivatives(mol, calc).ok_or_else(|| {
            Error::InvalidInput("missing coordination derivative builder".to_string())
        })?;
        runtime.scf.set_cn(Some(cn));
        runtime.coord = Some(coord);
    } else {
        match calc.method.as_str() {
            "GFN2-xTB" => runtime.scf.set_cn(Some(Gfn2NCoord::new(mol).get_cn(mol))),
            "GFN1-xTB" | "IPEA1-xTB" => runtime.scf.set_cn(Some(Gfn1NCoord::new(mol).get_cn(mol))),
            _ => runtime.scf.set_cn(None),
        }
        runtime.coord = None;
    }
    runtime
        .scf
        .prepare(mol, &calc.basis, &calc.h0, &calc.coulomb)?;
    if calc.h0.is_gxtb() {
        runtime
            .scf
            .update_gxtb_dispersion_cache(mol, &mut runtime.dispersion_cache)?;
    }
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_RUNTIME_TIMING name=scf_prepare total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    if let Some(started) = total_started {
        eprintln!(
            "DBG_RUNTIME_TIMING name=total total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    debug_exit_in_runtime_stage("shell_terms");
    debug_exit_in_runtime_stage("shell_cache");
    debug_exit_in_runtime_stage("third_order");
    debug_exit_in_runtime_stage("multipole");
    debug_exit_in_runtime_stage("geometry");
    runtime.derivative_context = None;
    runtime.classical_prescf = None;
    Ok(())
}

fn gxtb_runtime_pre_scf_components(
    mol: &Structure,
    derivative_capability: GxtbDerivativeCapability,
) -> Result<GxtbPreparedPreScfComponents> {
    let model = GxtbModel::from_gxtb_tables(mol)?;
    Ok(model
        .prepare_pre_scf_components_with_gxtb_defaults_for_capability(
            mol,
            mol.total_charge,
            derivative_capability,
        )?
        .into_runtime_compact())
}

fn debug_exit_in_runtime_stage(stage: &str) {
    if diagnostic_env_var_os!("TB_DEBUG_RUNTIME_STAGE").is_none() {
        return;
    }
    eprintln!("DBG_RUNTIME_STAGE stage={stage}");
    if diagnostic_env_var_os!("TB_DEBUG_EXIT_AFTER_RUNTIME_STAGE")
        .map(|value| value == stage)
        .unwrap_or(false)
    {
        std::process::exit(0);
    }
}

fn prepare_classical_prescf(
    mol: &Structure,
    calc: &XtbCalculator,
    compute_derivatives: bool,
    runtime: &mut SinglepointRuntime,
) -> Result<Real> {
    let needs_refresh = runtime
        .classical_prescf
        .as_ref()
        .map(|cached| compute_derivatives && cached.gradient.is_none())
        .unwrap_or(true);
    if needs_refresh {
        let ctx = Context::default();
        if matches!(calc.method.as_str(), "g-xTB" | "gxtb") {
            let components = runtime
                .scf
                .shared_gxtb_pre_scf_components()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB classical pre-SCF energy requires prepared g-xTB components"
                            .to_string(),
                    )
                })?;
            let atomic_increment_energy = components.atomic_increment_energy;
            // Released ownership: pre-SCF classical assembly contains the
            // atomic increment and non-self-consistent ATM term. The
            // current-charge repulsion scalar and matching potential are both
            // owned exactly once by the live SCF assembly.
            let mut total_energies = components.atomic_increment_energies.clone();
            let mut total_grad = compute_derivatives.then(|| Array2::zeros((mol.natoms, 3)));
            let mut total_sigma = compute_derivatives.then(|| Array2::zeros((3, 3)));

            // Every D4 non-SCF entry point owns its geometry-cache refresh.
            // Calling `update` here rebuilt CN derivatives and the complete
            // D4S-rev reference tensor immediately before the selected entry
            // point rebuilt the same state again.
            let (dispersion_energy, dispersion_energies) = if compute_derivatives {
                let (energy, energies, gradient, sigma) = calc
                    .dispersion
                    .get_engrad_nonsc_full_atomwise(&ctx, mol, &mut runtime.dispersion_cache)?;
                debug_assert!((energies.sum() - energy).abs() <= 1.0e-8);
                if let Some(total_grad) = total_grad.as_mut() {
                    *total_grad += &gradient;
                }
                if let Some(total_sigma) = total_sigma.as_mut() {
                    *total_sigma += &sigma;
                }
                (energy, energies)
            } else {
                let (energy, energies) = calc.dispersion.get_engrad_nonsc_atomwise(
                    &ctx,
                    mol,
                    &mut runtime.dispersion_cache,
                )?;
                debug_assert!((energies.sum() - energy).abs() <= 1.0e-8);
                (energy, energies)
            };
            total_energies += &dispersion_energies;

            calc.interactions
                .update(mol, &mut runtime.interaction_cache)?;
            let interaction_energy = calc.interactions.get_engrad_nonsc(
                &ctx,
                mol,
                &mut runtime.interaction_cache,
                total_grad.as_mut(),
                total_sigma.as_mut(),
            )?;
            let interaction_energies = calc.interactions.get_engrad_nonsc_energies(
                &ctx,
                mol,
                &mut runtime.interaction_cache,
            )?;
            debug_assert!((interaction_energies.sum() - interaction_energy).abs() <= 1.0e-8);
            total_energies += &interaction_energies;
            let total_energy = total_energies.sum();

            if diagnostic_env_var!("TB_DEBUG_CLASSICAL").is_ok() {
                eprintln!(
                    "DBG_CLASSICAL_GXTB increment={:.12} d4srev_nonsc={:.12} interactions={:.12} total={:.12}",
                    atomic_increment_energy, dispersion_energy, interaction_energy, total_energy
                );
            }

            runtime.classical_prescf = Some(ClassicalPrescfResult {
                energy: total_energy,
                energies: total_energies,
                gradient: total_grad,
                sigma: total_sigma,
            });
            return Ok(total_energy);
        }

        let (repulsion_energies, repulsion_grad, repulsion_sigma) = if compute_derivatives {
            calc.repulsion.get_engrad_sigma_atomwise(mol)
        } else {
            (
                calc.repulsion.get_potential(mol),
                Array2::zeros((mol.natoms, 3)),
                Array2::zeros((3, 3)),
            )
        };
        let (dispersion_energies, dispersion_grad, dispersion_sigma) = if compute_derivatives {
            let (energy, energies, gradient, sigma) = calc
                .dispersion
                .get_engrad_nonsc_full_atomwise(&ctx, mol, &mut runtime.dispersion_cache)?;
            debug_assert!((energies.sum() - energy).abs() <= 1.0e-8);
            (energies, gradient, sigma)
        } else {
            (
                calc.dispersion.get_engrad_nonsc_energies(
                    &ctx,
                    mol,
                    &mut runtime.dispersion_cache,
                )?,
                Array2::zeros((mol.natoms, 3)),
                Array2::zeros((3, 3)),
            )
        };

        let mut total_energies = &repulsion_energies + &dispersion_energies;
        let mut total_grad = compute_derivatives.then(|| repulsion_grad + &dispersion_grad);
        let mut total_sigma = compute_derivatives.then(|| repulsion_sigma + &dispersion_sigma);

        if let Some(halogen) = &calc.halogen {
            let mut halogen_energies = vec![0.0; mol.natoms];
            if compute_derivatives {
                let mut halogen_grad = Array2::zeros((mol.natoms, 3));
                let mut halogen_sigma = Array2::zeros((3, 3));
                halogen.get_engrad(
                    mol,
                    &mut ContainerCache::new(),
                    &mut halogen_energies,
                    Some(&mut halogen_grad),
                    Some(&mut halogen_sigma),
                );
                if let Some(total_grad) = total_grad.as_mut() {
                    *total_grad += &halogen_grad;
                }
                if let Some(total_sigma) = total_sigma.as_mut() {
                    *total_sigma += &halogen_sigma;
                }
            } else {
                halogen.get_engrad(
                    mol,
                    &mut ContainerCache::new(),
                    &mut halogen_energies,
                    None,
                    None,
                );
            }
            for (atom, value) in halogen_energies.iter().copied().enumerate() {
                total_energies[atom] += value;
            }
        }

        calc.interactions
            .update(mol, &mut runtime.interaction_cache)?;
        let interaction_energy = calc.interactions.get_engrad_nonsc(
            &ctx,
            mol,
            &mut runtime.interaction_cache,
            total_grad.as_mut(),
            total_sigma.as_mut(),
        )?;
        let interaction_energies = calc.interactions.get_engrad_nonsc_energies(
            &ctx,
            mol,
            &mut runtime.interaction_cache,
        )?;
        debug_assert!((interaction_energies.sum() - interaction_energy).abs() <= 1.0e-8);
        total_energies += &interaction_energies;
        let total_energy = total_energies.sum();

        if diagnostic_env_var!("TB_DEBUG_CLASSICAL").is_ok() {
            eprintln!(
                "DBG_CLASSICAL {:.12} {:.12} {:.12} {:.12} {:.12}",
                repulsion_energies.sum(),
                dispersion_energies.sum(),
                total_energy - repulsion_energies.sum() - dispersion_energies.sum(),
                total_energy,
                0.0
            );
        }

        runtime.classical_prescf = Some(ClassicalPrescfResult {
            energy: total_energy,
            energies: total_energies,
            gradient: total_grad,
            sigma: total_sigma,
        });
    }

    runtime
        .classical_prescf
        .as_ref()
        .map(|cached| cached.energy)
        .ok_or_else(|| Error::InvalidInput("missing cached pre-SCF classical result".to_string()))
}

fn ensure_classical_prescf<'a>(
    mol: &Structure,
    calc: &XtbCalculator,
    compute_derivatives: bool,
    runtime: &'a mut SinglepointRuntime,
) -> Result<&'a ClassicalPrescfResult> {
    prepare_classical_prescf(mol, calc, compute_derivatives, runtime)?;
    runtime
        .classical_prescf
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("missing cached pre-SCF classical result".to_string()))
}

fn compute_singlepoint_energies_fortran(
    mol: &Structure,
    calc: &XtbCalculator,
    wfn: &Wavefunction,
    kt: Real,
    include_stabilizers: bool,
    runtime: &mut SinglepointRuntime,
) -> Result<Array1<Real>> {
    let mut energies = runtime
        .classical_prescf
        .as_ref()
        .ok_or_else(|| {
            Error::InvalidInput("missing cached pre-SCF classical atomwise energies".to_string())
        })?
        .energies
        .clone();
    if energies.len() != mol.natoms {
        return Err(Error::InvalidInput(format!(
            "pre-SCF classical energy has {} atom entries, expected {}",
            energies.len(),
            mol.natoms
        )));
    }
    let mut eelec = Array1::zeros(mol.natoms);
    if mol.natoms > 0 {
        eelec.fill(crate::scf::energy::electronic_entropy_correction(wfn, kt) / mol.natoms as Real);
    }

    {
        let (
            _cn,
            _shell_selfenergy,
            multipole,
            third_order,
            geometry,
            shell_cache,
            _gxtb_aes,
            _shell_tb_runtime,
            _gxtb_spin_polarization,
            _gxtb_pre_scf_components,
            _gxtb_model,
            _gxtb_model_cache,
            _dense_fock,
            _gxtb_dispersion,
            _gxtb_dispersion_cache,
        ) = runtime.scf.borrow_parts();
        let geometry = geometry.ok_or_else(|| {
            Error::InvalidInput("missing prepared SCF geometry for per-atom energies".to_string())
        })?;

        accumulate_electronic_h0_energies(&geometry.h0_matrix, &calc.basis, wfn, &mut eelec)?;

        if calc.h0.is_gfn2() {
            let shell_cache = shell_cache.ok_or_else(|| {
                Error::InvalidInput(
                    "missing GFN2 shell Coulomb cache for per-atom energies".to_string(),
                )
            })?;
            accumulate_shell_coulomb_energies(shell_cache.amat(), &calc.basis, wfn, &mut eelec)?;

            let third_order = third_order.ok_or_else(|| {
                Error::InvalidInput(
                    "missing GFN2 third-order interaction for per-atom energies".to_string(),
                )
            })?;
            if let Some(energies) = eelec.as_slice_mut() {
                third_order.energy_slice(wfn, mol, energies);
            } else {
                let mut third_order_energies = eelec.to_vec();
                third_order.energy(wfn, mol, &mut third_order_energies);
                eelec = Array1::from(third_order_energies);
            }

            let multipole = multipole.ok_or_else(|| {
                Error::InvalidInput(
                    "missing GFN2 multipole model for per-atom energies".to_string(),
                )
            })?;
            let mut multipole_input = MultipoleInputScratch::default();
            accumulate_gfn2_multipole_energies(
                multipole,
                wfn,
                mol,
                &mut multipole_input,
                &mut eelec,
            )?;
        }

        if let Some(spin) = calc.spin_polarization.as_ref() {
            let spin_energies = spin.get_energy_atomwise(mol, wfn);
            if spin_energies.len() != eelec.len() {
                return Err(Error::InvalidInput(format!(
                    "spin atomwise energy count {} does not match atom count {}",
                    spin_energies.len(),
                    eelec.len()
                )));
            }
            for (iat, value) in spin_energies.into_iter().enumerate() {
                eelec[iat] += value;
            }
        }
    }

    let ctx = Context::default();
    eelec += &calc
        .dispersion
        .get_energy_energies(&ctx, mol, &mut runtime.dispersion_cache, wfn)?;
    eelec += &calc.interactions.get_energy_energies_for_scf(
        &ctx,
        mol,
        &mut runtime.interaction_cache,
        wfn,
        include_stabilizers,
    )?;

    energies += &eelec;
    Ok(energies)
}

fn accumulate_electronic_h0_energies(
    h0: &Array2<Real>,
    basis: &BasisSet,
    wfn: &Wavefunction,
    energies: &mut Array1<Real>,
) -> Result<()> {
    let nao = basis.nao;
    if h0.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "atomwise H0 matrix has shape {:?}, expected ({nao}, {nao})",
            h0.dim()
        )));
    }
    if basis.ao2at.len() != nao {
        return Err(Error::InvalidInput(format!(
            "AO-to-atom map has length {}, expected {nao}",
            basis.ao2at.len()
        )));
    }
    if let Some(&iat) = basis.ao2at.iter().find(|&&iat| iat >= energies.len()) {
        return Err(Error::InvalidInput(format!(
            "AO-to-atom map contains atom {iat}, but atomwise output has length {}",
            energies.len()
        )));
    }
    for density in &wfn.density {
        if density.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "density matrix has shape {:?}, expected ({nao}, {nao})",
                density.dim()
            )));
        }
        for iao in 0..nao {
            let iat = basis.ao2at[iao];
            for jao in 0..nao {
                energies[iat] += h0[[jao, iao]] * density[[jao, iao]];
            }
        }
    }
    Ok(())
}

fn accumulate_shell_coulomb_energies(
    amat: &Array2<Real>,
    basis: &BasisSet,
    wfn: &Wavefunction,
    energies: &mut Array1<Real>,
) -> Result<()> {
    let qsh = wfn.qsh.first().ok_or_else(|| {
        Error::InvalidInput("GFN2 atomwise energy needs a shell-charge channel".to_string())
    })?;
    let nsh = basis.nsh;
    if qsh.len() != nsh
        || amat.dim() != (nsh, nsh)
        || basis.sh2at.len() != nsh
        || energies.len() != basis.nsh_at.len()
    {
        return Err(Error::InvalidInput(format!(
            "GFN2 atomwise shell energy has inconsistent dimensions: nsh={nsh}, qsh={}, amat={:?}, sh2at={}, atoms={}",
            qsh.len(),
            amat.dim(),
            basis.sh2at.len(),
            energies.len()
        )));
    }
    for ish in 0..nsh {
        let iat = basis.sh2at[ish];
        if iat >= energies.len() {
            return Err(Error::InvalidInput(format!(
                "GFN2 shell {ish} maps to out-of-range atom {iat}"
            )));
        }
        let mut vsh = 0.0;
        for jsh in 0..nsh {
            vsh += amat[[ish, jsh]] * qsh[jsh];
        }
        energies[iat] += 0.5 * qsh[ish] * vsh;
    }
    Ok(())
}

fn accumulate_gfn2_multipole_energies(
    multipole: &crate::coulomb::multipole::Multipole,
    wfn: &Wavefunction,
    mol: &Structure,
    scratch: &mut MultipoleInputScratch,
    energies: &mut Array1<Real>,
) -> Result<()> {
    if energies.len() != mol.natoms {
        return Err(Error::InvalidInput(format!(
            "GFN2 atomwise multipole energy needs {} entries, got {}",
            mol.natoms,
            energies.len()
        )));
    }
    let inputs = scratch.prepare(wfn, mol.natoms, 0)?;

    let values = energies
        .as_slice_mut()
        .expect("atomwise energy storage must be contiguous");
    multipole.accumulate_energy_by_atom(
        inputs.charges.as_ref(),
        inputs.dipoles,
        inputs.quadrupoles_fortran,
        values,
    );
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FinalDerivativeComponentMask {
    classical: bool,
    route_b_repulsion: bool,
    shell_coulomb: bool,
    gxtb_aes: bool,
    dispersion: bool,
    interactions: bool,
    dense_exchange: bool,
    hamiltonian: bool,
    qvszp_response: bool,
    cn_chain: bool,
}

impl FinalDerivativeComponentMask {
    fn all() -> Self {
        Self {
            classical: true,
            route_b_repulsion: true,
            shell_coulomb: true,
            gxtb_aes: true,
            dispersion: true,
            interactions: true,
            dense_exchange: true,
            hamiltonian: true,
            qvszp_response: true,
            cn_chain: true,
        }
    }

    fn is_all(self) -> bool {
        self == Self::all()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbPeriodicDerivativeWriter {
    ClassicalPreScf,
    TbAes,
    D4Pair,
    DenseExchange,
    ChargeDependentRepulsion,
    InteractionList,
    FusedH0,
    QvszpEeqbcResponse,
    H0CnChain,
    PostH0AnisotropyGradient,
}

/// One cumulative normal-runtime periodic derivative boundary.
///
/// The arrays are snapshots after the named writer. Keeping cumulative raw
/// sigma is required because the released 3D exchange writer assigns that
/// target rather than adding to it.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbPeriodicDerivativeBoundary {
    pub writer: GxtbPeriodicDerivativeWriter,
    pub gradient: Array2<Real>,
    pub sigma: Array2<Real>,
    pub h0_dedcn: Array1<Real>,
}

/// Complete cumulative writer ledger returned by fixed-state derivative replay.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbPeriodicDerivativeTrace {
    pub boundaries: Vec<GxtbPeriodicDerivativeBoundary>,
    pub gradient: Array2<Real>,
    pub sigma: Array2<Real>,
}

/// Complete external state required to replay the production periodic
/// derivative ladder without running SCF.
#[derive(Debug, Clone)]
pub struct GxtbPeriodicDerivativeReplayInput {
    pub wavefunction: Wavefunction,
    pub final_potential: Potential,
    /// Exact final-Fock exchange shell source consumed by H0 and q-vSZP.
    ///
    /// Replay has no SCF producer object, so the capsule must inject the
    /// captured value at the same typed handoff used by normal runtime.
    pub exchange_shell_potential_handoff: Array1<Real>,
}

fn validate_gxtb_periodic_derivative_replay_input(
    mol: &Structure,
    calc: &XtbCalculator,
    input: &GxtbPeriodicDerivativeReplayInput,
) -> Result<()> {
    if mol.periodic == PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "g-xTB periodic derivative replay requires a periodic structure".to_string(),
        ));
    }
    if !calc.h0.is_gxtb() {
        return Err(Error::InvalidInput(
            "periodic derivative replay is available only for g-xTB".to_string(),
        ));
    }
    let wfn = &input.wavefunction;
    let nspin = wfn.nspin;
    let nat = mol.natoms;
    let nsh = calc.basis.nsh;
    let nao = calc.basis.nao;
    if !matches!(nspin, 1 | 2) {
        return Err(Error::InvalidInput(format!(
            "periodic derivative capsule spin count must be 1 or 2, got {nspin}"
        )));
    }
    if wfn.density.len() != nspin {
        return Err(Error::InvalidInput(format!(
            "periodic derivative capsule density channel count is {}, expected {nspin}",
            wfn.density.len()
        )));
    }
    if wfn.xmat.len() != nspin {
        return Err(Error::InvalidInput(format!(
            "periodic derivative capsule energy-weighted density channel count is {}, expected {nspin}",
            wfn.xmat.len()
        )));
    }
    for (channel, (density, xmat)) in wfn.density.iter().zip(&wfn.xmat).enumerate() {
        if density.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "periodic derivative capsule density channel {channel} has shape {:?}, expected ({nao}, {nao})",
                density.dim()
            )));
        }
        if xmat.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "periodic derivative capsule energy-weighted density channel {channel} has shape {:?}, expected ({nao}, {nao})",
                xmat.dim()
            )));
        }
        if !density
            .iter()
            .chain(xmat.iter())
            .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "periodic derivative capsule density/X channel {channel} contains non-finite values"
            )));
        }
    }
    let charge_shapes_ok = wfn.qat.first().is_some_and(|values| values.len() == nat)
        && wfn.qsh.first().is_some_and(|values| values.len() == nsh)
        && wfn
            .dpat
            .first()
            .is_some_and(|values| values.dim() == (3, nat))
        && wfn
            .qpat
            .first()
            .is_some_and(|values| values.dim() == (6, nat));
    if !charge_shapes_ok {
        return Err(Error::InvalidInput(format!(
            "periodic derivative capsule charge/multipole shape mismatch for nat={nat}, nsh={nsh}"
        )));
    }
    if !wfn
        .qat
        .iter()
        .flat_map(|values| values.iter())
        .chain(wfn.qsh.iter().flat_map(|values| values.iter()))
        .chain(wfn.dpat.iter().flat_map(|values| values.iter()))
        .chain(wfn.qpat.iter().flat_map(|values| values.iter()))
        .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "periodic derivative capsule charge/multipole channels contain non-finite values"
                .to_string(),
        ));
    }

    let potential = &input.final_potential;
    if potential.nspin != nspin
        || potential.nat != nat
        || potential.nsh != nsh
        || potential.nao != nao
        || potential.vat.dim() != (nat, nspin)
        || potential.vsh.dim() != (nsh, nspin)
        || potential.vao.dim() != (nao, nspin)
        || potential.vdp.dim() != (3, nat, nspin)
        || potential.vqp.dim() != (6, nat, nspin)
    {
        return Err(Error::InvalidInput(format!(
            "periodic derivative capsule finalized potential shape mismatch for nspin={nspin}, nat={nat}, nsh={nsh}, nao={nao}"
        )));
    }
    if !potential
        .vat
        .iter()
        .chain(potential.vsh.iter())
        .chain(potential.vao.iter())
        .chain(potential.vdp.iter())
        .chain(potential.vqp.iter())
        .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "periodic derivative capsule finalized potential contains non-finite values"
                .to_string(),
        ));
    }
    if input.exchange_shell_potential_handoff.len() != nsh {
        return Err(Error::InvalidInput(format!(
            "periodic derivative capsule exchange shell-potential handoff has length {}, expected {nsh}",
            input.exchange_shell_potential_handoff.len()
        )));
    }
    if !input
        .exchange_shell_potential_handoff
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "periodic derivative capsule exchange shell-potential handoff contains non-finite values"
                .to_string(),
        ));
    }
    Ok(())
}

/// Replay the one production periodic g-xTB derivative executor from an
/// explicit accepted wavefunction and finalized potential.
pub fn xtb_gxtb_replay_periodic_derivative_ledger(
    mol: &Structure,
    calc: &XtbCalculator,
    input: &GxtbPeriodicDerivativeReplayInput,
    accuracy: AccuracySettings,
) -> Result<GxtbPeriodicDerivativeTrace> {
    validate_gxtb_periodic_derivative_replay_input(mol, calc, input)?;
    let mut runtime = SinglepointRuntime::default();
    prepare_singlepoint_runtime(&mut runtime, mol, calc, true, accuracy.integral_cutoff)?;
    let result = compute_final_derivatives(
        mol,
        calc,
        &input.wavefunction,
        H0FinalPotentialRef::Owned(&input.final_potential),
        &accuracy,
        &mut runtime,
        true,
        Some(input.exchange_shell_potential_handoff.view()),
    )?;
    Ok(GxtbPeriodicDerivativeTrace {
        boundaries: result.periodic_trace,
        gradient: result.gradient,
        sigma: result.sigma,
    })
}

const GXTB_PERIODIC_DERIVATIVE_WRITER_ORDER: [GxtbPeriodicDerivativeWriter; 10] = [
    GxtbPeriodicDerivativeWriter::ClassicalPreScf,
    GxtbPeriodicDerivativeWriter::TbAes,
    GxtbPeriodicDerivativeWriter::D4Pair,
    GxtbPeriodicDerivativeWriter::DenseExchange,
    GxtbPeriodicDerivativeWriter::ChargeDependentRepulsion,
    GxtbPeriodicDerivativeWriter::InteractionList,
    GxtbPeriodicDerivativeWriter::FusedH0,
    GxtbPeriodicDerivativeWriter::QvszpEeqbcResponse,
    GxtbPeriodicDerivativeWriter::H0CnChain,
    GxtbPeriodicDerivativeWriter::PostH0AnisotropyGradient,
];

#[derive(Debug, Default)]
struct GxtbPeriodicDerivativeWriterLedger {
    writers: Vec<GxtbPeriodicDerivativeWriter>,
    boundaries: Option<Vec<GxtbPeriodicDerivativeBoundary>>,
}

impl GxtbPeriodicDerivativeWriterLedger {
    fn new(capture_boundaries: bool) -> Self {
        Self {
            writers: Vec::new(),
            boundaries: capture_boundaries.then(Vec::new),
        }
    }

    fn record(
        &mut self,
        writer: GxtbPeriodicDerivativeWriter,
        gradient: &Array2<Real>,
        sigma: &Array2<Real>,
        h0_dedcn: &Array1<Real>,
    ) {
        self.writers.push(writer);
        if let Some(boundaries) = self.boundaries.as_mut() {
            boundaries.push(GxtbPeriodicDerivativeBoundary {
                writer,
                gradient: gradient.clone(),
                sigma: sigma.clone(),
                h0_dedcn: h0_dedcn.clone(),
            });
        }
    }

    fn validate(&self) -> Result<()> {
        if self.writers.as_slice() != GXTB_PERIODIC_DERIVATIVE_WRITER_ORDER {
            return Err(Error::InvalidInput(format!(
                "normal periodic g-xTB derivative writer sequence mismatch: actual={:?}, expected={:?}",
                self.writers, GXTB_PERIODIC_DERIVATIVE_WRITER_ORDER
            )));
        }
        Ok(())
    }

    fn into_boundaries(self) -> Vec<GxtbPeriodicDerivativeBoundary> {
        self.boundaries.unwrap_or_default()
    }
}

/// Compute the full post-SCF gradient and stress ladder in tblite order.
fn compute_final_derivatives(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
    final_potential: H0FinalPotentialRef<'_>,
    accuracy: &AccuracySettings,
    runtime: &mut SinglepointRuntime,
    capture_periodic_trace: bool,
    replay_exchange_shell_potential_handoff: Option<ArrayView1<'_, Real>>,
) -> Result<FinalDerivativeResult> {
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;

    let gradient_components = FinalDerivativeComponentMask::all();

    let (mut gradient, mut sigma) = runtime
        .final_derivative_scratch
        .take_gradient_sigma(mol.natoms);
    let mut d_edcn = runtime.final_derivative_scratch.take_d_edcn(mol.natoms);
    let ctx = Context::default();
    let mut gxtb_exchange_overlap_handoff_adjoint = None;
    let mut gxtb_exchange_shell_potential_handoff = None;
    let mut gxtb_finite_tb_aes_response = None;
    let mut gxtb_periodic_writer_ledger =
        GxtbPeriodicDerivativeWriterLedger::new(capture_periodic_trace);
    let mut timing = FinalDerivativeTimingSummary::from_env();
    let total_started = timing.as_ref().map(|_| Instant::now());

    if gradient_components.classical {
        let classical = ensure_classical_prescf(mol, xtb_calc, true, runtime)?;
        if let Some(classical_grad) = classical.gradient.as_ref() {
            gradient += classical_grad;
        }
        if let Some(classical_sigma) = classical.sigma.as_ref() {
            sigma += classical_sigma;
        }
        if xtb_calc.h0.is_gxtb() && mol.periodic != PeriodicBoundary::None {
            gxtb_periodic_writer_ledger.record(
                GxtbPeriodicDerivativeWriter::ClassicalPreScf,
                &gradient,
                &sigma,
                &d_edcn,
            );
        }
    }
    let coord = runtime.coord.as_ref();
    debug_print_gradient_snapshot("repulsion", &gradient);
    debug_print_sigma_snapshot("repulsion", &sigma);
    debug_print_gradient_snapshot("dispersion", &gradient);
    debug_print_sigma_snapshot("dispersion", &sigma);

    debug_print_gradient_snapshot("classical_total", &gradient);
    debug_print_sigma_snapshot("classical_total", &sigma);

    if gradient_components.shell_coulomb && xtb_calc.h0.is_gfn2() && !wfn.qsh.is_empty() {
        let shell_started = timing.as_ref().map(|_| Instant::now());
        runtime
            .final_derivative_scratch
            .prepare_shell_coulomb_derivs(mol.natoms, xtb_calc.basis.nsh);
        let qsh = wfn.qsh.first().ok_or_else(|| {
            Error::InvalidInput(
                "missing shell charge channel for shell Coulomb derivatives".to_string(),
            )
        })?;
        shell_coulomb_gradient_sigma_into_with_cache_and_scratch(
            &xtb_calc.coulomb,
            mol,
            &xtb_calc.basis,
            qsh,
            runtime.scf.shell_cache_mut(),
            &mut runtime.final_derivative_scratch.shell_dadr,
            &mut runtime.final_derivative_scratch.shell_dad_l,
            &mut gradient,
            &mut sigma,
        )?;
        if let (Some(stats), Some(started)) = (timing.as_mut(), shell_started) {
            stats.shell_coulomb_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_shell_coulomb", &gradient);
        debug_print_sigma_snapshot("after_shell_coulomb", &sigma);
        let coord = coord.ok_or_else(|| {
            Error::InvalidInput("missing cached GFN2 coordination derivatives".to_string())
        })?;
        let nat = mol.natoms;
        if nat > 0 {
            let multipole_started = timing.as_ref().map(|_| Instant::now());
            let model = runtime.scf.multipole().ok_or_else(|| {
                Error::InvalidInput("missing cached GFN2 multipole runtime".to_string())
            })?;
            let inputs = runtime
                .final_derivative_scratch
                .multipole_input
                .prepare(wfn, nat, 0)?;
            model.gradient_sigma_into(
                mol,
                inputs.charges.as_ref(),
                inputs.dipoles,
                inputs.quadrupoles_fortran,
                Some(&coord.dcndr),
                Some(&coord.dcnd_l),
                &mut gradient,
                &mut sigma,
            )?;
            if let (Some(stats), Some(started)) = (timing.as_mut(), multipole_started) {
                stats.multipole_coulomb_time += started.elapsed();
            }
            debug_print_gradient_snapshot("after_multipole_coulomb", &gradient);
            debug_print_sigma_snapshot("after_multipole_coulomb", &sigma);
        }
    } else if gradient_components.shell_coulomb && !xtb_calc.h0.is_gxtb() {
        if let Some(charges) = wfn.qat.first() {
            let shell_started = timing.as_ref().map(|_| Instant::now());
            if charges.len() == mol.natoms {
                let coulomb_grad = xtb_calc
                    .coulomb
                    .gradient(charges.as_slice().unwrap_or(&[]), &mol.positions);
                for (iat, g) in coulomb_grad.iter().enumerate().take(mol.natoms) {
                    gradient[[iat, 0]] += g[0];
                    gradient[[iat, 1]] += g[1];
                    gradient[[iat, 2]] += g[2];
                }
                sigma += &xtb_calc
                    .coulomb
                    .calculate_sigma(charges.as_slice().unwrap_or(&[]), &mol.positions);
            }
            if let (Some(stats), Some(started)) = (timing.as_mut(), shell_started) {
                stats.shell_coulomb_time += started.elapsed();
            }
        }
    }
    debug_print_gradient_snapshot("after_coulomb", &gradient);
    debug_print_sigma_snapshot("after_coulomb", &sigma);

    if xtb_calc.h0.is_gxtb() && gradient_components.gxtb_aes {
        let (
            _,
            _,
            _,
            _,
            _,
            _,
            gxtb_aes,
            gxtb_shell_tb_runtime,
            _,
            gxtb_pre_scf_components,
            _,
            _,
            _,
            _,
            _,
        ) = runtime.scf.borrow_parts();
        if let (Some(components), Some(shell_tb), Some(aes)) =
            (gxtb_pre_scf_components, gxtb_shell_tb_runtime, gxtb_aes)
        {
            let aes_started = timing.as_ref().map(|_| Instant::now());
            let atomic_charges = wfn.qat.first().ok_or_else(|| {
                Error::InvalidInput(
                    "normal g-xTB TB/AES derivative route is missing accepted atomic charges"
                        .to_string(),
                )
            })?;
            let shell_charges = wfn.qsh.first().ok_or_else(|| {
                Error::InvalidInput(
                    "normal g-xTB TB/AES derivative route is missing accepted shell charges"
                        .to_string(),
                )
            })?;
            let dipoles = wfn.dpat.first().ok_or_else(|| {
                Error::InvalidInput(
                    "normal g-xTB TB/AES derivative route is missing accepted dipoles".to_string(),
                )
            })?;
            let quadrupoles = wfn.qpat.first().ok_or_else(|| {
                Error::InvalidInput(
                    "normal g-xTB TB/AES derivative route is missing accepted quadrupoles"
                        .to_string(),
                )
            })?;
            let response = gxtb_tb_aes_response_from_live_accepted_moments(
                mol,
                components,
                shell_tb,
                aes,
                atomic_charges,
                shell_charges,
                dipoles,
                quadrupoles,
            )?;
            let mut owners = vec![
                &response.aes_charge_dipole,
                &response.aes_dipole_dipole,
                &response.aes_charge_quadrupole,
                &response.aes_dipole_quadrupole,
                &response.aes_quadrupole_quadrupole,
            ];
            if mol.periodic != PeriodicBoundary::None {
                owners.splice(
                    0..0,
                    [&response.tb1, &response.tb2, &response.tb3, &response.tb4],
                );
            }
            for owner in owners {
                gradient += &owner.gradient;
                sigma += &owner.sigma;
            }
            if mol.periodic == PeriodicBoundary::None {
                gxtb_finite_tb_aes_response = Some(response);
            }
            if let (Some(stats), Some(started)) = (timing.as_mut(), aes_started) {
                stats.gxtb_aes_time += started.elapsed();
            }
            debug_print_gradient_snapshot("after_gxtb_aes_explicit", &gradient);
            debug_print_sigma_snapshot("after_gxtb_aes_explicit", &sigma);
            if mol.periodic != PeriodicBoundary::None {
                gxtb_periodic_writer_ledger.record(
                    GxtbPeriodicDerivativeWriter::TbAes,
                    &gradient,
                    &sigma,
                    &d_edcn,
                );
            }
        }
    }

    if gradient_components.dispersion {
        let dispersion_started = timing.as_ref().map(|_| Instant::now());
        xtb_calc.dispersion.get_gradient_sigma_into(
            &ctx,
            mol,
            &mut runtime.dispersion_cache,
            wfn,
            &mut gradient,
            &mut sigma,
        )?;
        if let (Some(stats), Some(started)) = (timing.as_mut(), dispersion_started) {
            stats.dispersion_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_dispersion", &gradient);
        debug_print_sigma_snapshot("after_dispersion", &sigma);
        if xtb_calc.h0.is_gxtb() && mol.periodic != PeriodicBoundary::None {
            gxtb_periodic_writer_ledger.record(
                GxtbPeriodicDerivativeWriter::D4Pair,
                &gradient,
                &sigma,
                &d_edcn,
            );
        }
    }

    if xtb_calc.h0.is_gxtb() && gradient_components.dense_exchange {
        let dense_exchange_started = timing.as_ref().map(|_| Instant::now());
        let (_, _, _, _, _, _, _, _, _, components, _, _, dense_fock, _, _) =
            runtime.scf.borrow_parts();
        if let Some(components) = components {
            let charge_shell_charges = wfn.qsh.first().ok_or_else(|| {
                Error::InvalidInput(
                    "normal g-xTB derivative runtime is missing accepted charge-channel qsh"
                        .to_string(),
                )
            })?;
            let dense_fock = dense_fock.ok_or_else(|| {
                Error::InvalidInput(
                    "normal g-xTB derivative runtime is missing its live dense-exchange owner"
                        .to_string(),
                )
            })?;
            let live_exchange = dense_fock
                .as_any_mut()
                .downcast_mut::<GxtbMfxOfxDenseFock>()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "normal g-xTB derivative runtime dense-exchange owner has the wrong type"
                            .to_string(),
                    )
                })?;
            let exchange = gxtb_released_exchange_runtime_derivative_split_with_shell_charges(
                mol,
                components,
                live_exchange,
                &wfn.density,
                charge_shell_charges,
            )?;
            if mol.periodic == PeriodicBoundary::None {
                // The released finite `get_kgrad` direct destination owns
                // only gamma/Mulliken and BO response. Its overlap destination
                // is the AO adjoint seeded into wdensity and consumed once by
                // the downstream H0/Pulay traversal below.
                gradient += &exchange.explicit_mulliken_bocorr.gradient;
                sigma += &exchange.explicit_mulliken_bocorr.sigma;
            } else {
                apply_gxtb_released_periodic_exchange_3d_sigma_assignment(&gradient, &mut sigma)?;
            }
            gxtb_exchange_overlap_handoff_adjoint = Some(exchange.overlap_handoff_adjoint);
            // The released H0/q-vSZP derivative writers consume the shell
            // source committed by the final Fock-producing call.  Rebuilding
            // it from the accepted post-solve density is a different state.
            // Normal runtime therefore requires the dense-Fock owner's cache;
            // fixed-state replay injects the captured value explicitly.
            let shell_potential_handoff = if let Some(handoff) =
                replay_exchange_shell_potential_handoff
            {
                handoff.to_owned()
            } else {
                live_exchange
                    .last_shell_potential_handoff()
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "normal g-xTB derivative runtime is missing the final-Fock exchange shell-potential handoff"
                                .to_string(),
                        )
                    })?
                    .to_owned()
            };
            gxtb_exchange_shell_potential_handoff = Some(shell_potential_handoff);
            if mol.periodic != PeriodicBoundary::None {
                gxtb_periodic_writer_ledger.record(
                    GxtbPeriodicDerivativeWriter::DenseExchange,
                    &gradient,
                    &sigma,
                    &d_edcn,
                );
            }
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), dense_exchange_started) {
            stats.interactions_time += started.elapsed();
            stats.dense_exchange_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_dense_exchange", &gradient);
        debug_print_sigma_snapshot("after_dense_exchange", &sigma);
    }

    if xtb_calc.h0.is_gxtb() && gradient_components.route_b_repulsion {
        let route_b_started = timing.as_ref().map(|_| Instant::now());
        let (_, _, _, _, _, _, _, _, _, gxtb_pre_scf_components, gxtb_model, gxtb_cache, _, _, _) =
            runtime.scf.borrow_parts();
        if let (Some(components), Some(model), Some(cache), Some(charges)) = (
            gxtb_pre_scf_components,
            gxtb_model,
            gxtb_cache,
            wfn.qat.first().and_then(|qat| qat.as_slice()),
        ) {
            let internal_coordination = components
                .internal_coordination_derivatives
                .as_ref()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB repulsion response is missing the prepared internal-CN derivative bundle"
                            .to_string(),
                    )
                })?;
            let route_b_energy = model.repulsion_gradient_sigma_from_pre_scf_state_fixed_charges(
                &components.state,
                internal_coordination.cartesian_derivatives(),
                internal_coordination.lattice_derivatives(),
                charges,
                cache,
                &mut gradient,
                &mut sigma,
            )?;
            if diagnostic_env_var_os!("TB_DEBUG_GRADIENT").is_some() {
                eprintln!(
                    "DBG_GXTB_REPULSION_ROUTE_B_FIXED_CHARGE_GRAD energy={route_b_energy:.16e}"
                );
            }
            if mol.periodic != PeriodicBoundary::None {
                gxtb_periodic_writer_ledger.record(
                    GxtbPeriodicDerivativeWriter::ChargeDependentRepulsion,
                    &gradient,
                    &sigma,
                    &d_edcn,
                );
            }
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), route_b_started) {
            stats.interactions_time += started.elapsed();
            stats.route_b_repulsion_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_gxtb_repulsion_route_b", &gradient);
        debug_print_sigma_snapshot("after_gxtb_repulsion_route_b", &sigma);
    }

    // Released g-xTB writer order is D4 -> exchange -> interaction list.  The
    // order is numerically observable in 3D because the exchange worker
    // assigns raw sigma before the repulsion writer adds its contribution.
    if gradient_components.interactions {
        let interactions_started = timing.as_ref().map(|_| Instant::now());
        xtb_calc.interactions.get_gradient_for_scf(
            &ctx,
            mol,
            &mut runtime.interaction_cache,
            wfn,
            &mut gradient,
            &mut sigma,
            accuracy.include_stabilizers,
        )?;
        if let (Some(stats), Some(started)) = (timing.as_mut(), interactions_started) {
            stats.interactions_time += started.elapsed();
            stats.interaction_list_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_interactions", &gradient);
        debug_print_sigma_snapshot("after_interactions", &sigma);
        if xtb_calc.h0.is_gxtb() && mol.periodic != PeriodicBoundary::None {
            gxtb_periodic_writer_ledger.record(
                GxtbPeriodicDerivativeWriter::InteractionList,
                &gradient,
                &sigma,
                &d_edcn,
            );
        }
    }

    let has_proper_wfn = wfn
        .density
        .iter()
        .any(|d| d.iter().any(|&x| x.abs() > 1e-10))
        || wfn.xmat.iter().any(|x| x.iter().any(|&v| v.abs() > 1e-10));

    let needs_h0_derivative_ladder = has_proper_wfn
        && (gradient_components.hamiltonian
            || gradient_components.qvszp_response
            || gradient_components.cn_chain);

    if needs_h0_derivative_ladder {
        // Finite ACP Cartesian motion and q-vSZP coefficient response consume
        // the same final charge density, projector source, and AO--auxiliary
        // primitive recurrence.  Keep their fused handoff alive until the
        // released coefficient callback below consumes it.
        let mut prepared_finite_acp_basis_response = None;
        let mut prepared_finite_normal_derivative_cgtos = None;
        let mut prepared_h0_derivative_cgtos = None;
        let mut prepared_h0_qeff_adjoint = None;
        let hamiltonian_started = timing.as_ref().map(|_| Instant::now());
        let h0_inputs = build_h0_derivative_inputs(
            &xtb_calc.basis,
            wfn,
            final_potential,
            &mut runtime.final_derivative_scratch,
        );
        let mut adjusted_h0_vsh = None;
        let mut adjusted_h0_vao = None;
        if let Some(shell_handoff) = gxtb_exchange_shell_potential_handoff.as_ref() {
            if shell_handoff.len() != xtb_calc.basis.nsh {
                return Err(Error::InvalidInput(format!(
                    "g-xTB H0 exchange shell-potential handoff has length {}, expected {}",
                    shell_handoff.len(),
                    xtb_calc.basis.nsh
                )));
            }
            let mut vsh = h0_inputs.potential.vsh.to_owned();
            let mut vao = h0_inputs.potential.vao.to_owned();
            for ish in 0..xtb_calc.basis.nsh {
                vsh[[ish, 0]] += shell_handoff[ish];
                let first_ao = xtb_calc.basis.iao_sh[ish];
                let shell_nao = xtb_calc.basis.nao_sh[ish];
                for local_ao in 0..shell_nao {
                    vao[[first_ao + local_ao, 0]] += shell_handoff[ish];
                }
            }
            adjusted_h0_vsh = Some(vsh);
            adjusted_h0_vao = Some(vao);
        }
        let h0_potential = FinalizedScfPotential {
            nspin: h0_inputs.potential.nspin,
            nat: h0_inputs.potential.nat,
            nsh: h0_inputs.potential.nsh,
            nao: h0_inputs.potential.nao,
            vat: h0_inputs.potential.vat,
            vsh: adjusted_h0_vsh.as_ref().unwrap_or(h0_inputs.potential.vsh),
            vao: adjusted_h0_vao.as_ref().unwrap_or(h0_inputs.potential.vao),
            vdp: h0_inputs.potential.vdp,
            vqp: h0_inputs.potential.vqp,
        };
        // The released H0 argument-9 static anisotropy field is another
        // atom-local dipole potential.  Its Cartesian integral response is
        // exactly linear in the same multipole-gradient recurrence as `vdp`;
        // the non-vacuous water test above pins that adding the field here is
        // identical to the former second full AO-pair traversal.  Keep the
        // unmodified potential for the q-vSZP callback, which owns its own
        // explicitly recovered coefficient-space field term.
        let adjusted_h0_vdp = if xtb_calc.h0.is_gxtb() && gradient_components.hamiltonian {
            let field = gxtb_h0_binary_anisotropy_field(mol)?;
            let mut vdp = h0_potential.vdp.to_owned();
            for atom in 0..mol.natoms {
                for dir in 0..3 {
                    vdp[[dir, atom, 0]] += field[[atom, dir]];
                }
            }
            Some(vdp)
        } else {
            None
        };
        let fused_h0_potential = FinalizedScfPotential {
            nspin: h0_potential.nspin,
            nat: h0_potential.nat,
            nsh: h0_potential.nsh,
            nao: h0_potential.nao,
            vat: h0_potential.vat,
            vsh: h0_potential.vsh,
            vao: h0_potential.vao,
            vdp: adjusted_h0_vdp.as_ref().unwrap_or(h0_potential.vdp),
            vqp: h0_potential.vqp,
        };
        debug_print_h0_density_inputs_if_requested(&h0_inputs.spin_inputs, &h0_inputs.potential);
        let mut gxtb_h0_effective_charges = None;
        let gxtb_h0_derivative_basis = if xtb_calc.h0.is_gxtb() {
            let (_, _, _, _, _, _, _, _, _, components, _, _, _, _, _) = runtime.scf.borrow_parts();
            let components = components.as_ref().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB H0 derivative is missing its prepared dual-basis state".to_string(),
                )
            })?;
            gxtb_h0_effective_charges =
                Some(components.state.h0_qvszp_effective_charges().to_vec());
            Some(components.h0_basis.clone())
        } else {
            None
        };
        let context_started = timing.as_ref().map(|_| Instant::now());
        if runtime.derivative_context.is_none() {
            let derivative_basis = gxtb_h0_derivative_basis.as_ref().unwrap_or(&xtb_calc.basis);
            runtime.derivative_context = Some(build_hamiltonian_derivative_context(
                mol,
                derivative_basis,
                accuracy.integral_cutoff,
            )?);
        }
        let deriv_context = runtime
            .derivative_context
            .as_ref()
            .expect("Hamiltonian derivative context must be initialized");
        // g-xTB traverses the descriptor-adapted H0 basis. The ordinary-basis
        // context was previously built first and never consumed, followed by a
        // second full context build for this actual traversal.
        let gxtb_h0_derivative_context = xtb_calc.h0.is_gxtb().then_some(deriv_context);
        if let (Some(stats), Some(started)) = (timing.as_mut(), context_started) {
            stats.hamiltonian_context_time += started.elapsed();
        }
        // The released exchange writer seeds the wdensity destination before
        // the orbital energy-weighted density is formed. Both the H0 writer
        // and its q-vSZP coefficient callbacks consume that same adjusted X;
        // using the orbital-only X in the callback replay breaks ownership
        // even when the H0 Cartesian writer itself is exact.
        let h0_spin_inputs = if let Some(adjoint) = gxtb_exchange_overlap_handoff_adjoint.as_ref() {
            HamiltonianSpinInputs {
                charge_density: h0_inputs.spin_inputs.charge_density,
                magnet_density: h0_inputs.spin_inputs.magnet_density,
                charge_xmat: h0_inputs.spin_inputs.charge_xmat.plus(adjoint),
            }
        } else {
            h0_inputs.spin_inputs
        };

        if gradient_components.hamiltonian {
            if xtb_calc.h0.is_gxtb() {
                let (_, _, _, _, _, _, _, _, _, gxtb_pre_scf_components, _, _, _, _, _) =
                    runtime.scf.borrow_parts();
                let components = gxtb_pre_scf_components.as_ref().ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB ACP derivative owner is missing its prepared pre-SCF state"
                            .to_string(),
                    )
                })?;
                // The released 3D H0 call receives an anisotropy descriptor,
                // but the NaCl mutation capture proves it is inactive: zeroing
                // that argument leaves the complete writer unchanged.  The
                // finite static-field response therefore remains a finite-only
                // owner; the periodic fixed-field integral is already fused
                // into `get_gxtb_hamiltonian_gradient_into_dual_basis` above.
                if mol.periodic == PeriodicBoundary::None {
                    let acp_started = timing.as_ref().map(|_| Instant::now());
                    let charge_density =
                        grad_stage("acp.borrow_or_materialize_charge_density", || {
                            borrow_or_materialize_hamiltonian_matrix_input(
                                h0_spin_inputs.charge_density,
                            )
                        });
                    let internal_coordination = components
                        .internal_coordination_derivatives
                        .as_ref()
                        .ok_or_else(|| {
                            Error::InvalidInput(
                                "g-xTB ACP response is missing the prepared internal-CN derivative bundle"
                                    .to_string(),
                            )
                        })?;
                    let acp = if gradient_components.qvszp_response {
                        let normal_derivative_cgtos = grad_stage("acp.qvszp_cgtos", || {
                            qvszp_descriptor_derivative_cgtos(
                                mol,
                                components.state.qvszp_effective_charges(),
                                false,
                            )
                        })?;
                        let (acp, basis_response) = grad_stage("acp.fused_response", || {
                            gxtb_acp_fixed_density_and_qvszp_basis_response_from_charge_density(
                                mol,
                                components,
                                charge_density.view(),
                                internal_coordination.cartesian_derivatives(),
                                &normal_derivative_cgtos,
                            )
                        })?;
                        prepared_finite_acp_basis_response = Some(basis_response);
                        prepared_finite_normal_derivative_cgtos = Some(normal_derivative_cgtos);
                        acp
                    } else {
                        gxtb_acp_fixed_density_response_from_charge_density(
                            mol,
                            components,
                            charge_density.view(),
                            internal_coordination.cartesian_derivatives(),
                        )?
                    };
                    gradient += &acp.auxiliary_overlap.gradient;
                    gradient += &acp.cn_coefficient.gradient;
                    sigma += &acp.auxiliary_overlap.sigma;
                    sigma += &acp.cn_coefficient.sigma;
                    if let (Some(stats), Some(started)) = (timing.as_mut(), acp_started) {
                        stats.acp_time += started.elapsed();
                    }
                } else {
                    // The released periodic ACP producer is the recovered
                    // Binary3dStubZero forward owner. Its fixed-density
                    // derivative is therefore the same exact zero; do not run
                    // the finite auxiliary-projector or CN response here.
                    debug_assert_eq!(
                        crate::xtb::acp::GxtbPbcAcpContraction::binary_for_structure(mol),
                        crate::xtb::acp::GxtbPbcAcpContraction::Binary3dStubZero
                    );
                }
                debug_print_gradient_snapshot("after_acp", &gradient);
                debug_print_sigma_snapshot("after_acp", &sigma);
            }
            let shell_selfenergy = runtime.scf.shell_selfenergy().ok_or_else(|| {
                Error::InvalidInput("missing cached shell selfenergy runtime".to_string())
            })?;
            let dsedcn = runtime.scf.dsedcn().ok_or_else(|| {
                Error::InvalidInput(
                    "missing cached shell selfenergy derivative runtime".to_string(),
                )
            })?;
            if xtb_calc.h0.is_gxtb() {
                let h0_basis = gxtb_h0_derivative_basis.as_ref().expect("g-xTB H0 basis");
                if h0_basis.nao != xtb_calc.basis.nao || h0_basis.nsh != xtb_calc.basis.nsh {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB H0 derivative dual bases must share AO/shell dimensions, normal=({},{}) h0=({},{})",
                        xtb_calc.basis.nao, xtb_calc.basis.nsh, h0_basis.nao, h0_basis.nsh
                    )));
                }
                if gradient_components.qvszp_response {
                    prepared_h0_derivative_cgtos = Some(qvszp_descriptor_derivative_cgtos(
                        mol,
                        gxtb_h0_effective_charges.as_deref().ok_or_else(|| {
                            Error::InvalidInput(
                                "g-xTB fused H0 q-vSZP response is missing its effective charges"
                                    .to_string(),
                            )
                        })?,
                        true,
                    )?);
                    prepared_h0_qeff_adjoint = Some(Array1::zeros(mol.natoms));
                }
                let fused_h0_started = timing.as_ref().map(|_| Instant::now());
                if let (Some(derivative_cgtos), Some(adjoint)) = (
                    prepared_h0_derivative_cgtos.as_deref(),
                    prepared_h0_qeff_adjoint.as_mut(),
                ) {
                    xtb_calc
                        .h0
                        .get_gxtb_hamiltonian_gradient_and_qvszp_adjoint_into_dual_basis(
                            mol,
                            gxtb_h0_derivative_context.expect("g-xTB H0 derivative context"),
                            h0_basis,
                            &xtb_calc.basis,
                            &h0_spin_inputs,
                            &fused_h0_potential,
                            shell_selfenergy,
                            dsedcn,
                            derivative_cgtos,
                            adjoint,
                            &mut d_edcn,
                            &mut gradient,
                            &mut sigma,
                            &mut runtime.hamiltonian_workspace,
                        )?;
                } else {
                    xtb_calc.h0.get_gxtb_hamiltonian_gradient_into_dual_basis(
                        mol,
                        gxtb_h0_derivative_context.expect("g-xTB H0 derivative context"),
                        h0_basis,
                        &xtb_calc.basis,
                        &h0_spin_inputs,
                        &fused_h0_potential,
                        shell_selfenergy,
                        dsedcn,
                        &mut d_edcn,
                        &mut gradient,
                        &mut sigma,
                        &mut runtime.hamiltonian_workspace,
                    )?;
                }
                if let (Some(stats), Some(started)) = (timing.as_mut(), fused_h0_started) {
                    stats.fused_h0_time += started.elapsed();
                }
            } else {
                xtb_calc.h0.get_hamiltonian_gradient_into(
                    mol,
                    deriv_context,
                    &xtb_calc.basis,
                    &h0_spin_inputs,
                    &h0_potential,
                    shell_selfenergy,
                    dsedcn,
                    &mut d_edcn,
                    &mut gradient,
                    &mut sigma,
                    &mut runtime.hamiltonian_workspace,
                )?;
            }
            // The fixed-field AO-integral owner is already present in the
            // fused `vdp` above.  The separate public replay remains the
            // diagnostic oracle for its released call boundary.
            debug_print_gradient_snapshot("after_h0_final_potential", &gradient);
            debug_print_sigma_snapshot("after_h0_final_potential", &sigma);
            if xtb_calc.h0.is_gxtb() {
                let (_, _, _, _, _, _, _, _, _, gxtb_pre_scf_components, _, _, _, _, _) =
                    runtime.scf.borrow_parts();
                let components = gxtb_pre_scf_components.as_ref().ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB anisotropy derivative owner is missing its prepared pre-SCF state"
                            .to_string(),
                    )
                })?;
                if mol.periodic == PeriodicBoundary::None {
                    let anisotropy_started = timing.as_ref().map(|_| Instant::now());
                    let anisotropy = gxtb_h0_anisotropy_fixed_density_field_response(
                        mol,
                        components,
                        &wfn.density,
                    )?;
                    gradient += &anisotropy.gradient;
                    sigma += &anisotropy.sigma;
                    if let (Some(stats), Some(started)) = (timing.as_mut(), anisotropy_started) {
                        stats.anisotropy_time += started.elapsed();
                    }
                }
                debug_print_gradient_snapshot("after_gxtb_anisotropy", &gradient);
                debug_print_sigma_snapshot("after_gxtb_anisotropy", &sigma);
                if mol.periodic == PeriodicBoundary::None {
                    let tb_writer_started = timing.as_ref().map(|_| Instant::now());
                    let tb_aes = gxtb_finite_tb_aes_response.as_ref().ok_or_else(|| {
                        Error::InvalidInput(
                            "finite g-xTB derivative runtime lost its accepted TB/AES response"
                                .to_string(),
                        )
                    })?;
                    for owner in [&tb_aes.tb1, &tb_aes.tb2, &tb_aes.tb3, &tb_aes.tb4] {
                        gradient += &owner.gradient;
                        sigma += &owner.sigma;
                    }
                    if let (Some(stats), Some(started)) = (timing.as_mut(), tb_writer_started) {
                        stats.tb_writer_time += started.elapsed();
                    }
                }
                debug_print_gradient_snapshot("after_gxtb_tb1_tb4", &gradient);
                debug_print_sigma_snapshot("after_gxtb_tb1_tb4", &sigma);
                debug_print_gradient_snapshot("after_h0_anisotropy", &gradient);
                debug_print_sigma_snapshot("after_h0_anisotropy", &sigma);
            }
            debug_print_gradient_snapshot("after_hamiltonian", &gradient);
            debug_print_sigma_snapshot("after_hamiltonian", &sigma);
            if xtb_calc.h0.is_gxtb() && mol.periodic != PeriodicBoundary::None {
                gxtb_periodic_writer_ledger.record(
                    GxtbPeriodicDerivativeWriter::FusedH0,
                    &gradient,
                    &sigma,
                    &d_edcn,
                );
            }
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), hamiltonian_started) {
            stats.hamiltonian_time += started.elapsed();
        }

        // `get_coeff_derivs` is called inside the released H0 multipole/overlap
        // kernels and returns the effective-charge adjoints. The outer
        // singlepoint then contracts those adjoints through EEQBC and q-vSZP
        // charge/CN derivatives. On symmetric NaCl the Cartesian delta is
        // zero, but the lattice delta is not; omitting it made the H0-return
        // sigma look like the public result when it is only an intermediate.
        if xtb_calc.h0.is_gxtb() && gradient_components.qvszp_response {
            let qvszp_response_started = timing.as_ref().map(|_| Instant::now());
            let (_, _, _, _, _, _, _, _, _, gxtb_pre_scf_components, gxtb_model, _, _, _, _) =
                runtime.scf.borrow_parts();
            if let (Some(components), Some(model)) = (gxtb_pre_scf_components, gxtb_model) {
                add_gxtb_qvszp_basis_response_gradient_sigma(
                    mol,
                    model,
                    components,
                    &h0_spin_inputs,
                    GxtbQvszpNormalAdjointSource::RuntimeFinalPotential {
                        potential: &h0_potential,
                        derivative_context: gxtb_h0_derivative_context
                            .expect("g-xTB q-vSZP H0 derivative context"),
                        exchange_shell_potential: gxtb_exchange_shell_potential_handoff
                            .as_ref()
                            .ok_or_else(|| {
                                Error::InvalidInput(
                                    "normal g-xTB q-vSZP response is missing the recovered KFOCK shell-potential handoff"
                                        .to_string(),
                                    )
                            })?,
                        shell_charges: wfn.qsh.first().ok_or_else(|| {
                            Error::InvalidInput(
                                "normal g-xTB q-vSZP response is missing accepted charge-channel qsh"
                                    .to_string(),
                            )
                        })?.view(),
                        prepared_finite_acp_basis_response: prepared_finite_acp_basis_response
                            .as_ref(),
                        prepared_normal_derivative_cgtos:
                            prepared_finite_normal_derivative_cgtos.as_deref(),
                        prepared_h0_basis_response: prepared_h0_qeff_adjoint.as_ref(),
                    },
                    &mut gradient,
                    &mut sigma,
                )?;
            }
            if let (Some(stats), Some(started)) = (timing.as_mut(), qvszp_response_started) {
                let elapsed = started.elapsed();
                stats.hamiltonian_time += elapsed;
                stats.qvszp_time += elapsed;
            }
            debug_print_gradient_snapshot("after_qvszp_basis_response", &gradient);
            debug_print_sigma_snapshot("after_qvszp_basis_response", &sigma);
            if mol.periodic != PeriodicBoundary::None {
                gxtb_periodic_writer_ledger.record(
                    GxtbPeriodicDerivativeWriter::QvszpEeqbcResponse,
                    &gradient,
                    &sigma,
                    &d_edcn,
                );
            }
        }

        // The released H0 worker returns its own CN adjoint in `d_edcn`; the
        // outer singlepoint then contracts that tail with both dcndr and
        // dcndL.  This is separate from the TB/AES CN adjoints already
        // contracted by their component writers.  NaCl makes the distinction
        // easy to miss: its Cartesian contraction is symmetry-zero, while the
        // lattice contraction changes the post-H0 sigma before `$gradlatt`.
        if gradient_components.cn_chain {
            let cn_chain_started = timing.as_ref().map(|_| Instant::now());
            if final_derivative_full_debug_enabled() {
                eprintln!(
                    "DBG_FINAL_DEDCN values={:?}",
                    d_edcn.as_slice().unwrap_or(&[])
                );
            }
            if xtb_calc.h0.is_gxtb() {
                let (_, _, _, _, _, _, _, _, _, components, _, _, _, _, _) =
                    runtime.scf.borrow_parts();
                let internal = components
                    .and_then(|components| components.internal_coordination_derivatives.as_ref())
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "g-xTB H0 CN chain is missing the shared internal-CN derivative bundle"
                                .to_string(),
                        )
                    })?;
                apply_cn_chain_rule_views(
                    &mut gradient,
                    &mut sigma,
                    internal.cartesian_derivatives(),
                    internal.lattice_derivatives(),
                    &d_edcn,
                );
            } else if let Some(coord_data) = coord.as_ref() {
                apply_cn_chain_rule(&mut gradient, &mut sigma, coord_data, &d_edcn);
            }
            if let (Some(stats), Some(started)) = (timing.as_mut(), cn_chain_started) {
                stats.cn_chain_time += started.elapsed();
            }
            debug_print_gradient_snapshot("after_cn_chain", &gradient);
            debug_print_sigma_snapshot("after_cn_chain", &sigma);
            if xtb_calc.h0.is_gxtb() && mol.periodic != PeriodicBoundary::None {
                gxtb_periodic_writer_ledger.record(
                    GxtbPeriodicDerivativeWriter::H0CnChain,
                    &gradient,
                    &sigma,
                    &d_edcn,
                );
            }
        }

        // The released singlepoint calls `get_anisotropy_gradient` after the
        // four post-H0 q-vSZP/CN contractions.  Its third argument is the
        // local-dipole adjoint returned by the H0 derivative traversal, not
        // the accepted Mulliken `dpat`: x86 worker `FUN_01391b30` excludes
        // nonzero same-atom periodic images but retains a distinct central
        // onsite shell pass.  The provenance-bound NaCoO2 callback capture
        // pins both that `(3,nat)` handoff and this final gradient-only delta.
        if xtb_calc.h0.is_gxtb()
            && mol.periodic != PeriodicBoundary::None
            && gradient_components.hamiltonian
        {
            let (_, _, _, _, _, _, _, _, _, gxtb_pre_scf_components, _, _, _, _, _) =
                runtime.scf.borrow_parts();
            let components = gxtb_pre_scf_components.as_ref().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB post-H0 anisotropy writer is missing its prepared pre-SCF state"
                        .to_string(),
                )
            })?;
            let anisotropy =
                gxtb_h0_anisotropy_fixed_density_field_response(mol, components, &wfn.density)?;
            gradient += &anisotropy.gradient;
            sigma += &anisotropy.sigma;
            debug_print_gradient_snapshot("after_post_h0_anisotropy", &gradient);
            debug_print_sigma_snapshot("after_post_h0_anisotropy", &sigma);
            gxtb_periodic_writer_ledger.record(
                GxtbPeriodicDerivativeWriter::PostH0AnisotropyGradient,
                &gradient,
                &sigma,
                &d_edcn,
            );
        }
    }

    if xtb_calc.h0.is_gxtb()
        && mol.periodic != PeriodicBoundary::None
        && gradient_components.is_all()
    {
        gxtb_periodic_writer_ledger.validate()?;
    }

    debug_print_gradient_snapshot("final_total", &gradient);
    debug_print_sigma_snapshot("final_total", &sigma);

    if let (Some(stats), Some(started)) = (timing.as_mut(), total_started) {
        stats.total_time = started.elapsed();
        stats.emit();
    }

    runtime
        .final_derivative_scratch
        .cache_gradient_sigma(&gradient, &sigma);
    runtime.final_derivative_scratch.cache_d_edcn(&d_edcn);

    Ok(FinalDerivativeResult {
        gradient,
        sigma,
        periodic_trace: gxtb_periodic_writer_ledger.into_boundaries(),
    })
}

#[cfg(test)]
fn compute_stress(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
) -> Result<ndarray::Array2<Real>> {
    let potential = zero_final_potential(mol, calc, wfn)?;
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;
    let mut runtime = build_singlepoint_runtime(
        mol,
        xtb_calc,
        true,
        AccuracySettings::default().integral_cutoff,
    )?;
    Ok(compute_final_derivatives(
        mol,
        calc,
        wfn,
        H0FinalPotentialRef::Owned(&potential),
        &AccuracySettings::default(),
        &mut runtime,
        false,
        None,
    )?
    .sigma)
}

fn compute_coordination_derivatives(
    mol: &Structure,
    calc: &XtbCalculator,
) -> Option<(Vec<Real>, CoordinationDerivatives)> {
    match calc.method.as_str() {
        "GFN2-xTB" => {
            let ncoord = Gfn2NCoord::new(mol);
            let (cn, dcndr, dcnd_l) = ncoord.get_cn_with_derivatives(mol);
            Some((cn, CoordinationDerivatives { dcndr, dcnd_l }))
        }
        "GFN1-xTB" | "IPEA1-xTB" => {
            let ncoord = Gfn1NCoord::new(mol);
            let (cn, dcndr, dcnd_l) = ncoord.get_cn_with_derivatives(mol);
            Some((cn, CoordinationDerivatives { dcndr, dcnd_l }))
        }
        _ => None,
    }
}

pub(crate) struct H0DerivativeInputs<'a> {
    pub(crate) spin_inputs: HamiltonianSpinInputs<'a>,
    pub(crate) potential: FinalizedScfPotential<'a>,
}

pub(crate) enum H0FinalPotentialRef<'a> {
    Owned(&'a Potential),
    Scratch(&'a ScfPotentialScratch),
}

pub(crate) fn build_h0_derivative_inputs<'a>(
    basis: &'a BasisSet,
    wfn: &'a Wavefunction,
    final_potential: H0FinalPotentialRef<'a>,
    scratch: &'a mut FinalDerivativeScratch,
) -> H0DerivativeInputs<'a> {
    let dim = basis.nao;
    let spin_inputs = if wfn.nspin == 2 {
        let density_alpha = wfn
            .density
            .first()
            .expect("unrestricted H0 derivatives need an alpha density");
        let density_beta = wfn
            .density
            .get(1)
            .expect("unrestricted H0 derivatives need a beta density");
        let xmat_alpha = wfn
            .xmat
            .first()
            .expect("unrestricted H0 derivatives need an alpha energy-weighted density");
        let xmat_beta = wfn
            .xmat
            .get(1)
            .expect("unrestricted H0 derivatives need a beta energy-weighted density");
        assert_eq!(density_alpha.dim(), (dim, dim));
        assert_eq!(density_beta.dim(), (dim, dim));
        assert_eq!(xmat_alpha.dim(), (dim, dim));
        assert_eq!(xmat_beta.dim(), (dim, dim));
        HamiltonianSpinInputs::unrestricted_factorized(
            density_alpha,
            density_beta,
            xmat_alpha,
            xmat_beta,
        )
    } else {
        let density = wfn
            .density
            .first()
            .expect("wavefunction density missing logical charge channel");
        let xmat = wfn
            .xmat
            .first()
            .expect("restricted H0 derivatives need an energy-weighted density");
        assert_eq!(density.dim(), (dim, dim));
        let xmat = if xmat.dim() == (dim, dim) {
            xmat
        } else {
            assert_eq!(
                xmat.dim(),
                (0, 0),
                "restricted energy-weighted density must be materialized or use the lazy-zero sentinel"
            );
            if scratch.lazy_zero_xmat.dim() != (dim, dim) {
                scratch.lazy_zero_xmat = Array2::zeros((dim, dim));
            } else {
                scratch.lazy_zero_xmat.fill(0.0);
            }
            &scratch.lazy_zero_xmat
        };
        HamiltonianSpinInputs::restricted(density, xmat)
    };

    let potential = match final_potential {
        H0FinalPotentialRef::Owned(potential) => FinalizedScfPotential::from_owned(potential),
        H0FinalPotentialRef::Scratch(scratch_potential) => finalize_scf_potential_from_scratch(
            scratch_potential,
            basis,
            &mut scratch.final_potential_vao,
        ),
    };
    H0DerivativeInputs {
        spin_inputs,
        potential,
    }
}

fn materialize_hamiltonian_matrix_input(input: HamiltonianMatrixInput<'_>) -> Array2<Real> {
    let dim = input.dim();
    let mut matrix = Array2::zeros(dim);
    for row in 0..dim.0 {
        for col in 0..dim.1 {
            matrix[[row, col]] = input.value(row, col);
        }
    }
    matrix
}

fn borrow_or_materialize_hamiltonian_matrix_input(
    input: HamiltonianMatrixInput<'_>,
) -> Cow<'_, Array2<Real>> {
    match input {
        HamiltonianMatrixInput::Materialized(matrix) => Cow::Borrowed(matrix),
        _ => Cow::Owned(materialize_hamiltonian_matrix_input(input)),
    }
}

fn gxtb_spin_density_channels_from_hamiltonian_inputs(
    spin_inputs: &HamiltonianSpinInputs<'_>,
) -> Vec<Array2<Real>> {
    let charge_density = materialize_hamiltonian_matrix_input(spin_inputs.charge_density);
    if let Some(magnet_density) = spin_inputs.magnet_density {
        let magnet_density = materialize_hamiltonian_matrix_input(magnet_density);
        let alpha = (&charge_density + &magnet_density) * 0.5;
        let beta = (&charge_density - &magnet_density) * 0.5;
        vec![alpha, beta]
    } else {
        vec![charge_density]
    }
}

fn trace_matrix_input_product(
    left: HamiltonianMatrixInput<'_>,
    right: &Array2<Real>,
    label: &str,
) -> Result<Real> {
    let dim = right.dim();
    if left.dim() != dim {
        return Err(Error::InvalidInput(format!(
            "{label} dimensions mismatch: left={:?}, right={:?}",
            left.dim(),
            dim
        )));
    }
    let mut value = 0.0;
    for row in 0..dim.0 {
        for col in 0..dim.1 {
            value += left.value(row, col) * right[[row, col]];
        }
    }
    Ok(value)
}

fn trace_matrix_product(left: &Array2<Real>, right: &Array2<Real>, label: &str) -> Result<Real> {
    if left.dim() != right.dim() {
        return Err(Error::InvalidInput(format!(
            "{label} dimensions mismatch: left={:?}, right={:?}",
            left.dim(),
            right.dim()
        )));
    }
    Ok(left.iter().zip(right.iter()).map(|(a, b)| a * b).sum())
}

fn qvszp_basis_derivative_integrals_for_atom(
    mol: &Structure,
    basis: &BasisSet,
    derivative_cgtos: &[Vec<Cgto>],
    target_atom: usize,
) -> Result<HamiltonianIntegrals> {
    qvszp_basis_derivative_integrals_for_atom_with_same_atom(
        mol,
        basis,
        derivative_cgtos,
        target_atom,
        true,
        None,
    )
}

fn qvszp_basis_derivative_integrals_for_atom_with_same_atom(
    mol: &Structure,
    basis: &BasisSet,
    derivative_cgtos: &[Vec<Cgto>],
    target_atom: usize,
    include_same_atom: bool,
    shell_pair_screening_cutoff2: Option<&[Real]>,
) -> Result<HamiltonianIntegrals> {
    if target_atom >= mol.natoms || derivative_cgtos.len() != mol.natoms {
        return Err(Error::InvalidInput(format!(
            "q-vSZP AO-integral derivative target {target_atom} or derivative atom count {} is inconsistent with {} atoms",
            derivative_cgtos.len(),
            mol.natoms
        )));
    }
    let nao = basis.nao();
    let mut overlap = Array2::<Real>::zeros((nao, nao));
    let mut dipole = [
        Array2::<Real>::zeros((nao, nao)),
        Array2::<Real>::zeros((nao, nao)),
        Array2::<Real>::zeros((nao, nao)),
    ];
    let mut quadrupole = [
        Array2::<Real>::zeros((nao, nao)),
        Array2::<Real>::zeros((nao, nao)),
        Array2::<Real>::zeros((nao, nao)),
        Array2::<Real>::zeros((nao, nao)),
        Array2::<Real>::zeros((nao, nao)),
        Array2::<Real>::zeros((nao, nao)),
    ];
    let ntyp_basis = basis.nsh_id.len().max(1);
    let mut multipole_workspace = MultipoleCgtoWorkspace::default();

    let cutoff = basis.realspace_cutoff(None);
    let translations = lattice_points_for_structure_cutoff(mol, cutoff)?;
    let adjacency = AdjacencyList::from_structure_with_cartesian_translations(
        mol,
        &translations,
        cutoff,
        false,
    );

    for iat in 0..mol.natoms {
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        let pos_i = mol.positions[iat];
        let start = adjacency.inl()[iat];
        let end = adjacency.inl()[iat + 1];

        for idx in start..end {
            let jat = adjacency.nlat()[idx];
            if iat != target_atom && jat != target_atom {
                continue;
            }
            if !include_same_atom && iat == jat {
                continue;
            }
            let itr = adjacency.nltr()[idx];
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let pos_j = mol.positions[jat];
            let vec = [
                pos_i.x - pos_j.x - translations[[0, itr]],
                pos_i.y - pos_j.y - translations[[1, itr]],
                pos_i.z - pos_j.z - translations[[2, itr]],
            ];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
            if r2 <= Real::EPSILON {
                continue;
            }

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let ish_type = basis.sh2type[ish];
                let idx_i = local_ish * ntyp_basis + ish_type;
                let cgto_i = basis
                    .cgtos
                    .get(idx_i)
                    .and_then(|shells| shells.first())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing q-vSZP AO derivative column CGTO atom={iat} shell={local_ish}"
                        ))
                    })?;
                let dcgto_i = if iat == target_atom {
                    Some(derivative_cgtos[iat].get(local_ish).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing q-vSZP AO derivative column derivative CGTO atom={iat} shell={local_ish}"
                        ))
                    })?)
                } else {
                    None
                };
                let iao_i = basis.iao_sh[ish];
                let nao_i = basis.nao_sh[ish];

                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    if shell_pair_screening_cutoff2
                        .is_some_and(|cutoff2| r2 > cutoff2[ish * basis.nsh + jsh])
                    {
                        continue;
                    }
                    let jsh_type = basis.sh2type[jsh];
                    let idx_j = local_jsh * ntyp_basis + jsh_type;
                    let cgto_j = basis
                        .cgtos
                        .get(idx_j)
                        .and_then(|shells| shells.first())
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "missing q-vSZP AO derivative row CGTO atom={jat} shell={local_jsh}"
                            ))
                        })?;
                    let dcgto_j = if jat == target_atom {
                        Some(derivative_cgtos[jat].get(local_jsh).ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "missing q-vSZP AO derivative row derivative CGTO atom={jat} shell={local_jsh}"
                            ))
                        })?)
                    } else {
                        None
                    };
                    let iao_j = basis.iao_sh[jsh];
                    let nao_j = basis.nao_sh[jsh];
                    let mut accumulate = |row_cgto: &Cgto, col_cgto: &Cgto| {
                        multipole_cgto_into(
                            row_cgto,
                            col_cgto,
                            r2,
                            &vec,
                            basis.intcut,
                            &mut multipole_workspace,
                        );
                        for mu in 0..nao_i {
                            for nu in 0..nao_j {
                                let row = iao_j + nu;
                                let col = iao_i + mu;
                                let ds = multipole_workspace.overlap[[nu, mu]];
                                let dd = std::array::from_fn::<_, 3, _>(|cart| {
                                    multipole_workspace.dipole[cart][[nu, mu]]
                                });
                                let dq = std::array::from_fn::<_, 6, _>(|cart| {
                                    multipole_workspace.quadrupole[cart][[nu, mu]]
                                });
                                overlap[[row, col]] += ds;
                                for cart in 0..3 {
                                    dipole[cart][[row, col]] += dd[cart];
                                }
                                for cart in 0..6 {
                                    quadrupole[cart][[row, col]] += dq[cart];
                                }
                                if iat != jat {
                                    let (reverse_dipole, reverse_quadrupole) =
                                        shift_operator_values(&vec, ds, &dd, &dq);
                                    overlap[[col, row]] += ds;
                                    for cart in 0..3 {
                                        dipole[cart][[col, row]] += reverse_dipole[cart];
                                    }
                                    for cart in 0..6 {
                                        quadrupole[cart][[col, row]] += reverse_quadrupole[cart];
                                    }
                                }
                            }
                        }
                    };

                    if let Some(dcgto_i) = dcgto_i {
                        accumulate(cgto_j, dcgto_i);
                    }
                    if let Some(dcgto_j) = dcgto_j {
                        accumulate(dcgto_j, cgto_i);
                    }
                }
            }
        }
    }

    if include_same_atom {
        let vec0 = [0.0, 0.0, 0.0];
        let iat = target_atom;
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        for local_ish in 0..nsh_i {
            let ish = is + local_ish;
            let ish_type = basis.sh2type[ish];
            let idx_i = local_ish * ntyp_basis + ish_type;
            let cgto_i = basis
                .cgtos
                .get(idx_i)
                .and_then(|shells| shells.first())
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                    "missing onsite q-vSZP AO derivative column CGTO atom={iat} shell={local_ish}"
                ))
                })?;
            let dcgto_i = derivative_cgtos[iat].get(local_ish).ok_or_else(|| {
            Error::InvalidInput(format!(
                "missing onsite q-vSZP AO derivative column derivative CGTO atom={iat} shell={local_ish}"
            ))
        })?;
            let iao_i = basis.iao_sh[ish];
            let nao_i = basis.nao_sh[ish];

            for local_jsh in 0..=local_ish {
                let jsh = is + local_jsh;
                let jsh_type = basis.sh2type[jsh];
                let idx_j = local_jsh * ntyp_basis + jsh_type;
                let cgto_j = basis
                    .cgtos
                    .get(idx_j)
                    .and_then(|shells| shells.first())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                        "missing onsite q-vSZP AO derivative row CGTO atom={iat} shell={local_jsh}"
                    ))
                    })?;
                let dcgto_j = derivative_cgtos[iat].get(local_jsh).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing onsite q-vSZP AO derivative row derivative CGTO atom={iat} shell={local_jsh}"
                ))
            })?;
                let iao_j = basis.iao_sh[jsh];
                let nao_j = basis.nao_sh[jsh];

                let mut accumulate = |row_cgto: &Cgto, col_cgto: &Cgto| {
                    multipole_cgto_into(
                        row_cgto,
                        col_cgto,
                        0.0,
                        &vec0,
                        basis.intcut,
                        &mut multipole_workspace,
                    );
                    for mu in 0..nao_i {
                        for nu in 0..nao_j {
                            let row = iao_j + nu;
                            let col = iao_i + mu;
                            overlap[[row, col]] += multipole_workspace.overlap[[nu, mu]];
                            for cart in 0..3 {
                                dipole[cart][[row, col]] +=
                                    multipole_workspace.dipole[cart][[nu, mu]];
                            }
                            for cart in 0..6 {
                                quadrupole[cart][[row, col]] +=
                                    multipole_workspace.quadrupole[cart][[nu, mu]];
                            }
                            if local_ish != local_jsh {
                                overlap[[col, row]] += multipole_workspace.overlap[[nu, mu]];
                                for cart in 0..3 {
                                    dipole[cart][[col, row]] +=
                                        multipole_workspace.dipole[cart][[nu, mu]];
                                }
                                for cart in 0..6 {
                                    quadrupole[cart][[col, row]] +=
                                        multipole_workspace.quadrupole[cart][[nu, mu]];
                                }
                            }
                        }
                    }
                };
                accumulate(cgto_j, dcgto_i);
                accumulate(dcgto_j, cgto_i);
            }
        }
    }

    Ok(HamiltonianIntegrals::from_dense(
        basis, overlap, dipole, quadrupole,
    ))
}

fn component_directional_fock_from_integral_derivative(
    mol: &Structure,
    basis: &BasisSet,
    derivative_integrals: &HamiltonianIntegrals,
    component: &GxtbFixedDensityAoComponent,
) -> Array2<Real> {
    assert_eq!(
        component.prepared_shell_potential.len(),
        basis.nsh,
        "fixed-density component shell potential has the wrong length"
    );
    assert_eq!(
        component.dipole_potential.dim(),
        (3, mol.natoms),
        "fixed-density component dipole potential has the wrong shape"
    );
    assert_eq!(
        component.quadrupole_potential_internal.dim(),
        (6, mol.natoms),
        "fixed-density component quadrupole potential has the wrong shape"
    );
    let mut scratch = ScfPotentialScratch::new(mol, basis, 1);
    for ish in 0..basis.nsh {
        scratch.vsh[[ish, 0]] = component.prepared_shell_potential[ish];
    }
    for atom in 0..mol.natoms {
        for cart in 0..3 {
            scratch.vdp[[cart, atom, 0]] = component.dipole_potential[[cart, atom]];
        }
        for cart in 0..6 {
            scratch.vqp[[cart, atom, 0]] = component.quadrupole_potential_internal[[cart, atom]];
        }
    }

    let sparse_cache = SparseIntegralKernelCache::from_integrals(derivative_integrals);
    let mut fock = Array2::<Real>::zeros((basis.nao(), basis.nao()));
    let zero_h0 = Array2::<Real>::zeros((basis.nao(), basis.nao()));
    build_restricted_fock_upper_from_scratch_integrals_cached(
        &mut fock,
        &zero_h0,
        &derivative_integrals.overlap,
        &scratch,
        basis,
        0,
        1.0,
        derivative_integrals,
        &sparse_cache,
    );
    gxtb_mirror_symmetric_matrix(&mut fock);
    fock
}

fn gxtb_mirror_symmetric_matrix(matrix: &mut Array2<Real>) {
    assert_eq!(
        matrix.nrows(),
        matrix.ncols(),
        "symmetric g-xTB matrix must be square"
    );
    let n = matrix.nrows();
    for row in 0..n {
        for col in (row + 1)..n {
            let value = matrix[[row, col]];
            matrix[[col, row]] = value;
        }
    }
}

fn gxtb_qvszp_total_electronic_lagrangian_scalar(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
    qvszp_cn: &[Real],
    qvszp_charges: &[Real],
    eeqbc_charges: &[Real],
) -> Result<Real> {
    let state = model.pre_scf_state(
        components.state.positions(),
        components.state.translations(),
        GxtbCoordinationNumberInput {
            eeqbc: components.state.coordination_numbers().eeqbc(),
            qvszp: qvszp_cn,
            internal: components.state.coordination_numbers().internal(),
            d4s_rev: components.state.coordination_numbers().d4s_rev(),
        },
        qvszp_charges,
        eeqbc_charges,
    )?;
    gxtb_qvszp_total_electronic_lagrangian_scalar_from_effective_charges(
        mol,
        model,
        components,
        spin_inputs,
        qvszp_cn,
        qvszp_charges,
        eeqbc_charges,
        state.qvszp_effective_charges(),
        state.h0_qvszp_effective_charges(),
    )
}

#[derive(Debug, Clone, Copy)]
struct GxtbQvszpLagrangianComponents {
    #[cfg_attr(not(test), allow(dead_code))]
    values: [Real; 15],
    total: Real,
}

fn gxtb_qvszp_lagrangian_components_from_effective_charges(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
    qvszp_cn: &[Real],
    qvszp_charges: &[Real],
    eeqbc_charges: &[Real],
    qvszp_effective_charges: &[Real],
    h0_qvszp_effective_charges: &[Real],
) -> Result<GxtbQvszpLagrangianComponents> {
    let natoms = mol.natoms;
    if qvszp_cn.len() != natoms {
        return Err(Error::InvalidInput(format!(
            "q-vSZP response CN length mismatch: got {}, expected {natoms}",
            qvszp_cn.len()
        )));
    }
    if qvszp_charges.len() != natoms
        || eeqbc_charges.len() != natoms
        || qvszp_effective_charges.len() != natoms
        || h0_qvszp_effective_charges.len() != natoms
    {
        return Err(Error::InvalidInput(format!(
            "q-vSZP response length mismatch: qvszp={}, eeqbc={}, qeff={}, h0_qeff={}, expected {natoms}",
            qvszp_charges.len(),
            eeqbc_charges.len(),
            qvszp_effective_charges.len(),
            h0_qvszp_effective_charges.len()
        )));
    }

    let state = model.pre_scf_state(
        components.state.positions(),
        components.state.translations(),
        GxtbCoordinationNumberInput {
            eeqbc: components.state.coordination_numbers().eeqbc(),
            qvszp: qvszp_cn,
            internal: components.state.coordination_numbers().internal(),
            d4s_rev: components.state.coordination_numbers().d4s_rev(),
        },
        qvszp_charges,
        eeqbc_charges,
    )?;

    let table = gxtb_qvszp_basis_table();
    let acp_basis = table.gxtb_descriptor_basis_set(mol, qvszp_effective_charges)?;
    let h0_basis = table.gxtb_h0_basis_set(mol, h0_qvszp_effective_charges)?;
    let scf_integrals = build_integral_bundle_for_structure(&acp_basis, mol)?;
    let h0_integrals = build_integral_bundle_for_structure(&h0_basis, mol)?;
    let overlap = scf_integrals.overlap.clone();
    let one_electron = model
        .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_and_translations(
            mol,
            &h0_basis,
            h0_integrals,
            &acp_basis,
            &state,
            state.translations(),
        )?;

    let density_channels = gxtb_spin_density_channels_from_hamiltonian_inputs(spin_inputs);
    let dim = one_electron.hamiltonian.dim();
    if overlap.dim() != dim || spin_inputs.charge_xmat.dim() != dim {
        return Err(Error::InvalidInput(format!(
            "q-vSZP total response density/xmat dimensions mismatch: H={:?}, S={:?}, W={:?}",
            dim,
            overlap.dim(),
            spin_inputs.charge_xmat.dim()
        )));
    }
    for (spin, density) in density_channels.iter().enumerate() {
        if density.dim() != dim {
            return Err(Error::InvalidInput(format!(
                "q-vSZP total response density channel {spin} has shape {:?}, expected {:?}",
                density.dim(),
                dim
            )));
        }
    }

    let wfn = model.fixed_density_wavefunction_from_density_channels(
        mol,
        &acp_basis,
        &scf_integrals,
        &density_channels,
    )?;
    let component_set = model
        .fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
            mol,
            &acp_basis,
            &scf_integrals,
            &state,
            &one_electron,
            &wfn,
        )?;

    let aes = model.aes_from_pre_scf_state_with_gxtb_defaults(mol, &state)?;
    let aes_terms = aes.energy_terms(
        mol,
        wfn.qat[0].as_slice().ok_or_else(|| {
            Error::InvalidInput("q-vSZP AES charge array is not contiguous".to_string())
        })?,
        &wfn.dpat[0],
        &wfn.qpat[0],
    )?;

    let pulay_metric = trace_matrix_input_product(spin_inputs.charge_xmat, &overlap, "q-vSZP W*S")?;
    let values = [
        component_set.eeht.energy,
        component_set.eh1_static.energy,
        component_set.eacp.energy,
        component_set.e1.energy,
        component_set.e2.energy,
        component_set.e3.energy,
        component_set.e4.energy,
        aes_terms.charge_dipole,
        aes_terms.dipole_dipole,
        aes_terms.charge_quadrupole,
        aes_terms.dipole_quadrupole,
        aes_terms.quadrupole_quadrupole,
        component_set.ekfock.energy,
        component_set.espin.energy,
        -pulay_metric,
    ];
    Ok(GxtbQvszpLagrangianComponents {
        values,
        total: component_set.total_energy - pulay_metric,
    })
}

fn gxtb_qvszp_total_electronic_lagrangian_scalar_from_effective_charges(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
    qvszp_cn: &[Real],
    qvszp_charges: &[Real],
    eeqbc_charges: &[Real],
    qvszp_effective_charges: &[Real],
    h0_qvszp_effective_charges: &[Real],
) -> Result<Real> {
    Ok(gxtb_qvszp_lagrangian_components_from_effective_charges(
        mol,
        model,
        components,
        spin_inputs,
        qvszp_cn,
        qvszp_charges,
        eeqbc_charges,
        qvszp_effective_charges,
        h0_qvszp_effective_charges,
    )?
    .total)
}

#[derive(Debug, Clone, Copy)]
enum GxtbQvszpNormalAdjointSource<'a, 'potential> {
    /// Normal runtime ownership: consume the same finalized potential passed
    /// to the released H0 gradient writer.
    RuntimeFinalPotential {
        potential: &'a FinalizedScfPotential<'potential>,
        derivative_context: &'a HamiltonianDerivativeContext,
        exchange_shell_potential: &'a Array1<Real>,
        /// Accepted charge-channel shell populations from the converged
        /// wavefunction.  The runtime already owns these values; rebuilding a
        /// fixed-density wavefunction here repeated the full multipole
        /// population analysis during every final derivative evaluation.
        shell_charges: ArrayView1<'a, Real>,
        /// Finite ACP coefficient adjoint produced together with its Cartesian
        /// derivative in the shared AO--auxiliary primitive traversal.
        prepared_finite_acp_basis_response: Option<&'a Array1<Real>>,
        /// The q-vSZP derivative CGTOs used by that fused traversal and reused
        /// by the remaining H0 coefficient response.
        prepared_normal_derivative_cgtos: Option<&'a [Vec<Cgto>]>,
        /// H0-adapted coefficient adjoint accumulated inside the main H0
        /// Cartesian derivative traversal.  When present, the later q-vSZP
        /// chain consumes it directly instead of replaying the H0 pair graph.
        prepared_h0_basis_response: Option<&'a Array1<Real>>,
    },
    /// Focused component-test surface for the reconstructed fixed-density
    /// scalar ledger. Normal runtime never selects this route.
    ReconstructedDiagnostic,
}

fn gxtb_qvszp_effective_charge_lagrangian_adjoint(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
    qvszp_cn: &[Real],
    qvszp_charges: &[Real],
    eeqbc_charges: &[Real],
    normal_source: GxtbQvszpNormalAdjointSource<'_, '_>,
) -> Result<(Array1<Real>, Array1<Real>)> {
    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_QVSZP_TIMING").is_some();
    let total_started = collect_timing.then(Instant::now);
    let setup_started = collect_timing.then(Instant::now);
    let runtime_fused_owner = matches!(
        normal_source,
        GxtbQvszpNormalAdjointSource::RuntimeFinalPotential { .. }
    );
    // Normal runtime differentiates the exact immutable pre-SCF substrate
    // retained by `GxtbPreparedPreScfComponents`.  Rebuilding the state,
    // descriptor bases, integral bundles, and one-electron Hamiltonian here
    // duplicated the complete pre-SCF setup after convergence.  The
    // reconstructed branch remains available only for focused scalar-ledger
    // diagnostics whose descriptor inputs can intentionally differ.
    let reconstructed = if runtime_fused_owner {
        None
    } else {
        let state = model.pre_scf_state(
            components.state.positions(),
            components.state.translations(),
            GxtbCoordinationNumberInput {
                eeqbc: components.state.coordination_numbers().eeqbc(),
                qvszp: qvszp_cn,
                internal: components.state.coordination_numbers().internal(),
                d4s_rev: components.state.coordination_numbers().d4s_rev(),
            },
            qvszp_charges,
            eeqbc_charges,
        )?;
        let table = gxtb_qvszp_basis_table();
        let acp_basis = table.gxtb_descriptor_basis_set(mol, state.qvszp_effective_charges())?;
        let h0_basis = table.gxtb_h0_basis_set(mol, state.h0_qvszp_effective_charges())?;
        let scf_integrals = build_integral_bundle_for_structure(&acp_basis, mol)?;
        let h0_integrals = build_integral_bundle_for_structure(&h0_basis, mol)?;
        let one_electron = model
            .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_and_translations(
                mol,
                &h0_basis,
                h0_integrals,
                &acp_basis,
                &state,
                state.translations(),
            )?;
        Some((state, acp_basis, h0_basis, scf_integrals, one_electron))
    };
    let (state, acp_basis, h0_basis, scf_integrals, one_electron) =
        if let Some((state, acp_basis, h0_basis, scf_integrals, one_electron)) =
            reconstructed.as_ref()
        {
            (state, acp_basis, h0_basis, scf_integrals, one_electron)
        } else {
            (
                &components.state,
                &components.acp_basis,
                &components.h0_basis,
                &components.scf_integrals,
                &components.one_electron,
            )
        };
    let qeff = state.qvszp_effective_charges();
    let h0_qeff = state.h0_qvszp_effective_charges();
    if diagnostic_env_var_os!("TB_DEBUG_QVSZP_ADJOINT").is_some() {
        eprintln!("DBG_QVSZP_STATE normal_qeff={qeff:?} h0_qeff={h0_qeff:?}");
    }
    let overlap = &scf_integrals.overlap;
    let charge_density = borrow_or_materialize_hamiltonian_matrix_input(spin_inputs.charge_density);
    // Fixed-density wavefunction/component reconstruction is a diagnostic
    // surface. The normal derivative route consumes the accepted SCF views
    // directly and must not manufacture charge/magnetization channel copies.
    let density_channels = (!runtime_fused_owner)
        .then(|| gxtb_spin_density_channels_from_hamiltonian_inputs(spin_inputs));
    let magnet_density = if runtime_fused_owner {
        None
    } else {
        spin_inputs
            .magnet_density
            .map(materialize_hamiltonian_matrix_input)
    };
    let dim = one_electron.hamiltonian.dim();
    if overlap.dim() != dim || charge_density.dim() != dim || spin_inputs.charge_xmat.dim() != dim {
        return Err(Error::InvalidInput(format!(
            "q-vSZP analytical adjoint dimensions mismatch: H={:?}, S={:?}, P={:?}, W={:?}",
            dim,
            overlap.dim(),
            charge_density.dim(),
            spin_inputs.charge_xmat.dim()
        )));
    }

    let diagnostic_wfn = if runtime_fused_owner {
        None
    } else {
        Some(
            model.fixed_density_wavefunction_from_density_channels(
                mol,
                acp_basis,
                scf_integrals,
                density_channels
                    .as_deref()
                    .expect("diagnostic q-vSZP density channels"),
            )?,
        )
    };
    let diagnostic_component_set = if let Some(wfn) = diagnostic_wfn.as_ref() {
        Some(
            model.fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
                mol,
                acp_basis,
                scf_integrals,
                state,
                one_electron,
                wfn,
            )?,
        )
    } else {
        None
    };

    let prepared_normal_derivative_cgtos = match normal_source {
        GxtbQvszpNormalAdjointSource::RuntimeFinalPotential {
            prepared_normal_derivative_cgtos,
            ..
        } => prepared_normal_derivative_cgtos,
        GxtbQvszpNormalAdjointSource::ReconstructedDiagnostic => None,
    };
    let rebuilt_normal_derivative_cgtos = if prepared_normal_derivative_cgtos.is_none() {
        Some(qvszp_descriptor_derivative_cgtos(mol, qeff, false)?)
    } else {
        None
    };
    let normal_derivative_cgtos = prepared_normal_derivative_cgtos.unwrap_or_else(|| {
        rebuilt_normal_derivative_cgtos
            .as_deref()
            .expect("q-vSZP normal derivative CGTOs must be prepared")
    });
    let prepared_h0_basis_response = match normal_source {
        GxtbQvszpNormalAdjointSource::RuntimeFinalPotential {
            prepared_h0_basis_response,
            ..
        } => prepared_h0_basis_response,
        GxtbQvszpNormalAdjointSource::ReconstructedDiagnostic => None,
    };
    let need_h0_derivative_cgtos = prepared_h0_basis_response.is_none()
        || diagnostic_env_var_os!("TB_DEBUG_QVSZP_ADJOINT").is_some();
    let h0_derivative_cgtos = need_h0_derivative_cgtos
        .then(|| qvszp_descriptor_derivative_cgtos(mol, h0_qeff, true))
        .transpose()?;
    if diagnostic_env_var_os!("TB_DEBUG_QVSZP_ADJOINT").is_some() {
        eprintln!(
            "DBG_QVSZP_XMAT {:?}",
            materialize_hamiltonian_matrix_input(spin_inputs.charge_xmat)
                .iter()
                .copied()
                .collect::<Vec<_>>()
        );
        eprintln!(
            "DBG_QVSZP_PMAT {:?}",
            materialize_hamiltonian_matrix_input(spin_inputs.charge_density)
                .iter()
                .copied()
                .collect::<Vec<_>>()
        );
        for (kind, cgtos) in [
            ("normal", normal_derivative_cgtos),
            (
                "h0",
                h0_derivative_cgtos
                    .as_deref()
                    .expect("debug q-vSZP H0 derivative CGTOs"),
            ),
        ] {
            for (atom, shells) in cgtos.iter().enumerate() {
                for (shell, cgto) in shells.iter().enumerate() {
                    eprintln!(
                        "DBG_QVSZP_DCGTO kind={kind} atom={atom} shell={shell} angular={} coefficients={:?}",
                        cgto.angular, cgto.coefficients
                    );
                }
            }
        }
    }
    let h0 = CoreHamiltonian::new_gxtb(mol, h0_basis)?;
    let mut qeff_adjoint = Array1::<Real>::zeros(mol.natoms);
    let mut h0_qeff_adjoint = Array1::<Real>::zeros(mol.natoms);
    let acp_model = AcpModel::new(AcpParameters::from_gxtb_tables())?;
    let rebuilt_acp_source = if !runtime_fused_owner {
        Some(acp_model.projector_source(mol, acp_basis, state.coordination_numbers().internal())?)
    } else {
        None
    };
    let acp_source = if runtime_fused_owner && mol.periodic == PeriodicBoundary::None {
        components.acp_source.as_ref()
    } else {
        rebuilt_acp_source.as_ref()
    };
    if let GxtbQvszpNormalAdjointSource::RuntimeFinalPotential {
        potential,
        exchange_shell_potential,
        shell_charges,
        ..
    } = normal_source
    {
        if potential.nat != mol.natoms
            || potential.nsh != acp_basis.nsh
            || potential.nao != acp_basis.nao()
            || potential.vsh.dim() != (acp_basis.nsh, potential.nspin)
            || potential.vdp.dim() != (3, mol.natoms, potential.nspin)
            || potential.vqp.dim() != (6, mol.natoms, potential.nspin)
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB q-vSZP runtime adjoint potential does not match the normal basis: nat={} nsh={} nao={} nspin={} vsh={:?} vdp={:?} vqp={:?}",
                potential.nat,
                potential.nsh,
                potential.nao,
                potential.nspin,
                potential.vsh.dim(),
                potential.vdp.dim(),
                potential.vqp.dim(),
            )));
        }
        if exchange_shell_potential.len() != acp_basis.nsh || shell_charges.len() != acp_basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB q-vSZP runtime shell handoffs have exchange={} charge={} shells, expected {}",
                exchange_shell_potential.len(),
                shell_charges.len(),
                acp_basis.nsh,
            )));
        }
    }

    if runtime_fused_owner {
        if let Some(started) = setup_started {
            eprintln!(
                "DBG_QVSZP_TIMING name=setup total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
    }

    // The normal runtime owner is the direct released H0 traversal below.
    // Keep the reconstructed whole-electronic scalar traversal isolated to
    // diagnostics; none of its component reconstruction is needed by the
    // accepted-potential runtime route.
    if !runtime_fused_owner {
        let component_set = diagnostic_component_set.as_ref().ok_or_else(|| {
            Error::InvalidInput("diagnostic q-vSZP component ledger was not prepared".to_string())
        })?;
        let wfn = diagnostic_wfn.as_ref().ok_or_else(|| {
            Error::InvalidInput("diagnostic q-vSZP wavefunction was not prepared".to_string())
        })?;
        let acp_source = acp_source.ok_or_else(|| {
            Error::InvalidInput("diagnostic q-vSZP ACP source was not prepared".to_string())
        })?;
        let acp_projected = acp_source.project_density(charge_density.view())?;
        let scalar_components: [(&str, &GxtbFixedDensityAoComponent); 5] = [
            ("E1", &component_set.e1),
            ("E2", &component_set.e2),
            ("E3", &component_set.e3),
            ("E4", &component_set.e4),
            ("EAES", &component_set.eaes),
        ];
        let h1_field = gxtb_h0_binary_anisotropy_field(mol)?;

        for atom in 0..mol.natoms {
            let mut value = acp_model.projected_overlap_basis_derivative_energy_for_atom(
                mol,
                acp_basis,
                state.coordination_numbers().internal(),
                atom,
                &normal_derivative_cgtos[atom],
                acp_projected.view(),
                acp_source.weights.view(),
            )?;
            let acp_term = value;

            let derivative_integrals = qvszp_basis_derivative_integrals_for_atom(
                mol,
                acp_basis,
                normal_derivative_cgtos,
                atom,
            )?;
            let mut d_h1 = Array2::<Real>::zeros(dim);
            apply_gxtb_h0_local_centered_anisotropy_field(
                &mut d_h1,
                acp_basis,
                mol,
                h1_field.view(),
                &derivative_integrals,
            )?;
            let h1_term = trace_matrix_product(
                &charge_density,
                &d_h1,
                "q-vSZP normal-basis static H1 source derivative",
            )?;
            value += h1_term;
            let pulay_term = -trace_matrix_input_product(
                spin_inputs.charge_xmat,
                &derivative_integrals.overlap,
                "q-vSZP normal-basis Pulay dS/dqeff",
            )?;
            value += pulay_term;
            let mut scalar_term = 0.0;
            let mut spin_term = 0.0;
            for (label, component) in scalar_components {
                let d_fock = component_directional_fock_from_integral_derivative(
                    mol,
                    acp_basis,
                    &derivative_integrals,
                    component,
                );
                let term = trace_matrix_product(
                    &charge_density,
                    &d_fock,
                    &format!("q-vSZP normal-basis {label} source derivative"),
                )?;
                scalar_term += term;
                value += term;
            }
            if let Some(magnet_density) = magnet_density.as_ref() {
                let d_spin_fock = component_directional_fock_from_integral_derivative(
                    mol,
                    acp_basis,
                    &derivative_integrals,
                    &component_set.espin,
                );
                spin_term = trace_matrix_product(
                    magnet_density,
                    &d_spin_fock,
                    "q-vSZP normal-basis spin source derivative",
                )?;
                value += spin_term;
            }
            let shell_charges = wfn.qsh.first().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB diagnostic q-vSZP adjoint is missing accepted charge-channel qsh"
                        .to_string(),
                )
            })?;
            let mut exchange =
                GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(mol, acp_basis)?;
            let exchange_term = exchange
                .complete_overlap_directional_derivative_for_density_with_shell_charges(
                    mol,
                    acp_basis,
                    overlap,
                    density_channels
                        .as_deref()
                        .expect("diagnostic q-vSZP density channels"),
                    wfn.nspin,
                    Some(shell_charges.view()),
                    &derivative_integrals.overlap,
                )?;
            value += exchange_term;
            if diagnostic_env_var_os!("TB_DEBUG_QVSZP_ADJOINT").is_some() {
                eprintln!(
                    "DBG_QVSZP_ADJOINT_NORMAL_TERMS atom={atom} acp={acp_term:.16e} h1={h1_term:.16e} pulay={pulay_term:.16e} scalar={scalar_term:.16e} spin={spin_term:.16e} exchange={exchange_term:.16e} total={value:.16e}"
                );
            }
            qeff_adjoint[atom] = value;
        }
    }

    if let GxtbQvszpNormalAdjointSource::RuntimeFinalPotential {
        potential,
        derivative_context,
        shell_charges: _,
        prepared_finite_acp_basis_response,
        ..
    } = normal_source
    {
        let normal_started = collect_timing.then(Instant::now);
        qeff_adjoint = gxtb_h0_qvszp_normal_effective_charge_adjoint(
            &h0,
            mol,
            h0_basis,
            acp_basis,
            derivative_context,
            *spin_inputs,
            potential,
            normal_derivative_cgtos,
        )?;
        if let Some(started) = normal_started {
            eprintln!(
                "DBG_QVSZP_TIMING name=normal_h0_adjoint total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        if diagnostic_env_var_os!("TB_DEBUG_QVSZP_ADJOINT").is_some() {
            eprintln!("DBG_QVSZP_DIRECT_H0_NORMAL_ADJOINT {qeff_adjoint:?}");
        }

        if mol.periodic == PeriodicBoundary::None {
            let acp_started = collect_timing.then(Instant::now);
            // Released finite (`0d`) ownership is not the same as the periodic
            // (`3d`) callback recovered for O12.  In the released x86 water
            // boundary (binary SHA-256 1b4e30b6..., input SHA-256 7b36e801...;
            // `var/gxtb_recovery/o11_ownership_ghidra/replay_20260715/
            // h0_all_descriptor_deltas_native.gdb.log`, SHA-256 75afba67...),
            // ACP has already seeded H0 arguments 15/16 before the H0 call.
            // The H0 delta itself additionally contains the molecular
            // exchange-overlap coefficient response.  The fused periodic
            // worker has neither the finite ACP writer nor this `0d` exchange
            // route, and is kept separately pinned by the O12 capsules.
            let rebuilt_acp_terms = if prepared_finite_acp_basis_response.is_none() {
                let acp_source = acp_source.ok_or_else(|| {
                    Error::InvalidInput(
                        "finite g-xTB q-vSZP runtime is missing its ACP source".to_string(),
                    )
                })?;
                let acp_projected = acp_source.project_density(charge_density.view())?;
                Some(
                    acp_model.projected_overlap_basis_derivative_energy_all_atoms(
                        mol,
                        acp_basis,
                        state.coordination_numbers().internal(),
                        normal_derivative_cgtos,
                        acp_projected.view(),
                        acp_source.weights.view(),
                    )?,
                )
            } else {
                None
            };
            let acp_terms = prepared_finite_acp_basis_response.unwrap_or_else(|| {
                rebuilt_acp_terms
                    .as_ref()
                    .expect("finite ACP basis response must be prepared")
            });
            if acp_terms.len() != mol.natoms {
                return Err(Error::InvalidInput(format!(
                    "prepared finite ACP basis response has {} atoms, expected {}",
                    acp_terms.len(),
                    mol.natoms
                )));
            }
            for atom in 0..mol.natoms {
                let acp_term = acp_terms[atom];
                // The molecular exchange-overlap response is already present
                // in `spin_inputs.charge_xmat`: the caller adds the captured
                // KFOCK wdensity adjoint before entering this released H0
                // coefficient callback. Rebuilding N full dS matrices here
                // evaluated the same response a second time.
                qeff_adjoint[atom] += acp_term;
                if diagnostic_env_var_os!("TB_DEBUG_QVSZP_ADJOINT").is_some() {
                    eprintln!(
                        "DBG_QVSZP_FINITE_PRE_H0 atom={atom} acp={acp_term:.16e} exchange_via_wdensity=true total={:.16e}",
                        qeff_adjoint[atom],
                    );
                }
            }
            if let Some(started) = acp_started {
                eprintln!(
                    "DBG_QVSZP_TIMING name=acp_basis_response total_ms={:.3}",
                    1.0e3 * started.elapsed().as_secs_f64()
                );
            }
        }
    }

    let h0_started = collect_timing.then(Instant::now);
    if let Some(prepared) = prepared_h0_basis_response {
        if prepared.len() != mol.natoms {
            return Err(Error::InvalidInput(format!(
                "prepared g-xTB H0 q-vSZP response has {} atoms, expected {}",
                prepared.len(),
                mol.natoms
            )));
        }
        h0_qeff_adjoint.assign(prepared);
    } else if runtime_fused_owner {
        let shell_selfenergy =
            gxtb_h0_shell_selfenergy_from_internal_cn(&h0, h0_basis, mol, state)?;
        h0_qeff_adjoint = gxtb_h0_qvszp_basis_derivative_adjoint(
            &h0,
            mol,
            h0_basis,
            &shell_selfenergy,
            h0_derivative_cgtos
                .as_deref()
                .expect("runtime q-vSZP H0 derivative CGTOs"),
            charge_density.view(),
        )?;
    } else {
        let shell_selfenergy =
            gxtb_h0_shell_selfenergy_from_internal_cn(&h0, h0_basis, mol, state)?;
        let h0_derivative_cgtos = h0_derivative_cgtos
            .as_deref()
            .expect("diagnostic q-vSZP H0 derivative CGTOs");
        for atom in 0..mol.natoms {
            let d_h0 = gxtb_h0_qvszp_basis_derivative_hamiltonian(
                &h0,
                mol,
                h0_basis,
                &shell_selfenergy,
                atom,
                h0_derivative_cgtos,
            )?;

            let h0_term = trace_matrix_product(&charge_density, &d_h0, "q-vSZP dH0/dqeff")?;
            if diagnostic_env_var_os!("TB_DEBUG_QVSZP_ADJOINT").is_some() {
                eprintln!("DBG_QVSZP_ADJOINT_TERMS atom={atom} h0={h0_term:.16e}");
            }

            h0_qeff_adjoint[atom] = h0_term;
        }
    }

    if runtime_fused_owner {
        if let Some(started) = h0_started {
            eprintln!(
                "DBG_QVSZP_TIMING name=h0_basis_response total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        if let Some(started) = total_started {
            eprintln!(
                "DBG_QVSZP_TIMING name=total total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
    }

    Ok((qeff_adjoint, h0_qeff_adjoint))
}

#[cfg(test)]
#[allow(dead_code)]
fn gxtb_qvszp_effective_charge_lagrangian_adjoint_finite_difference_reference(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
    qvszp_cn: &[Real],
    qvszp_charges: &[Real],
    eeqbc_charges: &[Real],
) -> Result<(Array1<Real>, Array1<Real>)> {
    const STEP: Real = 1.0e-5;

    let state = model.pre_scf_state(
        components.state.positions(),
        components.state.translations(),
        GxtbCoordinationNumberInput {
            eeqbc: components.state.coordination_numbers().eeqbc(),
            qvszp: qvszp_cn,
            internal: components.state.coordination_numbers().internal(),
            d4s_rev: components.state.coordination_numbers().d4s_rev(),
        },
        qvszp_charges,
        eeqbc_charges,
    )?;
    let mut qeff = state.qvszp_effective_charges().to_vec();
    let mut h0_qeff = state.h0_qvszp_effective_charges().to_vec();
    let mut qeff_adjoint = Array1::<Real>::zeros(mol.natoms);
    let mut h0_qeff_adjoint = Array1::<Real>::zeros(mol.natoms);

    for atom in 0..mol.natoms {
        let saved = qeff[atom];
        qeff[atom] = saved + STEP;
        let plus = gxtb_qvszp_total_electronic_lagrangian_scalar_from_effective_charges(
            mol,
            model,
            components,
            spin_inputs,
            qvszp_cn,
            qvszp_charges,
            eeqbc_charges,
            &qeff,
            &h0_qeff,
        )?;
        qeff[atom] = saved - STEP;
        let minus = gxtb_qvszp_total_electronic_lagrangian_scalar_from_effective_charges(
            mol,
            model,
            components,
            spin_inputs,
            qvszp_cn,
            qvszp_charges,
            eeqbc_charges,
            &qeff,
            &h0_qeff,
        )?;
        qeff[atom] = saved;
        qeff_adjoint[atom] = (plus - minus) / (2.0 * STEP);

        let saved_h0 = h0_qeff[atom];
        h0_qeff[atom] = saved_h0 + STEP;
        let plus_h0 = gxtb_qvszp_total_electronic_lagrangian_scalar_from_effective_charges(
            mol,
            model,
            components,
            spin_inputs,
            qvszp_cn,
            qvszp_charges,
            eeqbc_charges,
            &qeff,
            &h0_qeff,
        )?;
        h0_qeff[atom] = saved_h0 - STEP;
        let minus_h0 = gxtb_qvszp_total_electronic_lagrangian_scalar_from_effective_charges(
            mol,
            model,
            components,
            spin_inputs,
            qvszp_cn,
            qvszp_charges,
            eeqbc_charges,
            &qeff,
            &h0_qeff,
        )?;
        h0_qeff[atom] = saved_h0;
        h0_qeff_adjoint[atom] = (plus_h0 - minus_h0) / (2.0 * STEP);
    }

    Ok((qeff_adjoint, h0_qeff_adjoint))
}

fn gxtb_qvszp_basis_response_descriptors_for_structure(
    structure: &Structure,
    model: &GxtbModel,
    translations: ArrayView2<'_, Real>,
) -> Result<(Array1<Real>, Array1<Real>)> {
    let (qvszp_cn, _, _) = qvszp_coordination_numbers_with_derivatives(structure, translations)?;
    let positions = model.positions_from_structure(structure)?;
    let mut cache = GxtbModelCache::new(structure.natoms);
    model.solve_eeqbc2025_for_structure(
        structure,
        GxtbPrescfInput {
            positions: positions.view(),
            translations,
            external_potential: None,
            total_charge: structure.total_charge,
        },
        &mut cache,
    )?;
    Ok((qvszp_cn, cache.eeqbc2025.charges.clone()))
}

fn gxtb_qvszp_descriptor_lagrangian_scalar_for_structure(
    source_structure: &Structure,
    reference_mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
) -> Result<Real> {
    let (qvszp_cn, eeqbc_charges) = gxtb_qvszp_basis_response_descriptors_for_structure(
        source_structure,
        model,
        components.state.translations(),
    )?;
    let qvszp_cn_slice = qvszp_cn.as_slice().ok_or_else(|| {
        Error::InvalidInput("q-vSZP response CN descriptor array is not contiguous".to_string())
    })?;
    let eeqbc_charges_slice = eeqbc_charges.as_slice().ok_or_else(|| {
        Error::InvalidInput("q-vSZP response charge descriptor array is not contiguous".to_string())
    })?;

    gxtb_qvszp_total_electronic_lagrangian_scalar(
        reference_mol,
        model,
        components,
        spin_inputs,
        qvszp_cn_slice,
        eeqbc_charges_slice,
        eeqbc_charges_slice,
    )
}

/// Fixed-density EEQBC/q-vSZP descriptor response at a finite reference geometry.
///
/// This is the explicit O11 owner boundary for the pre-SCF charge/CN response.
/// The AO density and energy-weighted density channels are immutable inputs; the
/// returned gradient and strain derivative contain only the response caused by
/// the EEQBC and q-vSZP descriptors used to rebuild the normal and H0-adapted
/// bases. AO-integral, H0/ACP, and other explicit-coordinate derivatives remain
/// separate owners in the final derivative ladder.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbQvszpEeqbcFixedDensityResponse {
    pub gradient: Array2<Real>,
    pub sigma: Array2<Real>,
}

fn gxtb_fixed_density_hamiltonian_spin_inputs<'a>(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    density: &'a [Array2<Real>],
    xmat: &'a [Array2<Real>],
) -> Result<HamiltonianSpinInputs<'a>> {
    if density.len() != xmat.len() || !(1..=2).contains(&density.len()) {
        return Err(Error::InvalidInput(format!(
            "g-xTB fixed-density derivative needs matching one or two density/X channels, got density={} xmat={}",
            density.len(),
            xmat.len()
        )));
    }
    if components.state.atomic_numbers()
        != mol
            .elements
            .iter()
            .map(|element| element.atomic_number() as usize)
            .collect::<Vec<_>>()
    {
        return Err(Error::InvalidInput(
            "g-xTB fixed-density derivative structure does not match the prepared pre-SCF owner"
                .to_string(),
        ));
    }
    let nao = components.acp_basis.nao();
    for (channel, (density, xmat)) in density.iter().zip(xmat.iter()).enumerate() {
        if density.dim() != (nao, nao) || xmat.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB fixed-density derivative channel {channel} shape mismatch: density={:?} xmat={:?}, expected ({nao}, {nao})",
                density.dim(),
                xmat.dim()
            )));
        }
        if !density
            .iter()
            .chain(xmat.iter())
            .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB fixed-density derivative channel {channel} contains non-finite values"
            )));
        }
    }

    Ok(if density.len() == 1 {
        HamiltonianSpinInputs::restricted(&density[0], &xmat[0])
    } else {
        HamiltonianSpinInputs::unrestricted_factorized(&density[0], &density[1], &xmat[0], &xmat[1])
    })
}

/// Evaluate the analytic fixed-density EEQBC/q-vSZP descriptor owner.
pub fn gxtb_qvszp_eeqbc_fixed_density_response(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
    xmat: &[Array2<Real>],
) -> Result<GxtbQvszpEeqbcFixedDensityResponse> {
    if mol.periodic != mctc::io::PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "finite g-xTB EEQBC/q-vSZP response cannot be used for a periodic structure"
                .to_string(),
        ));
    }
    let spin_inputs = gxtb_fixed_density_hamiltonian_spin_inputs(mol, components, density, xmat)?;
    let mut gradient = Array2::<Real>::zeros((mol.natoms, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    add_gxtb_qvszp_basis_response_gradient_sigma(
        mol,
        model,
        components,
        &spin_inputs,
        GxtbQvszpNormalAdjointSource::ReconstructedDiagnostic,
        &mut gradient,
        &mut sigma,
    )?;
    Ok(GxtbQvszpEeqbcFixedDensityResponse { gradient, sigma })
}

/// Named finite fixed-density owners in the released H0/ACP writer sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbH0AcpFixedDensityResponse {
    pub eht_scaled_overlap: GxtbCartesianDerivativeComponent,
    pub eht_shell_distance_polynomial: GxtbCartesianDerivativeComponent,
    pub eht_cn_shell_energy: GxtbCartesianDerivativeComponent,
    pub acp_auxiliary_overlap: GxtbCartesianDerivativeComponent,
    pub acp_cn_coefficient: GxtbCartesianDerivativeComponent,
}

#[derive(Debug, Clone, PartialEq)]
struct GxtbAcpFixedDensityResponse {
    auxiliary_overlap: GxtbCartesianDerivativeComponent,
    cn_coefficient: GxtbCartesianDerivativeComponent,
}

impl GxtbH0AcpFixedDensityResponse {
    /// Exactly-once sum of the five explicit H0/ACP owners. The separate
    /// EEQBC/q-vSZP basis-adaptation owner is returned by
    /// `gxtb_qvszp_eeqbc_fixed_density_response`.
    pub fn total(&self) -> GxtbCartesianDerivativeComponent {
        let mut gradient = Array2::<Real>::zeros(self.eht_scaled_overlap.gradient.dim());
        let mut sigma = Array2::<Real>::zeros((3, 3));
        for owner in [
            &self.eht_scaled_overlap,
            &self.eht_shell_distance_polynomial,
            &self.eht_cn_shell_energy,
            &self.acp_auxiliary_overlap,
            &self.acp_cn_coefficient,
        ] {
            gradient += &owner.gradient;
            sigma += &owner.sigma;
        }
        GxtbCartesianDerivativeComponent { gradient, sigma }
    }
}

fn molecular_strain_derivative_from_gradient(
    structure: &Structure,
    gradient: &Array2<Real>,
) -> Array2<Real> {
    let mut sigma = Array2::<Real>::zeros((3, 3));
    for atom in 0..structure.natoms {
        let position = structure.positions[atom];
        let coords = [position.x, position.y, position.z];
        for row in 0..3 {
            for col in 0..3 {
                sigma[[row, col]] += gradient[[atom, row]] * coords[col];
            }
        }
    }
    sigma
}

fn gxtb_acp_fixed_density_response_from_charge_density(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    charge_density: ArrayView2<'_, Real>,
    internal_dcndr: ArrayView3<'_, Real>,
) -> Result<GxtbAcpFixedDensityResponse> {
    let acp = AcpModel::new(AcpParameters::from_gxtb_tables())?;
    let acp_source = components.acp_source.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "finite g-xTB ACP derivative is missing its prepared projector source".to_string(),
        )
    })?;
    let acp_components = acp.fixed_density_gradient_components_from_projector_source(
        mol,
        &components.acp_basis,
        components.state.coordination_numbers().internal(),
        acp_source,
        charge_density,
        internal_dcndr,
    )?;
    let overlap_sigma =
        molecular_strain_derivative_from_gradient(mol, &acp_components.auxiliary_overlap);
    let cn_sigma = molecular_strain_derivative_from_gradient(mol, &acp_components.cn_coefficient);
    Ok(GxtbAcpFixedDensityResponse {
        auxiliary_overlap: GxtbCartesianDerivativeComponent {
            gradient: acp_components.auxiliary_overlap,
            sigma: overlap_sigma,
        },
        cn_coefficient: GxtbCartesianDerivativeComponent {
            gradient: acp_components.cn_coefficient,
            sigma: cn_sigma,
        },
    })
}

/// Evaluate the two finite ACP Cartesian owners and the q-vSZP coefficient
/// adjoint in their exact shared AO--auxiliary traversal.
fn gxtb_acp_fixed_density_and_qvszp_basis_response_from_charge_density(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    charge_density: ArrayView2<'_, Real>,
    internal_dcndr: ArrayView3<'_, Real>,
    normal_derivative_cgtos: &[Vec<Cgto>],
) -> Result<(GxtbAcpFixedDensityResponse, Array1<Real>)> {
    let acp = AcpModel::new(AcpParameters::from_gxtb_tables())?;
    let acp_source = components.acp_source.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "finite g-xTB fused ACP derivative is missing its prepared projector source"
                .to_string(),
        )
    })?;
    let fused = acp.fixed_density_gradient_components_and_basis_derivative_from_projector_source(
        mol,
        &components.acp_basis,
        components.state.coordination_numbers().internal(),
        acp_source,
        charge_density,
        internal_dcndr,
        normal_derivative_cgtos,
    )?;
    let overlap_sigma =
        molecular_strain_derivative_from_gradient(mol, &fused.fixed_density.auxiliary_overlap);
    let cn_sigma =
        molecular_strain_derivative_from_gradient(mol, &fused.fixed_density.cn_coefficient);
    Ok((
        GxtbAcpFixedDensityResponse {
            auxiliary_overlap: GxtbCartesianDerivativeComponent {
                gradient: fused.fixed_density.auxiliary_overlap,
                sigma: overlap_sigma,
            },
            cn_coefficient: GxtbCartesianDerivativeComponent {
                gradient: fused.fixed_density.cn_coefficient,
                sigma: cn_sigma,
            },
        },
        fused.projected_overlap_basis_derivative,
    ))
}

/// Evaluate only the two ACP derivative destinations consumed by normal
/// finite g-xTB runtime. The combined H0/ACP diagnostic surface below also
/// evaluates three EHT destinations, which the fused normal H0 writer already
/// owns and must not rebuild.
fn gxtb_acp_fixed_density_response(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<GxtbAcpFixedDensityResponse> {
    let zero_xmat = density
        .iter()
        .map(|channel| Array2::<Real>::zeros(channel.dim()))
        .collect::<Vec<_>>();
    let spin_inputs =
        gxtb_fixed_density_hamiltonian_spin_inputs(mol, components, density, &zero_xmat)?;
    let charge_density = materialize_hamiltonian_matrix_input(spin_inputs.charge_density);
    let (_, internal_dcndr, _) =
        gxtb_internal_coordination_numbers_with_derivatives(mol, components.state.translations())?;
    gxtb_acp_fixed_density_response_from_charge_density(
        mol,
        components,
        charge_density.view(),
        internal_dcndr.view(),
    )
}

/// Evaluate the five explicit finite fixed-density H0/ACP derivative owners.
///
/// This is the O11.2d component surface. It uses the same prepared H0 and ACP
/// sources as normal runtime, holds the accepted AO density fixed, and leaves
/// q-vSZP coefficient adaptation to its already-gated O11.2b owner.
pub fn gxtb_h0_acp_fixed_density_response(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<GxtbH0AcpFixedDensityResponse> {
    if mol.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "finite g-xTB H0/ACP response cannot be used for a periodic structure".to_string(),
        ));
    }
    let zero_xmat = density
        .iter()
        .map(|channel| Array2::<Real>::zeros(channel.dim()))
        .collect::<Vec<_>>();
    let spin_inputs =
        gxtb_fixed_density_hamiltonian_spin_inputs(mol, components, density, &zero_xmat)?;
    let h0 = CoreHamiltonian::new_gxtb(mol, &components.h0_basis)?;
    let shell_selfenergy = gxtb_h0_shell_selfenergy_from_internal_cn(
        &h0,
        &components.h0_basis,
        mol,
        &components.state,
    )?;
    let mut dsedcn = vec![0.0; components.h0_basis.nsh];
    for atom in 0..mol.natoms {
        let type_idx = components.h0_basis.atom_types[atom];
        let shell_start = components.h0_basis.ish_at[atom];
        for local_shell in 0..components.h0_basis.nsh_at[atom] {
            dsedcn[shell_start + local_shell] = -h0.kcn[[local_shell, type_idx]];
        }
    }
    let context = build_hamiltonian_derivative_context(mol, &components.h0_basis, 1.0e-12)?;
    let eht = h0.gxtb_fixed_density_eht_derivative_components(
        mol,
        &context,
        &components.h0_basis,
        spin_inputs.charge_density,
        &shell_selfenergy,
        &dsedcn,
    )?;

    let (_, internal_dcndr, internal_dcnd_l) =
        gxtb_internal_coordination_numbers_with_derivatives(mol, components.state.translations())?;
    let mut eht_cn_gradient = Array2::<Real>::zeros((mol.natoms, 3));
    let mut eht_cn_sigma = Array2::<Real>::zeros((3, 3));
    for moved_atom in 0..mol.natoms {
        for cn_atom in 0..mol.natoms {
            for cart in 0..3 {
                eht_cn_gradient[[moved_atom, cart]] += internal_dcndr[[cart, moved_atom, cn_atom]]
                    * eht.cn_shell_energy_d_edcn[cn_atom];
            }
        }
    }
    for cn_atom in 0..mol.natoms {
        for row in 0..3 {
            for col in 0..3 {
                eht_cn_sigma[[row, col]] +=
                    internal_dcnd_l[[row, col, cn_atom]] * eht.cn_shell_energy_d_edcn[cn_atom];
            }
        }
    }

    let charge_density = materialize_hamiltonian_matrix_input(spin_inputs.charge_density);
    let acp = gxtb_acp_fixed_density_response_from_charge_density(
        mol,
        components,
        charge_density.view(),
        internal_dcndr.view(),
    )?;

    Ok(GxtbH0AcpFixedDensityResponse {
        eht_scaled_overlap: eht.scaled_overlap,
        eht_shell_distance_polynomial: eht.shell_distance_polynomial,
        eht_cn_shell_energy: GxtbCartesianDerivativeComponent {
            gradient: eht_cn_gradient,
            sigma: eht_cn_sigma,
        },
        acp_auxiliary_overlap: acp.auxiliary_overlap,
        acp_cn_coefficient: acp.cn_coefficient,
    })
}

/// Evaluate the distinct released `get_anisotropy_gradient` owner at fixed AO
/// density and fixed local-dipole adjoint.
pub fn gxtb_h0_anisotropy_fixed_density_field_adjoint(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<Array2<Real>> {
    let zero_xmat = density
        .iter()
        .map(|channel| Array2::<Real>::zeros(channel.dim()))
        .collect::<Vec<_>>();
    let spin_inputs =
        gxtb_fixed_density_hamiltonian_spin_inputs(mol, components, density, &zero_xmat)?;
    let charge_density = materialize_hamiltonian_matrix_input(spin_inputs.charge_density);
    if mol.periodic == PeriodicBoundary::None {
        // With only the central molecular image, the prepared dense normal-
        // basis multipoles retain the complete local-centered operator.  The
        // explicit image traversal is required only for PBC, where summed
        // dense dipoles lose the released same-atom image split.
        Ok(gxtb_h0_local_centered_anisotropy_field_adjoint(
            &components.acp_basis,
            mol,
            &components.scf_integrals,
            charge_density.view(),
        )?)
    } else {
        Ok(compute_multipole_fused_local_centered_vector_field_adjoint(
            &components.acp_basis,
            mol,
            mol.lattice.as_ref(),
            charge_density.view(),
        )?)
    }
}

/// Evaluate the distinct released `get_anisotropy_gradient` owner at fixed AO
/// density and fixed local-dipole adjoint.
pub fn gxtb_h0_anisotropy_fixed_density_field_response(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<GxtbCartesianDerivativeComponent> {
    let field_adjoint = gxtb_h0_anisotropy_fixed_density_field_adjoint(mol, components, density)?;
    Ok(gxtb_h0_anisotropy_field_gradient(
        mol,
        field_adjoint.view(),
    )?)
}

/// Fixed-field AO integral and local-origin shift response owned by the
/// released H0 Hamiltonian-gradient writer.
pub fn gxtb_h0_anisotropy_fixed_field_integral_response(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<GxtbCartesianDerivativeComponent> {
    let zero_xmat = density
        .iter()
        .map(|channel| Array2::<Real>::zeros(channel.dim()))
        .collect::<Vec<_>>();
    let spin_inputs =
        gxtb_fixed_density_hamiltonian_spin_inputs(mol, components, density, &zero_xmat)?;
    let charge_density = materialize_hamiltonian_matrix_input(spin_inputs.charge_density);
    gxtb_h0_anisotropy_fixed_field_integral_response_from_charge_density(
        mol,
        components,
        charge_density.view(),
        None,
    )
}

/// Replay one provenance-selected atom/image reduction of the fixed-field H0
/// anisotropy writer.
///
/// This is a diagnostic narrowing of the ordinary traversal, not a production
/// selector. `density` retains the public fixed-density convention: one
/// restricted charge channel or two alpha/beta channels.
pub fn gxtb_h0_anisotropy_fixed_field_integral_pair_response(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
    iat: usize,
    jat: usize,
    vector: [Real; 3],
) -> Result<GxtbCartesianDerivativeComponent> {
    let zero_xmat = density
        .iter()
        .map(|channel| Array2::<Real>::zeros(channel.dim()))
        .collect::<Vec<_>>();
    let spin_inputs =
        gxtb_fixed_density_hamiltonian_spin_inputs(mol, components, density, &zero_xmat)?;
    let charge_density = materialize_hamiltonian_matrix_input(spin_inputs.charge_density);
    gxtb_h0_anisotropy_fixed_field_integral_response_from_charge_density(
        mol,
        components,
        charge_density.view(),
        Some((iat, jat, vector)),
    )
}

fn gxtb_h0_anisotropy_fixed_field_integral_response_from_charge_density(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    charge_density: ArrayView2<'_, Real>,
    isolated_pair: Option<(usize, usize, [Real; 3])>,
) -> Result<GxtbCartesianDerivativeComponent> {
    let field = gxtb_h0_binary_anisotropy_field(mol)?;
    let context = build_hamiltonian_derivative_context(mol, &components.acp_basis, 1.0e-12)?;
    let context = if let Some((iat, jat, vector)) = isolated_pair {
        context.isolated_pair_matching_vector(mol, &components.acp_basis, iat, jat, vector)?
    } else {
        context
    };
    Ok(gxtb_h0_local_centered_anisotropy_fixed_field_derivative(
        &components.acp_basis,
        mol,
        &context,
        field.view(),
        charge_density,
    )?)
}

/// Direct fixed-state replay of the released fused H0 writer.
///
/// This is a diagnostic component constructor, not an alternate runtime path.
/// Callers provide the exact density, energy-weighted density, and finalized
/// potential observed at the H0 entry. As in local tblite
/// `xtb/singlepoint.f90`, unrestricted H0-entry planes are already represented
/// as charge/magnetization after `updown_to_magnet`; they are not alpha/beta
/// orbital channels. Passing an explicit zero density or X matrix isolates the
/// two linear x86 mutation contracts without introducing a production selector
/// or fallback.
pub fn gxtb_fused_h0_fixed_state_response(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
    xmat: &[Array2<Real>],
    potential: &Potential,
    integral_cutoff: Real,
) -> Result<GxtbCartesianDerivativeComponent> {
    gxtb_fused_h0_fixed_state_response_impl(
        mol,
        components,
        density,
        xmat,
        potential,
        integral_cutoff,
        None,
        true,
    )
}

/// Periodic-only facade for the fixed-state fused H0 replay.
pub fn gxtb_periodic_fused_h0_fixed_state_response(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
    xmat: &[Array2<Real>],
    potential: &Potential,
    integral_cutoff: Real,
) -> Result<GxtbCartesianDerivativeComponent> {
    if mol.periodic == PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "fused periodic H0 replay requires a periodic structure".to_string(),
        ));
    }
    gxtb_fused_h0_fixed_state_response_impl(
        mol,
        components,
        density,
        xmat,
        potential,
        integral_cutoff,
        None,
        true,
    )
}

/// Replay exactly one atom/image reduction from the released fused H0 worker.
///
/// This provenance diagnostic selects a pair from the ordinary derivative
/// context by atom identity and physical displacement, then executes the same
/// dual-basis contraction and fixed-field integral response used by the
/// released H0 writer. It excludes only the distinct post-H0 field-coordinate
/// writer. It is not a fallback or a selectable production route.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_periodic_fused_h0_fixed_state_pair_response(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
    xmat: &[Array2<Real>],
    potential: &Potential,
    integral_cutoff: Real,
    iat: usize,
    jat: usize,
    vector: [Real; 3],
) -> Result<GxtbCartesianDerivativeComponent> {
    if mol.periodic == PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "fused periodic H0 pair replay requires a periodic structure".to_string(),
        ));
    }
    gxtb_fused_h0_fixed_state_response_impl(
        mol,
        components,
        density,
        xmat,
        potential,
        integral_cutoff,
        Some((iat, jat, vector)),
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn gxtb_fused_h0_fixed_state_response_impl(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
    xmat: &[Array2<Real>],
    potential: &Potential,
    integral_cutoff: Real,
    isolated_pair: Option<(usize, usize, [Real; 3])>,
    include_anisotropy_field: bool,
) -> Result<GxtbCartesianDerivativeComponent> {
    let validated_spin_inputs =
        gxtb_fixed_density_hamiltonian_spin_inputs(mol, components, density, xmat)?;
    // This replay surface consumes arrays captured at the released H0 entry,
    // which occurs after Fortran `updown_to_magnet(wfn%density)` and
    // `updown_to_magnet(wdensity)`. Normal Rust runtime starts from alpha/beta
    // wavefunction channels and performs the equivalent factorization in
    // `build_h0_derivative_inputs`; do not apply that transform a second time
    // to the captured charge/magnetization planes here. The H0 worker consumes
    // only charge X (plane zero), exactly as local tblite does.
    let spin_inputs = if density.len() == 2 {
        HamiltonianSpinInputs::unrestricted(&density[0], &density[1], &xmat[0])
    } else {
        validated_spin_inputs
    };
    let nao = components.acp_basis.nao();
    let nsh = components.acp_basis.nsh;
    let nspin = density.len();
    if potential.nspin != nspin
        || potential.nat != mol.natoms
        || potential.nsh != nsh
        || potential.nao != nao
        || potential.vat.dim() != (mol.natoms, nspin)
        || potential.vsh.dim() != (nsh, nspin)
        || potential.vao.dim() != (nao, nspin)
        || potential.vdp.dim() != (3, mol.natoms, nspin)
        || potential.vqp.dim() != (6, mol.natoms, nspin)
    {
        return Err(Error::InvalidInput(format!(
            "fused H0 replay potential shape mismatch for nspin={nspin}, nat={}, nsh={nsh}, nao={nao}",
            mol.natoms
        )));
    }
    let finalized = FinalizedScfPotential {
        nspin,
        nat: mol.natoms,
        nsh,
        nao,
        vat: &potential.vat,
        vsh: &potential.vsh,
        vao: &potential.vao,
        vdp: &potential.vdp,
        vqp: &potential.vqp,
    };
    let h0 = CoreHamiltonian::new_gxtb(mol, &components.h0_basis)?;
    let shell_selfenergy = gxtb_h0_shell_selfenergy_from_internal_cn(
        &h0,
        &components.h0_basis,
        mol,
        &components.state,
    )?;
    let mut dsedcn = vec![0.0; components.h0_basis.nsh];
    for atom in 0..mol.natoms {
        let type_idx = components.h0_basis.atom_types[atom];
        let shell_start = components.h0_basis.ish_at[atom];
        for local_shell in 0..components.h0_basis.nsh_at[atom] {
            dsedcn[shell_start + local_shell] = -h0.kcn[[local_shell, type_idx]];
        }
    }
    let context = build_hamiltonian_derivative_context(mol, &components.h0_basis, integral_cutoff)?;
    let context = if let Some((iat, jat, vector)) = isolated_pair {
        context.isolated_pair_matching_vector(mol, &components.h0_basis, iat, jat, vector)?
    } else {
        context
    };
    let mut d_edcn = Array1::<Real>::zeros(mol.natoms);
    let mut gradient = Array2::<Real>::zeros((mol.natoms, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    let mut workspace = HamiltonianGradientWorkspace::default();
    h0.get_gxtb_hamiltonian_gradient_into_dual_basis(
        mol,
        &context,
        &components.h0_basis,
        &components.acp_basis,
        &spin_inputs,
        &finalized,
        &shell_selfenergy,
        &dsedcn,
        &mut d_edcn,
        &mut gradient,
        &mut sigma,
        &mut workspace,
    )?;
    if include_anisotropy_field {
        // Captured released H0-entry planes have already undergone Fortran's
        // in-place `updown_to_magnet`: plane zero is charge density, not alpha
        // density. Reusing the alpha/beta fixed-density facade here would add
        // the magnetization plane to charge a second time. Keep this replay on
        // the same exact charge view consumed by the fused H0 worker above.
        let charge_density = materialize_hamiltonian_matrix_input(spin_inputs.charge_density);
        let fixed_field = gxtb_h0_anisotropy_fixed_field_integral_response_from_charge_density(
            mol,
            components,
            charge_density.view(),
            isolated_pair,
        )?;
        gradient += &fixed_field.gradient;
        sigma += &fixed_field.sigma;
    }
    Ok(GxtbCartesianDerivativeComponent { gradient, sigma })
}

/// Fixed-field scalar boundary for the H0 anisotropy integral/shift writer.
/// The reference field and accepted AO density remain frozen while only the
/// AO integrals and local center shift follow `source_structure`.
pub fn gxtb_h0_anisotropy_fixed_field_integral_lagrangian(
    source_structure: &Structure,
    reference_mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<Real> {
    if source_structure.natoms != reference_mol.natoms
        || source_structure.elements != reference_mol.elements
    {
        return Err(Error::InvalidInput(
            "g-xTB fixed-field H0 anisotropy source and reference structures must preserve atom order"
                .to_string(),
        ));
    }
    let zero_xmat = density
        .iter()
        .map(|channel| Array2::<Real>::zeros(channel.dim()))
        .collect::<Vec<_>>();
    let spin_inputs =
        gxtb_fixed_density_hamiltonian_spin_inputs(reference_mol, components, density, &zero_xmat)?;
    let charge_density = materialize_hamiltonian_matrix_input(spin_inputs.charge_density);
    let field = gxtb_h0_binary_anisotropy_field(reference_mol)?;
    let integrals = build_integral_bundle_for_structure(&components.acp_basis, source_structure)?;
    let mut hamiltonian = Array2::<Real>::zeros(charge_density.dim());
    apply_gxtb_h0_local_centered_anisotropy_field(
        &mut hamiltonian,
        &components.acp_basis,
        source_structure,
        field.view(),
        &integrals,
    )?;
    trace_matrix_product(
        &charge_density,
        &hamiltonian,
        "g-xTB fixed-field H0 anisotropy integral Lagrangian",
    )
}

/// Field-only displaced scalar for the distinct released anisotropy-gradient
/// writer. The AO local-dipole adjoint is frozen at the reference geometry;
/// its integral/shift response belongs to the preceding H0 writer.
pub fn gxtb_h0_anisotropy_fixed_density_field_lagrangian(
    source_structure: &Structure,
    reference_mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<Real> {
    let zero_xmat = density
        .iter()
        .map(|channel| Array2::<Real>::zeros(channel.dim()))
        .collect::<Vec<_>>();
    let spin_inputs =
        gxtb_fixed_density_hamiltonian_spin_inputs(reference_mol, components, density, &zero_xmat)?;
    let charge_density = materialize_hamiltonian_matrix_input(spin_inputs.charge_density);
    let field_adjoint = compute_multipole_fused_local_centered_vector_field_adjoint(
        &components.acp_basis,
        reference_mol,
        reference_mol.lattice.as_ref(),
        charge_density.view(),
    )?;
    let field = gxtb_h0_binary_anisotropy_field(source_structure)?;
    Ok(field
        .iter()
        .zip(field_adjoint.iter())
        .map(|(field, adjoint)| field * adjoint)
        .sum())
}

/// Evaluate the finite fixed-density `E_EHT + E_ACP` scalar at a displaced
/// explicit geometry while retaining the accepted pre-SCF descriptor owners.
///
/// Internal CN is regenerated because it is an H0/ACP physical owner. EEQBC,
/// q-vSZP, and D4 descriptor channels remain fixed so their geometry response
/// is neither duplicated nor hidden inside this O11.2d scalar.
pub fn gxtb_h0_acp_fixed_density_lagrangian(
    source_structure: &Structure,
    reference_mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<Real> {
    let components = gxtb_h0_acp_fixed_density_component_lagrangian(
        source_structure,
        reference_mol,
        model,
        components,
        density,
    )?;
    Ok(components.eht + components.acp)
}

/// Split displaced fixed-density scalar used to localize the O11.2d H0/ACP
/// component gate without changing the runtime owner set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbH0AcpFixedDensityComponentLagrangian {
    pub eht: Real,
    pub acp: Real,
}

pub fn gxtb_h0_acp_fixed_density_component_lagrangian(
    source_structure: &Structure,
    reference_mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<GxtbH0AcpFixedDensityComponentLagrangian> {
    if source_structure.natoms != reference_mol.natoms
        || source_structure.elements != reference_mol.elements
    {
        return Err(Error::InvalidInput(
            "g-xTB H0/ACP displaced scalar must preserve atom identities".to_string(),
        ));
    }
    let zero_xmat = density
        .iter()
        .map(|channel| Array2::<Real>::zeros(channel.dim()))
        .collect::<Vec<_>>();
    let spin_inputs =
        gxtb_fixed_density_hamiltonian_spin_inputs(reference_mol, components, density, &zero_xmat)?;
    let total_density = materialize_hamiltonian_matrix_input(spin_inputs.charge_density);
    let (internal_cn, _, _) = gxtb_internal_coordination_numbers_with_derivatives(
        source_structure,
        components.state.translations(),
    )?;
    let positions = model.positions_from_structure(source_structure)?;
    let state = model.pre_scf_state(
        positions.view(),
        components.state.translations(),
        GxtbCoordinationNumberInput {
            eeqbc: components.state.coordination_numbers().eeqbc(),
            qvszp: components.state.coordination_numbers().qvszp(),
            internal: internal_cn.as_slice(),
            d4s_rev: components.state.coordination_numbers().d4s_rev(),
        },
        components.state.qvszp_charges(),
        components.state.eeqbc_charges(),
    )?;
    let table = gxtb_qvszp_basis_table();
    let h0_basis = table.gxtb_h0_basis_set(source_structure, state.h0_qvszp_effective_charges())?;
    let acp_basis =
        table.gxtb_descriptor_basis_set(source_structure, state.qvszp_effective_charges())?;
    let h0_integrals = build_integral_bundle_for_structure(&h0_basis, source_structure)?;
    let one_electron = model
        .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_and_translations(
            source_structure,
            &h0_basis,
            h0_integrals,
            &acp_basis,
            &state,
            state.translations(),
        )?;
    let energy = one_electron.energy(total_density.view())?;
    Ok(GxtbH0AcpFixedDensityComponentLagrangian {
        eht: energy.e_eht,
        acp: energy.e_acp,
    })
}

/// Nine named explicit-coordinate owners closed by O11.3a.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbTbAesFixedDensityResponse {
    pub tb1: GxtbCartesianDerivativeComponent,
    pub tb2: GxtbCartesianDerivativeComponent,
    pub tb3: GxtbCartesianDerivativeComponent,
    pub tb4: GxtbCartesianDerivativeComponent,
    pub aes_charge_dipole: GxtbCartesianDerivativeComponent,
    pub aes_dipole_dipole: GxtbCartesianDerivativeComponent,
    pub aes_charge_quadrupole: GxtbCartesianDerivativeComponent,
    pub aes_dipole_quadrupole: GxtbCartesianDerivativeComponent,
    pub aes_quadrupole_quadrupole: GxtbCartesianDerivativeComponent,
}

fn component_with_molecular_sigma(
    structure: &Structure,
    gradient: Array2<Real>,
) -> GxtbCartesianDerivativeComponent {
    let sigma = molecular_strain_derivative_from_gradient(structure, &gradient);
    GxtbCartesianDerivativeComponent { gradient, sigma }
}

/// Push one AES rank's dipole-response-scale adjoint through the internal-CN
/// chain rule into that rank's gradient and sigma destinations.
fn apply_aes_scale_adjoint_cn_chain(
    structure: &Structure,
    scale_adjoint: &[Real],
    scale_dcn: &[Real],
    internal_dcndr: ArrayView3<'_, Real>,
    internal_dcnd_l: ArrayView3<'_, Real>,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) {
    for cn_atom in 0..structure.natoms {
        let d_edcn = scale_adjoint[cn_atom] * scale_dcn[cn_atom];
        for moved_atom in 0..structure.natoms {
            for cart in 0..3 {
                gradient[[moved_atom, cart]] +=
                    internal_dcndr[[cart, moved_atom, cn_atom]] * d_edcn;
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                sigma[[row, col]] += internal_dcnd_l[[row, col, cn_atom]] * d_edcn;
            }
        }
    }
}

/// Evaluate TB1-TB4 and all five AES rank owners at fixed accepted density.
pub fn gxtb_tb_aes_fixed_density_response(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<GxtbTbAesFixedDensityResponse> {
    let wfn = model.fixed_density_wavefunction_from_density_channels(
        mol,
        &components.acp_basis,
        &components.scf_integrals,
        density,
    )?;
    let atomic_charges = wfn.qat.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB TB/AES response is missing accepted atomic charges".to_string())
    })?;
    let shell_charges = wfn.qsh.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB TB/AES response is missing accepted shell charges".to_string())
    })?;
    let dipoles = wfn.dpat.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB TB/AES response is missing accepted dipoles".to_string())
    })?;
    let quadrupoles = wfn.qpat.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB TB/AES response is missing accepted quadrupoles".to_string())
    })?;
    gxtb_tb_aes_response_from_accepted_moments(
        mol,
        model,
        components,
        atomic_charges,
        shell_charges,
        dipoles,
        quadrupoles,
    )
}

/// Evaluate the released TB1-TB4/AES derivative writer from one accepted
/// charge-and-multipole state.
///
/// This is the ownership boundary used by the periodic derivative ledger.  A
/// density-driven caller must reconstruct `qat`, `qsh`, `dpat`, and `qpat`
/// together, then call this function once; no channel may be silently rebuilt
/// from a different density or SCF cycle.
pub fn gxtb_tb_aes_response_from_accepted_moments(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    atomic_charges: &Array1<Real>,
    shell_charges: &Array1<Real>,
    dipoles: &Array2<Real>,
    quadrupoles: &Array2<Real>,
) -> Result<GxtbTbAesFixedDensityResponse> {
    let mut shell_tb = grad_stage("tbaes.shell_tb_runtime", || {
        model.shell_tb_runtime_from_pre_scf_state(mol, &components.acp_basis, &components.state)
    })?;
    let aes = grad_stage("tbaes.aes_model", || {
        model.aes_from_pre_scf_state_with_gxtb_defaults(mol, &components.state)
    })?;
    gxtb_tb_aes_response_from_live_accepted_moments(
        mol,
        components,
        &mut shell_tb,
        &aes,
        atomic_charges,
        shell_charges,
        dipoles,
        quadrupoles,
    )
}

fn gxtb_tb_aes_response_from_live_accepted_moments(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    shell_tb: &mut GxtbShellTbRuntime,
    aes: &crate::xtb::gxtb_aes::GxtbAnisotropicElectrostatics,
    atomic_charges: &Array1<Real>,
    shell_charges: &Array1<Real>,
    dipoles: &Array2<Real>,
    quadrupoles: &Array2<Real>,
) -> Result<GxtbTbAesFixedDensityResponse> {
    if atomic_charges.len() != mol.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB accepted atomic-charge extent mismatch: got {}, expected {}",
            atomic_charges.len(),
            mol.natoms
        )));
    }
    if shell_charges.len() != components.acp_basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB accepted shell-charge extent mismatch: got {}, expected {}",
            shell_charges.len(),
            components.acp_basis.nsh
        )));
    }
    if dipoles.dim() != (3, mol.natoms) {
        return Err(Error::InvalidInput(format!(
            "g-xTB accepted dipole extent mismatch: got {:?}, expected (3, {})",
            dipoles.dim(),
            mol.natoms
        )));
    }
    if quadrupoles.dim() != (6, mol.natoms) {
        return Err(Error::InvalidInput(format!(
            "g-xTB accepted quadrupole extent mismatch: got {:?}, expected (6, {})",
            quadrupoles.dim(),
            mol.natoms
        )));
    }
    let internal_coordination = components
        .internal_coordination_derivatives
        .as_ref()
        .ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB TB/AES response is missing the prepared internal-CN derivative bundle"
                    .to_string(),
            )
        })?;
    let internal_cn = internal_coordination.coordination_numbers();
    let internal_dcndr = internal_coordination.cartesian_derivatives();
    let internal_dcnd_l = internal_coordination.lattice_derivatives();
    let tb = grad_stage("tbaes.shell_tb_gradient", || {
        shell_tb.fixed_charge_explicit_gradient_with_cn_lattice_derivatives(
            mol,
            &components.acp_basis,
            internal_cn,
            internal_dcndr,
            internal_dcnd_l,
            atomic_charges.view(),
            shell_charges.view(),
        )
    })?;
    let contiguous_charges = atomic_charges.as_slice().ok_or_else(|| {
        Error::InvalidInput("g-xTB AES accepted charges are not contiguous".to_string())
    })?;
    // Finite and periodic structures each take their native fused traversal.
    // The periodic dispatcher has three active Ewald ranks and two exact-zero
    // ranks; both direct and reciprocal image work are visited once. Legacy
    // weight-selected traversals remain test-only parity oracles and cannot
    // replace this production owner.
    let ranks = grad_stage("tbaes.aes_rank_sweep", || {
        if mol.periodic == PeriodicBoundary::None {
            aes.finite_rank_gradient_sigma_and_scale_adjoints(
                mol,
                contiguous_charges,
                dipoles,
                quadrupoles,
            )
        } else {
            aes.periodic_rank_gradient_sigma_and_scale_adjoints(
                mol,
                contiguous_charges,
                dipoles,
                quadrupoles,
            )
        }
    })?;
    let scale_dcn = gxtb_aes_dipole_response_scale_cn_derivatives(mol, internal_cn)?;
    let GxtbAesRankDerivatives {
        gradient,
        sigma,
        scale_adjoint,
    } = ranks;
    let aes_components = grad_stage("tbaes.aes_cn_chain", || {
        gradient
            .into_iter()
            .zip(sigma)
            .zip(scale_adjoint)
            .map(|((mut gradient, mut sigma), scale_adjoint)| {
                apply_aes_scale_adjoint_cn_chain(
                    mol,
                    scale_adjoint.as_slice().expect("contiguous AES adjoint"),
                    &scale_dcn,
                    internal_dcndr,
                    internal_dcnd_l,
                    &mut gradient,
                    &mut sigma,
                );
                GxtbCartesianDerivativeComponent { gradient, sigma }
            })
            .collect::<Vec<_>>()
    });
    let (tb1, tb2) = if mol.periodic != PeriodicBoundary::None {
        // Periodic TB1 and TB2 now use exactly the same kernel owners as their
        // scalar energies and SCF potentials.  This removes the former
        // released-writer shortcut, which mixed the TB2 kernel into the TB1
        // fixed-reference cross term and omitted the CN-dependent Hubbard
        // response.
        let tb1 = GxtbCartesianDerivativeComponent {
            gradient: &tb.first_order_onsite + &tb.first_order_offsite,
            sigma: &tb.first_order_onsite_sigma + &tb.first_order_offsite_sigma,
        };
        let tb2 = GxtbCartesianDerivativeComponent {
            gradient: tb.second_order.clone(),
            sigma: tb.second_order_sigma.clone(),
        };
        (tb1, tb2)
    } else {
        (
            component_with_molecular_sigma(mol, &tb.first_order_onsite + &tb.first_order_offsite),
            component_with_molecular_sigma(mol, tb.second_order.clone()),
        )
    };
    let mut aes_components = aes_components.into_iter();
    Ok(GxtbTbAesFixedDensityResponse {
        tb1,
        tb2,
        tb3: component_with_molecular_sigma(mol, tb.third_order),
        tb4: component_with_molecular_sigma(mol, tb.fourth_order),
        aes_charge_dipole: aes_components.next().unwrap(),
        aes_dipole_dipole: aes_components.next().unwrap(),
        aes_charge_quadrupole: aes_components.next().unwrap(),
        aes_dipole_quadrupole: aes_components.next().unwrap(),
        aes_quadrupole_quadrupole: aes_components.next().unwrap(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbTbAesFixedDensityLagrangian {
    pub values: [Real; 9],
}

/// Displaced fixed-charge/fixed-moment scalar for the nine O11.3a owners.
pub fn gxtb_tb_aes_fixed_density_lagrangian(
    source_structure: &Structure,
    reference_mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<GxtbTbAesFixedDensityLagrangian> {
    let wfn = model.fixed_density_wavefunction_from_density_channels(
        reference_mol,
        &components.acp_basis,
        &components.scf_integrals,
        density,
    )?;
    let atomic_charges = wfn.qat.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB displaced TB/AES scalar is missing atomic charges".to_string())
    })?;
    let shell_charges = wfn.qsh.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB displaced TB/AES scalar is missing shell charges".to_string())
    })?;
    let dipoles = wfn.dpat.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB displaced TB/AES scalar is missing dipoles".to_string())
    })?;
    let quadrupoles = wfn.qpat.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB displaced TB/AES scalar is missing quadrupoles".to_string())
    })?;
    let (internal_cn, _, _) = gxtb_internal_coordination_numbers_with_derivatives(
        source_structure,
        components.state.translations(),
    )?;
    let table = gxtb_qvszp_basis_table();
    let basis = table
        .gxtb_descriptor_basis_set(source_structure, components.state.qvszp_effective_charges())?;
    let mut shell_tb = GxtbShellTbRuntime::from_gxtb_tables_with_translations(
        source_structure,
        &basis,
        internal_cn.as_slice(),
        components.state.translations(),
    )?;
    let mut fixed_wfn = Wavefunction::default();
    fixed_wfn.qat = vec![atomic_charges.clone()];
    fixed_wfn.qsh = vec![shell_charges.clone()];
    let tb = shell_tb.energy(&basis, &fixed_wfn)?;
    let aes = crate::xtb::gxtb_aes::GxtbAnisotropicElectrostatics::from_gxtb_tables_with_coordination_numbers(
        source_structure,
        internal_cn.as_slice(),
    )?;
    let aes_terms = aes.energy_terms(
        source_structure,
        atomic_charges.as_slice().ok_or_else(|| {
            Error::InvalidInput("g-xTB displaced AES charges are not contiguous".to_string())
        })?,
        dipoles,
        quadrupoles,
    )?;
    Ok(GxtbTbAesFixedDensityLagrangian {
        values: [
            tb.first_order_onsite,
            tb.first_order_offsite + tb.second_order,
            tb.third_order,
            tb.fourth_order,
            aes_terms.charge_dipole,
            aes_terms.dipole_dipole,
            aes_terms.charge_quadrupole,
            aes_terms.dipole_quadrupole,
            aes_terms.quadrupole_quadrupole,
        ],
    })
}

/// Released `get_kgrad` fixed-density derivative destinations.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbReleasedExchangeFixedDensityResponse {
    /// Direct x86 exchange-gradient writer: shell-gamma/Mulliken plus BO.
    pub explicit_mulliken_bocorr: GxtbCartesianDerivativeComponent,
    /// AO-overlap response handed downstream to the final Pulay owner.
    pub overlap_handoff: GxtbCartesianDerivativeComponent,
    /// AO-overlap adjoint retained in the released wdensity scratch and
    /// consumed by the downstream fused H0 derivative writer.
    pub overlap_handoff_adjoint: Array2<Real>,
    /// Shell-potential overlap response consumed by the downstream finalized
    /// H0 potential writer.  This is distinct from the direct `get_kgrad`
    /// destinations above, but belongs to the same released exchange scalar.
    pub shell_potential_overlap: GxtbCartesianDerivativeComponent,
    /// Shell-scalar response handed to the downstream H0 potential owner.
    ///
    /// The released exchange Fock applies this source with the exchange sign,
    /// while `get_hamiltonian_gradient` receives the positive source in its
    /// finalized shell/AO potential.  Keeping the value explicit prevents the
    /// SCF Fock and derivative handoffs from being conflated.
    pub shell_potential_handoff: Array1<Real>,
}

#[derive(Debug, Clone, PartialEq)]
struct GxtbReleasedExchangeRuntimeDerivative {
    explicit_mulliken_bocorr: GxtbCartesianDerivativeComponent,
    overlap_handoff_adjoint: Array2<Real>,
}

impl GxtbReleasedExchangeFixedDensityResponse {
    pub fn total(&self) -> GxtbCartesianDerivativeComponent {
        sum_gxtb_cartesian_components(
            self.explicit_mulliken_bocorr.gradient.nrows(),
            &[
                &self.explicit_mulliken_bocorr,
                &self.overlap_handoff,
                &self.shell_potential_overlap,
            ],
        )
    }
}

/// Apply the released periodic exchange writer's 3D sigma assignment.
///
/// Focused x86 decompilation and live return deltas show that
/// `get_gmulliken_derivs_3d` leaves the atomic gradient unchanged and assigns
/// the first three atom-gradient vectors to the three sigma columns.  The
/// subsequent `get_gbocorr_derivs_3d` repeats the same assignment, so applying
/// this operation twice is idempotent.  Neither 3D worker consumes the two
/// `get_kgrad` derivative matrices.
///
/// The released Fortran worker reads nine contiguous values even when fewer
/// than three atoms exist.  That is an out-of-bounds binary artifact, not a
/// physical owner.  Rust preserves every defined source value and explicitly
/// zeroes unavailable columns; the two-atom raw-lattice tail remains an O12.5
/// portability/parity obligation rather than unsafe memory access.
pub fn apply_gxtb_released_periodic_exchange_3d_sigma_assignment(
    gradient: &Array2<Real>,
    sigma: &mut Array2<Real>,
) -> Result<()> {
    if gradient.ncols() != 3 || sigma.dim() != (3, 3) {
        return Err(Error::InvalidInput(format!(
            "released periodic exchange 3D assignment needs (nat,3)/(3,3) targets, got {:?}/{:?}",
            gradient.dim(),
            sigma.dim()
        )));
    }
    sigma.fill(0.0);
    for atom in 0..gradient.nrows().min(3) {
        for axis in 0..3 {
            sigma[[axis, atom]] = gradient[[atom, axis]];
        }
    }
    Ok(())
}

fn shell_potential_overlap_directional_response(
    basis: &BasisSet,
    charge_density: &Array2<Real>,
    shell_potential: &Array1<Real>,
    overlap_derivative: &Array2<Real>,
) -> Result<Real> {
    let shape = (basis.nao, basis.nao);
    if charge_density.dim() != shape || overlap_derivative.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "shell-potential overlap response needs AO shape {shape:?}, got density {:?} and dS {:?}",
            charge_density.dim(),
            overlap_derivative.dim(),
        )));
    }
    if shell_potential.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "shell-potential overlap response has {} shell values, expected {}",
            shell_potential.len(),
            basis.nsh,
        )));
    }
    let mut value = 0.0;
    for mu in 0..basis.nao {
        let potential = shell_potential[basis.ao2sh[mu]];
        for nu in 0..basis.nao {
            value -= potential * charge_density[[mu, nu]] * overlap_derivative[[nu, mu]];
        }
    }
    Ok(value)
}

fn fixed_density_shell_potential_overlap_response(
    mol: &Structure,
    basis: &BasisSet,
    density: &[Array2<Real>],
    shell_potential: &Array1<Real>,
) -> Result<GxtbCartesianDerivativeComponent> {
    if density.is_empty() {
        return Err(Error::InvalidInput(
            "shell-potential overlap response needs at least one density channel".to_string(),
        ));
    }
    let charge_density = density
        .iter()
        .fold(Array2::<Real>::zeros(density[0].dim()), |sum, channel| {
            sum + channel
        });
    let mut gradient = Array2::<Real>::zeros((mol.natoms, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    for iat in 0..mol.natoms {
        for jat in 0..iat {
            let vector = [
                mol.positions[iat][0] - mol.positions[jat][0],
                mol.positions[iat][1] - mol.positions[jat][1],
                mol.positions[iat][2] - mol.positions[jat][2],
            ];
            let r2 = vector.iter().map(|value| value * value).sum::<Real>();
            if r2 <= 1.0e-24 {
                continue;
            }
            let mut pair_derivative = [0.0; 3];
            for direction in 0..3 {
                let d_overlap = fixed_basis_overlap_derivative_pair_matrix(
                    basis, iat, jat, r2, &vector, direction,
                )?;
                let value = shell_potential_overlap_directional_response(
                    basis,
                    &charge_density,
                    shell_potential,
                    &d_overlap,
                )?;
                pair_derivative[direction] = value;
                gradient[[iat, direction]] += value;
                gradient[[jat, direction]] -= value;
            }
            for row in 0..3 {
                for col in 0..3 {
                    sigma[[row, col]] += pair_derivative[row] * vector[col];
                }
            }
        }
    }
    Ok(GxtbCartesianDerivativeComponent { gradient, sigma })
}

/// Analytic finite-coordinate split of the released exchange owner.
///
/// The accepted AO density is fixed. Charge-channel shell charges are rebuilt
/// from that same density and the reference overlap, then passed to the live
/// `get_kfock` source constructor. The returned split preserves the x86
/// `get_kgrad` destinations instead of collapsing its overlap handoff into the
/// explicit Mulliken/bond-order writer.
pub fn gxtb_released_exchange_fixed_density_response_split(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<GxtbReleasedExchangeFixedDensityResponse> {
    let wfn = model.fixed_density_wavefunction_from_density_channels(
        mol,
        &components.acp_basis,
        &components.scf_integrals,
        density,
    )?;
    let qsh = wfn.qsh.first().ok_or_else(|| {
        Error::InvalidInput(
            "g-xTB released-exchange response is missing live charge shell charges".to_string(),
        )
    })?;
    gxtb_released_exchange_fixed_density_response_split_with_shell_charges(
        mol,
        model,
        components,
        &wfn.density,
        qsh,
    )
}

pub fn gxtb_released_exchange_fixed_density_response_split_with_shell_charges(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
    charge_shell_charges: &Array1<Real>,
) -> Result<GxtbReleasedExchangeFixedDensityResponse> {
    if charge_shell_charges.len() != components.acp_basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB released-exchange handoff needs {} live charge shell values, got {}",
            components.acp_basis.nsh,
            charge_shell_charges.len()
        )));
    }
    let mut exchange = model.mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
        mol,
        &components.acp_basis,
        &components.state,
    )?;
    let sources = exchange.source_generator_for_density_with_shell_charges(
        mol,
        &components.acp_basis,
        &components.scf_integrals.overlap,
        density,
        density.len(),
        Some(charge_shell_charges.view()),
    )?;
    let split = exchange.released_kfock_derivative_split_for_density_with_shell_charges(
        mol,
        &components.acp_basis,
        &components.scf_integrals.overlap,
        density,
        density.len(),
        Some(charge_shell_charges.view()),
    )?;
    let shell_potential_handoff = sources.vsh_exchange.column(0).to_owned();
    let shell_potential_overlap = if mol.periodic == PeriodicBoundary::None {
        fixed_density_shell_potential_overlap_response(
            mol,
            &components.acp_basis,
            density,
            &shell_potential_handoff,
        )?
    } else {
        // The periodic exchange 3D workers ignore the get_kgrad overlap
        // matrices.  The finalized H0 periodic writer owns any downstream
        // shell-potential response and is recovered independently in O12.
        GxtbCartesianDerivativeComponent {
            gradient: Array2::zeros((mol.natoms, 3)),
            sigma: Array2::zeros((3, 3)),
        }
    };
    Ok(GxtbReleasedExchangeFixedDensityResponse {
        explicit_mulliken_bocorr: GxtbCartesianDerivativeComponent {
            gradient: split.explicit_mulliken_bocorr_gradient,
            sigma: split.explicit_mulliken_bocorr_sigma,
        },
        overlap_handoff: GxtbCartesianDerivativeComponent {
            gradient: split.overlap_handoff_gradient,
            sigma: split.overlap_handoff_sigma,
        },
        overlap_handoff_adjoint: split.overlap_handoff_adjoint,
        shell_potential_overlap,
        shell_potential_handoff,
    })
}

/// Build only the released exchange derivative destinations consumed by the
/// normal finite single-point runtime.
///
/// The full fixed-density response above is a diagnostic scalar decomposition:
/// it reconstructs the exchange shell-potential source and its standalone
/// overlap response. Normal runtime already owns the exact shell-potential
/// handoff produced by the accepted final Fock call and feeds that value to the
/// fused H0 writer, so rebuilding those diagnostic destinations here would do
/// duplicate AO work from a different lifecycle boundary.
/// Sub-stage probe for the g-xTB gradient assembly.
///
/// `TB_DEBUG_FINAL_DERIV_TIMING` resolves the assembly down to its writer
/// buckets; this resolves the expensive buckets one level further, which is
/// what distinguishes "this owner is inherently costly" from "this owner is
/// re-running a traversal it already ran".  Enabled only when
/// `TB_DEBUG_GRAD_STAGE` is set on a `runtime-diagnostics` build; otherwise
/// the closure runs with no clock and no output.
#[inline]
fn grad_stage<T>(name: &str, f: impl FnOnce() -> T) -> T {
    if diagnostic_env_var_os!("TB_DEBUG_GRAD_STAGE").is_some() {
        let started = Instant::now();
        let value = f();
        eprintln!(
            "DBG_GRAD_STAGE name={name} total_ms={:.3}",
            1_000.0 * started.elapsed().as_secs_f64()
        );
        value
    } else {
        f()
    }
}

fn gxtb_released_exchange_runtime_derivative_split_with_shell_charges(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    exchange: &mut GxtbMfxOfxDenseFock,
    density: &[Array2<Real>],
    charge_shell_charges: &Array1<Real>,
) -> Result<GxtbReleasedExchangeRuntimeDerivative> {
    if charge_shell_charges.len() != components.acp_basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB released-exchange runtime handoff needs {} live charge shell values, got {}",
            components.acp_basis.nsh,
            charge_shell_charges.len()
        )));
    }
    let runtime = grad_stage("exchange.kfock_runtime_derivative", || {
        exchange.released_kfock_runtime_derivative_for_density_with_shell_charges(
            mol,
            &components.acp_basis,
            &components.scf_integrals.overlap,
            density,
            density.len(),
            Some(charge_shell_charges.view()),
        )
    })?;
    Ok(GxtbReleasedExchangeRuntimeDerivative {
        explicit_mulliken_bocorr: GxtbCartesianDerivativeComponent {
            gradient: runtime.explicit_mulliken_bocorr_gradient,
            sigma: runtime.explicit_mulliken_bocorr_sigma,
        },
        overlap_handoff_adjoint: runtime.overlap_handoff_adjoint,
    })
}

/// Total fixed-density exchange derivative, retained for the six-case scalar
/// equation gate. Normal runtime uses the split API above so each destination
/// has exactly one owner.
pub fn gxtb_released_exchange_fixed_density_response(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<GxtbCartesianDerivativeComponent> {
    Ok(
        gxtb_released_exchange_fixed_density_response_split(mol, model, components, density)?
            .total(),
    )
}

/// Displaced scalar for the released exchange fixed-density component gate.
///
/// q-vSZP descriptor coefficients remain fixed because their response is owned
/// by O11.2b. AO overlap, the MFX distance kernel, and the live shell charges
/// derived from the displaced overlap are rebuilt, so the scalar exercises the
/// complete `gamma/cache1a0/cache290` response owned by `get_kgrad`.
pub fn gxtb_released_exchange_fixed_density_lagrangian(
    source_structure: &Structure,
    reference_mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<Real> {
    if source_structure.periodic != PeriodicBoundary::None
        || reference_mol.periodic != PeriodicBoundary::None
    {
        return Err(Error::InvalidInput(
            "finite g-xTB released-exchange Lagrangian cannot be used for PBC".to_string(),
        ));
    }
    if source_structure.natoms != reference_mol.natoms
        || source_structure.elements != reference_mol.elements
    {
        return Err(Error::InvalidInput(
            "g-xTB released-exchange source and reference structures must preserve atom order"
                .to_string(),
        ));
    }

    let table = gxtb_qvszp_basis_table();
    let basis = table
        .gxtb_descriptor_basis_set(source_structure, components.state.qvszp_effective_charges())?;
    let integrals = build_integral_bundle_for_structure(&basis, source_structure)?;
    let wfn = model.fixed_density_wavefunction_from_density_channels(
        source_structure,
        &basis,
        &integrals,
        density,
    )?;
    let qsh = wfn.qsh.first().ok_or_else(|| {
        Error::InvalidInput(
            "g-xTB displaced released-exchange scalar is missing live charge shell charges"
                .to_string(),
        )
    })?;
    let mut exchange =
        GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(source_structure, &basis)?;
    Ok(exchange
        .component_energy_for_density_with_shell_charges(
            source_structure,
            &basis,
            &integrals.overlap,
            &wfn.density,
            wfn.nspin,
            Some(qsh.view()),
        )?
        .total)
}

/// Fixed-density coordinate response of SI Eqs. 120-124.
///
/// The element-only `W` constants have exact-zero coordinate response. The
/// sole finite molecular owner is the AO-overlap response of the accepted
/// alpha-minus-beta shell magnetization.
pub fn gxtb_spin_fixed_density_response(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<GxtbCartesianDerivativeComponent> {
    if mol.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "finite g-xTB spin response cannot be used for PBC".to_string(),
        ));
    }
    if density.len() != 2 {
        return Err(Error::InvalidInput(format!(
            "g-xTB spin response needs explicit alpha/beta densities, got {} channels",
            density.len()
        )));
    }
    let wfn = model.fixed_density_wavefunction_from_density_channels(
        mol,
        &components.acp_basis,
        &components.scf_integrals,
        density,
    )?;
    let magnetization = wfn.qsh.get(1).ok_or_else(|| {
        Error::InvalidInput("g-xTB spin response is missing shell magnetization".to_string())
    })?;
    let spin = GxtbSpinPolarization::from_gxtb_tables(mol, &components.acp_basis)?;
    let shell_potential =
        spin.potential_from_shell_magnetizations(magnetization.as_slice().ok_or_else(|| {
            Error::InvalidInput("g-xTB spin shell magnetization must be contiguous".to_string())
        })?)?;
    let magnet_density = &density[0] - &density[1];
    let mut gradient = Array2::<Real>::zeros((mol.natoms, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    for iat in 0..mol.natoms {
        for jat in 0..iat {
            let vector = [
                mol.positions[iat][0] - mol.positions[jat][0],
                mol.positions[iat][1] - mol.positions[jat][1],
                mol.positions[iat][2] - mol.positions[jat][2],
            ];
            let r2 = vector.iter().map(|value| value * value).sum::<Real>();
            if r2 <= 1.0e-24 {
                continue;
            }
            let mut pair_derivative = [0.0; 3];
            for direction in 0..3 {
                let overlap_derivative = fixed_basis_overlap_derivative_pair_matrix(
                    &components.acp_basis,
                    iat,
                    jat,
                    r2,
                    &vector,
                    direction,
                )?;
                let mut shell_magnetization_derivative =
                    Array1::<Real>::zeros(components.acp_basis.nsh);
                for mu in 0..components.acp_basis.nao {
                    let shell = components.acp_basis.ao2sh[mu];
                    for nu in 0..components.acp_basis.nao {
                        shell_magnetization_derivative[shell] -=
                            magnet_density[[mu, nu]] * overlap_derivative[[nu, mu]];
                    }
                }
                let value = shell_potential
                    .iter()
                    .zip(shell_magnetization_derivative.iter())
                    .map(|(potential, derivative)| potential * derivative)
                    .sum::<Real>();
                pair_derivative[direction] = value;
                gradient[[iat, direction]] += value;
                gradient[[jat, direction]] -= value;
            }
            for row in 0..3 {
                for col in 0..3 {
                    sigma[[row, col]] += pair_derivative[row] * vector[col];
                }
            }
        }
    }
    Ok(GxtbCartesianDerivativeComponent { gradient, sigma })
}

/// Displaced fixed-density scalar for the isolated spin-response gate.
pub fn gxtb_spin_fixed_density_lagrangian(
    source_structure: &Structure,
    reference_mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<Real> {
    if density.len() != 2 {
        return Err(Error::InvalidInput(format!(
            "g-xTB displaced spin scalar needs alpha/beta densities, got {} channels",
            density.len()
        )));
    }
    if source_structure.natoms != reference_mol.natoms
        || source_structure.elements != reference_mol.elements
    {
        return Err(Error::InvalidInput(
            "g-xTB spin source and reference structures must preserve atom order".to_string(),
        ));
    }
    let table = gxtb_qvszp_basis_table();
    let basis = table
        .gxtb_descriptor_basis_set(source_structure, components.state.qvszp_effective_charges())?;
    let integrals = build_integral_bundle_for_structure(&basis, source_structure)?;
    let wfn = model.fixed_density_wavefunction_from_density_channels(
        source_structure,
        &basis,
        &integrals,
        density,
    )?;
    GxtbSpinPolarization::from_gxtb_tables(source_structure, &basis)?.energy(&wfn)
}

/// Four independently gated finite D4S-rev coordinate owners.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbD4SRevFixedDensityResponse {
    pub two_body_pair: GxtbCartesianDerivativeComponent,
    pub two_body_cn: GxtbCartesianDerivativeComponent,
    pub two_body_accepted_charge: GxtbCartesianDerivativeComponent,
    pub atm: GxtbCartesianDerivativeComponent,
}

fn fixed_density_atomic_charge_overlap_response(
    mol: &Structure,
    basis: &BasisSet,
    density: &[Array2<Real>],
    atom_potential: &Array1<Real>,
) -> Result<GxtbCartesianDerivativeComponent> {
    if density.is_empty() {
        return Err(Error::InvalidInput(
            "fixed-density atomic-charge response needs at least one density channel".to_string(),
        ));
    }
    if atom_potential.len() != mol.natoms {
        return Err(Error::InvalidInput(format!(
            "fixed-density atomic-charge potential has length {}, expected {}",
            atom_potential.len(),
            mol.natoms
        )));
    }
    let charge_density = density
        .iter()
        .fold(Array2::<Real>::zeros(density[0].dim()), |sum, channel| {
            sum + channel
        });
    let mut gradient = Array2::<Real>::zeros((mol.natoms, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    for iat in 0..mol.natoms {
        for jat in 0..iat {
            let vector = [
                mol.positions[iat][0] - mol.positions[jat][0],
                mol.positions[iat][1] - mol.positions[jat][1],
                mol.positions[iat][2] - mol.positions[jat][2],
            ];
            let r2 = vector.iter().map(|value| value * value).sum::<Real>();
            if r2 <= 1.0e-24 {
                continue;
            }
            let mut pair_derivative = [0.0; 3];
            for direction in 0..3 {
                let overlap_derivative = fixed_basis_overlap_derivative_pair_matrix(
                    basis, iat, jat, r2, &vector, direction,
                )?;
                let mut charge_derivative = Array1::<Real>::zeros(mol.natoms);
                for mu in 0..basis.nao {
                    let atom = basis.ao2at[mu];
                    for nu in 0..basis.nao {
                        charge_derivative[atom] -=
                            charge_density[[mu, nu]] * overlap_derivative[[nu, mu]];
                    }
                }
                let value = atom_potential.dot(&charge_derivative);
                pair_derivative[direction] = value;
                gradient[[iat, direction]] += value;
                gradient[[jat, direction]] -= value;
            }
            for row in 0..3 {
                for col in 0..3 {
                    sigma[[row, col]] += pair_derivative[row] * vector[col];
                }
            }
        }
    }
    Ok(GxtbCartesianDerivativeComponent { gradient, sigma })
}

/// Explicit-coordinate response of the final energy-weighted-overlap
/// Lagrangian, `-Tr[W S]`, at fixed q-vSZP descriptor coefficients.
pub fn gxtb_final_overlap_lagrangian_response(
    mol: &Structure,
    components: &GxtbPreparedPreScfComponents,
    xmat: &[Array2<Real>],
) -> Result<GxtbCartesianDerivativeComponent> {
    if xmat.is_empty() {
        return Err(Error::InvalidInput(
            "g-xTB final-overlap response needs at least one X-matrix channel".to_string(),
        ));
    }
    let expected = (components.acp_basis.nao, components.acp_basis.nao);
    if xmat.iter().any(|channel| channel.dim() != expected) {
        return Err(Error::InvalidInput(format!(
            "g-xTB final-overlap X-matrix shape must be {expected:?}"
        )));
    }
    let charge_xmat = xmat
        .iter()
        .fold(Array2::<Real>::zeros(expected), |sum, channel| {
            sum + channel
        });
    let mut gradient = Array2::<Real>::zeros((mol.natoms, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    for iat in 0..mol.natoms {
        for jat in 0..iat {
            let vector = [
                mol.positions[iat][0] - mol.positions[jat][0],
                mol.positions[iat][1] - mol.positions[jat][1],
                mol.positions[iat][2] - mol.positions[jat][2],
            ];
            let r2 = vector.iter().map(|value| value * value).sum::<Real>();
            if r2 <= 1.0e-24 {
                continue;
            }
            let mut pair_derivative = [0.0; 3];
            for direction in 0..3 {
                let overlap_derivative = fixed_basis_overlap_derivative_pair_matrix(
                    &components.acp_basis,
                    iat,
                    jat,
                    r2,
                    &vector,
                    direction,
                )?;
                let value = -charge_xmat
                    .iter()
                    .zip(overlap_derivative.t().iter())
                    .map(|(weight, derivative)| weight * derivative)
                    .sum::<Real>();
                pair_derivative[direction] = value;
                gradient[[iat, direction]] += value;
                gradient[[jat, direction]] -= value;
            }
            for row in 0..3 {
                for col in 0..3 {
                    sigma[[row, col]] += pair_derivative[row] * vector[col];
                }
            }
        }
    }
    Ok(GxtbCartesianDerivativeComponent { gradient, sigma })
}

/// Displaced explicit-coordinate scalar for the final `-Tr[W S]` owner.
/// Descriptor coefficients and W remain fixed; only AO-center motion is
/// rebuilt here, while descriptor response remains owned by O11.2b.
pub fn gxtb_final_overlap_lagrangian_scalar(
    source_structure: &Structure,
    components: &GxtbPreparedPreScfComponents,
    xmat: &[Array2<Real>],
) -> Result<Real> {
    let table = gxtb_qvszp_basis_table();
    let basis = table
        .gxtb_descriptor_basis_set(source_structure, components.state.qvszp_effective_charges())?;
    let integrals = build_integral_bundle_for_structure(&basis, source_structure)?;
    let expected = integrals.overlap.dim();
    if xmat.is_empty() || xmat.iter().any(|channel| channel.dim() != expected) {
        return Err(Error::InvalidInput(format!(
            "g-xTB final-overlap scalar needs one or two X matrices with shape {expected:?}"
        )));
    }
    Ok(-xmat
        .iter()
        .flat_map(|channel| channel.iter())
        .zip(integrals.overlap.iter().cycle())
        .map(|(weight, overlap)| weight * overlap)
        .sum::<Real>())
}

/// Analytic D4S-rev response at the accepted fixed density.
pub fn gxtb_d4srev_fixed_density_response(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<GxtbD4SRevFixedDensityResponse> {
    if mol.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "finite g-xTB D4S-rev response cannot be used for PBC".to_string(),
        ));
    }
    let wfn = model.fixed_density_wavefunction_from_density_channels(
        mol,
        &components.acp_basis,
        &components.scf_integrals,
        density,
    )?;
    let charges = wfn.qat.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB D4S-rev response is missing accepted charges".to_string())
    })?;
    let d4 = D4Dispersion::from_gxtb(mol);
    let response = d4.d4srev_fixed_charge_derivative_components(mol, charges)?;
    let charge_response = fixed_density_atomic_charge_overlap_response(
        mol,
        &components.acp_basis,
        density,
        &response.two_body_charge_potential,
    )?;
    Ok(GxtbD4SRevFixedDensityResponse {
        two_body_pair: GxtbCartesianDerivativeComponent {
            gradient: response.two_body_pair_gradient,
            sigma: response.two_body_pair_sigma,
        },
        two_body_cn: GxtbCartesianDerivativeComponent {
            gradient: response.two_body_cn_gradient,
            sigma: response.two_body_cn_sigma,
        },
        two_body_accepted_charge: charge_response,
        atm: GxtbCartesianDerivativeComponent {
            gradient: response.atm_gradient,
            sigma: response.atm_sigma,
        },
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbD4SRevFixedDensityLagrangian {
    pub values: [Real; 4],
}

/// Independently controlled displaced scalars for D4 pair, CN, charge, and ATM.
pub fn gxtb_d4srev_fixed_density_lagrangian(
    source_structure: &Structure,
    reference_mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<GxtbD4SRevFixedDensityLagrangian> {
    if source_structure.natoms != reference_mol.natoms
        || source_structure.elements != reference_mol.elements
    {
        return Err(Error::InvalidInput(
            "g-xTB D4S-rev source and reference structures must preserve atom order".to_string(),
        ));
    }
    let reference_wfn = model.fixed_density_wavefunction_from_density_channels(
        reference_mol,
        &components.acp_basis,
        &components.scf_integrals,
        density,
    )?;
    let reference_charge = reference_wfn.qat.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB D4S-rev scalar is missing reference charges".to_string())
    })?;
    let table = gxtb_qvszp_basis_table();
    let source_basis = table
        .gxtb_descriptor_basis_set(source_structure, components.state.qvszp_effective_charges())?;
    let source_integrals = build_integral_bundle_for_structure(&source_basis, source_structure)?;
    let source_wfn = model.fixed_density_wavefunction_from_density_channels(
        source_structure,
        &source_basis,
        &source_integrals,
        density,
    )?;
    let source_charge = source_wfn.qat.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB D4S-rev scalar is missing displaced charges".to_string())
    })?;
    let d4 = D4Dispersion::from_gxtb(reference_mol);
    let reference_cn = d4.d4srev_coordination_numbers(reference_mol)?;
    let source_cn = d4.d4srev_coordination_numbers(source_structure)?;
    let pair = d4.d4srev_two_body_energy_from_charge_and_coordination(
        source_structure,
        reference_charge,
        &reference_cn,
    )?;
    let cn = d4.d4srev_two_body_energy_from_charge_and_coordination(
        reference_mol,
        reference_charge,
        &source_cn,
    )?;
    let charge = d4.d4srev_two_body_energy_from_charge_and_coordination(
        reference_mol,
        source_charge,
        &reference_cn,
    )?;
    let atm = d4
        .d4srev_source_state_from_charge(
            source_structure,
            &mut ContainerCache::new(),
            &Array1::<Real>::zeros(source_structure.natoms),
        )?
        .atm_energy;
    Ok(GxtbD4SRevFixedDensityLagrangian {
        values: [pair, cn, charge, atm],
    })
}

/// Three independently gated released g-xTB repulsion coordinate owners.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbRepulsionFixedDensityResponse {
    pub distance: GxtbCartesianDerivativeComponent,
    pub internal_cn: GxtbCartesianDerivativeComponent,
    pub accepted_charge: GxtbCartesianDerivativeComponent,
}

/// Analytic g-xTB repulsion response at the accepted fixed density.
pub fn gxtb_repulsion_fixed_density_response(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<GxtbRepulsionFixedDensityResponse> {
    if mol.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "finite g-xTB repulsion response cannot be used for PBC".to_string(),
        ));
    }
    let wfn = model.fixed_density_wavefunction_from_density_channels(
        mol,
        &components.acp_basis,
        &components.scf_integrals,
        density,
    )?;
    let charges = wfn.qat.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB repulsion response is missing accepted charges".to_string())
    })?;
    let (_, internal_dcndr, internal_dcnd_l) =
        gxtb_internal_coordination_numbers_with_derivatives(mol, components.state.translations())?;
    let natoms = mol.natoms;
    let zero_cartesian = Array3::<Real>::zeros((3, natoms, natoms));
    let zero_strain = Array3::<Real>::zeros((3, 3, natoms));

    let mut distance_gradient = Array2::<Real>::zeros((natoms, 3));
    let mut distance_sigma = Array2::<Real>::zeros((3, 3));
    let mut distance_cache = model.new_cache();
    model.repulsion_gradient_sigma_from_pre_scf_state_fixed_charges(
        &components.state,
        zero_cartesian.view(),
        zero_strain.view(),
        charges.as_slice().ok_or_else(|| {
            Error::InvalidInput("g-xTB accepted repulsion charges are not contiguous".to_string())
        })?,
        &mut distance_cache,
        &mut distance_gradient,
        &mut distance_sigma,
    )?;

    let mut distance_cn_gradient = Array2::<Real>::zeros((natoms, 3));
    let mut distance_cn_sigma = Array2::<Real>::zeros((3, 3));
    let mut cn_cache = model.new_cache();
    model.repulsion_gradient_sigma_from_pre_scf_state_fixed_charges(
        &components.state,
        internal_dcndr.view(),
        internal_dcnd_l.view(),
        charges.as_slice().unwrap(),
        &mut cn_cache,
        &mut distance_cn_gradient,
        &mut distance_cn_sigma,
    )?;
    let internal_cn = GxtbCartesianDerivativeComponent {
        gradient: &distance_cn_gradient - &distance_gradient,
        sigma: &distance_cn_sigma - &distance_sigma,
    };

    let mut charge_cache = model.new_cache();
    let mut atom_potential = Array1::<Real>::zeros(natoms);
    model.repulsion_charge_potential_from_pre_scf_state_with_charges(
        &components.state,
        charges.as_slice().unwrap(),
        &mut charge_cache,
        atom_potential.as_slice_mut().unwrap(),
    )?;
    let accepted_charge = fixed_density_atomic_charge_overlap_response(
        mol,
        &components.acp_basis,
        density,
        &atom_potential,
    )?;

    Ok(GxtbRepulsionFixedDensityResponse {
        distance: GxtbCartesianDerivativeComponent {
            gradient: distance_gradient,
            sigma: distance_sigma,
        },
        internal_cn,
        accepted_charge,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbRepulsionFixedDensityLagrangian {
    pub values: [Real; 3],
}

/// Independently controlled displaced repulsion scalars for distance, CN, and
/// accepted Mulliken-charge response.
pub fn gxtb_repulsion_fixed_density_lagrangian(
    source_structure: &Structure,
    reference_mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<GxtbRepulsionFixedDensityLagrangian> {
    if source_structure.natoms != reference_mol.natoms
        || source_structure.elements != reference_mol.elements
    {
        return Err(Error::InvalidInput(
            "g-xTB repulsion source and reference structures must preserve atom order".to_string(),
        ));
    }
    let reference_wfn = model.fixed_density_wavefunction_from_density_channels(
        reference_mol,
        &components.acp_basis,
        &components.scf_integrals,
        density,
    )?;
    let reference_charges = reference_wfn.qat.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB repulsion scalar is missing reference charges".to_string())
    })?;

    let table = gxtb_qvszp_basis_table();
    let source_basis = table
        .gxtb_descriptor_basis_set(source_structure, components.state.qvszp_effective_charges())?;
    let source_integrals = build_integral_bundle_for_structure(&source_basis, source_structure)?;
    let source_wfn = model.fixed_density_wavefunction_from_density_channels(
        source_structure,
        &source_basis,
        &source_integrals,
        density,
    )?;
    let source_charges = source_wfn.qat.first().ok_or_else(|| {
        Error::InvalidInput("g-xTB repulsion scalar is missing displaced charges".to_string())
    })?;
    let (source_cn, _, _) = gxtb_internal_coordination_numbers_with_derivatives(
        source_structure,
        components.state.translations(),
    )?;
    let source_positions = model.positions_from_structure(source_structure)?;
    let reference_positions = model.positions_from_structure(reference_mol)?;
    let translations = components.state.translations();
    let reference_cn = components.state.coordination_numbers().internal();
    let mut cache = model.new_cache();
    let distance = model.repulsion_energy(
        GxtbRepulsionInput {
            positions: source_positions.view(),
            translations,
            coordination_numbers: reference_cn,
            charges: reference_charges.as_slice().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB reference repulsion charges are not contiguous".to_string(),
                )
            })?,
        },
        &mut cache,
    )?;
    let internal_cn = model.repulsion_energy(
        GxtbRepulsionInput {
            positions: reference_positions.view(),
            translations,
            coordination_numbers: source_cn.as_slice(),
            charges: reference_charges.as_slice().unwrap(),
        },
        &mut cache,
    )?;
    let accepted_charge = model.repulsion_energy(
        GxtbRepulsionInput {
            positions: reference_positions.view(),
            translations,
            coordination_numbers: reference_cn,
            charges: source_charges.as_slice().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB displaced repulsion charges are not contiguous".to_string(),
                )
            })?,
        },
        &mut cache,
    )?;
    Ok(GxtbRepulsionFixedDensityLagrangian {
        values: [distance, internal_cn, accepted_charge],
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct GxtbO11FixedDensityOwner {
    pub name: &'static str,
    pub response: GxtbCartesianDerivativeComponent,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GxtbO11FixedDensityOwnerPanelResponse {
    pub owners: Vec<GxtbO11FixedDensityOwner>,
}

impl GxtbO11FixedDensityOwnerPanelResponse {
    pub fn total(&self) -> GxtbCartesianDerivativeComponent {
        let natoms = self
            .owners
            .first()
            .map(|owner| owner.response.gradient.nrows())
            .unwrap_or(0);
        let mut gradient = Array2::<Real>::zeros((natoms, 3));
        let mut sigma = Array2::<Real>::zeros((3, 3));
        for owner in &self.owners {
            gradient += &owner.response.gradient;
            sigma += &owner.response.sigma;
        }
        GxtbCartesianDerivativeComponent { gradient, sigma }
    }
}

fn sum_gxtb_cartesian_components(
    natoms: usize,
    components: &[&GxtbCartesianDerivativeComponent],
) -> GxtbCartesianDerivativeComponent {
    let mut gradient = Array2::<Real>::zeros((natoms, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    for component in components {
        gradient += &component.gradient;
        sigma += &component.sigma;
    }
    GxtbCartesianDerivativeComponent { gradient, sigma }
}

/// The 14-row finite O11 ownership ledger evaluated from the named recovered
/// producers. Every row is present exactly once, including analytic-zero
/// atomic increment and restricted-spin rows.
pub fn gxtb_o11_fixed_density_owner_panel_response(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
    xmat: &[Array2<Real>],
) -> Result<GxtbO11FixedDensityOwnerPanelResponse> {
    let natoms = mol.natoms;
    let zero = || GxtbCartesianDerivativeComponent {
        gradient: Array2::<Real>::zeros((natoms, 3)),
        sigma: Array2::<Real>::zeros((3, 3)),
    };
    let qvszp = gxtb_qvszp_eeqbc_fixed_density_response(mol, model, components, density, xmat)?;
    let h0 = gxtb_h0_acp_fixed_density_response(mol, components, density)?;
    let static_h1 = gxtb_h0_anisotropy_fixed_density_field_response(mol, components, density)?;
    let static_h1_integral =
        gxtb_h0_anisotropy_fixed_field_integral_response(mol, components, density)?;
    let h0_total = h0.total();
    let h0_acp_static_h1 =
        sum_gxtb_cartesian_components(natoms, &[&h0_total, &static_h1_integral, &static_h1]);
    let tb_aes = gxtb_tb_aes_fixed_density_response(mol, model, components, density)?;
    let aes = sum_gxtb_cartesian_components(
        natoms,
        &[
            &tb_aes.aes_charge_dipole,
            &tb_aes.aes_dipole_dipole,
            &tb_aes.aes_charge_quadrupole,
            &tb_aes.aes_dipole_quadrupole,
            &tb_aes.aes_quadrupole_quadrupole,
        ],
    );
    let exchange =
        gxtb_released_exchange_fixed_density_response_split(mol, model, components, density)?;
    let released_exchange = sum_gxtb_cartesian_components(
        natoms,
        &[
            &exchange.explicit_mulliken_bocorr,
            &exchange.shell_potential_overlap,
        ],
    );
    let spin = if density.len() == 2 {
        gxtb_spin_fixed_density_response(mol, model, components, density)?
    } else {
        zero()
    };
    let d4 = gxtb_d4srev_fixed_density_response(mol, model, components, density)?;
    let d4_pair_cn_charge = sum_gxtb_cartesian_components(
        natoms,
        &[
            &d4.two_body_pair,
            &d4.two_body_cn,
            &d4.two_body_accepted_charge,
        ],
    );
    let repulsion = gxtb_repulsion_fixed_density_response(mol, model, components, density)?;
    let repulsion_total = sum_gxtb_cartesian_components(
        natoms,
        &[
            &repulsion.distance,
            &repulsion.internal_cn,
            &repulsion.accepted_charge,
        ],
    );
    let final_overlap_w = gxtb_final_overlap_lagrangian_response(mol, components, xmat)?;
    let final_overlap =
        sum_gxtb_cartesian_components(natoms, &[&final_overlap_w, &exchange.overlap_handoff]);
    Ok(GxtbO11FixedDensityOwnerPanelResponse {
        owners: vec![
            GxtbO11FixedDensityOwner {
                name: "atomic_increment",
                response: zero(),
            },
            GxtbO11FixedDensityOwner {
                name: "qvszp_eeqbc",
                response: GxtbCartesianDerivativeComponent {
                    gradient: qvszp.gradient,
                    sigma: qvszp.sigma,
                },
            },
            GxtbO11FixedDensityOwner {
                name: "h0_acp_static_h1",
                response: h0_acp_static_h1,
            },
            GxtbO11FixedDensityOwner {
                name: "tb1",
                response: tb_aes.tb1,
            },
            GxtbO11FixedDensityOwner {
                name: "tb2",
                response: tb_aes.tb2,
            },
            GxtbO11FixedDensityOwner {
                name: "tb3",
                response: tb_aes.tb3,
            },
            GxtbO11FixedDensityOwner {
                name: "tb4",
                response: tb_aes.tb4,
            },
            GxtbO11FixedDensityOwner {
                name: "aes",
                response: aes,
            },
            GxtbO11FixedDensityOwner {
                name: "released_exchange",
                response: released_exchange,
            },
            GxtbO11FixedDensityOwner {
                name: "spin",
                response: spin,
            },
            GxtbO11FixedDensityOwner {
                name: "d4srev_pair_cn_charge",
                response: d4_pair_cn_charge,
            },
            GxtbO11FixedDensityOwner {
                name: "d4srev_atm",
                response: d4.atm,
            },
            GxtbO11FixedDensityOwner {
                name: "charge_dependent_repulsion",
                response: repulsion_total,
            },
            GxtbO11FixedDensityOwner {
                name: "final_overlap_lagrangian",
                response: final_overlap,
            },
        ],
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct GxtbO11FixedDensityOwnerPanelLagrangian {
    pub names: [&'static str; 14],
    pub values: [Real; 14],
    pub strain_values: [Real; 14],
}

impl GxtbO11FixedDensityOwnerPanelLagrangian {
    pub fn total(&self) -> Real {
        self.values.iter().sum()
    }

    /// Released strain ledger. The static-H1 anisotropy writer is deliberately
    /// frozen because x86 proves that writer mutates gradient only and leaves
    /// all nine sigma entries unchanged.
    pub fn strain_total(&self) -> Real {
        self.strain_values.iter().sum()
    }
}

/// Displaced once-only scalar ledger matching
/// [`gxtb_o11_fixed_density_owner_panel_response`].
pub fn gxtb_o11_fixed_density_owner_panel_lagrangian(
    source_structure: &Structure,
    reference_mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
    xmat: &[Array2<Real>],
) -> Result<GxtbO11FixedDensityOwnerPanelLagrangian> {
    let names = [
        "atomic_increment",
        "qvszp_eeqbc",
        "h0_acp_static_h1",
        "tb1",
        "tb2",
        "tb3",
        "tb4",
        "aes",
        "released_exchange",
        "spin",
        "d4srev_pair_cn_charge",
        "d4srev_atm",
        "charge_dependent_repulsion",
        "final_overlap_lagrangian",
    ];
    let qvszp = gxtb_qvszp_eeqbc_fixed_density_descriptor_lagrangian(
        source_structure,
        reference_mol,
        model,
        components,
        density,
        xmat,
    )?;
    let h0_acp = gxtb_h0_acp_fixed_density_lagrangian(
        source_structure,
        reference_mol,
        model,
        components,
        density,
    )?;
    let static_h1 = gxtb_h0_anisotropy_fixed_density_field_lagrangian(
        source_structure,
        reference_mol,
        components,
        density,
    )?;
    let static_h1_integral = gxtb_h0_anisotropy_fixed_field_integral_lagrangian(
        source_structure,
        reference_mol,
        components,
        density,
    )?;
    let static_h1_strain_reference = gxtb_h0_anisotropy_fixed_density_field_lagrangian(
        reference_mol,
        reference_mol,
        components,
        density,
    )?;
    let tb_aes = gxtb_tb_aes_fixed_density_lagrangian(
        source_structure,
        reference_mol,
        model,
        components,
        density,
    )?;
    let exchange = gxtb_released_exchange_fixed_density_lagrangian(
        source_structure,
        reference_mol,
        model,
        components,
        density,
    )?;
    let spin = if density.len() == 2 {
        gxtb_spin_fixed_density_lagrangian(
            source_structure,
            reference_mol,
            model,
            components,
            density,
        )?
    } else {
        0.0
    };
    let d4 = gxtb_d4srev_fixed_density_lagrangian(
        source_structure,
        reference_mol,
        model,
        components,
        density,
    )?
    .values;
    let repulsion = gxtb_repulsion_fixed_density_lagrangian(
        source_structure,
        reference_mol,
        model,
        components,
        density,
    )?
    .values;
    let final_overlap = gxtb_final_overlap_lagrangian_scalar(source_structure, components, xmat)?;
    let values = [
        0.0,
        qvszp,
        h0_acp + static_h1_integral + static_h1,
        tb_aes.values[0],
        tb_aes.values[1],
        tb_aes.values[2],
        tb_aes.values[3],
        tb_aes.values[4..9].iter().sum(),
        exchange,
        spin,
        d4[0] + d4[1] + d4[2],
        d4[3],
        repulsion.iter().sum(),
        final_overlap,
    ];
    let mut strain_values = values;
    strain_values[2] = h0_acp + static_h1_integral + static_h1_strain_reference;
    Ok(GxtbO11FixedDensityOwnerPanelLagrangian {
        names,
        values,
        strain_values,
    })
}

/// Evaluate the descriptor-only fixed-density Lagrangian at a displaced source geometry.
///
/// The `reference_mol`, prepared components, AO density, and X matrices stay
/// fixed. Only EEQBC/q-vSZP charge and CN descriptors are regenerated from
/// `source_mol`. This is the independent scalar boundary used to central-
/// difference the analytic owner without mixing in explicit AO-integral motion.
pub fn gxtb_qvszp_eeqbc_fixed_density_descriptor_lagrangian(
    source_mol: &Structure,
    reference_mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
    xmat: &[Array2<Real>],
) -> Result<Real> {
    if source_mol.periodic != mctc::io::PeriodicBoundary::None
        || reference_mol.periodic != mctc::io::PeriodicBoundary::None
    {
        return Err(Error::InvalidInput(
            "finite g-xTB EEQBC/q-vSZP descriptor Lagrangian cannot be used for PBC".to_string(),
        ));
    }
    if source_mol.natoms != reference_mol.natoms || source_mol.elements != reference_mol.elements {
        return Err(Error::InvalidInput(
            "g-xTB descriptor source and reference structures must have identical atom order"
                .to_string(),
        ));
    }
    let spin_inputs =
        gxtb_fixed_density_hamiltonian_spin_inputs(reference_mol, components, density, xmat)?;
    gxtb_qvszp_descriptor_lagrangian_scalar_for_structure(
        source_mol,
        reference_mol,
        model,
        components,
        &spin_inputs,
    )
}

fn add_gxtb_qvszp_basis_response_gradient_sigma(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
    normal_source: GxtbQvszpNormalAdjointSource<'_, '_>,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) -> Result<()> {
    if mol.natoms == 0 {
        return Ok(());
    }

    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_QVSZP_TIMING").is_some();
    let positions = model.positions_from_structure(mol)?;
    let mut eeqbc_cache = model.eeqbc2025().new_cache();
    let cn_started = collect_timing.then(Instant::now);
    let (_, qvszp_dcndr, qvszp_dcnd_l) =
        qvszp_coordination_numbers_with_derivatives(mol, components.state.translations())?;
    if let Some(started) = cn_started {
        eprintln!(
            "DBG_QVSZP_TIMING name=cn_derivatives total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    // The q-vSZP basis differentiated here is the immutable prepared basis
    // used by the forward H0/Fock writer.  Re-solving EEQBC through the finite
    // response path silently created a different periodic charge state and
    // therefore differentiated a basis that never appeared in the SCF.
    let qvszp_cn_slice = components.state.coordination_numbers().qvszp();
    let qvszp_charges = components.state.qvszp_charges();
    let eeqbc_charges = components.state.eeqbc_charges();

    let (qeff_adjoint, h0_qeff_adjoint) = gxtb_qvszp_effective_charge_lagrangian_adjoint(
        mol,
        model,
        components,
        spin_inputs,
        qvszp_cn_slice,
        qvszp_charges,
        eeqbc_charges,
        normal_source,
    )?;

    let (charge_adjoint, cn_adjoint) = gxtb_qvszp_transformed_adjoint_vectors(
        mol,
        qvszp_cn_slice,
        eeqbc_charges,
        &qeff_adjoint,
        &h0_qeff_adjoint,
    )?;
    let eeqbc_started = collect_timing.then(Instant::now);
    let eeqbc_response = if mol.periodic == PeriodicBoundary::None {
        model
            .eeqbc2025()
            .solve_charges_with_contracted_derivatives(
                Eeqbc2025SolveInput {
                    positions: positions.view(),
                    translations: components.state.translations(),
                    external_potential: None,
                    total_charge: mol.total_charge,
                },
                model.eeqbc2025_parameters(),
                charge_adjoint.view(),
                &mut eeqbc_cache,
            )?
    } else {
        let lattice = gxtb_lattice_matrix(mol)?;
        model
            .eeqbc2025()
            .solve_charges_periodic_with_contracted_derivatives(
                Eeqbc2025PeriodicSolveInput {
                    positions: positions.view(),
                    lattice: lattice.view(),
                    periodic: gxtb_periodic_flags(mol.periodic),
                    external_potential: None,
                    total_charge: mol.total_charge,
                },
                model.eeqbc2025_parameters(),
                charge_adjoint.view(),
                &mut eeqbc_cache,
            )?
    };
    if let Some(started) = eeqbc_started {
        eprintln!(
            "DBG_QVSZP_TIMING name=eeqbc_contracted_derivatives total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    let chain_started = collect_timing.then(Instant::now);
    *gradient += &eeqbc_response.gradient;
    *sigma += &eeqbc_response.sigma;
    for atom in 0..mol.natoms {
        for moved_atom in 0..mol.natoms {
            for cart in 0..3 {
                gradient[[moved_atom, cart]] +=
                    cn_adjoint[atom] * qvszp_dcndr[[cart, moved_atom, atom]];
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                sigma[[row, col]] += cn_adjoint[atom] * qvszp_dcnd_l[[row, col, atom]];
            }
        }
    }
    if let Some(started) = chain_started {
        eprintln!(
            "DBG_QVSZP_TIMING name=chain_contraction total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn gxtb_qvszp_transformed_adjoint_vectors(
    mol: &Structure,
    qvszp_cn: &[Real],
    eeqbc_charges: &[Real],
    qeff_adjoint: &Array1<Real>,
    h0_qeff_adjoint: &Array1<Real>,
) -> Result<(Array1<Real>, Array1<Real>)> {
    for (label, len) in [
        ("q-vSZP CN", qvszp_cn.len()),
        ("EEQBC charge", eeqbc_charges.len()),
        ("normal qeff adjoint", qeff_adjoint.len()),
        ("H0 qeff adjoint", h0_qeff_adjoint.len()),
    ] {
        if len != mol.natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB q-vSZP transformed adjoint {label} has length {len}, expected {}",
                mol.natoms,
            )));
        }
    }

    let normal_parameters = gxtb_qvszp_effective_charge_parameters();
    if normal_parameters.len() < 103 {
        return Err(Error::InvalidInput(
            "g-xTB q-vSZP parameter tables are unexpectedly short".to_string(),
        ));
    }

    let mut charge_adjoint = Array1::<Real>::zeros(mol.natoms);
    let mut cn_adjoint = Array1::<Real>::zeros(mol.natoms);
    for atom in 0..mol.natoms {
        let atomic_number = mol.elements[atom].atomic_number() as usize;
        if atomic_number == 0 || atomic_number > normal_parameters.len() {
            return Err(Error::InvalidInput(format!(
                "q-vSZP basis response does not cover atom {atom} with atomic number {atomic_number}"
            )));
        }
        let normal_deriv = qvszp_effective_charge_derivatives(
            eeqbc_charges[atom],
            qvszp_cn[atom],
            eeqbc_charges[atom],
            normal_parameters[atomic_number - 1],
        )?;
        let h0_parameters = gxtb_h0_qvszp_effective_charge_parameters(
            atomic_number,
            normal_parameters[atomic_number - 1],
        )?;
        let h0_deriv = qvszp_effective_charge_derivatives(
            eeqbc_charges[atom],
            qvszp_cn[atom],
            eeqbc_charges[atom],
            h0_parameters,
        )?;
        let normal_charge_weight = normal_deriv.charge + normal_deriv.eeqbc_charge;
        let h0_charge_weight = h0_deriv.charge + h0_deriv.eeqbc_charge;
        charge_adjoint[atom] =
            qeff_adjoint[atom] * normal_charge_weight + h0_qeff_adjoint[atom] * h0_charge_weight;
        cn_adjoint[atom] = qeff_adjoint[atom] * normal_deriv.coordination_number
            + h0_qeff_adjoint[atom] * h0_deriv.coordination_number;
    }
    if diagnostic_env_var_os!("TB_DEBUG_QVSZP_ADJOINT").is_some() {
        eprintln!(
            "DBG_QVSZP_TRANSFORM_INPUT cn={qvszp_cn:?} eeqbc={eeqbc_charges:?} normal={qeff_adjoint:?} h0={h0_qeff_adjoint:?}"
        );
        eprintln!(
            "DBG_QVSZP_TRANSFORMED charge={:?} cn={:?}",
            charge_adjoint.as_slice().unwrap_or(&[]),
            cn_adjoint.as_slice().unwrap_or(&[])
        );
    }
    Ok((charge_adjoint, cn_adjoint))
}

#[cfg(test)]
fn add_gxtb_qvszp_basis_response_gradient_sigma_finite_difference_reference(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) -> Result<()> {
    const STEP: Real = 1.0e-5;

    for atom in 0..mol.natoms {
        for cart in 0..3 {
            let mut plus = mol.clone();
            let mut minus = mol.clone();
            plus.positions[atom][cart] += STEP;
            minus.positions[atom][cart] -= STEP;

            let e_plus = gxtb_qvszp_descriptor_lagrangian_scalar_for_structure(
                &plus,
                mol,
                model,
                components,
                spin_inputs,
            )?;
            let e_minus = gxtb_qvszp_descriptor_lagrangian_scalar_for_structure(
                &minus,
                mol,
                model,
                components,
                spin_inputs,
            )?;
            gradient[[atom, cart]] += (e_plus - e_minus) / (2.0 * STEP);
        }
    }

    for row in 0..3 {
        for col in 0..3 {
            let mut plus = mol.clone();
            let mut minus = mol.clone();
            for atom in 0..mol.natoms {
                let displacement = STEP * mol.positions[atom][col];
                plus.positions[atom][row] += displacement;
                minus.positions[atom][row] -= displacement;
            }

            let e_plus = gxtb_qvszp_descriptor_lagrangian_scalar_for_structure(
                &plus,
                mol,
                model,
                components,
                spin_inputs,
            )?;
            let e_minus = gxtb_qvszp_descriptor_lagrangian_scalar_for_structure(
                &minus,
                mol,
                model,
                components,
                spin_inputs,
            )?;
            sigma[[row, col]] += (e_plus - e_minus) / (2.0 * STEP);
        }
    }

    Ok(())
}

fn apply_cn_chain_rule(
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
    coord: &CoordinationDerivatives,
    d_edcn: &Array1<Real>,
) {
    apply_cn_chain_rule_views(
        gradient,
        sigma,
        coord.dcndr.view(),
        coord.dcnd_l.view(),
        d_edcn,
    );
}

fn apply_cn_chain_rule_views(
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
    dcndr: ArrayView3<'_, Real>,
    dcnd_l: ArrayView3<'_, Real>,
    d_edcn: &Array1<Real>,
) {
    let nat = d_edcn.len();
    assert_eq!(
        gradient.dim(),
        (nat, 3),
        "CN chain-rule gradient has the wrong shape"
    );
    assert_eq!(
        sigma.dim(),
        (3, 3),
        "CN chain-rule stress has the wrong shape"
    );
    assert_eq!(
        dcndr.dim(),
        (3, nat, nat),
        "CN coordinate derivatives have the wrong shape"
    );
    assert_eq!(
        dcnd_l.dim(),
        (3, 3, nat),
        "CN lattice derivatives have the wrong shape"
    );
    for iat in 0..nat {
        for jat in 0..nat {
            for cart in 0..3 {
                gradient[[iat, cart]] += dcndr[[cart, iat, jat]] * d_edcn[jat];
            }
        }
    }

    for iat in 0..nat {
        for row in 0..3 {
            for col in 0..3 {
                sigma[[row, col]] += dcnd_l[[row, col, iat]] * d_edcn[iat];
            }
        }
    }
}

fn final_derivative_debug_enabled() -> bool {
    diagnostic_env_var!("TB_DEBUG_FINAL_DERIVS").is_ok()
}

fn final_derivative_full_debug_enabled() -> bool {
    diagnostic_env_var!("TB_DEBUG_FINAL_DERIVS_FULL").is_ok()
}

fn h0_density_debug_enabled() -> bool {
    diagnostic_env_var!("TB_DEBUG_H0_DENSITY").is_ok()
}

fn fro_norm(matrix: &Array2<Real>) -> Real {
    matrix.iter().map(|v| v * v).sum::<Real>().sqrt()
}

fn debug_print_gradient_snapshot(label: &str, gradient: &Array2<Real>) {
    if !final_derivative_debug_enabled() {
        return;
    }
    let g11 = gradient.get((0, 0)).copied().unwrap_or(0.0);
    let g12 = gradient.get((0, 1)).copied().unwrap_or(0.0);
    let g13 = gradient.get((0, 2)).copied().unwrap_or(0.0);
    eprintln!(
        "DBG_FINAL_GRAD label={} fro={:.16e} g11={:.16e} g12={:.16e} g13={:.16e}",
        label,
        fro_norm(gradient),
        g11,
        g12,
        g13
    );
    if final_derivative_full_debug_enabled() {
        for i in 0..gradient.nrows() {
            let mut line = format!(
                "DBG_FINAL_GRAD_ROW label={} i={} ncol={}",
                label,
                i,
                gradient.ncols()
            );
            for j in 0..gradient.ncols() {
                line.push_str(&format!(" g{}={:.16e}", j, gradient[[i, j]]));
            }
            eprintln!("{line}");
        }
    }
}

fn debug_print_sigma_snapshot(label: &str, sigma: &Array2<Real>) {
    if !final_derivative_debug_enabled() {
        return;
    }
    let s11 = sigma.get((0, 0)).copied().unwrap_or(0.0);
    let s12 = sigma.get((0, 1)).copied().unwrap_or(0.0);
    let s13 = sigma.get((0, 2)).copied().unwrap_or(0.0);
    eprintln!(
        "DBG_FINAL_SIGMA label={} fro={:.16e} s11={:.16e} s12={:.16e} s13={:.16e}",
        label,
        fro_norm(sigma),
        s11,
        s12,
        s13
    );
    if final_derivative_full_debug_enabled() {
        for i in 0..sigma.nrows() {
            let mut line = format!(
                "DBG_FINAL_SIGMA_ROW label={} i={} ncol={}",
                label,
                i,
                sigma.ncols()
            );
            for j in 0..sigma.ncols() {
                line.push_str(&format!(" s{}={:.16e}", j, sigma[[i, j]]));
            }
            eprintln!("{line}");
        }
    }
}

fn debug_print_h0_density_inputs_if_requested(
    spin_inputs: &HamiltonianSpinInputs<'_>,
    potential: &FinalizedScfPotential<'_>,
) {
    if !h0_density_debug_enabled() {
        return;
    }

    let (rows, cols) = spin_inputs.charge_density.dim();
    let mut density_norm_sq = 0.0;
    let mut xmat_norm_sq = 0.0;
    for row in 0..rows {
        for col in 0..cols {
            let p = spin_inputs.charge_density.value(row, col);
            let x = spin_inputs.charge_xmat.value(row, col);
            density_norm_sq += p * p;
            xmat_norm_sq += x * x;
        }
    }
    let density_norm = density_norm_sq.sqrt();
    let xmat_norm = xmat_norm_sq.sqrt();
    let p11 = if rows > 0 && cols > 0 {
        spin_inputs.charge_density.value(0, 0)
    } else {
        0.0
    };
    let p21 = if rows > 1 && cols > 0 {
        spin_inputs.charge_density.value(1, 0)
    } else {
        0.0
    };
    let x11 = if rows > 0 && cols > 0 {
        spin_inputs.charge_xmat.value(0, 0)
    } else {
        0.0
    };
    let x21 = if rows > 1 && cols > 0 {
        spin_inputs.charge_xmat.value(1, 0)
    } else {
        0.0
    };
    let vao_norm = potential.vao.iter().map(|v| v * v).sum::<Real>().sqrt();
    let vdp_norm = potential.vdp.iter().map(|v| v * v).sum::<Real>().sqrt();
    let vqp_norm = potential.vqp.iter().map(|v| v * v).sum::<Real>().sqrt();
    let vao1 = potential.vao.get((0, 0)).copied().unwrap_or(0.0);
    let vao2 = potential.vao.get((1, 0)).copied().unwrap_or(0.0);
    let vdp1 = potential.vdp.get((0, 0, 0)).copied().unwrap_or(0.0);
    let vqp1 = potential.vqp.get((0, 0, 0)).copied().unwrap_or(0.0);

    eprintln!(
        "DBG_H0_DENSITY pmat_norm={:.16e} p11={:.16e} p21={:.16e} xmat_norm={:.16e} x11={:.16e} x21={:.16e} vao_norm={:.16e} vao1={:.16e} vao2={:.16e} vdp_norm={:.16e} vdp1={:.16e} vqp_norm={:.16e} vqp1={:.16e}",
        density_norm,
        p11,
        p21,
        xmat_norm,
        x11,
        x21,
        vao_norm,
        vao1,
        vao2,
        vdp_norm,
        vdp1,
        vqp_norm,
        vqp1
    );
}

#[cfg(test)]
mod runtime_guard_tests {
    use super::*;
    use crate::localization::{ShellLocalizationU, ShellLocalizationUTerm};
    use mctc::io::{read_poscar, read_structure, CoordinateUnit, Element};
    use nalgebra::Point3;
    use std::fs::File;
    use std::path::PathBuf;

    #[test]
    fn finite_static_anisotropy_field_fuses_into_h0_dipole_potential() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .unwrap();
        let nao = components.acp_basis.nao();
        let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
            let lo = row.min(col) as Real;
            let hi = row.max(col) as Real;
            (0.37 + 0.013 * lo - 0.007 * hi) / (1.0 + lo + hi)
        });
        let separate = gxtb_h0_anisotropy_fixed_field_integral_response_from_charge_density(
            &structure,
            &components,
            density.view(),
            None,
        )
        .unwrap();
        let explicit_field_adjoint = compute_multipole_fused_local_centered_vector_field_adjoint(
            &components.acp_basis,
            &structure,
            None,
            density.view(),
        )
        .unwrap();
        let cached_field_adjoint = gxtb_h0_local_centered_anisotropy_field_adjoint(
            &components.acp_basis,
            &structure,
            &components.scf_integrals,
            density.view(),
        )
        .unwrap();
        let field_adjoint_error = (&cached_field_adjoint - &explicit_field_adjoint)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, Real::max);
        assert!(
            field_adjoint_error <= 2.0e-13,
            "cached finite local-field adjoint mismatch: {field_adjoint_error:.16e}"
        );

        let field = gxtb_h0_binary_anisotropy_field(&structure).unwrap();
        let mut vdp = Array3::<Real>::zeros((3, structure.natoms, 1));
        for atom in 0..structure.natoms {
            for dir in 0..3 {
                vdp[[dir, atom, 0]] = field[[atom, dir]];
            }
        }
        let vat = Array2::<Real>::zeros((structure.natoms, 1));
        let vsh = Array2::<Real>::zeros((components.acp_basis.nsh, 1));
        let vao = Array2::<Real>::zeros((nao, 1));
        let vqp = Array3::<Real>::zeros((6, structure.natoms, 1));
        let potential = FinalizedScfPotential {
            nspin: 1,
            nat: structure.natoms,
            nsh: components.acp_basis.nsh,
            nao,
            vat: &vat,
            vsh: &vsh,
            vao: &vao,
            vdp: &vdp,
            vqp: &vqp,
        };
        let zero_xmat = Array2::<Real>::zeros((nao, nao));
        let spin_inputs = HamiltonianSpinInputs::restricted(&density, &zero_xmat);
        let context =
            build_hamiltonian_derivative_context(&structure, &components.h0_basis, 1.0e-12)
                .unwrap();
        let shell_selfenergy = vec![0.0; components.h0_basis.nsh];
        let dsedcn = vec![0.0; components.h0_basis.nsh];
        let mut d_edcn = Array1::zeros(structure.natoms);
        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut workspace = HamiltonianGradientWorkspace::default();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &components.h0_basis).unwrap();
        h0.get_gxtb_hamiltonian_gradient_into_dual_basis(
            &structure,
            &context,
            &components.h0_basis,
            &components.acp_basis,
            &spin_inputs,
            &potential,
            &shell_selfenergy,
            &dsedcn,
            &mut d_edcn,
            &mut gradient,
            &mut sigma,
            &mut workspace,
        )
        .unwrap();

        let gradient_error = (&gradient - &separate.gradient)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, Real::max);
        let sigma_error = (&sigma - &separate.sigma)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, Real::max);
        assert!(
            gradient_error <= 2.0e-13 && sigma_error <= 2.0e-13,
            "fused static-field H0 dipole potential mismatch: gradient={gradient_error:.16e} sigma={sigma_error:.16e}"
        );
    }

    fn assert_finite_runtime_exchange_split_matches_diagnostic(
        fixture: &str,
        charge: Real,
        unpaired: usize,
    ) {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gxtb")
            .join(fixture);
        let mut structure = read_structure(&path, None, CoordinateUnit::Angstrom)
            .expect("read finite exchange runtime fixture");
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let calc = XtbCalculator::gxtb(&structure).expect("build finite g-xTB calculator");
        let accuracy = AccuracySettings::default();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let mut runtime =
            build_singlepoint_runtime(&structure, &calc, true, accuracy.integral_cutoff).unwrap();
        let scf = run_scf(&structure, &calc, &mut wfn, &accuracy, &mut runtime)
            .expect("converge finite exchange runtime fixture");
        assert!(scf.converged);

        let (_, _, _, _, _, _, _, _, _, components, model, _, dense_fock, _, _) =
            runtime.scf.borrow_parts();
        let components = components.as_ref().expect("prepared g-xTB components");
        let model = model.as_ref().expect("prepared g-xTB model");
        let charge_qsh = wfn.qsh.first().expect("accepted shell charges");
        let diagnostic = gxtb_released_exchange_fixed_density_response_split_with_shell_charges(
            &structure,
            model,
            components,
            &wfn.density,
            charge_qsh,
        )
        .expect("diagnostic exchange response");
        let live_exchange = dense_fock
            .expect("live dense exchange")
            .as_any_mut()
            .downcast_mut::<GxtbMfxOfxDenseFock>()
            .expect("g-xTB dense exchange type");
        let runtime_split = gxtb_released_exchange_runtime_derivative_split_with_shell_charges(
            &structure,
            components,
            live_exchange,
            &wfn.density,
            charge_qsh,
        )
        .expect("runtime exchange response");

        let explicit_error = (&runtime_split.explicit_mulliken_bocorr.gradient
            - &diagnostic.explicit_mulliken_bocorr.gradient)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let sigma_error = (&runtime_split.explicit_mulliken_bocorr.sigma
            - &diagnostic.explicit_mulliken_bocorr.sigma)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let adjoint_error = (&runtime_split.overlap_handoff_adjoint
            - &diagnostic.overlap_handoff_adjoint)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            explicit_error <= 1.0e-14,
            "explicit destination drift: {explicit_error:.16e}"
        );
        assert!(
            sigma_error <= 1.0e-14,
            "explicit sigma drift: {sigma_error:.16e}"
        );
        assert!(adjoint_error <= 1.0e-14, "overlap adjoint drift");
    }

    #[test]
    fn finite_runtime_exchange_split_matches_required_diagnostic_destinations() {
        for (fixture, charge, unpaired) in [
            ("water_normal/water_normal.xyz", 0.0, 0),
            ("water_cation/water.xyz", 1.0, 1),
        ] {
            assert_finite_runtime_exchange_split_matches_diagnostic(fixture, charge, unpaired);
        }
    }

    #[test]
    fn finite_runtime_acp_response_matches_acp_only_diagnostic_destinations() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gxtb/water_normal/water_normal.xyz");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom)
            .expect("read finite ACP runtime fixture");
        let calc = XtbCalculator::gxtb(&structure).expect("build finite g-xTB calculator");
        let accuracy = AccuracySettings::default();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let mut runtime =
            build_singlepoint_runtime(&structure, &calc, true, accuracy.integral_cutoff).unwrap();
        let scf = run_scf(&structure, &calc, &mut wfn, &accuracy, &mut runtime)
            .expect("converge finite ACP runtime fixture");
        assert!(scf.converged);

        let (_, _, _, _, _, _, _, _, _, components, _, _, _, _, _) = runtime.scf.borrow_parts();
        let components = components.as_ref().expect("prepared g-xTB components");
        let diagnostic = gxtb_h0_acp_fixed_density_response(&structure, components, &wfn.density)
            .expect("diagnostic H0/ACP response");
        let runtime_acp = gxtb_acp_fixed_density_response(&structure, components, &wfn.density)
            .expect("runtime ACP response");

        let overlap_error = (&runtime_acp.auxiliary_overlap.gradient
            - &diagnostic.acp_auxiliary_overlap.gradient)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let cn_error = (&runtime_acp.cn_coefficient.gradient
            - &diagnostic.acp_cn_coefficient.gradient)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(overlap_error <= 1.0e-14, "ACP overlap destination drift");
        assert!(cn_error <= 1.0e-14, "ACP CN destination drift");
    }

    #[test]
    fn test_final_derivatives_use_runtime_coulomb_hook() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.74 * bohr, 0.0, 0.0),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.qat[0] = ndarray::arr1(&[1.0, -1.0]);
        wfn.density[0][[0, 0]] = 1.0;

        let potential = zero_final_potential(&structure, &calc, &wfn).unwrap();
        let mut runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            true,
            AccuracySettings::default().integral_cutoff,
        )
        .unwrap();
        assert!(
            runtime.derivative_context.is_none(),
            "H0 derivative context should be built lazily after SCF scratch is released"
        );
        let derivs = compute_final_derivatives(
            &structure,
            &calc,
            &wfn,
            H0FinalPotentialRef::Owned(&potential),
            &AccuracySettings::default(),
            &mut runtime,
            false,
            None,
        )
        .unwrap();
        assert_eq!(derivs.gradient.shape(), &[2, 3]);
        assert!(derivs.gradient.iter().any(|v| v.abs() > 1.0e-12));
        assert!(runtime.derivative_context.is_some());
    }

    #[test]
    fn test_stress_returns_tensor_from_runtime_hooks() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.74 * bohr, 0.0, 0.0),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.qat[0] = ndarray::arr1(&[1.0, -1.0]);

        let stress = compute_stress(&structure, &calc, &wfn).unwrap();
        assert_eq!(stress.shape(), &[3, 3]);
        assert!(stress.iter().all(|v| v.is_finite()));
        assert!(stress.iter().any(|v| v.abs() > 1.0e-12));
    }

    #[test]
    fn test_build_h0_derivative_inputs_factorizes_uhf_spin_views() {
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.nuhf = 0.0;
        wfn.initialize_occupation(structure.nelectrons(), 2);
        wfn.density[0][[0, 0]] = 1.5;
        wfn.density[1][[0, 0]] = 0.5;
        wfn.coeff[0][[0, 0]] = 1.0;
        wfn.coeff[1][[0, 0]] = 1.0;
        wfn.focc[0][0] = 3.0;
        wfn.focc[1][0] = 1.0;
        wfn.emo[0][0] = 1.0;
        wfn.emo[1][0] = 1.0;
        wfn.update_energy_weighted_density();

        let potential = zero_final_potential(&structure, &calc, &wfn).unwrap();
        let mut scratch = FinalDerivativeScratch::default();
        let inputs = build_h0_derivative_inputs(
            &calc.basis,
            &wfn,
            H0FinalPotentialRef::Owned(&potential),
            &mut scratch,
        );

        let charge_density_00 = inputs.spin_inputs.charge_density.value(0, 0);
        let magnet_density_00 = inputs
            .spin_inputs
            .magnet_density
            .expect("uhf magnet density")
            .value(0, 0);
        let charge_xmat_00 = inputs.spin_inputs.charge_xmat.value(0, 0);
        assert_eq!(inputs.potential.nspin, 2);
        drop(inputs);

        assert!((charge_density_00 - 2.0).abs() < 1.0e-12);
        assert!((magnet_density_00 - 1.0).abs() < 1.0e-12);
        assert!((charge_xmat_00 - 4.0).abs() < 1.0e-12);
    }

    #[test]
    fn materialized_hamiltonian_input_reuses_its_matrix_storage() {
        let matrix = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let borrowed = borrow_or_materialize_hamiltonian_matrix_input(
            HamiltonianMatrixInput::materialized(&matrix),
        );

        assert!(
            matches!(borrowed, Cow::Borrowed(_)),
            "an already materialized density must not be copied for q-vSZP derivatives"
        );
    }

    /// Periodic g-xTB symmetry regression on ideal rocksalt MgO.
    ///
    /// Every atom sits on an inversion center, so the converged SCF must be
    /// fully symmetric: equal charges within each sublattice, vanishing atomic
    /// dipoles, and (through the runtime force route) vanishing forces. This
    /// locks in the periodic corrections to the H0 anisotropy field (lattice
    /// images), the AES dipole surface term (vacuum boundary), the paper-mode
    /// TB2/TB3 gating, and the image-summed TB3 gradient; the released binary
    /// instead polarizes and charge-orders this crystal.
    #[test]
    fn gxtb_periodic_mgo_scf_is_inversion_symmetric() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let a = 4.212 * 1.8897261246204404;
        let frac: [[Real; 3]; 8] = [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
        ];
        let elements = vec![
            Element::Magnesium,
            Element::Magnesium,
            Element::Magnesium,
            Element::Magnesium,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
        ];
        let positions = frac
            .iter()
            .map(|f| Point3::new(f[0] * a, f[1] * a, f[2] * a))
            .collect::<Vec<_>>();
        let structure = Structure::new(elements, positions).unwrap().with_lattice(
            mctc::io::Lattice::new(nalgebra::Matrix3::identity() * a),
            mctc::io::PeriodicBoundary::Bulk,
        );

        let calc = XtbCalculator::gxtb(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let accuracy = AccuracySettings::default();
        let mut runtime =
            build_singlepoint_runtime(&structure, &calc, true, accuracy.integral_cutoff).unwrap();
        calc.dispersion
            .update(&structure, &mut runtime.dispersion_cache)
            .unwrap();
        calc.interactions
            .update(&structure, &mut runtime.interaction_cache)
            .unwrap();
        let scf_result = run_scf(&structure, &calc, &mut wfn, &accuracy, &mut runtime).unwrap();
        assert!(scf_result.converged, "MgO g-xTB SCF must converge");

        // The anisotropy field itself must vanish on this lattice.
        let field = gxtb_h0_binary_anisotropy_field(&structure).unwrap();
        for atom in 0..structure.natoms {
            for cart in 0..3 {
                assert!(
                    field[[atom, cart]].abs() < 1.0e-12,
                    "H0 anisotropy field must vanish on ideal rocksalt (atom {atom})"
                );
            }
        }

        // Sublattice charges agree and atomic dipoles vanish.
        let qat = &wfn.qat[0];
        for atom in 1..4 {
            assert!(
                (qat[atom] - qat[0]).abs() < 1.0e-8,
                "Mg charges must be identical: {} vs {}",
                qat[atom],
                qat[0]
            );
        }
        for atom in 5..8 {
            assert!(
                (qat[atom] - qat[4]).abs() < 1.0e-8,
                "O charges must be identical: {} vs {}",
                qat[atom],
                qat[4]
            );
        }
        assert!(
            qat[0] > 0.01 && qat[4] < -0.01,
            "MgO must stay Mg-positive/O-negative: Mg={}, O={}",
            qat[0],
            qat[4]
        );
        let dpat = &wfn.dpat[0];
        for atom in 0..structure.natoms {
            for cart in 0..3 {
                assert!(
                    dpat[[cart, atom]].abs() < 1.0e-8,
                    "atomic dipole must vanish on an inversion center (atom {atom}: {})",
                    dpat[[cart, atom]]
                );
            }
        }
    }

    #[test]
    fn o12_3c_10d_3_nacl_w_only_h0_writer_respects_image_complete_cubic_symmetry() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gxtb/pbc_o12/nacl_rocksalt/NaCl.poscar");
        let structure = read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap();
        let calc = XtbCalculator::gxtb(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let accuracy = AccuracySettings::default();
        let mut runtime =
            build_singlepoint_runtime(&structure, &calc, true, accuracy.integral_cutoff).unwrap();
        calc.dispersion
            .update(&structure, &mut runtime.dispersion_cache)
            .unwrap();
        calc.interactions
            .update(&structure, &mut runtime.interaction_cache)
            .unwrap();
        let scf_result = run_scf(&structure, &calc, &mut wfn, &accuracy, &mut runtime).unwrap();
        assert!(scf_result.converged, "NaCl g-xTB SCF must converge");
        // The released binary needs 15 cycles here because its Wigner-Seitz
        // `get_pairs` hands consumers compact distance-slot indices, shifting
        // every diagonal image set by one translation (see
        // `crate::wignerseitz::get_pairs`). With the indexing fixed and the
        // periodic TB2/TB3 gates on the paper kernels the symmetric NaCl SCC
        // converges in 11 cycles; the pinned intermediates below deviate from
        // the x86 capture for the same reasons.
        assert_eq!(
            scf_result.iterations, 11,
            "post-PBC-fix NaCl SCF cycle count"
        );
        wfn.update_energy_weighted_density();

        let (h0_basis, exchange_seed) = {
            let (_, _, _, _, _, _, _, _, _, components, model, _, _, _, _) =
                runtime.scf.borrow_parts();
            let components = components
                .as_ref()
                .expect("W-only H0 gate needs prepared g-xTB components");
            let model = model
                .as_ref()
                .expect("W-only H0 gate needs prepared g-xTB model");
            let qsh = wfn
                .qsh
                .first()
                .expect("W-only H0 gate needs accepted charge-channel qsh");
            let exchange = gxtb_released_exchange_fixed_density_response_split_with_shell_charges(
                &structure,
                model,
                components,
                &wfn.density,
                qsh,
            )
            .unwrap();
            (
                components.h0_basis.clone(),
                exchange.overlap_handoff_adjoint,
            )
        };
        let shell_selfenergy = runtime
            .scf
            .shell_selfenergy()
            .expect("W-only H0 gate needs live shell selfenergies")
            .to_vec();
        let dsedcn = runtime
            .scf
            .dsedcn()
            .expect("W-only H0 gate needs live selfenergy CN derivatives")
            .to_vec();

        let mut derivative_scratch = FinalDerivativeScratch::default();
        let h0_inputs = build_h0_derivative_inputs(
            &calc.basis,
            &wfn,
            H0FinalPotentialRef::Scratch(&scf_result.final_potential),
            &mut derivative_scratch,
        );
        let orbital_w = materialize_hamiltonian_matrix_input(h0_inputs.spin_inputs.charge_xmat);
        let adjusted_w = orbital_w + exchange_seed;
        let zero_density = Array2::zeros(adjusted_w.dim());
        let spin_inputs = HamiltonianSpinInputs::restricted(&zero_density, &adjusted_w);
        let h0_context =
            build_hamiltonian_derivative_context(&structure, &h0_basis, accuracy.integral_cutoff)
                .unwrap();
        let mut d_edcn = Array1::zeros(structure.natoms);
        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut workspace = HamiltonianGradientWorkspace::default();
        calc.h0
            .get_gxtb_hamiltonian_gradient_into_dual_basis(
                &structure,
                &h0_context,
                &h0_basis,
                &calc.basis,
                &spin_inputs,
                &h0_inputs.potential,
                &shell_selfenergy,
                &dsedcn,
                &mut d_edcn,
                &mut gradient,
                &mut sigma,
                &mut workspace,
            )
            .unwrap();

        // SI Eqs. 63/64/68 retain translated same-atom H0 blocks. The exact
        // scalar changes when those blocks are restored, while cubic symmetry
        // remains the source-backed invariant: zero force and isotropic stress.
        let gradient_error = gradient
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let sigma_diagonal = [sigma[[0, 0]], sigma[[1, 1]], sigma[[2, 2]]];
        let sigma_mean = sigma_diagonal.iter().sum::<Real>() / 3.0;
        let sigma_error = sigma_diagonal
            .iter()
            .map(|value| (value - sigma_mean).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "O12.3c-10d-3 W-only H0 gradient={gradient_error:.16e} sigma={sigma_error:.16e} actual_gradient_atom0={:?} actual_sigma_diag={:?}",
            gradient.row(0).to_vec(),
            sigma_diagonal
        );
        assert!(
            gradient_error <= 1.0e-10 && sigma_error <= 1.0e-8,
            "image-complete W-only H0 writer violates cubic symmetry"
        );
        assert!(
            sigma_mean.abs() > 1.0e-3,
            "W-only stress fixture must be non-vacuous"
        );
    }

    #[test]
    fn o12_3c_10d_4_nacl_density_only_h0_writer_respects_image_complete_cubic_symmetry() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gxtb/pbc_o12/nacl_rocksalt/NaCl.poscar");
        let structure = read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap();
        let calc = XtbCalculator::gxtb(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let accuracy = AccuracySettings::default();
        let mut runtime =
            build_singlepoint_runtime(&structure, &calc, true, accuracy.integral_cutoff).unwrap();
        calc.dispersion
            .update(&structure, &mut runtime.dispersion_cache)
            .unwrap();
        calc.interactions
            .update(&structure, &mut runtime.interaction_cache)
            .unwrap();
        let scf_result = run_scf(&structure, &calc, &mut wfn, &accuracy, &mut runtime).unwrap();
        assert!(scf_result.converged, "NaCl g-xTB SCF must converge");
        // 15 cycles in the released binary; 11 after the Wigner-Seitz
        // compact-index fix and the paper-mode periodic TB2/TB3 gates (see
        // `o12_3c_10d_3_nacl_w_only_...` above). The pinned component values
        // below likewise deviate from the x86 capture: the diagonal image
        // sets are no longer shifted by one translation, so the symmetric
        // crystal produces symmetric values.
        assert_eq!(
            scf_result.iterations, 11,
            "post-PBC-fix NaCl SCF cycle count"
        );
        wfn.update_energy_weighted_density();

        let (h0_basis, shell_potential_handoff, fixed_field_integral) = {
            let (_, _, _, _, _, _, _, _, _, components, model, _, _, _, _) =
                runtime.scf.borrow_parts();
            let components = components
                .as_ref()
                .expect("density-only H0 gate needs prepared g-xTB components");
            let model = model
                .as_ref()
                .expect("density-only H0 gate needs prepared g-xTB model");
            let qsh = wfn
                .qsh
                .first()
                .expect("density-only H0 gate needs accepted charge-channel qsh");
            let exchange = gxtb_released_exchange_fixed_density_response_split_with_shell_charges(
                &structure,
                model,
                components,
                &wfn.density,
                qsh,
            )
            .unwrap();
            let fixed_field_integral = gxtb_h0_anisotropy_fixed_field_integral_response(
                &structure,
                components,
                &wfn.density,
            )
            .unwrap();
            (
                components.h0_basis.clone(),
                exchange.shell_potential_handoff,
                fixed_field_integral,
            )
        };
        let shell_selfenergy = runtime
            .scf
            .shell_selfenergy()
            .expect("density-only H0 gate needs live shell selfenergies")
            .to_vec();
        let dsedcn = runtime
            .scf
            .dsedcn()
            .expect("density-only H0 gate needs live selfenergy CN derivatives")
            .to_vec();

        let mut derivative_scratch = FinalDerivativeScratch::default();
        let h0_inputs = build_h0_derivative_inputs(
            &calc.basis,
            &wfn,
            H0FinalPotentialRef::Scratch(&scf_result.final_potential),
            &mut derivative_scratch,
        );
        let density = materialize_hamiltonian_matrix_input(h0_inputs.spin_inputs.charge_density);
        let zero_w = Array2::zeros(density.dim());
        let spin_inputs = HamiltonianSpinInputs::restricted(&density, &zero_w);
        let mut adjusted_vsh = h0_inputs.potential.vsh.to_owned();
        let mut adjusted_vao = h0_inputs.potential.vao.to_owned();
        for shell in 0..calc.basis.nsh {
            let handoff = shell_potential_handoff[shell];
            adjusted_vsh[[shell, 0]] += handoff;
            let first_ao = calc.basis.iao_sh[shell];
            for local_ao in 0..calc.basis.nao_sh[shell] {
                adjusted_vao[[first_ao + local_ao, 0]] += handoff;
            }
        }
        let potential = FinalizedScfPotential {
            nspin: h0_inputs.potential.nspin,
            nat: h0_inputs.potential.nat,
            nsh: h0_inputs.potential.nsh,
            nao: h0_inputs.potential.nao,
            vat: h0_inputs.potential.vat,
            vsh: &adjusted_vsh,
            vao: &adjusted_vao,
            vdp: h0_inputs.potential.vdp,
            vqp: h0_inputs.potential.vqp,
        };
        let h0_context =
            build_hamiltonian_derivative_context(&structure, &h0_basis, accuracy.integral_cutoff)
                .unwrap();
        let mut d_edcn = Array1::zeros(structure.natoms);
        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut workspace = HamiltonianGradientWorkspace::default();
        calc.h0
            .get_gxtb_hamiltonian_gradient_into_dual_basis(
                &structure,
                &h0_context,
                &h0_basis,
                &calc.basis,
                &spin_inputs,
                &potential,
                &shell_selfenergy,
                &dsedcn,
                &mut d_edcn,
                &mut gradient,
                &mut sigma,
                &mut workspace,
            )
            .unwrap();
        gradient += &fixed_field_integral.gradient;
        sigma += &fixed_field_integral.sigma;

        let zero_selfenergy = vec![0.0; shell_selfenergy.len()];
        let zero_dsedcn = vec![0.0; dsedcn.len()];
        let mut potential_gradient = Array2::zeros((structure.natoms, 3));
        let mut potential_sigma = Array2::zeros((3, 3));
        let mut potential_d_edcn = Array1::zeros(structure.natoms);
        calc.h0
            .get_gxtb_hamiltonian_gradient_into_dual_basis(
                &structure,
                &h0_context,
                &h0_basis,
                &calc.basis,
                &spin_inputs,
                &potential,
                &zero_selfenergy,
                &zero_dsedcn,
                &mut potential_d_edcn,
                &mut potential_gradient,
                &mut potential_sigma,
                &mut workspace,
            )
            .unwrap();
        potential_gradient += &fixed_field_integral.gradient;
        potential_sigma += &fixed_field_integral.sigma;

        let zero_vao = Array2::zeros(adjusted_vao.dim());
        let multipole_only_potential = FinalizedScfPotential {
            nspin: potential.nspin,
            nat: potential.nat,
            nsh: potential.nsh,
            nao: potential.nao,
            vat: potential.vat,
            vsh: potential.vsh,
            vao: &zero_vao,
            vdp: potential.vdp,
            vqp: potential.vqp,
        };
        let mut multipole_gradient = Array2::zeros((structure.natoms, 3));
        let mut multipole_sigma = Array2::zeros((3, 3));
        let mut multipole_d_edcn = Array1::zeros(structure.natoms);
        calc.h0
            .get_gxtb_hamiltonian_gradient_into_dual_basis(
                &structure,
                &h0_context,
                &h0_basis,
                &calc.basis,
                &spin_inputs,
                &multipole_only_potential,
                &zero_selfenergy,
                &zero_dsedcn,
                &mut multipole_d_edcn,
                &mut multipole_gradient,
                &mut multipole_sigma,
                &mut workspace,
            )
            .unwrap();
        let zero_vdp = Array3::zeros(potential.vdp.dim());
        let quadrupole_only_potential = FinalizedScfPotential {
            nspin: potential.nspin,
            nat: potential.nat,
            nsh: potential.nsh,
            nao: potential.nao,
            vat: potential.vat,
            vsh: potential.vsh,
            vao: &zero_vao,
            vdp: &zero_vdp,
            vqp: potential.vqp,
        };
        let mut quadrupole_gradient = Array2::zeros((structure.natoms, 3));
        let mut quadrupole_sigma = Array2::zeros((3, 3));
        let mut quadrupole_d_edcn = Array1::zeros(structure.natoms);
        calc.h0
            .get_gxtb_hamiltonian_gradient_into_dual_basis(
                &structure,
                &h0_context,
                &h0_basis,
                &calc.basis,
                &spin_inputs,
                &quadrupole_only_potential,
                &zero_selfenergy,
                &zero_dsedcn,
                &mut quadrupole_d_edcn,
                &mut quadrupole_gradient,
                &mut quadrupole_sigma,
                &mut workspace,
            )
            .unwrap();
        let zero_vqp = Array3::zeros(potential.vqp.dim());
        let dipole_only_potential = FinalizedScfPotential {
            nspin: potential.nspin,
            nat: potential.nat,
            nsh: potential.nsh,
            nao: potential.nao,
            vat: potential.vat,
            vsh: potential.vsh,
            vao: &zero_vao,
            vdp: potential.vdp,
            vqp: &zero_vqp,
        };
        let mut dipole_gradient = Array2::zeros((structure.natoms, 3));
        let mut dipole_sigma = Array2::zeros((3, 3));
        let mut dipole_d_edcn = Array1::zeros(structure.natoms);
        calc.h0
            .get_gxtb_hamiltonian_gradient_into_dual_basis(
                &structure,
                &h0_context,
                &h0_basis,
                &calc.basis,
                &spin_inputs,
                &dipole_only_potential,
                &zero_selfenergy,
                &zero_dsedcn,
                &mut dipole_d_edcn,
                &mut dipole_gradient,
                &mut dipole_sigma,
                &mut workspace,
            )
            .unwrap();
        let scalar_gradient = &potential_gradient - &multipole_gradient;
        let scalar_sigma = &potential_sigma - &multipole_sigma;

        let eht_gradient = &gradient - &potential_gradient;
        let eht_sigma = &sigma - &potential_sigma;
        let max_abs = |array: &Array2<Real>| {
            array
                .iter()
                .map(|value| value.abs())
                .fold(0.0_f64, f64::max)
        };
        let diagonal_spread = |array: &Array2<Real>| {
            let diagonal = [array[[0, 0]], array[[1, 1]], array[[2, 2]]];
            let mean = diagonal.iter().sum::<Real>() / 3.0;
            diagonal
                .iter()
                .map(|value| (value - mean).abs())
                .fold(0.0_f64, f64::max)
        };
        let max_abs_difference = |lhs: &Array2<Real>, rhs: &Array2<Real>| {
            lhs.iter()
                .zip(rhs.iter())
                .map(|(lhs, rhs)| (lhs - rhs).abs())
                .fold(0.0_f64, f64::max)
        };
        let potential_rebuilt_gradient = &scalar_gradient + &multipole_gradient;
        let potential_rebuilt_sigma = &scalar_sigma + &multipole_sigma;
        let multipole_rebuilt_gradient = &dipole_gradient + &quadrupole_gradient;
        let multipole_rebuilt_sigma = &dipole_sigma + &quadrupole_sigma;
        let potential_gradient_error =
            max_abs_difference(&potential_gradient, &potential_rebuilt_gradient);
        let potential_sigma_error = max_abs_difference(&potential_sigma, &potential_rebuilt_sigma);
        let multipole_gradient_error =
            max_abs_difference(&multipole_gradient, &multipole_rebuilt_gradient);
        let multipole_sigma_error = max_abs_difference(&multipole_sigma, &multipole_rebuilt_sigma);
        let gradient_error = max_abs(&gradient);
        let sigma_error = diagonal_spread(&sigma);
        let scalar_gradient_error = max_abs(&scalar_gradient);
        let scalar_sigma_error = diagonal_spread(&scalar_sigma);
        let eht_gradient_error = max_abs(&eht_gradient);
        let eht_sigma_error = diagonal_spread(&eht_sigma);
        eprintln!(
            "O12.3c-10d-4 density-only H0 gradient={gradient_error:.16e} sigma={sigma_error:.16e} actual_gradient_atom0={:?} actual_sigma_diag={:?}",
            gradient.row(0).to_vec(),
            [sigma[[0, 0]], sigma[[1, 1]], sigma[[2, 2]]]
        );
        eprintln!(
            "O12.3c-10d-4 split potential_gradient={potential_gradient_error:.16e} potential_sigma={potential_sigma_error:.16e} eht_gradient={eht_gradient_error:.16e} eht_sigma={eht_sigma_error:.16e} actual_potential_gradient_atom0={:?} actual_eht_gradient_atom0={:?} actual_potential_sigma_diag={:?} actual_eht_sigma_diag={:?}",
            potential_gradient.row(0).to_vec(),
            eht_gradient.row(0).to_vec(),
            [potential_sigma[[0, 0]], potential_sigma[[1, 1]], potential_sigma[[2, 2]]],
            [eht_sigma[[0, 0]], eht_sigma[[1, 1]], eht_sigma[[2, 2]]],
        );
        eprintln!(
            "O12.3c-10d-4 potential split scalar_gradient={scalar_gradient_error:.16e} scalar_sigma={scalar_sigma_error:.16e} multipole_gradient={multipole_gradient_error:.16e} multipole_sigma={multipole_sigma_error:.16e} actual_scalar_gradient_atom0={:?} actual_multipole_gradient_atom0={:?} actual_scalar_sigma_diag={:?} actual_multipole_sigma_diag={:?}",
            scalar_gradient.row(0).to_vec(),
            multipole_gradient.row(0).to_vec(),
            [scalar_sigma[[0, 0]], scalar_sigma[[1, 1]], scalar_sigma[[2, 2]]],
            [multipole_sigma[[0, 0]], multipole_sigma[[1, 1]], multipole_sigma[[2, 2]]],
        );
        eprintln!(
            "O12.3c-10d-4 multipole subowners dipole_gradient_atom0={:?} dipole_sigma={:?} quadrupole_gradient_atom0={:?} quadrupole_sigma={:?}",
            dipole_gradient.row(0).to_vec(),
            dipole_sigma.iter().copied().collect::<Vec<_>>(),
            quadrupole_gradient.row(0).to_vec(),
            quadrupole_sigma.iter().copied().collect::<Vec<_>>(),
        );
        assert!(
            multipole_gradient_error <= 1.0e-12 && multipole_sigma_error <= 1.0e-12,
            "image-complete normal-q-vSZP multipole subowners do not reassemble"
        );
        assert!(
            eht_gradient_error <= 1.0e-10 && eht_sigma_error <= 1.0e-8,
            "image-complete H0-adapted EHT owner violates cubic symmetry"
        );
        assert!(
            potential_gradient_error <= 1.0e-12
                && potential_sigma_error <= 1.0e-12
                && scalar_gradient_error <= 1.0e-10
                && scalar_sigma_error <= 1.0e-8,
            "image-complete scalar/multipole H0 potential owners are inconsistent"
        );
        assert!(
            gradient_error <= 1.0e-8 && sigma_error <= 1.0e-6,
            "image-complete density-only H0 writer violates cubic symmetry"
        );
        assert!(
            max_abs(&sigma) > 1.0e-3,
            "density-only stress fixture must be non-vacuous"
        );
        assert!(
            max_abs(&quadrupole_sigma) > 1.0e-10,
            "multipole sigma split fixture must be non-vacuous"
        );
    }

    #[test]
    #[cfg(feature = "recovery-tests")]
    // Opt-in: discovery-only nine-way x86 H0 owner decomposition; release uses the one-pass capsule ledger
    fn o12_3c_triclinic_h0_linear_owners_match_released_x86() {
        fn values(descriptor: &serde_json::Value, expected: usize, label: &str) -> Vec<Real> {
            let values = descriptor
                .as_array()
                .or_else(|| descriptor["values"].as_array())
                .unwrap_or_else(|| panic!("{label}.values must be an array"));
            assert_eq!(values.len(), expected, "{label} extent");
            values
                .iter()
                .map(|value| {
                    value
                        .as_f64()
                        .unwrap_or_else(|| panic!("{label} contains a non-number"))
                })
                .collect()
        }

        fn array2(
            descriptor: &serde_json::Value,
            rows: usize,
            cols: usize,
            label: &str,
        ) -> Array2<Real> {
            let source = values(descriptor, rows * cols, label);
            let mut output = Array2::zeros((rows, cols));
            for col in 0..cols {
                for row in 0..rows {
                    output[[row, col]] = source[row + rows * col];
                }
            }
            output
        }

        fn array3(
            descriptor: &serde_json::Value,
            first: usize,
            second: usize,
            third: usize,
            label: &str,
        ) -> Array3<Real> {
            let source = values(descriptor, first * second * third, label);
            let mut output = Array3::zeros((first, second, third));
            for k in 0..third {
                for j in 0..second {
                    for i in 0..first {
                        output[[i, j, k]] = source[i + first * (j + second * k)];
                    }
                }
            }
            output
        }

        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gxtb/pbc_o12/nacl_triclinic_probe");
        let structure = read_poscar(
            File::open(root.join("NaCl.poscar")).unwrap(),
            CoordinateUnit::Angstrom,
        )
        .unwrap();
        let capsule: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("derivative_capsule.json")).unwrap(),
        )
        .unwrap();
        let oracle: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("h0_linear_components.json")).unwrap(),
        )
        .unwrap();
        let calc = XtbCalculator::gxtb(&structure).unwrap();
        let accuracy = AccuracySettings::default();
        let mut runtime =
            build_singlepoint_runtime(&structure, &calc, true, accuracy.integral_cutoff).unwrap();
        let components = {
            let (_, _, _, _, _, _, _, _, _, components, _, _, _, _, _) = runtime.scf.borrow_parts();
            components
                .expect("triclinic H0 gate needs prepared g-xTB components")
                .clone()
        };
        let shell_selfenergy = runtime
            .scf
            .shell_selfenergy()
            .expect("triclinic H0 gate needs live shell selfenergies")
            .to_vec();
        let dsedcn = runtime
            .scf
            .dsedcn()
            .expect("triclinic H0 gate needs shell-energy CN derivatives")
            .to_vec();

        let nao = calc.basis.nao;
        let nat = structure.natoms;
        let density = array2(&capsule["h0_entry"]["density"], nao, nao, "H0 density");
        let xmat = array2(&capsule["h0_entry"]["wdensity"], nao, nao, "H0 wdensity");
        let potential_json = &capsule["h0_entry"]["final_potential"];
        let mut potential = Potential::new(&structure, &calc.basis, 1, false);
        potential.vat = array2(&potential_json["vat"], nat, 1, "H0 vat");
        potential.vsh = array2(&potential_json["vsh"], calc.basis.nsh, 1, "H0 vsh");
        potential.vao = array2(&potential_json["vao"], nao, 1, "H0 vao");
        potential.vdp = array3(&potential_json["vdp"], 3, nat, 1, "H0 vdp");
        let fortran_vqp = array3(&potential_json["vqp"], 6, nat, 1, "H0 vqp");
        const FORTRAN_TO_INTERNAL_QPAT: [usize; 6] = [0, 1, 3, 2, 4, 5];
        for atom in 0..nat {
            for fortran_component in 0..6 {
                potential.vqp[[FORTRAN_TO_INTERNAL_QPAT[fortran_component], atom, 0]] =
                    fortran_vqp[[fortran_component, atom, 0]];
            }
        }
        let finalized_potential = FinalizedScfPotential::from_owned(&potential);
        let context = build_hamiltonian_derivative_context(
            &structure,
            &components.h0_basis,
            accuracy.integral_cutoff,
        )
        .unwrap();
        let zero_density = Array2::zeros((nao, nao));
        let zero_xmat = Array2::zeros((nao, nao));
        let zero_selfenergy = vec![0.0; shell_selfenergy.len()];
        let evaluate = |mode: &str| {
            let (mode_density, mode_xmat, mode_selfenergy) = match mode {
                "total" => (&density, &xmat, shell_selfenergy.as_slice()),
                "zero_density" => (&zero_density, &xmat, shell_selfenergy.as_slice()),
                "zero_xmat" => (&density, &zero_xmat, shell_selfenergy.as_slice()),
                "zero_selfenergy" => (&density, &xmat, zero_selfenergy.as_slice()),
                _ => panic!("unknown H0 linear mode {mode}"),
            };
            let spin_inputs = HamiltonianSpinInputs::restricted(mode_density, mode_xmat);
            let mut d_edcn = Array1::zeros(nat);
            let mut gradient = Array2::zeros((nat, 3));
            let mut sigma = Array2::zeros((3, 3));
            let mut workspace = HamiltonianGradientWorkspace::default();
            calc.h0
                .get_gxtb_hamiltonian_gradient_into_dual_basis(
                    &structure,
                    &context,
                    &components.h0_basis,
                    &calc.basis,
                    &spin_inputs,
                    &finalized_potential,
                    mode_selfenergy,
                    &dsedcn,
                    &mut d_edcn,
                    &mut gradient,
                    &mut sigma,
                    &mut workspace,
                )
                .unwrap();
            (gradient, sigma)
        };

        let mut failures = Vec::new();
        for mode in ["total", "zero_density", "zero_xmat", "zero_selfenergy"] {
            let (gradient, sigma) = evaluate(mode);
            let expected_gradient = values(
                &oracle["modes"][mode]["gradient_delta"],
                nat * 3,
                &format!("{mode} x86 gradient"),
            );
            let expected_sigma = values(
                &oracle["modes"][mode]["sigma_delta"],
                9,
                &format!("{mode} x86 sigma"),
            );
            let gradient_error = gradient
                .iter()
                .zip(&expected_gradient)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            let sigma_error = sigma
                .iter()
                .zip(&expected_sigma)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            eprintln!(
                "O12 triclinic H0 linear mode={mode} gradient={gradient_error:.16e} sigma={sigma_error:.16e} actual_gradient={:?} actual_sigma={:?}",
                gradient.iter().copied().collect::<Vec<_>>(),
                sigma.iter().copied().collect::<Vec<_>>(),
            );
            if gradient_error > 2.0e-11 || sigma_error > 1.0e-8 {
                failures.push(format!(
                    "{mode}: gradient={gradient_error:.3e} sigma={sigma_error:.3e}"
                ));
            }
        }
        let zero_vao = Array2::zeros(finalized_potential.vao.dim());
        let zero_vdp = Array3::zeros(finalized_potential.vdp.dim());
        let zero_vqp = Array3::zeros(finalized_potential.vqp.dim());
        for mode in [
            "potential_total",
            "zero_vao",
            "zero_vdp",
            "zero_vqp",
            "zero_multipoles",
        ] {
            let mode_potential = FinalizedScfPotential {
                nspin: finalized_potential.nspin,
                nat: finalized_potential.nat,
                nsh: finalized_potential.nsh,
                nao: finalized_potential.nao,
                vat: finalized_potential.vat,
                vsh: finalized_potential.vsh,
                vao: if mode == "zero_vao" {
                    &zero_vao
                } else {
                    finalized_potential.vao
                },
                vdp: if matches!(mode, "zero_vdp" | "zero_multipoles") {
                    &zero_vdp
                } else {
                    finalized_potential.vdp
                },
                vqp: if matches!(mode, "zero_vqp" | "zero_multipoles") {
                    &zero_vqp
                } else {
                    finalized_potential.vqp
                },
            };
            let spin_inputs = HamiltonianSpinInputs::restricted(&density, &zero_xmat);
            let mut d_edcn = Array1::zeros(nat);
            let mut gradient = Array2::zeros((nat, 3));
            let mut sigma = Array2::zeros((3, 3));
            let mut workspace = HamiltonianGradientWorkspace::default();
            calc.h0
                .get_gxtb_hamiltonian_gradient_into_dual_basis(
                    &structure,
                    &context,
                    &components.h0_basis,
                    &calc.basis,
                    &spin_inputs,
                    &mode_potential,
                    &zero_selfenergy,
                    &dsedcn,
                    &mut d_edcn,
                    &mut gradient,
                    &mut sigma,
                    &mut workspace,
                )
                .unwrap();
            let expected_gradient = values(
                &oracle["potential_modes"][mode]["gradient_delta"],
                nat * 3,
                &format!("{mode} x86 gradient"),
            );
            let expected_sigma = values(
                &oracle["potential_modes"][mode]["sigma_delta"],
                9,
                &format!("{mode} x86 sigma"),
            );
            let gradient_error = gradient
                .iter()
                .zip(&expected_gradient)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            let sigma_error = sigma
                .iter()
                .zip(&expected_sigma)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            eprintln!(
                "O12 triclinic H0 potential mode={mode} gradient={gradient_error:.16e} sigma={sigma_error:.16e} actual_gradient={:?} actual_sigma={:?}",
                gradient.iter().copied().collect::<Vec<_>>(),
                sigma.iter().copied().collect::<Vec<_>>(),
            );
            if gradient_error > 2.0e-11 || sigma_error > 1.0e-8 {
                failures.push(format!(
                    "{mode}: gradient={gradient_error:.3e} sigma={sigma_error:.3e}"
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "triclinic H0 linear owner mismatches:\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn test_energy_only_singlepoint_leaves_xmat_zeroed() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.74 * bohr, 0.0, 0.0),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();

        let result = xtb_singlepoint(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings {
                compute_gradient: false,
                ..AccuracySettings::default()
            },
        )
        .unwrap();

        assert!(result.energy.is_finite());
        assert_eq!(result.energies.len(), 0);
        assert!(wfn
            .xmat
            .iter()
            .all(|x| x.iter().all(|&v| v.abs() < 1.0e-12)));

        let mut atomwise_wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let atomwise = xtb_singlepoint(
            &structure,
            &calc,
            &mut atomwise_wfn,
            AccuracySettings {
                compute_gradient: false,
                atom_energy_mode: AtomEnergyMode::Atomwise,
                ..AccuracySettings::default()
            },
        )
        .unwrap();

        assert_eq!(atomwise.energies.len(), structure.natoms);
        assert!(atomwise.energies.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn test_gxtb_qvszp_eeqbc_basis_response_chain_matches_descriptor_central_difference() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("O").unwrap(),
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.9572 * bohr, 0.0, 0.0),
                Point3::new(-0.2399872 * bohr, 0.927297 * bohr, 0.0),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .unwrap();

        let dim = components.h0_basis.nao();
        let mut density = Array2::<Real>::zeros((dim, dim));
        let mut xmat = Array2::<Real>::zeros((dim, dim));
        for idx in 0..dim {
            density[[idx, idx]] = if idx % 2 == 0 { 0.45 } else { 0.18 };
            xmat[[idx, idx]] = 0.01 * (idx as Real + 1.0);
        }
        if dim > 1 {
            density[[0, 1]] = 0.02;
            density[[1, 0]] = 0.02;
            xmat[[0, 1]] = -0.005;
            xmat[[1, 0]] = -0.005;
        }
        let spin_inputs = HamiltonianSpinInputs::restricted(&density, &xmat);
        let mut chain_gradient = Array2::<Real>::zeros((structure.natoms, 3));
        let mut chain_sigma = Array2::<Real>::zeros((3, 3));
        add_gxtb_qvszp_basis_response_gradient_sigma(
            &structure,
            &model,
            &components,
            &spin_inputs,
            GxtbQvszpNormalAdjointSource::ReconstructedDiagnostic,
            &mut chain_gradient,
            &mut chain_sigma,
        )
        .unwrap();

        let mut fd_gradient = Array2::<Real>::zeros((structure.natoms, 3));
        let mut fd_sigma = Array2::<Real>::zeros((3, 3));
        add_gxtb_qvszp_basis_response_gradient_sigma_finite_difference_reference(
            &structure,
            &model,
            &components,
            &spin_inputs,
            &mut fd_gradient,
            &mut fd_sigma,
        )
        .unwrap();

        let mut max_gradient_error: Real = 0.0;
        let mut max_gradient_position = (0, 0);
        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let error = (chain_gradient[[atom, cart]] - fd_gradient[[atom, cart]]).abs();
                if error > max_gradient_error {
                    max_gradient_error = error;
                    max_gradient_position = (atom, cart);
                }
            }
        }
        let mut max_sigma_error: Real = 0.0;
        let mut max_sigma_position = (0, 0);
        for row in 0..3 {
            for col in 0..3 {
                let error = (chain_sigma[[row, col]] - fd_sigma[[row, col]]).abs();
                if error > max_sigma_error {
                    max_sigma_error = error;
                    max_sigma_position = (row, col);
                }
            }
        }
        eprintln!(
            "MEASURE_GXTB_QVSZP_EEQBC_CHAIN max_gradient_error={max_gradient_error:.3e} atom={} cart={} max_sigma_error={max_sigma_error:.3e} row={} col={}",
            max_gradient_position.0,
            max_gradient_position.1,
            max_sigma_position.0,
            max_sigma_position.1,
        );
        const O11_RESPONSE_TOLERANCE: Real = 2.0e-6;
        assert!(
            max_gradient_error <= O11_RESPONSE_TOLERANCE,
            "q-vSZP/EEQBC basis-response gradient mismatch: max_error={max_gradient_error:.16e} at atom={} cart={}, tolerance={O11_RESPONSE_TOLERANCE:.1e}",
            max_gradient_position.0,
            max_gradient_position.1,
        );
        assert!(
            max_sigma_error <= O11_RESPONSE_TOLERANCE,
            "q-vSZP/EEQBC basis-response sigma mismatch: max_error={max_sigma_error:.16e} at row={} col={}, tolerance={O11_RESPONSE_TOLERANCE:.1e}",
            max_sigma_position.0,
            max_sigma_position.1,
        );
    }

    #[test]
    fn test_gxtb_qvszp_analytic_adjoint_matches_descriptor_fd_and_reports_timing() {
        let bohr = 1.8897259886;
        let mut elements = Vec::new();
        let mut positions = Vec::new();
        for (shift_x, shift_y) in [
            (0.0, 0.0),
            (3.1 * bohr, 0.35 * bohr),
            (-2.7 * bohr, 2.5 * bohr),
        ] {
            elements.push(Element::from_symbol("O").unwrap());
            elements.push(Element::from_symbol("H").unwrap());
            elements.push(Element::from_symbol("H").unwrap());
            positions.push(Point3::new(shift_x, shift_y, 0.0));
            positions.push(Point3::new(shift_x + 0.9572 * bohr, shift_y, 0.0));
            positions.push(Point3::new(
                shift_x - 0.2399872 * bohr,
                shift_y + 0.927297 * bohr,
                0.0,
            ));
        }
        let structure = Structure::new(elements, positions).unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .unwrap();

        let dim = components.h0_basis.nao();
        let mut density = Array2::<Real>::zeros((dim, dim));
        let mut xmat = Array2::<Real>::zeros((dim, dim));
        for idx in 0..dim {
            density[[idx, idx]] = if idx % 2 == 0 { 0.45 } else { 0.18 };
            xmat[[idx, idx]] = 0.01 * (idx as Real + 1.0);
        }
        if dim > 1 {
            density[[0, 1]] = 0.02;
            density[[1, 0]] = 0.02;
            xmat[[0, 1]] = -0.005;
            xmat[[1, 0]] = -0.005;
        }
        let spin_inputs = HamiltonianSpinInputs::restricted(&density, &xmat);

        let analytic_started = Instant::now();
        let (qeff_adj, h0_qeff_adj) = gxtb_qvszp_effective_charge_lagrangian_adjoint(
            &structure,
            &model,
            &components,
            &spin_inputs,
            components.state.coordination_numbers().qvszp(),
            components.state.eeqbc_charges(),
            components.state.eeqbc_charges(),
            GxtbQvszpNormalAdjointSource::ReconstructedDiagnostic,
        )
        .unwrap();
        let analytic_time = analytic_started.elapsed();

        let fd_started = Instant::now();
        let (qeff_fd, h0_qeff_fd) =
            gxtb_qvszp_effective_charge_lagrangian_adjoint_finite_difference_reference(
                &structure,
                &model,
                &components,
                &spin_inputs,
                components.state.coordination_numbers().qvszp(),
                components.state.eeqbc_charges(),
                components.state.eeqbc_charges(),
            )
            .unwrap();
        let fd_time = fd_started.elapsed();

        let mut max_error: Real = 0.0;
        let mut max_qeff_error: Real = 0.0;
        let mut max_h0_qeff_error: Real = 0.0;
        for atom in 0..structure.natoms {
            let qeff_error = (qeff_adj[atom] - qeff_fd[atom]).abs();
            let h0_qeff_error = (h0_qeff_adj[atom] - h0_qeff_fd[atom]).abs();
            if diagnostic_env_var_os!("TB_DEBUG_QVSZP_ADJOINT").is_some() {
                eprintln!(
                    "DBG_QVSZP_ADJOINT atom={atom} qeff_adj={:.16e} qeff_fd={:.16e} h0_adj={:.16e} h0_fd={:.16e} h0_err={:.16e}",
                    qeff_adj[atom],
                    qeff_fd[atom],
                    h0_qeff_adj[atom],
                    h0_qeff_fd[atom],
                    h0_qeff_error
                );
            }
            max_qeff_error = max_qeff_error.max(qeff_error);
            max_h0_qeff_error = max_h0_qeff_error.max(h0_qeff_error);
            max_error = max_error.max(qeff_error);
            max_error = max_error.max(h0_qeff_error);
        }
        let analytic_ms = analytic_time.as_secs_f64() * 1.0e3;
        let fd_ms = fd_time.as_secs_f64() * 1.0e3;
        let speedup = if analytic_ms > 0.0 {
            fd_ms / analytic_ms
        } else {
            Real::INFINITY
        };
        eprintln!(
            "MEASURE_GXTB_QVSZP_ADJOINT analytic_ms={analytic_ms:.6} descriptor_fd_ms={fd_ms:.6} speedup={speedup:.3} max_error={max_error:.3e} max_qeff_error={max_qeff_error:.3e} max_h0_qeff_error={max_h0_qeff_error:.3e}"
        );
        const ADJOINT_TOLERANCE: Real = 2.0e-8;
        assert!(
            max_error <= ADJOINT_TOLERANCE,
            "q-vSZP analytical qeff adjoint mismatch against descriptor finite difference: max_error={max_error:.16e}, tolerance={ADJOINT_TOLERANCE:.1e}"
        );
    }

    #[test]
    fn o11_2b_water_accepted_density_qvszp_adjoints_match_descriptor_central_difference() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb/water");
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let structure =
            read_structure(&root.join("water.xyz"), None, CoordinateUnit::Angstrom).unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .unwrap();
        let nao = fixture["nao"].as_u64().unwrap() as usize;
        assert_eq!(nao, components.acp_basis.nao());
        let values = fixture["descriptors"][0]["density"].as_array().unwrap();
        let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
            values[row + nao * col].as_f64().unwrap()
        });
        let xmat = density.mapv(|value| 0.07 * value);
        let spin_inputs = HamiltonianSpinInputs::restricted(&density, &xmat);

        let (normal_analytic, h0_analytic) = gxtb_qvszp_effective_charge_lagrangian_adjoint(
            &structure,
            &model,
            &components,
            &spin_inputs,
            components.state.coordination_numbers().qvszp(),
            components.state.eeqbc_charges(),
            components.state.eeqbc_charges(),
            GxtbQvszpNormalAdjointSource::ReconstructedDiagnostic,
        )
        .unwrap();
        let (normal_numerical, h0_numerical) =
            gxtb_qvszp_effective_charge_lagrangian_adjoint_finite_difference_reference(
                &structure,
                &model,
                &components,
                &spin_inputs,
                components.state.coordination_numbers().qvszp(),
                components.state.eeqbc_charges(),
                components.state.eeqbc_charges(),
            )
            .unwrap();

        let labels = [
            "eht",
            "h1",
            "acp",
            "tb1",
            "tb2",
            "tb3",
            "tb4",
            "aes_charge_dipole",
            "aes_dipole_dipole",
            "aes_charge_quadrupole",
            "aes_dipole_quadrupole",
            "aes_quadrupole_quadrupole",
            "exchange",
            "spin",
            "pulay",
        ];
        let mut qeff = components.state.qvszp_effective_charges().to_vec();
        let h0_qeff = components.state.h0_qvszp_effective_charges().to_vec();
        for atom in 0..structure.natoms {
            let saved = qeff[atom];
            qeff[atom] = saved + 1.0e-5;
            let plus = gxtb_qvszp_lagrangian_components_from_effective_charges(
                &structure,
                &model,
                &components,
                &spin_inputs,
                components.state.coordination_numbers().qvszp(),
                components.state.eeqbc_charges(),
                components.state.eeqbc_charges(),
                &qeff,
                &h0_qeff,
            )
            .unwrap();
            qeff[atom] = saved - 1.0e-5;
            let minus = gxtb_qvszp_lagrangian_components_from_effective_charges(
                &structure,
                &model,
                &components,
                &spin_inputs,
                components.state.coordination_numbers().qvszp(),
                components.state.eeqbc_charges(),
                components.state.eeqbc_charges(),
                &qeff,
                &h0_qeff,
            )
            .unwrap();
            qeff[atom] = saved;
            let derivatives = std::array::from_fn::<_, 15, _>(|index| {
                (plus.values[index] - minus.values[index]) / 2.0e-5
            });
            eprintln!(
                "O11.2b water normal-adjoint components atom={atom}: {:?}",
                labels.iter().zip(derivatives.iter()).collect::<Vec<_>>()
            );
        }

        let mut normal_error = 0.0_f64;
        let mut h0_error = 0.0_f64;
        for atom in 0..structure.natoms {
            normal_error = normal_error.max((normal_analytic[atom] - normal_numerical[atom]).abs());
            h0_error = h0_error.max((h0_analytic[atom] - h0_numerical[atom]).abs());
        }
        eprintln!(
            "O11.2b water accepted-density adjoints: normal_error={normal_error:.16e} h0_error={h0_error:.16e} normal_analytic={normal_analytic:?} normal_numerical={normal_numerical:?} h0_analytic={h0_analytic:?} h0_numerical={h0_numerical:?}"
        );
        assert!(
            normal_error <= 2.0e-8,
            "normal q-vSZP accepted-density adjoint mismatch: {normal_error:.16e}"
        );
        assert!(
            h0_error <= 2.0e-8,
            "H0 q-vSZP accepted-density adjoint mismatch: {h0_error:.16e}"
        );
    }

    #[test]
    fn o11_2b_qvszp_basis_derivative_multipoles_match_central_difference() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb/water");
        let structure =
            read_structure(&root.join("water.xyz"), None, CoordinateUnit::Angstrom).unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .unwrap();
        let mut qeff = components.state.qvszp_effective_charges().to_vec();
        let table = gxtb_qvszp_basis_table();
        let base_basis = table.gxtb_descriptor_basis_set(&structure, &qeff).unwrap();
        let derivative_cgtos = qvszp_descriptor_derivative_cgtos(&structure, &qeff, false).unwrap();
        let dense_multipoles = |integrals: &HamiltonianIntegrals| {
            let nao = base_basis.nao();
            let mut dipole = std::array::from_fn::<_, 3, _>(|_| Array2::zeros((nao, nao)));
            let mut quadrupole = std::array::from_fn::<_, 6, _>(|_| Array2::zeros((nao, nao)));
            for block in &integrals.multipole_blocks {
                for row_offset in 0..block.span.nrows {
                    for col_offset in 0..block.span.ncols {
                        let row = block.span.row_start + row_offset;
                        let col = block.span.col_start + col_offset;
                        for cart in 0..3 {
                            dipole[cart][[row, col]] =
                                integrals.dipole_value(block, cart, row_offset, col_offset);
                        }
                        for cart in 0..6 {
                            quadrupole[cart][[row, col]] =
                                integrals.quadrupole_value(block, cart, row_offset, col_offset);
                        }
                    }
                }
            }
            (dipole, quadrupole)
        };

        let step = 1.0e-5;
        let mut max_overlap_error = 0.0_f64;
        let mut max_dipole_error = 0.0_f64;
        let mut max_quadrupole_error = 0.0_f64;
        for atom in 0..structure.natoms {
            let analytic = qvszp_basis_derivative_integrals_for_atom(
                &structure,
                &base_basis,
                &derivative_cgtos,
                atom,
            )
            .unwrap();
            let (analytic_dipole, analytic_quadrupole) = dense_multipoles(&analytic);
            let saved = qeff[atom];
            qeff[atom] = saved + step;
            let plus_basis = table.gxtb_descriptor_basis_set(&structure, &qeff).unwrap();
            let plus = build_integral_bundle_for_structure(&plus_basis, &structure).unwrap();
            let (plus_dipole, plus_quadrupole) = dense_multipoles(&plus);
            qeff[atom] = saved - step;
            let minus_basis = table.gxtb_descriptor_basis_set(&structure, &qeff).unwrap();
            let minus = build_integral_bundle_for_structure(&minus_basis, &structure).unwrap();
            let (minus_dipole, minus_quadrupole) = dense_multipoles(&minus);
            qeff[atom] = saved;

            for ((a, p), m) in analytic
                .overlap
                .iter()
                .zip(plus.overlap.iter())
                .zip(minus.overlap.iter())
            {
                max_overlap_error = max_overlap_error.max((a - (p - m) / (2.0 * step)).abs());
            }
            for cart in 0..3 {
                for ((a, p), m) in analytic_dipole[cart]
                    .iter()
                    .zip(plus_dipole[cart].iter())
                    .zip(minus_dipole[cart].iter())
                {
                    max_dipole_error = max_dipole_error.max((a - (p - m) / (2.0 * step)).abs());
                }
            }
            for cart in 0..6 {
                for ((a, p), m) in analytic_quadrupole[cart]
                    .iter()
                    .zip(plus_quadrupole[cart].iter())
                    .zip(minus_quadrupole[cart].iter())
                {
                    max_quadrupole_error =
                        max_quadrupole_error.max((a - (p - m) / (2.0 * step)).abs());
                }
            }
        }
        eprintln!(
            "O11.2b q-vSZP derivative-integral parity: overlap={max_overlap_error:.16e} dipole={max_dipole_error:.16e} quadrupole={max_quadrupole_error:.16e}"
        );
        assert!(max_overlap_error <= 2.0e-8);
        assert!(max_dipole_error <= 2.0e-8);
        assert!(max_quadrupole_error <= 2.0e-8);
    }

    #[test]
    fn o12_3_qvszp_periodic_basis_derivative_multipoles_match_central_difference() {
        let lattice_length = 12.0;
        let structure = Structure::new(
            vec![Element::Silicon, Element::Silicon],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.0, 3.0, 3.0)],
        )
        .unwrap()
        .with_lattice(
            mctc::io::Lattice::new(nalgebra::Matrix3::new(
                lattice_length,
                0.0,
                0.0,
                0.0,
                lattice_length,
                0.0,
                0.0,
                0.0,
                lattice_length,
            )),
            PeriodicBoundary::Bulk,
        );
        let table = gxtb_qvszp_basis_table();
        let mut qeff = vec![0.12, -0.08];
        let base_basis = table.gxtb_descriptor_basis_set(&structure, &qeff).unwrap();
        let derivative_cgtos = qvszp_descriptor_derivative_cgtos(&structure, &qeff, false).unwrap();
        let dense_multipoles = |integrals: &HamiltonianIntegrals| {
            let nao = base_basis.nao();
            let mut dipole = std::array::from_fn::<_, 3, _>(|_| Array2::zeros((nao, nao)));
            let mut quadrupole = std::array::from_fn::<_, 6, _>(|_| Array2::zeros((nao, nao)));
            for block in &integrals.multipole_blocks {
                for row_offset in 0..block.span.nrows {
                    for col_offset in 0..block.span.ncols {
                        let row = block.span.row_start + row_offset;
                        let col = block.span.col_start + col_offset;
                        for cart in 0..3 {
                            dipole[cart][[row, col]] =
                                integrals.dipole_value(block, cart, row_offset, col_offset);
                        }
                        for cart in 0..6 {
                            quadrupole[cart][[row, col]] =
                                integrals.quadrupole_value(block, cart, row_offset, col_offset);
                        }
                    }
                }
            }
            (dipole, quadrupole)
        };

        let step = 1.0e-5;
        let mut max_overlap_error = 0.0_f64;
        let mut max_dipole_error = 0.0_f64;
        let mut max_quadrupole_error = 0.0_f64;
        for atom in 0..structure.natoms {
            let analytic = qvszp_basis_derivative_integrals_for_atom(
                &structure,
                &base_basis,
                &derivative_cgtos,
                atom,
            )
            .unwrap();
            let (analytic_dipole, analytic_quadrupole) = dense_multipoles(&analytic);
            let saved = qeff[atom];
            qeff[atom] = saved + step;
            let plus_basis = table.gxtb_descriptor_basis_set(&structure, &qeff).unwrap();
            let plus = build_integral_bundle_for_structure(&plus_basis, &structure).unwrap();
            let (plus_dipole, plus_quadrupole) = dense_multipoles(&plus);
            qeff[atom] = saved - step;
            let minus_basis = table.gxtb_descriptor_basis_set(&structure, &qeff).unwrap();
            let minus = build_integral_bundle_for_structure(&minus_basis, &structure).unwrap();
            let (minus_dipole, minus_quadrupole) = dense_multipoles(&minus);
            qeff[atom] = saved;

            for ((a, p), m) in analytic
                .overlap
                .iter()
                .zip(plus.overlap.iter())
                .zip(minus.overlap.iter())
            {
                max_overlap_error = max_overlap_error.max((a - (p - m) / (2.0 * step)).abs());
            }
            for cart in 0..3 {
                for ((a, p), m) in analytic_dipole[cart]
                    .iter()
                    .zip(plus_dipole[cart].iter())
                    .zip(minus_dipole[cart].iter())
                {
                    max_dipole_error = max_dipole_error.max((a - (p - m) / (2.0 * step)).abs());
                }
            }
            for cart in 0..6 {
                for ((a, p), m) in analytic_quadrupole[cart]
                    .iter()
                    .zip(plus_quadrupole[cart].iter())
                    .zip(minus_quadrupole[cart].iter())
                {
                    max_quadrupole_error =
                        max_quadrupole_error.max((a - (p - m) / (2.0 * step)).abs());
                }
            }
        }
        eprintln!(
            "O12.3 periodic q-vSZP derivative-integral parity: overlap={max_overlap_error:.16e} dipole={max_dipole_error:.16e} quadrupole={max_quadrupole_error:.16e}"
        );
        assert!(max_overlap_error <= 2.0e-8);
        assert!(max_dipole_error <= 2.0e-8);
        assert!(max_quadrupole_error <= 2.0e-8);
    }

    #[test]
    fn o12_3_qvszp_periodic_h0_basis_derivative_matches_central_difference() {
        let lattice_length = 12.0;
        let structure = Structure::new(
            vec![Element::Silicon, Element::Silicon],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.0, 3.0, 3.0)],
        )
        .unwrap()
        .with_lattice(
            mctc::io::Lattice::new(nalgebra::Matrix3::new(
                lattice_length,
                0.0,
                0.0,
                0.0,
                lattice_length,
                0.0,
                0.0,
                0.0,
                lattice_length,
            )),
            PeriodicBoundary::Bulk,
        );
        let table = gxtb_qvszp_basis_table();
        let mut qeff = vec![0.09, -0.11];
        let base_basis = table.gxtb_h0_basis_set(&structure, &qeff).unwrap();
        let derivative_cgtos = qvszp_descriptor_derivative_cgtos(&structure, &qeff, true).unwrap();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &base_basis).unwrap();
        let mut shell_selfenergy = vec![0.0; base_basis.nsh];
        for atom in 0..structure.natoms {
            let element_type = base_basis.atom_types[atom];
            for local_shell in 0..base_basis.nsh_at[atom] {
                shell_selfenergy[base_basis.ish_at[atom] + local_shell] =
                    h0.get_selfenergy(element_type, local_shell);
            }
        }

        let step = 1.0e-5;
        let mut max_error = 0.0_f64;
        for atom in 0..structure.natoms {
            let analytic = gxtb_h0_qvszp_basis_derivative_hamiltonian(
                &h0,
                &structure,
                &base_basis,
                &shell_selfenergy,
                atom,
                &derivative_cgtos,
            )
            .unwrap();
            let saved = qeff[atom];
            qeff[atom] = saved + step;
            let plus_basis = table.gxtb_h0_basis_set(&structure, &qeff).unwrap();
            let (_, plus) = h0
                .build_integrals_and_hamiltonian_fused(
                    &structure,
                    &plus_basis,
                    Some(&shell_selfenergy),
                )
                .unwrap();
            qeff[atom] = saved - step;
            let minus_basis = table.gxtb_h0_basis_set(&structure, &qeff).unwrap();
            let (_, minus) = h0
                .build_integrals_and_hamiltonian_fused(
                    &structure,
                    &minus_basis,
                    Some(&shell_selfenergy),
                )
                .unwrap();
            qeff[atom] = saved;

            for ((a, p), m) in analytic.iter().zip(plus.iter()).zip(minus.iter()) {
                max_error = max_error.max((a - (p - m) / (2.0 * step)).abs());
            }
        }
        eprintln!("O12.3 periodic q-vSZP H0 basis-derivative parity: {max_error:.16e}");
        assert!(max_error <= 2.0e-8);
    }

    fn co_structure(distance_bohr: Real) -> Structure {
        Structure::new(
            vec![
                Element::from_symbol("C").unwrap(),
                Element::from_symbol("O").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(distance_bohr, 0.0, 0.0),
            ],
        )
        .unwrap()
    }

    fn co_energy_gradient_with_optional_shell_u(
        distance_bohr: Real,
        with_shell_u: bool,
    ) -> (Real, Array2<Real>) {
        let structure = co_structure(distance_bohr);
        let mut calc = XtbCalculator::new_gfn2(&structure).unwrap();
        if with_shell_u {
            let term = ShellLocalizationUTerm::new(8, 1, 0.10, 0.0)
                .unwrap()
                .with_width(0.10)
                .unwrap();
            let interaction = ShellLocalizationU::new(&structure, &calc.basis, vec![term]).unwrap();
            calc = calc.with_interaction(Box::new(interaction));
        }

        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let result = xtb_singlepoint(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings {
                compute_gradient: true,
                max_iterations: 400,
                energy_threshold: 1.0e-8,
                density_threshold: 1.0e-6,
                ..AccuracySettings::default()
            },
        )
        .unwrap();
        (result.energy, result.gradient.expect("gradient requested"))
    }

    #[test]
    fn shell_localization_u_hamiltonian_gradient_matches_energy_finite_difference() {
        let bohr_per_angstrom = 1.889_725_988_6;
        let distance = 1.15 * bohr_per_angstrom;
        let step = 1.0e-3 * bohr_per_angstrom;

        let (_, gradient_with_u) = co_energy_gradient_with_optional_shell_u(distance, true);
        let (_, gradient_without_u) = co_energy_gradient_with_optional_shell_u(distance, false);

        let (plus_with_u, _) = co_energy_gradient_with_optional_shell_u(distance + step, true);
        let (minus_with_u, _) = co_energy_gradient_with_optional_shell_u(distance - step, true);
        let (plus_without_u, _) = co_energy_gradient_with_optional_shell_u(distance + step, false);
        let (minus_without_u, _) = co_energy_gradient_with_optional_shell_u(distance - step, false);

        let finite_difference =
            ((plus_with_u - plus_without_u) - (minus_with_u - minus_without_u)) / (2.0 * step);
        let analytic = gradient_with_u[[1, 0]] - gradient_without_u[[1, 0]];

        assert!(
            (finite_difference - analytic).abs() < 1.0e-6,
            "Hamiltonian shell-localization U gradient mismatch: finite-difference={finite_difference:.16e}, analytic={analytic:.16e}"
        );
    }

    #[test]
    fn test_singlepoint_records_electronic_temperature_in_wavefunction() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.74 * bohr, 0.0, 0.0),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let electronic_temperature = 0.0009500425735635351;

        xtb_singlepoint(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings {
                electronic_temperature: ElectronicTemperature::Explicit(electronic_temperature),
                ..AccuracySettings::default()
            },
        )
        .unwrap();

        assert!((wfn.kt - electronic_temperature).abs() < 1.0e-15);
    }

    #[test]
    fn test_build_h0_derivative_inputs_zero_expands_lazy_rhf_xmat() {
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.initialize_occupation(structure.nelectrons(), 1);
        wfn.density[0][[0, 0]] = 2.0;
        assert_eq!(wfn.xmat[0].dim(), (0, 0));

        let potential = zero_final_potential(&structure, &calc, &wfn).unwrap();
        let mut scratch = FinalDerivativeScratch::default();
        let inputs = build_h0_derivative_inputs(
            &calc.basis,
            &wfn,
            H0FinalPotentialRef::Owned(&potential),
            &mut scratch,
        );

        assert_eq!(
            inputs.spin_inputs.charge_xmat.dim(),
            (calc.basis.nao(), calc.basis.nao())
        );
        let (rows, cols) = inputs.spin_inputs.charge_xmat.dim();
        for row in 0..rows {
            for col in 0..cols {
                assert!(inputs.spin_inputs.charge_xmat.value(row, col).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn test_run_scf_exposes_final_potential_channels_for_derivative_inputs() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.initialize_occupation(structure.nelectrons(), 1);
        let mut runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            true,
            AccuracySettings::default().integral_cutoff,
        )
        .unwrap();
        calc.dispersion
            .update(&structure, &mut runtime.dispersion_cache)
            .unwrap();
        calc.interactions
            .update(&structure, &mut runtime.interaction_cache)
            .unwrap();
        let scf_result = run_scf(
            &structure,
            &calc,
            &mut wfn,
            &AccuracySettings::default(),
            &mut runtime,
        )
        .unwrap();

        let mut scratch = FinalDerivativeScratch::default();
        let inputs = build_h0_derivative_inputs(
            &calc.basis,
            &wfn,
            H0FinalPotentialRef::Scratch(&scf_result.final_potential),
            &mut scratch,
        );
        for spin in 0..scf_result.final_potential.nspin {
            for ish in 0..calc.basis.nsh {
                let expected = scf_result.final_potential.vsh[[ish, spin]];
                let iao = calc.basis.iao_sh[ish];
                let nbf = calc.basis.nao_sh[ish];
                for iao_local in 0..nbf {
                    assert!(
                        (inputs.potential.vao[[iao + iao_local, spin]] - expected).abs() < 1.0e-12
                    );
                }
            }
        }
    }

    #[test]
    fn test_build_singlepoint_runtime_keeps_shell_cache_for_energy_only_gfn2() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.74 * bohr, 0.0, 0.0),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();

        let runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            false,
            AccuracySettings::default().integral_cutoff,
        )
        .unwrap();

        assert!(runtime.scf.has_shell_cache());
    }

    #[cfg(test)]
    fn magnetite_fe3o4_pbc_structure() -> mctc::io::Structure {
        let a = 15.8;
        let lattice = mctc::io::Lattice::new(nalgebra::Matrix3::new(
            a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a,
        ));
        let mut structure = mctc::io::Structure::new(
            vec![
                mctc::io::Element::Iron,
                mctc::io::Element::Iron,
                mctc::io::Element::Iron,
                mctc::io::Element::Oxygen,
                mctc::io::Element::Oxygen,
                mctc::io::Element::Oxygen,
                mctc::io::Element::Oxygen,
            ],
            vec![
                nalgebra::Point3::new(0.000 * a, 0.000 * a, 0.000 * a),
                nalgebra::Point3::new(0.500 * a, 0.500 * a, 0.500 * a),
                nalgebra::Point3::new(0.250 * a, 0.250 * a, 0.250 * a),
                nalgebra::Point3::new(0.125 * a, 0.125 * a, 0.375 * a),
                nalgebra::Point3::new(0.375 * a, 0.875 * a, 0.125 * a),
                nalgebra::Point3::new(0.875 * a, 0.375 * a, 0.875 * a),
                nalgebra::Point3::new(0.625 * a, 0.625 * a, 0.625 * a),
            ],
        )
        .unwrap();
        structure.lattice = Some(lattice);
        structure.periodic = mctc::io::PeriodicBoundary::Bulk;
        structure.num_unpaired = 4;
        structure
    }

    #[test]
    fn test_build_singlepoint_runtime_prepares_periodic_unrestricted_gxtb() {
        let structure = magnetite_fe3o4_pbc_structure();
        let calc =
            XtbCalculator::gxtb(&structure).expect("build periodic open-shell g-xTB calculator");
        assert!(calc.is_spin_polarized());

        let runtime = build_singlepoint_runtime(&structure, &calc, false, 1.0e-8)
            .expect("prepare periodic unrestricted g-xTB singlepoint runtime");
        let components = runtime
            .scf
            .gxtb_pre_scf_components()
            .expect("runtime should retain periodic g-xTB pre-SCF components");

        assert_eq!(components.state.translations().ncols(), 3);
        assert!(components.state.translations().nrows() > 1);
        assert_eq!(
            components.state.coordination_numbers().internal().len(),
            structure.natoms
        );
        assert!(components
            .state
            .coordination_numbers()
            .internal()
            .iter()
            .all(|value| value.is_finite()));
    }

    #[test]
    fn test_build_singlepoint_runtime_auto_prepares_gxtb_internal_cn() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();

        use crate::container::InteractionList;
        use crate::coulomb::effective::EffectiveCoulomb;
        use crate::disp::d4::D4Dispersion;
        use crate::repulsion::effective::EffectiveRepulsion;
        use crate::xtb::gxtb::GxtbModel;
        use crate::xtb::h0::CoreHamiltonian;
        use crate::xtb::Gfn1Parameters;

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("prepare finite g-xTB components");
        let basis = components.acp_basis.clone();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
        let h0_digest = h0.provenance_digest();
        let gfn1_params = Gfn1Parameters::default();
        let calc = XtbCalculator {
            method: "g-xTB".to_string(),
            h0,
            basis,
            coulomb: EffectiveCoulomb::from_gfn1(),
            repulsion: EffectiveRepulsion::from_gfn1_structure(&gfn1_params, &structure),
            dispersion: Box::new(D4Dispersion::from_gfn1(&structure)),
            halogen: None,
            max_iter: 250,
            mixer_damping: 0.4,
            save_integrals: false,
            interactions: InteractionList::new(),
            solvation_model_type: None,
            solvation_model_label: None,
            spin_polarization: None,
            gxtb_pre_scf_components: Some(components.clone().into()),
            gxtb_pre_scf_structure: Some(structure.clone()),
            gxtb_pre_scf_h0_digest: Some(h0_digest),
        };

        let mut runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            false,
            AccuracySettings::default().integral_cutoff,
        )
        .unwrap();

        let expected_cn = components.state.coordination_numbers().internal();
        let (
            cn,
            _,
            _,
            _,
            geometry,
            shell_cache,
            gxtb_aes,
            shell_tb_runtime,
            gxtb_spin,
            gxtb_pre_scf_components,
            gxtb_model,
            gxtb_model_cache,
            dense_exchange,
            gxtb_dispersion,
            gxtb_dispersion_cache,
        ) = runtime.scf.borrow_parts();
        assert_eq!(
            cn.unwrap(),
            expected_cn,
            "finite g-xTB runtime should own internal coordination numbers"
        );
        let geometry = geometry.expect("finite g-xTB runtime should prepare SCF geometry");
        let acp_max = components
            .one_electron
            .h_acp
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!(
            acp_max > 1.0e-12,
            "water fixture must exercise a non-zero ACP contribution"
        );
        for ((row, col), actual) in geometry.h0_matrix.indexed_iter() {
            let expected = components.one_electron.hamiltonian[[row, col]];
            assert!(
                (*actual - expected).abs() <= 1.0e-14,
                "singlepoint g-xTB geometry H0 differs from prepared H_EHT + H_H1_aniso + H_ACP at ({row}, {col}): actual={:.16e}, expected={:.16e}",
                actual,
                expected
            );
        }
        assert!(shell_cache.is_none());
        assert!(gxtb_aes.is_some());
        assert!(shell_tb_runtime.is_some());
        assert!(gxtb_spin.is_some());
        assert!(gxtb_pre_scf_components.is_some());
        assert!(gxtb_model.is_some());
        assert!(gxtb_model_cache.is_some());
        assert!(dense_exchange.is_some());
        assert!(
            gxtb_dispersion.is_some(),
            "recovered binary D4 dispersion should be installed in the default g-xTB SCF hook"
        );
        assert!(
            gxtb_dispersion_cache.is_none(),
            "production g-xTB SCF state must reuse SinglepointRuntime's D4 cache instead of retaining a duplicate"
        );
    }

    #[test]
    fn test_gxtb_h0_derivative_inputs_use_actual_scf_energy_weighted_density() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::gxtb(&structure).expect("build g-xTB calculator");
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let mut runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            false,
            AccuracySettings::default().integral_cutoff,
        )
        .unwrap();
        let scf_result = run_scf(
            &structure,
            &calc,
            &mut wfn,
            &AccuracySettings {
                max_iterations: 80,
                energy_threshold: 1.0e-7,
                density_threshold: 1.0e-5,
                ..AccuracySettings::default()
            },
            &mut runtime,
        )
        .expect("run finite g-xTB SCF for actual W-matrix test");

        wfn.update_energy_weighted_density();
        let max_xmat = wfn.xmat[0]
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!(
            max_xmat > 1.0e-8,
            "SCF must produce a non-zero energy-weighted density matrix"
        );

        let mut scratch = FinalDerivativeScratch::default();
        let inputs = build_h0_derivative_inputs(
            &calc.basis,
            &wfn,
            H0FinalPotentialRef::Scratch(&scf_result.final_potential),
            &mut scratch,
        );
        let mut max_error: Real = 0.0;
        for row in 0..calc.basis.nao() {
            for col in 0..calc.basis.nao() {
                max_error = max_error.max(
                    (inputs.spin_inputs.charge_xmat.value(row, col) - wfn.xmat[0][[row, col]])
                        .abs(),
                );
            }
        }
        assert!(
            max_error < 1.0e-14,
            "g-xTB H0/Pulay derivative input lost the actual SCF energy-weighted density: max_error={max_error:.3e}"
        );
    }

    #[test]
    fn test_gxtb_classical_prescf_excludes_current_charge_repulsion_owned_by_scf() {
        use crate::container::InteractionList;
        use crate::coulomb::effective::EffectiveCoulomb;
        use crate::disp::d4::D4Dispersion;
        use crate::repulsion::effective::EffectiveRepulsion;
        use crate::xtb::gxtb::GxtbModel;
        use crate::xtb::h0::CoreHamiltonian;
        use crate::xtb::Gfn1Parameters;

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("prepare finite g-xTB components");
        assert!(
            components.repulsion_energy.abs() > 1.0e-8,
            "test must exercise a non-zero prepared repulsion component"
        );
        let basis = components.acp_basis.clone();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
        let h0_digest = h0.provenance_digest();
        let gfn1_params = Gfn1Parameters::default();
        let calc = XtbCalculator {
            method: "g-xTB".to_string(),
            h0,
            basis,
            coulomb: EffectiveCoulomb::from_gfn1(),
            repulsion: EffectiveRepulsion::from_gfn1_structure(&gfn1_params, &structure),
            dispersion: Box::new(D4Dispersion::from_gxtb_binary_wired(&structure)),
            halogen: None,
            max_iter: 250,
            mixer_damping: 0.4,
            save_integrals: false,
            interactions: InteractionList::new(),
            solvation_model_type: None,
            solvation_model_label: None,
            spin_polarization: None,
            gxtb_pre_scf_components: Some(components.clone().into()),
            gxtb_pre_scf_structure: Some(structure.clone()),
            gxtb_pre_scf_h0_digest: Some(h0_digest),
        };
        let ctx = crate::context::Context::default();
        let mut dcache = crate::container::ContainerCache::new();
        calc.dispersion
            .update(&structure, &mut dcache)
            .expect("update binary-wired D4 dispersion");
        let dispersion_energies = calc
            .dispersion
            .get_engrad_nonsc_energies(&ctx, &structure, &mut dcache)
            .expect("evaluate binary-wired D4 atomwise energies");
        assert!(
            dispersion_energies.sum().abs() > 1.0e-12,
            "test must exercise active binary-wired D4 dispersion"
        );
        let expected_classical = components.atomic_increment_energy + dispersion_energies.sum();
        let expected_atomwise = components.atomic_increment_energies.clone() + &dispersion_energies;
        let mut runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            false,
            AccuracySettings::default().integral_cutoff,
        )
        .unwrap();

        let actual_classical = prepare_classical_prescf(&structure, &calc, false, &mut runtime)
            .expect("prepare g-xTB classical pre-SCF energy");

        assert!(
            (actual_classical - expected_classical).abs() <= 1.0e-12,
            "g-xTB classical pre-SCF energy must exclude repulsion because the released current-charge scalar is owned by the SCF energy writer: actual={actual_classical:.16e}, expected={expected_classical:.16e}"
        );
        let cached_classical = runtime
            .classical_prescf
            .as_ref()
            .expect("g-xTB classical pre-SCF result should be cached");
        assert_eq!(cached_classical.energies.dim(), expected_atomwise.dim());
        for (iat, (&actual, &expected)) in cached_classical
            .energies
            .iter()
            .zip(expected_atomwise.iter())
            .enumerate()
        {
            assert!(
                (actual - expected).abs() <= 1.0e-12,
                "g-xTB atomwise classical pre-SCF energy mismatch at atom {iat}: actual={actual:.16e}, expected={expected:.16e}"
            );
        }
    }

    #[test]
    fn o11_6_live_gradient_uses_recovered_writer_sequence_exclusively() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::gxtb(&structure).expect("build g-xTB calculator");

        let result = (|| -> Result<()> {
            let mut wfn = Wavefunction::default();
            let mut runtime = SinglepointRuntime::default();
            let result = xtb_singlepoint_with_runtime(
                &structure,
                &calc,
                &mut wfn,
                AccuracySettings {
                    compute_gradient: true,
                    max_iterations: 120,
                    energy_threshold: 1.0e-7,
                    density_threshold: 1.0e-5,
                    ..AccuracySettings::default()
                },
                &mut runtime,
            )?;
            assert!(
                result.converged,
                "audit fixture must reach a relaxed SCF state"
            );
            let gradient = result
                .gradient
                .as_ref()
                .expect("component-toggle audit should request a gradient");
            assert_eq!(gradient.dim(), (structure.natoms, 3));
            assert!(gradient.iter().all(|value| value.is_finite()));
            assert!(
                gradient.iter().any(|value| value.abs() > 1.0e-12),
                "selected recovered components must produce a non-zero gradient"
            );

            let max_p = wfn
                .density
                .iter()
                .flat_map(|density| density.iter())
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            let max_w = wfn
                .xmat
                .iter()
                .flat_map(|xmat| xmat.iter())
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            assert!(
                max_p > 1.0e-8,
                "audit must use the actual converged density P"
            );
            assert!(
                max_w > 1.0e-8,
                "audit must use the actual converged energy-weighted density W"
            );
            assert!(
                wfn.qat.first().is_some_and(|charges| {
                    charges.len() == structure.natoms && charges.iter().all(|v| v.is_finite())
                }),
                "audit must expose actual converged atom charges"
            );
            assert!(
                wfn.qsh.first().is_some_and(|charges| {
                    charges.len() == calc.nsh() && charges.iter().all(|v| v.is_finite())
                }),
                "audit must expose actual converged shell charges"
            );
            assert!(
                wfn.dpat.first().is_some_and(|dipoles| {
                    dipoles.dim().0 == structure.natoms && dipoles.iter().all(|v| v.is_finite())
                }),
                "audit must expose actual converged AES dipole moments"
            );
            assert!(
                wfn.qpat.first().is_some_and(|quadrupoles| {
                    !quadrupoles.is_empty() && quadrupoles.iter().all(|v| v.is_finite())
                }),
                "audit must expose actual converged AES quadrupole moments"
            );

            let (
                _cn,
                _dcndr,
                _dcnd_l,
                _spread,
                geometry,
                _shell_cache,
                gxtb_aes,
                _shell_tb_runtime,
                _gxtb_spin,
                gxtb_pre_scf_components,
                _gxtb_model,
                _gxtb_model_cache,
                dense_fock,
                _gxtb_dispersion,
                _gxtb_dispersion_cache,
            ) = runtime.scf.borrow_parts();
            assert!(
                geometry.is_some(),
                "audit must keep the SCF geometry/integral state"
            );
            assert!(
                gxtb_aes.is_some(),
                "audit must keep the selected AES runtime"
            );
            assert!(
                gxtb_pre_scf_components.is_some(),
                "audit must keep the prepared g-xTB pre-SCF state for the selected repulsion route"
            );
            assert!(
                dense_fock.is_some(),
                "audit must keep the dense MFX/OFX Fock state for relaxed-gradient recovery"
            );
            let stress = result
                .stress
                .as_ref()
                .expect("live recovered-writer audit should request stress");
            assert!(
                stress.iter().all(|value| value.is_finite()),
                "live recovered writer sequence produced non-finite stress"
            );
            Ok(())
        })();

        result.expect("g-xTB exclusive recovered-writer assembly audit");
    }

    #[test]
    #[cfg(feature = "recovery-tests")]
    // Opt-in: intermediate x86 q-vSZP vector diagnostic; final-product parity is authoritative
    fn o11_6_runtime_qvszp_adjoint_vectors_match_x86_water_writer_sequence() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let accuracy = AccuracySettings {
            max_iterations: 200,
            energy_threshold: 1.0e-10,
            density_threshold: 1.0e-8,
            ..AccuracySettings::default()
        };
        let calc = XtbCalculator::gxtb(&structure).expect("build reference g-xTB calculator");
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let mut runtime =
            build_singlepoint_runtime(&structure, &calc, true, accuracy.integral_cutoff).unwrap();
        let scf_result = run_scf(&structure, &calc, &mut wfn, &accuracy, &mut runtime)
            .expect("run accepted-density g-xTB water SCF");
        wfn.update_energy_weighted_density();

        let (_, _, _, _, _, _, _, _, _, components, model, _, _, _, _) = runtime.scf.borrow_parts();
        let components = components
            .as_ref()
            .expect("runtime q-vSZP vector gate needs prepared components");
        let model = model
            .as_ref()
            .expect("runtime q-vSZP vector gate needs the g-xTB model");
        let charge_qsh = wfn
            .qsh
            .first()
            .expect("runtime q-vSZP vector gate needs accepted charge-channel qsh");
        let exchange = gxtb_released_exchange_fixed_density_response_split_with_shell_charges(
            &structure,
            model,
            components,
            &wfn.density,
            charge_qsh,
        )
        .expect("construct recovered KFOCK derivative handoffs");

        let mut derivative_scratch = FinalDerivativeScratch::default();
        let h0_inputs = build_h0_derivative_inputs(
            &calc.basis,
            &wfn,
            H0FinalPotentialRef::Scratch(&scf_result.final_potential),
            &mut derivative_scratch,
        );
        let mut adjusted_vsh = h0_inputs.potential.vsh.to_owned();
        let mut adjusted_vao = h0_inputs.potential.vao.to_owned();
        for shell in 0..calc.basis.nsh {
            let handoff = exchange.shell_potential_handoff[shell];
            adjusted_vsh[[shell, 0]] += handoff;
            let first_ao = calc.basis.iao_sh[shell];
            for local_ao in 0..calc.basis.nao_sh[shell] {
                adjusted_vao[[first_ao + local_ao, 0]] += handoff;
            }
        }
        let final_potential = FinalizedScfPotential {
            nspin: h0_inputs.potential.nspin,
            nat: h0_inputs.potential.nat,
            nsh: h0_inputs.potential.nsh,
            nao: h0_inputs.potential.nao,
            vat: h0_inputs.potential.vat,
            vsh: &adjusted_vsh,
            vao: &adjusted_vao,
            vdp: h0_inputs.potential.vdp,
            vqp: h0_inputs.potential.vqp,
        };
        let derivative_context =
            build_hamiltonian_derivative_context(&structure, &components.h0_basis, 1.0e-12)
                .expect("build runtime q-vSZP H0 derivative traversal");
        let (normal_adjoint, h0_adjoint) = gxtb_qvszp_effective_charge_lagrangian_adjoint(
            &structure,
            model,
            components,
            &h0_inputs.spin_inputs,
            components.state.coordination_numbers().qvszp(),
            components.state.eeqbc_charges(),
            components.state.eeqbc_charges(),
            GxtbQvszpNormalAdjointSource::RuntimeFinalPotential {
                potential: &final_potential,
                derivative_context: &derivative_context,
                exchange_shell_potential: &exchange.shell_potential_handoff,
                shell_charges: charge_qsh.view(),
                prepared_finite_acp_basis_response: None,
                prepared_normal_derivative_cgtos: None,
                prepared_h0_basis_response: None,
            },
        )
        .expect("construct recovered runtime q-vSZP adjoints");
        let (charge_vector, cn_vector) = gxtb_qvszp_transformed_adjoint_vectors(
            &structure,
            components.state.coordination_numbers().qvszp(),
            components.state.eeqbc_charges(),
            &normal_adjoint,
            &h0_adjoint,
        )
        .expect("transform recovered q-vSZP adjoints");
        let boundary_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gxtb/water/h0_qvszp_vector_boundary.json");
        let boundary: serde_json::Value = serde_json::from_reader(
            File::open(&boundary_path).expect("open released finite H0 q-vSZP boundary"),
        )
        .expect("parse released finite H0 q-vSZP boundary");
        assert_eq!(
            boundary["schema"],
            "gxtb-o11-finite-h0-qvszp-vector-boundary-v1"
        );
        assert_eq!(
            boundary["binary"]["sha256"],
            "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
        );
        assert_eq!(boundary["capture"]["h0_cn_argument"], 15);
        assert_eq!(boundary["capture"]["h0_charge_argument"], 16);
        let vector = |section: &str, field: &str| {
            boundary[section][field]
                .as_array()
                .unwrap_or_else(|| panic!("{section}.{field} must be an array"))
                .iter()
                .map(|value| {
                    value
                        .as_f64()
                        .unwrap_or_else(|| panic!("{section}.{field} must contain finite numbers"))
                })
                .collect::<Vec<_>>()
        };
        let entry_cn = vector("h0_entry", "cn_adjoint");
        let entry_charge = vector("h0_entry", "charge_adjoint");
        let delta_cn = vector("h0_delta", "cn_adjoint");
        let delta_charge = vector("h0_delta", "charge_adjoint");
        let expected_cn = vector("h0_return", "cn_adjoint");
        let expected_charge = vector("h0_return", "charge_adjoint");
        assert_eq!(expected_cn.len(), structure.natoms);
        assert_eq!(expected_charge.len(), structure.natoms);
        assert!(
            delta_cn
                .iter()
                .chain(delta_charge.iter())
                .fold(0.0_f64, |maximum, value| maximum.max(value.abs()))
                > 1.0e-3,
            "released finite H0 q-vSZP boundary must be non-vacuous"
        );
        for atom in 0..structure.natoms {
            assert!((entry_cn[atom] + delta_cn[atom] - expected_cn[atom]).abs() <= 1.0e-16);
            assert!(
                (entry_charge[atom] + delta_charge[atom] - expected_charge[atom]).abs() <= 1.0e-16
            );
        }
        let mut worst_error = 0.0_f64;
        for atom in 0..structure.natoms {
            worst_error = worst_error.max((cn_vector[atom] - expected_cn[atom]).abs());
            worst_error = worst_error.max((charge_vector[atom] - expected_charge[atom]).abs());
        }
        eprintln!(
            "O11.6 runtime q-vSZP vectors: cn={cn_vector:?} charge={charge_vector:?} worst_error={worst_error:.3e}"
        );
        assert!(
            worst_error <= 1.0e-7,
            "runtime q-vSZP finalized-potential writer sequence differs from x86: {worst_error:.16e}"
        );
    }

    #[test]
    fn o11_6_live_water_gradient_matches_relaxed_energy_central_difference() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let accuracy = AccuracySettings {
            max_iterations: 200,
            energy_threshold: 1.0e-10,
            density_threshold: 1.0e-8,
            ..AccuracySettings::default()
        };
        let calc = XtbCalculator::gxtb(&structure).expect("build reference g-xTB calculator");
        let mut wfn = Wavefunction::default();
        let analytic = xtb_singlepoint(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings {
                compute_gradient: true,
                ..accuracy.clone()
            },
        )
        .expect("run analytic g-xTB water gradient")
        .gradient
        .expect("analytic g-xTB water gradient");
        let released_gradient = [
            [0.0, 0.0, 0.066535457275174],
            [-0.037972318255259, 0.0, -0.033267728637587],
            [0.037972318255259, 0.0, -0.033267728637587],
        ];
        let mut released_error = 0.0_f64;
        for atom in 0..structure.natoms {
            for cart in 0..3 {
                released_error = released_error
                    .max((analytic[[atom, cart]] - released_gradient[atom][cart]).abs());
            }
        }
        eprintln!("O11.6 released water gradient max error={released_error:.3e}");
        assert!(
            released_error <= 1.0e-8,
            "live g-xTB water gradient differs from released x86 writer output: {released_error:.16e}"
        );

        const STEP: Real = 1.0e-4;
        for (atom, direction) in [(0usize, 2usize), (1usize, 0usize)] {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            plus.positions[atom][direction] += STEP;
            minus.positions[atom][direction] -= STEP;
            let energy = |molecule: &Structure| {
                let calculator =
                    XtbCalculator::gxtb(molecule).expect("build displaced g-xTB calculator");
                let mut displaced_wfn = Wavefunction::default();
                xtb_singlepoint(
                    molecule,
                    &calculator,
                    &mut displaced_wfn,
                    AccuracySettings {
                        compute_gradient: false,
                        ..accuracy.clone()
                    },
                )
                .expect("run displaced g-xTB energy")
                .energy
            };
            let numerical = (energy(&plus) - energy(&minus)) / (2.0 * STEP);
            let error = (analytic[[atom, direction]] - numerical).abs();
            eprintln!(
                "O11.6 relaxed energy derivative atom={atom} direction={direction} analytic={:.16e} numerical={numerical:.16e} error={error:.16e}",
                analytic[[atom, direction]],
            );
            assert!(
                error <= 2.0e-5,
                "live g-xTB water derivative is not the derivative of its relaxed energy: {error:.16e}"
            );
        }
    }

    #[test]
    fn periodic_static_anisotropy_field_writer_matches_central_difference() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let structure = displaced_nacl_rocksalt_structure();
        let model =
            GxtbModel::from_gxtb_tables(&structure).expect("construct periodic NaCl g-xTB model");
        let components = model
            .prepare_periodic_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("prepare periodic NaCl components");
        let nao = components.acp_basis.nao();
        let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
            let lo = row.min(col) as Real;
            let hi = row.max(col) as Real;
            (0.19 + 0.003 * lo - 0.002 * hi) / (1.0 + lo + hi)
        });
        let density = vec![density];

        let response =
            gxtb_h0_anisotropy_fixed_density_field_response(&structure, &components, &density)
                .expect("periodic anisotropy field response");
        let analytic = response.gradient[[0, 2]];

        let step = 1.0e-5;
        let mut plus = structure.clone();
        let mut minus = structure.clone();
        plus.positions[0][2] += step;
        minus.positions[0][2] -= step;
        let eplus = gxtb_h0_anisotropy_fixed_density_field_lagrangian(
            &plus,
            &structure,
            &components,
            &density,
        )
        .expect("positive displaced field Lagrangian");
        let eminus = gxtb_h0_anisotropy_fixed_density_field_lagrangian(
            &minus,
            &structure,
            &components,
            &density,
        )
        .expect("negative displaced field Lagrangian");
        let numerical = (eplus - eminus) / (2.0 * step);
        let error = (analytic - numerical).abs();
        eprintln!(
            "periodic anisotropy field derivative analytic={analytic:.16e} numerical={numerical:.16e} error={error:.16e}"
        );
        assert!(
            error <= 2.0e-9,
            "periodic anisotropy field-coordinate writer mismatch: {error:.16e}"
        );
    }

    fn rocksalt_structure(
        cation: Element,
        anion: Element,
        lattice_angstrom: Real,
        displacement: Option<(usize, usize, Real)>,
    ) -> Structure {
        const ANGSTROM_TO_BOHR: Real = 1.889_726_124_620_440_4;
        let lattice_length = lattice_angstrom * ANGSTROM_TO_BOHR;
        let mut positions = vec![
            Point3::new(0.5 * lattice_length, 0.0, 0.0),
            Point3::new(0.0, 0.5 * lattice_length, 0.0),
            Point3::new(0.0, 0.0, 0.5 * lattice_length),
            Point3::new(
                0.5 * lattice_length,
                0.5 * lattice_length,
                0.5 * lattice_length,
            ),
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.5 * lattice_length, 0.5 * lattice_length),
            Point3::new(0.5 * lattice_length, 0.0, 0.5 * lattice_length),
            Point3::new(0.5 * lattice_length, 0.5 * lattice_length, 0.0),
        ];
        if let Some((atom, direction, shift_angstrom)) = displacement {
            positions[atom][direction] += shift_angstrom * ANGSTROM_TO_BOHR;
        }
        Structure::new(
            vec![cation, cation, cation, cation, anion, anion, anion, anion],
            positions,
        )
        .unwrap()
        .with_lattice(
            mctc::io::Lattice::new(nalgebra::Matrix3::new(
                lattice_length,
                0.0,
                0.0,
                0.0,
                lattice_length,
                0.0,
                0.0,
                0.0,
                lattice_length,
            )),
            mctc::io::PeriodicBoundary::Bulk,
        )
    }

    fn displaced_nacl_rocksalt_structure() -> Structure {
        rocksalt_structure(Element::Sodium, Element::Chlorine, 5.64, Some((0, 2, 0.10)))
    }

    fn cscl_b2_structure() -> Structure {
        const ANGSTROM_TO_BOHR: Real = 1.889_726_124_620_440_4;
        let lattice_length = 4.12 * ANGSTROM_TO_BOHR;
        Structure::new(
            vec![Element::Cesium, Element::Chlorine],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(
                    0.5 * lattice_length,
                    0.5 * lattice_length,
                    0.5 * lattice_length,
                ),
            ],
        )
        .unwrap()
        .with_lattice(
            mctc::io::Lattice::new(nalgebra::Matrix3::new(
                lattice_length,
                0.0,
                0.0,
                0.0,
                lattice_length,
                0.0,
                0.0,
                0.0,
                lattice_length,
            )),
            mctc::io::PeriodicBoundary::Bulk,
        )
    }

    #[test]
    fn periodic_kcl_default_paper_tb2_avoids_charge_disproportionation() {
        let structure = rocksalt_structure(Element::Potassium, Element::Chlorine, 6.29, None);
        let accuracy = AccuracySettings {
            max_iterations: 400,
            energy_threshold: 1.0e-12,
            density_threshold: 1.0e-10,
            ..AccuracySettings::default()
        };
        let calc = XtbCalculator::gxtb(&structure).expect("build periodic KCl g-xTB calculator");
        let mut wfn = Wavefunction::default();
        let result = xtb_singlepoint(&structure, &calc, &mut wfn, accuracy)
            .expect("run periodic KCl with default paper-screened TB2");

        assert!(
            result.converged,
            "paper-screened periodic KCl SCF must converge"
        );
        assert!(
            result.iterations <= 50,
            "paper-screened periodic KCl should converge without the slow disproportionated basin; iterations={}",
            result.iterations
        );
        let max_abs_charge = wfn
            .qat
            .first()
            .expect("periodic KCl charge channel")
            .iter()
            .map(|charge| charge.abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "periodic KCl paper-TB2 regression iterations={} scf_energy={:.16e} max_abs_charge={max_abs_charge:.16e}",
            result.iterations,
            result.scf_energy,
        );
        assert!(
            max_abs_charge < 1.0,
            "paper-screened periodic KCl must not enter the approximately +/-4e charge-disproportionated branch: max_abs_charge={max_abs_charge:.16e}"
        );
    }

    #[test]
    fn periodic_cscl_b2_default_is_finite_neutral_and_symmetry_stationary() {
        let structure = cscl_b2_structure();
        let calculator =
            XtbCalculator::gxtb(&structure).expect("build periodic CsCl B2 g-xTB calculator");
        let mut wavefunction = Wavefunction::default();
        let result = xtb_singlepoint(
            &structure,
            &calculator,
            &mut wavefunction,
            AccuracySettings {
                max_iterations: 400,
                energy_threshold: 1.0e-12,
                density_threshold: 1.0e-10,
                compute_gradient: true,
                ..AccuracySettings::default()
            },
        )
        .expect("run periodic CsCl B2");

        assert!(result.converged, "periodic CsCl B2 SCF must converge");
        assert!(
            result.iterations <= 80,
            "periodic CsCl B2 should avoid a slow charge-disproportionated basin; iterations={}",
            result.iterations
        );
        assert!(result.energy.is_finite() && result.scf_energy.is_finite());
        let charges = wavefunction
            .qat
            .first()
            .expect("periodic CsCl charge channel");
        let charge_sum = charges.sum();
        let max_abs_charge = charges
            .iter()
            .map(|charge| charge.abs())
            .fold(0.0_f64, f64::max);
        let max_abs_gradient = result
            .gradient
            .as_ref()
            .expect("periodic CsCl analytic gradient")
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "periodic CsCl B2 regression iterations={} energy={:.16e} scf_energy={:.16e} charges={charges:?} max_abs_gradient={max_abs_gradient:.16e}",
            result.iterations,
            result.energy,
            result.scf_energy,
        );
        assert!(
            charge_sum.abs() <= 1.0e-8,
            "periodic CsCl charge channel must remain neutral: sum={charge_sum:.16e}"
        );
        assert!(
            (0.05..1.5).contains(&max_abs_charge),
            "periodic CsCl should have finite ionic charge without disproportionation: max_abs_charge={max_abs_charge:.16e}"
        );
        assert!(
            max_abs_gradient <= 1.0e-5,
            "ideal cubic CsCl must be stationary by symmetry: max_abs_gradient={max_abs_gradient:.16e}"
        );
    }

    #[test]
    fn periodic_nacl_relaxed_gradient_matches_energy_central_difference() {
        let structure = displaced_nacl_rocksalt_structure();
        let accuracy = AccuracySettings {
            max_iterations: 400,
            energy_threshold: 1.0e-12,
            density_threshold: 1.0e-10,
            ..AccuracySettings::default()
        };
        let calc = XtbCalculator::gxtb(&structure).expect("build periodic NaCl g-xTB calculator");
        let mut wfn = Wavefunction::default();
        let result = xtb_singlepoint(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings {
                compute_gradient: true,
                ..accuracy.clone()
            },
        )
        .expect("run analytic periodic NaCl gradient");
        assert!(result.converged, "periodic NaCl SCF must converge");
        let analytic = result.gradient.expect("periodic NaCl analytic gradient")[[0, 2]];

        let energy = |molecule: &Structure| {
            let calculator =
                XtbCalculator::gxtb(molecule).expect("build displaced periodic NaCl calculator");
            let mut displaced_wfn = Wavefunction::default();
            let result = xtb_singlepoint(
                molecule,
                &calculator,
                &mut displaced_wfn,
                AccuracySettings {
                    compute_gradient: false,
                    ..accuracy.clone()
                },
            )
            .expect("run displaced periodic NaCl energy");
            assert!(
                result.converged,
                "displaced periodic NaCl SCF must converge"
            );
            result.energy
        };

        let step = 2.0e-4;
        let mut plus = structure.clone();
        let mut minus = structure.clone();
        plus.positions[0][2] += step;
        minus.positions[0][2] -= step;
        let numerical = (energy(&plus) - energy(&minus)) / (2.0 * step);
        let error = (analytic - numerical).abs();
        eprintln!(
            "periodic NaCl relaxed derivative step={step:.1e} analytic={analytic:.16e} numerical={numerical:.16e} error={error:.16e}"
        );
        assert!(
            error <= 1.0e-6,
            "periodic NaCl relaxed gradient mismatch exceeds the variational-closure gate: {error:.16e}"
        );
    }

    #[test]
    #[cfg(feature = "slow-tests")]
    // Opt-in: expensive 48-SCF periodic all-component finite-difference audit
    fn periodic_nacl_relaxed_gradient_all_components_audit() {
        let structure = displaced_nacl_rocksalt_structure();
        let accuracy = AccuracySettings {
            max_iterations: 400,
            energy_threshold: 1.0e-12,
            density_threshold: 1.0e-10,
            ..AccuracySettings::default()
        };
        let calc = XtbCalculator::gxtb(&structure)
            .expect("build periodic NaCl all-component audit calculator");
        let mut wfn = Wavefunction::default();
        let result = xtb_singlepoint(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings {
                compute_gradient: true,
                ..accuracy.clone()
            },
        )
        .expect("run periodic NaCl all-component analytic gradient");
        assert!(result.converged, "periodic NaCl audit SCF must converge");
        let analytic = result
            .gradient
            .expect("periodic NaCl all-component analytic gradient");

        let energy = |molecule: &Structure| {
            let calculator =
                XtbCalculator::gxtb(molecule).expect("build displaced periodic NaCl calculator");
            let mut displaced_wfn = Wavefunction::default();
            let result = xtb_singlepoint(
                molecule,
                &calculator,
                &mut displaced_wfn,
                AccuracySettings {
                    compute_gradient: false,
                    ..accuracy.clone()
                },
            )
            .expect("run displaced periodic NaCl energy");
            assert!(
                result.converged,
                "displaced periodic NaCl SCF must converge"
            );
            result.energy
        };

        let step = 2.0e-4;
        let mut numerical = Array2::<Real>::zeros((structure.natoms, 3));
        let mut max_error = 0.0_f64;
        let mut max_component = (0usize, 0usize);
        for atom in 0..structure.natoms {
            for direction in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][direction] += step;
                minus.positions[atom][direction] -= step;
                numerical[[atom, direction]] = (energy(&plus) - energy(&minus)) / (2.0 * step);
                let error = (analytic[[atom, direction]] - numerical[[atom, direction]]).abs();
                if error > max_error {
                    max_error = error;
                    max_component = (atom, direction);
                }
                eprintln!(
                    "periodic NaCl all-component atom={atom} direction={direction} analytic={:.16e} numerical={:.16e} error={error:.16e}",
                    analytic[[atom, direction]],
                    numerical[[atom, direction]],
                );
            }
        }

        let analytic_force_sum = [
            analytic.column(0).sum(),
            analytic.column(1).sum(),
            analytic.column(2).sum(),
        ];
        let numerical_force_sum = [
            numerical.column(0).sum(),
            numerical.column(1).sum(),
            numerical.column(2).sum(),
        ];
        eprintln!(
            "periodic NaCl all-component max_error={max_error:.16e} max_atom={} max_direction={} analytic_force_sum={analytic_force_sum:?} numerical_force_sum={numerical_force_sum:?}",
            max_component.0,
            max_component.1,
        );
        assert!(
            max_error <= 1.0e-6,
            "periodic NaCl all-component relaxed gradient mismatch exceeds the variational-closure gate: {max_error:.16e} at atom {} direction {}",
            max_component.0,
            max_component.1,
        );
    }

    #[test]
    fn test_xtb_singlepoint_with_runtime_matches_plain_calls_across_geometry_steps() {
        let structure_a = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        let structure_b = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.82, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure_a).unwrap();
        let accuracy = AccuracySettings {
            compute_gradient: true,
            ..AccuracySettings::default()
        };

        let mut plain_wfn = Wavefunction::default();
        let plain_a =
            xtb_singlepoint(&structure_a, &calc, &mut plain_wfn, accuracy.clone()).unwrap();
        let plain_b =
            xtb_singlepoint(&structure_b, &calc, &mut plain_wfn, accuracy.clone()).unwrap();

        let mut runtime = SinglepointRuntime::default();
        let mut runtime_wfn = Wavefunction::default();
        let runtime_a = xtb_singlepoint_with_runtime(
            &structure_a,
            &calc,
            &mut runtime_wfn,
            accuracy.clone(),
            &mut runtime,
        )
        .unwrap();
        let runtime_b = xtb_singlepoint_with_runtime(
            &structure_b,
            &calc,
            &mut runtime_wfn,
            accuracy,
            &mut runtime,
        )
        .unwrap();

        assert!((runtime_a.energy - plain_a.energy).abs() < 1.0e-12);
        assert!((runtime_b.energy - plain_b.energy).abs() < 1.0e-12);
        assert_eq!(runtime_a.converged, plain_a.converged);
        assert_eq!(runtime_b.converged, plain_b.converged);
        assert_eq!(runtime_a.gradient, plain_a.gradient);
        assert_eq!(runtime_b.gradient, plain_b.gradient);
        assert_eq!(runtime_a.stress, plain_a.stress);
        assert_eq!(runtime_b.stress, plain_b.stress);
    }

    #[test]
    fn test_final_derivative_scratch_reuses_and_resets_buffers() {
        let mut scratch = FinalDerivativeScratch::default();

        let (mut gradient, mut sigma) = scratch.take_gradient_sigma(2);
        assert_eq!(gradient.dim(), (2, 3));
        assert_eq!(sigma.dim(), (3, 3));
        gradient[[0, 0]] = 1.5;
        sigma[[0, 0]] = -0.5;
        scratch.cache_gradient_sigma(&gradient, &sigma);

        let (gradient_reused, sigma_reused) = scratch.take_gradient_sigma(2);
        assert_eq!(gradient_reused.dim(), (2, 3));
        assert_eq!(sigma_reused.dim(), (3, 3));
        assert!(gradient_reused.iter().all(|v| v.abs() < 1.0e-12));
        assert!(sigma_reused.iter().all(|v| v.abs() < 1.0e-12));

        scratch.cache_gradient_sigma(&gradient_reused, &sigma_reused);
        let (gradient_resized, sigma_resized) = scratch.take_gradient_sigma(4);
        assert_eq!(gradient_resized.dim(), (4, 3));
        assert_eq!(sigma_resized.dim(), (3, 3));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::test_env::benchmark_water_structure;
    use crate::xtb::calculator::XtbCalculator;
    use crate::xtb::gxtb::GxtbDerivativeCapability;
    use mctc::io::{read_structure, CoordinateUnit, Element, Structure};
    use nalgebra::Point3;
    use ndarray::{Array1, Array2};
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};

    static TRAH_ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    #[test]
    fn energy_only_preparation_upgrades_before_derivative_runtime() {
        let structure = benchmark_water_structure();
        let calc = XtbCalculator::gxtb_with_derivative_capability(
            &structure,
            GxtbDerivativeCapability::EnergyOnly,
        )
        .expect("build energy-only g-xTB calculator");

        let runtime = build_singlepoint_runtime(&structure, &calc, true, 1.0e-8)
            .expect("build derivative runtime");
        let components = runtime
            .scf
            .gxtb_pre_scf_components()
            .expect("derivative runtime must retain prepared g-xTB components");

        assert_eq!(
            components.derivative_capability,
            GxtbDerivativeCapability::NuclearDerivatives
        );
        let source = components
            .acp_source
            .as_ref()
            .expect("finite derivative ACP source");
        assert_eq!(source.nao(), components.acp_basis.nao());
        assert_eq!(
            source.hamiltonian().unwrap().dim(),
            (components.acp_basis.nao(), components.acp_basis.nao())
        );
    }

    #[test]
    fn o11_1_derivative_inventory_covers_every_active_finite_owner_exactly_once() {
        let inventory = gxtb_finite_derivative_owner_inventory();
        validate_gxtb_finite_derivative_owner_inventory(inventory)
            .expect("O11.1 derivative inventory must be structurally complete");
        assert_eq!(
            inventory.len(),
            GxtbFiniteDerivativeOwnerComponent::COUNT,
            "O11.1 inventory row count"
        );

        let mapped_electronic: Vec<_> = inventory
            .iter()
            .filter_map(|owner| owner.fixed_density_owner)
            .collect();
        assert_eq!(
            mapped_electronic,
            vec![
                GxtbFixedDensityOwnerComponent::H0Acp,
                GxtbFixedDensityOwnerComponent::Tb1,
                GxtbFixedDensityOwnerComponent::Tb2,
                GxtbFixedDensityOwnerComponent::Tb3,
                GxtbFixedDensityOwnerComponent::Tb4,
                GxtbFixedDensityOwnerComponent::Aes,
                GxtbFixedDensityOwnerComponent::ReleasedExchange,
                GxtbFixedDensityOwnerComponent::Spin,
            ],
            "every O8 electronic owner must map to exactly one O11 derivative row"
        );

        let known_incomplete: Vec<_> = inventory
            .iter()
            .filter(|owner| owner.readiness == GxtbDerivativeReadiness::KnownIncomplete)
            .map(|owner| owner.component)
            .collect();
        assert_eq!(
            known_incomplete,
            Vec::<GxtbFiniteDerivativeOwnerComponent>::new(),
            "closed O11 inventory must not retain known-incomplete owners"
        );
        let spin = inventory
            .iter()
            .find(|owner| owner.component == GxtbFiniteDerivativeOwnerComponent::Spin)
            .expect("spin derivative owner must remain explicit");
        assert_eq!(
            spin.readiness,
            GxtbDerivativeReadiness::ComponentParityPassed,
            "the unrestricted overlap/Pulay spin owner must be component-gated"
        );
        assert!(
            spin.open_obligation.is_empty(),
            "closed spin ownership must not retain an open obligation"
        );
        assert_eq!(
            inventory[0].readiness,
            GxtbDerivativeReadiness::ComponentParityPassed,
            "the six-owner EEQBC/q-vSZP gate promotes the geometry-response owner"
        );

        validate_gxtb_finite_derivative_owner_parity(inventory)
            .expect("all active finite O11 derivative owners must have component parity");

        let mut invalid = inventory.to_vec();
        invalid[1] = invalid[0];
        assert!(validate_gxtb_finite_derivative_owner_inventory(&invalid).is_err());

        let mut invalid = inventory.to_vec();
        invalid[0].active_in_normal_runtime = false;
        assert!(validate_gxtb_finite_derivative_owner_inventory(&invalid).is_err());

        let mut invalid = inventory.to_vec();
        invalid[0].derivative_producer = "";
        assert!(validate_gxtb_finite_derivative_owner_inventory(&invalid).is_err());
    }

    fn with_trah_env<F>(enable_wip_trah: Option<&str>, disable_hard_pbc: bool, f: F)
    where
        F: FnOnce(),
    {
        let _guard = TRAH_ENV_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .expect("TRAH env test lock");
        let old_enable = std::env::var_os("TB_ENABLE_WIP_TRAH");
        let old_disable = std::env::var_os("TB_DISABLE_HARD_PBC_TRAH_POLICY");
        match enable_wip_trah {
            Some(value) => std::env::set_var("TB_ENABLE_WIP_TRAH", value),
            None => std::env::remove_var("TB_ENABLE_WIP_TRAH"),
        }
        if disable_hard_pbc {
            std::env::set_var("TB_DISABLE_HARD_PBC_TRAH_POLICY", "1");
        } else {
            std::env::remove_var("TB_DISABLE_HARD_PBC_TRAH_POLICY");
        }
        f();
        match old_enable {
            Some(value) => std::env::set_var("TB_ENABLE_WIP_TRAH", value),
            None => std::env::remove_var("TB_ENABLE_WIP_TRAH"),
        }
        match old_disable {
            Some(value) => std::env::set_var("TB_DISABLE_HARD_PBC_TRAH_POLICY", value),
            None => std::env::remove_var("TB_DISABLE_HARD_PBC_TRAH_POLICY"),
        }
    }

    fn dense_fortran_style_qsh(
        wfn: &Wavefunction,
        overlap: &ndarray::Array2<Real>,
    ) -> Vec<Array1<Real>> {
        let mut qsh = wfn.qsh.clone();
        for channel in &mut qsh {
            channel.fill(0.0);
        }
        let nspin = wfn.nspin.min(wfn.density.len()).min(qsh.len());
        for ispin in 0..nspin {
            let density = &wfn.density[ispin];
            let nao = density
                .nrows()
                .min(density.ncols())
                .min(wfn.ao_to_shell.len());
            for iao in 0..nao {
                let mut pao = 0.0;
                for jao in 0..nao {
                    pao += density[[jao, iao]] * overlap[[jao, iao]];
                }
                let ish = wfn.ao_to_shell[iao];
                if ish < qsh[ispin].len() {
                    qsh[ispin][ish] -= pao;
                }
            }
        }
        if nspin == 2 && qsh.len() >= 2 {
            let len = qsh[0].len().min(qsh[1].len());
            for ish in 0..len {
                let a = qsh[0][ish];
                let b = qsh[1][ish];
                qsh[0][ish] = a + b;
                qsh[1][ish] = a - b;
            }
        }
        if let Some(total) = qsh.first_mut() {
            let len = total.len().min(wfn.n0sh.len());
            for ish in 0..len {
                total[ish] += wfn.n0sh[ish];
            }
        }
        qsh
    }

    #[test]
    fn temperature_anneal_parser_accepts_fallback_mode() {
        let parsed = ScfTemperatureAnneal::from_spec(
            "fallback:0.006:2:17",
            DEFAULT_ELECTRONIC_TEMPERATURE_AU,
        )
        .unwrap()
        .expect("fallback anneal spec");
        assert_eq!(parsed.mode, ScfTemperatureAnnealMode::Fallback);
        assert_eq!(parsed.start_temperature, 0.006);
        assert_eq!(parsed.stages, 2);
        assert_eq!(parsed.stage_iterations, 17);

        let mixed_case = ScfTemperatureAnneal::from_spec(
            "Fallback:0.006:2:17",
            DEFAULT_ELECTRONIC_TEMPERATURE_AU,
        )
        .unwrap()
        .expect("mixed-case fallback anneal spec");
        assert_eq!(mixed_case.mode, ScfTemperatureAnnealMode::Fallback);
    }

    #[test]
    fn temperature_anneal_parser_accepts_explicit_schedule() {
        let parsed = ScfTemperatureAnneal::from_spec("0.009500434689,0.000950043469,0", 0.0)
            .unwrap()
            .expect("explicit anneal schedule");

        assert_eq!(
            parsed.schedule(0.0).unwrap(),
            vec![0.009500434689, 0.000950043469, 0.0]
        );
        assert_eq!(parsed.stage_iterations, SCF_ANNEAL_DEFAULT_STAGE_ITERATIONS);
        assert_eq!(parsed.mode, ScfTemperatureAnnealMode::Always);

        assert!(ScfTemperatureAnneal::from_spec(
            "fallback:0.009500434689,0.000950043469,0",
            0.0001,
        )
        .is_err());
    }

    #[test]
    fn temperature_anneal_auto_schedule_stages_then_returns_target() {
        let schedule = ScfTemperatureAnneal::auto()
            .schedule(DEFAULT_ELECTRONIC_TEMPERATURE_AU)
            .unwrap();
        assert_eq!(schedule.len(), 2);
        assert!((schedule[0] - SCF_ANNEAL_DEFAULT_START_TEMPERATURE_AU).abs() < 1.0e-15);
        assert!((schedule[1] - DEFAULT_ELECTRONIC_TEMPERATURE_AU).abs() < 1.0e-15);
    }

    #[test]
    fn explicit_temperature_schedule_preserves_requested_stages() {
        let requested = vec![0.009500434689, 0.000950043469, 0.0];
        let anneal = ScfTemperatureAnneal::explicit(requested.clone(), 80).unwrap();

        assert_eq!(anneal.schedule(0.0).unwrap(), requested);
        assert_eq!(anneal.start_temperature, 0.009500434689);
        assert_eq!(anneal.stages, 2);
        assert_eq!(anneal.stage_iterations, 80);
        assert_eq!(anneal.mode, ScfTemperatureAnnealMode::Always);
    }

    #[test]
    fn explicit_temperature_schedule_rejects_invalid_sequences() {
        assert!(ScfTemperatureAnneal::explicit(vec![0.0095], 80).is_err());
        assert!(ScfTemperatureAnneal::explicit(vec![0.0095, -0.001, 0.0], 80).is_err());
        assert!(ScfTemperatureAnneal::explicit(vec![0.0095, 0.0, 0.0], 80).is_err());
        assert!(ScfTemperatureAnneal::explicit(vec![0.0095, 0.001, 0.002], 80).is_err());
        assert!(ScfTemperatureAnneal::explicit(vec![0.0095, 0.001, 0.001], 80).is_err());
        assert!(ScfTemperatureAnneal::explicit(vec![0.0095, 0.001, 0.0], 0).is_err());

        let anneal = ScfTemperatureAnneal::explicit(vec![0.0095, 0.001, 0.0], 80).unwrap();
        assert!(anneal.schedule(0.0005).is_err());
    }

    #[test]
    fn temperature_anneal_rejects_invalid_settings() {
        assert!(ScfTemperatureAnneal::new(-0.1, 1, 10).is_err());
        assert!(ScfTemperatureAnneal::new(0.0, 1, 10).is_err());
        assert!(ScfTemperatureAnneal::new(0.005, 0, 10).is_err());
        assert!(ScfTemperatureAnneal::new(0.005, 1, 0).is_err());
        assert!(
            ScfTemperatureAnneal::from_spec("0.0005", DEFAULT_ELECTRONIC_TEMPERATURE_AU).is_err()
        );
    }

    #[test]
    fn temperature_anneal_runs_nonfinal_and_final_scf_stages() {
        use std::sync::{Arc, Mutex};

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let seen_max_iterations = Arc::new(Mutex::new(Vec::new()));
        let callback_seen = Arc::clone(&seen_max_iterations);

        let result = xtb_singlepoint(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings {
                max_iterations: 40,
                temperature_anneal: Some(ScfTemperatureAnneal::new(0.002, 1, 1).unwrap()),
                scf_progress: Some(ScfProgressCallback::new(move |progress| {
                    callback_seen.lock().unwrap().push(progress.max_iterations);
                })),
                ..AccuracySettings::default()
            },
        )
        .expect("temperature annealing should run a water single point");

        assert!(result.converged);
        let seen = seen_max_iterations.lock().unwrap();
        assert!(seen.contains(&1));
        assert!(seen.contains(&40));
    }

    #[test]
    fn gxtb_temperature_anneal_reports_elevated_stage_and_explicit_target() {
        use std::sync::{Arc, Mutex};

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::gxtb(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let callback_seen = Arc::clone(&seen);
        let target = 5.0e-4;

        let result = xtb_singlepoint(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings {
                max_iterations: 40,
                electronic_temperature: ElectronicTemperature::Explicit(target),
                temperature_anneal: Some(ScfTemperatureAnneal::new(0.002, 1, 1).unwrap()),
                scf_progress: Some(ScfProgressCallback::new(move |progress| {
                    callback_seen
                        .lock()
                        .unwrap()
                        .push((progress.max_iterations, progress.electronic_temperature));
                })),
                ..AccuracySettings::default()
            },
        )
        .expect("g-xTB temperature annealing should run");

        assert!(result.converged);
        let seen = seen.lock().unwrap();
        assert!(seen.iter().any(|&(limit, kt)| limit == 1 && kt == 0.002));
        assert!(seen.iter().any(|&(limit, kt)| limit == 40 && kt == target));
        assert_eq!(wfn.kt, target);
    }

    #[test]
    fn scf_accuracy_for_temperature_loosens_only_bootstrap_stages() {
        let accuracy = AccuracySettings {
            temperature_anneal: Some(ScfTemperatureAnneal::auto()),
            energy_threshold: 1.0e-8,
            density_threshold: 1.0e-7,
            compute_gradient: true,
            ..AccuracySettings::default()
        };

        let bootstrap = scf_accuracy_for_temperature(&accuracy, 0.004, 17, false, true, true);
        assert!(bootstrap.temperature_anneal.is_none());
        assert_eq!(
            bootstrap.electronic_temperature,
            ElectronicTemperature::Explicit(0.004)
        );
        assert_eq!(bootstrap.max_iterations, 17);
        assert!(!bootstrap.compute_gradient);
        assert!(bootstrap.include_stabilizers);
        assert_eq!(
            bootstrap.energy_threshold,
            SCF_ANNEAL_BOOTSTRAP_ENERGY_THRESHOLD
        );
        assert_eq!(
            bootstrap.density_threshold,
            SCF_ANNEAL_BOOTSTRAP_DENSITY_THRESHOLD
        );

        let final_stage = scf_accuracy_for_temperature(&accuracy, 0.001, 23, true, false, false);
        assert!(final_stage.temperature_anneal.is_none());
        assert_eq!(
            final_stage.electronic_temperature,
            ElectronicTemperature::Explicit(0.001)
        );
        assert_eq!(final_stage.max_iterations, 23);
        assert!(final_stage.compute_gradient);
        assert!(!final_stage.include_stabilizers);
        assert_eq!(final_stage.energy_threshold, accuracy.energy_threshold);
        assert_eq!(final_stage.density_threshold, accuracy.density_threshold);
    }

    fn two_water_structure(distance_bohr: Real) -> Structure {
        let single = benchmark_water_structure();
        let mut elements = single.elements.clone();
        elements.extend(single.elements.iter().copied());
        let mut positions = single.positions.clone();
        for position in &single.positions {
            let mut shifted = *position;
            shifted.x += distance_bohr;
            positions.push(shifted);
        }
        Structure::new(elements, positions).expect("two-water structure")
    }

    fn read_periodic_parity_structure(filename: &str) -> Structure {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems");
        path.push(filename);
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        assert_ne!(structure.periodic, mctc::io::PeriodicBoundary::None);
        structure
    }

    #[test]
    fn hard_pbc_gfn2_policy_keeps_autotrah_disabled_without_wip_gate() {
        let mut structure = read_periodic_parity_structure("MnO2_pyrolusite.poscar");
        structure.num_unpaired = 6;
        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);
        let mut settings = crate::scf::types::ScfSettings::default();

        with_trah_env(None, false, || {
            apply_hard_pbc_trah_policy(&structure, &calc, &mut settings);
        });

        assert!(!settings.auto_trah.enabled);
        assert!(!settings.trah.enabled);
    }

    #[test]
    fn hard_pbc_gfn2_policy_uses_reproducible_trah_starts_when_wip_gate_is_enabled() {
        let mut structure = read_periodic_parity_structure("MnO2_pyrolusite.poscar");
        structure.num_unpaired = 6;
        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);
        let mut settings = crate::scf::types::ScfSettings::default();

        with_trah_env(Some("1"), false, || {
            apply_hard_pbc_trah_policy(&structure, &calc, &mut settings);
        });

        assert!(settings.auto_trah.enabled);
        assert!(settings.trah.pseudo_random);
    }

    #[test]
    fn hard_pbc_gfn2_singlepoint_auto_enables_early_trah() {
        let mut structure = read_periodic_parity_structure("MnO2_pyrolusite.poscar");
        structure.num_unpaired = 6;
        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();

        let result = {
            let mut result = None;
            with_trah_env(Some("1"), false, || {
                result = Some(
                    xtb_singlepoint(
                        &structure,
                        &calc,
                        &mut wfn,
                        AccuracySettings {
                            max_iterations: 8,
                            ..AccuracySettings::default()
                        },
                    )
                    .unwrap(),
                );
            });
            result.expect("hard PBC AutoTRAH result")
        };

        assert!(!result.converged);
        assert_eq!(result.iterations, 8);
        assert!(
            result.scf_trah_steps > 0,
            "hard GFN2 PBC singlepoint should enter TRAH without explicit test-only settings"
        );
        assert!(
            result.scf_trah_accepted_steps > 0,
            "hard GFN2 PBC singlepoint should accept at least one TRAH step"
        );
    }

    #[test]
    fn accuracy_settings_can_enable_block_symmetrization_without_env() {
        let env_key = "TB_SCF_SYMMETRIZE_BLOCKS";
        let old_env = std::env::var_os(env_key);
        std::env::remove_var(env_key);

        let mut structure = two_water_structure(120.0);
        structure.total_charge = 1.0;
        structure.num_unpaired = 1;
        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);

        let mut baseline_wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let baseline = xtb_singlepoint(
            &structure,
            &calc,
            &mut baseline_wfn,
            AccuracySettings::default(),
        )
        .unwrap();

        let mut sym_wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let sym = xtb_singlepoint(
            &structure,
            &calc,
            &mut sym_wfn,
            AccuracySettings {
                symmetrize_blocks: true,
                ..AccuracySettings::default()
            },
        )
        .unwrap();

        if let Some(value) = old_env {
            std::env::set_var(env_key, value);
        }

        assert!(baseline.converged);
        assert!(sym.converged);
        assert!(sym.iterations < baseline.iterations);
        assert!((sym.energy - baseline.energy).abs() < 1.0e-5);
    }

    #[test]
    fn test_xtb_runtime_odd_electron_without_spin_polarization_is_restricted() {
        let mut structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        structure.num_unpaired = 1;
        let spin =
            validate_spin_occupation_runtime(&structure, structure.nelectrons(), false).unwrap();
        assert_eq!(spin.nspin, 1);
        assert_eq!(spin.nuhf, 1);
        assert_eq!(spin.nalpha, 1);
        assert_eq!(spin.nbeta, 0);
    }

    #[test]
    fn test_xtb_runtime_spin_polarized_even_electron_forces_two_spin_channels() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        let spin =
            validate_spin_occupation_runtime(&structure, structure.nelectrons(), true).unwrap();
        assert_eq!(spin.nspin, 2);
        assert_eq!(spin.nalpha, 1);
        assert_eq!(spin.nbeta, 1);
    }

    #[test]
    fn gxtb_atom_initial_moments_force_unrestricted_zero_total_afm_runtime() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::gxtb(&structure).unwrap();
        assert!(!calc.is_spin_polarized());
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();

        let result = xtb_singlepoint(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings {
                max_iterations: 1,
                initial_magnetic_moments: Some(vec![1.0, -1.0]),
                ..AccuracySettings::default()
            },
        )
        .unwrap();

        assert!(!result.converged);
        assert_eq!(wfn.nspin, 2);
        assert_eq!(wfn.nel, vec![1.0, 1.0]);
    }

    #[test]
    fn gfn2_rejects_atom_initial_moment_seed_instead_of_changing_default_theory() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();

        let error = xtb_singlepoint(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings {
                initial_magnetic_moments: Some(vec![1.0, -1.0]),
                ..AccuracySettings::default()
            },
        )
        .expect_err("GFN2 must not silently adopt the g-xTB moment seed");

        assert!(error.to_string().contains("g-xTB"));
    }

    #[test]
    fn xtb_singlepoint_exposes_final_hamiltonian_matching_mo_energies() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();

        let (result, matrices) = xtb_singlepoint_with_electronic_matrices(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings::default(),
            true,
        )
        .unwrap();

        assert!(result.converged);
        assert_eq!(matrices.overlap.dim(), (calc.basis.nao(), calc.basis.nao()));
        let hamiltonians = matrices.hamiltonian.as_ref().expect("hamiltonian");
        assert_eq!(hamiltonians.len(), wfn.nspin);
        let hamiltonian = &hamiltonians[0];
        assert_eq!(hamiltonian.dim(), (calc.basis.nao(), calc.basis.nao()));
        assert_symmetric(hamiltonian, 1.0e-12);

        let coeff = &wfn.coeff[0];
        for band in 0..wfn.emo[0].len() {
            let mut projected = 0.0;
            for mu in 0..coeff.nrows() {
                for nu in 0..coeff.nrows() {
                    projected += coeff[[mu, band]] * hamiltonian[[mu, nu]] * coeff[[nu, band]];
                }
            }
            assert!(
                (projected - wfn.emo[0][band]).abs() < 1.0e-9,
                "band {band}: c^T H c = {projected:.16e}, epsilon = {:.16e}",
                wfn.emo[0][band]
            );
        }
    }

    fn assert_symmetric(matrix: &Array2<Real>, tolerance: Real) {
        for row in 0..matrix.nrows() {
            for col in 0..matrix.ncols() {
                assert!(
                    (matrix[[row, col]] - matrix[[col, row]]).abs() <= tolerance,
                    "matrix is not symmetric at ({row}, {col})"
                );
            }
        }
    }

    #[test]
    fn test_xtb_runtime_uses_reference_electron_count_for_spin_parity() {
        let mut structure =
            Structure::new(vec![Element::Helium], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        structure.total_charge = -1.0;
        structure.num_unpaired = 1;

        let spin = validate_spin_occupation_runtime(&structure, 3, false).unwrap();

        assert_eq!(spin.nspin, 1);
        assert_eq!(spin.nuhf, 1);
        assert_eq!(spin.nalpha, 2);
        assert_eq!(spin.nbeta, 1);
    }

    #[test]
    fn test_xtb_configure_wavefunction_spin_occupation_rhf_writes_raw_channels() {
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let spin =
            validate_spin_occupation_runtime(&structure, structure.nelectrons(), false).unwrap();

        configure_wavefunction_spin_occupation(&mut wfn, structure.nelectrons() as Real, spin);

        assert_eq!(wfn.nspin, 1);
        assert_eq!(wfn.nel, vec![1.0, 1.0]);
        assert_eq!(wfn.focc.len(), 2);
        assert!((wfn.focc[0].sum() - 1.0).abs() < 1.0e-12);
        assert!((wfn.focc[1].sum() - 1.0).abs() < 1.0e-12);
        assert_eq!(wfn.focc[0][0], 1.0);
        assert_eq!(wfn.focc[1][0], 1.0);
        assert_eq!(wfn.focc[0], wfn.focc[1]);
    }

    #[test]
    fn test_xtb_configure_wavefunction_odd_electron_restricted_writes_raw_channels() {
        let mut structure = Structure::new(
            vec![Element::from_symbol("H").unwrap()],
            vec![Point3::new(0.0, 0.0, 0.0)],
        )
        .unwrap();
        structure.num_unpaired = 1;
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let spin =
            validate_spin_occupation_runtime(&structure, structure.nelectrons(), false).unwrap();

        configure_wavefunction_spin_occupation(&mut wfn, structure.nelectrons() as Real, spin);

        assert_eq!(wfn.nspin, 1);
        assert_eq!(wfn.nel, vec![1.0, 0.0]);
        assert_eq!(wfn.focc.len(), 2);
        assert!((wfn.focc[0].sum() - 1.0).abs() < 1.0e-12);
        assert!(wfn.focc[1].sum().abs() < 1.0e-12);
        assert_eq!(wfn.focc[0][0], 1.0);
        assert_eq!(wfn.focc[1][0], 0.0);
    }

    #[test]
    fn test_xtb_singlepoint_rejects_invalid_spin_parity_mismatch() {
        let mut structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        structure.num_unpaired = 1;
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();

        let err = match xtb_singlepoint(&structure, &calc, &mut wfn, AccuracySettings::default()) {
            Ok(_) => panic!("invalid parity input must be rejected explicitly"),
            Err(err) => err,
        };

        match err {
            Error::InvalidInput(msg) => assert!(msg.contains("electron/spin parity mismatch")),
            other => panic!("expected InvalidInput, got {:?}", other),
        }
    }

    #[test]
    fn test_gxtb_internal_coordination_derivatives_match_central_difference() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let translations = Array2::zeros((1, 3));
        let (_, dcndr, _) =
            gxtb_internal_coordination_numbers_with_derivatives(&structure, translations.view())
                .unwrap();
        let step = 1.0e-5;

        for moved in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                match cart {
                    0 => {
                        plus.positions[moved].x += step;
                        minus.positions[moved].x -= step;
                    }
                    1 => {
                        plus.positions[moved].y += step;
                        minus.positions[moved].y -= step;
                    }
                    _ => {
                        plus.positions[moved].z += step;
                        minus.positions[moved].z -= step;
                    }
                }
                let cn_plus =
                    gxtb_internal_coordination_numbers_with_derivatives(&plus, translations.view())
                        .unwrap()
                        .0;
                let cn_minus = gxtb_internal_coordination_numbers_with_derivatives(
                    &minus,
                    translations.view(),
                )
                .unwrap()
                .0;

                for target in 0..structure.natoms {
                    let numerical = (cn_plus[target] - cn_minus[target]) / (2.0 * step);
                    let analytic = dcndr[[cart, moved, target]];
                    assert!(
                        (numerical - analytic).abs() < 1.0e-7,
                        "dCN[{target}]/dR[{moved},{cart}] numerical={numerical:.16e} analytic={analytic:.16e}"
                    );
                }
            }
        }
    }

    #[test]
    fn o11_6_default_gxtb_gradient_request_runs_and_returns_finite_gradient() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::gxtb(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let accuracy = AccuracySettings {
            compute_gradient: true,
            energy_threshold: 1.0e-8,
            density_threshold: 1.0e-7,
            max_iterations: 300,
            ..AccuracySettings::default()
        };

        let result = xtb_singlepoint(&structure, &calc, &mut wfn, accuracy).unwrap();
        assert!(
            result.converged,
            "g-xTB water gradient SCF did not converge"
        );
        let gradient = result.gradient.expect("gradient must be present");
        assert_eq!(gradient.dim(), (structure.natoms, 3));
        assert!(gradient.iter().all(|value| value.is_finite()));
        let norm = gradient
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt();
        assert!(norm.is_finite() && norm > 0.0);
    }

    #[test]
    fn electronic_temperature_policy_distinguishes_method_default_and_explicit_values() {
        let mut oxygen =
            Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        oxygen.num_unpaired = 2;
        let gxtb_calc = XtbCalculator::gxtb(&oxygen).unwrap();
        let default_accuracy = AccuracySettings::default();
        assert_eq!(
            effective_electronic_temperature(&gxtb_calc, &default_accuracy).unwrap(),
            GXTB_ELECTRONIC_TEMPERATURE_AU
        );

        let explicit_accuracy = AccuracySettings {
            electronic_temperature: ElectronicTemperature::Explicit(
                DEFAULT_ELECTRONIC_TEMPERATURE_AU,
            ),
            ..AccuracySettings::default()
        };
        assert_eq!(
            effective_electronic_temperature(&gxtb_calc, &explicit_accuracy).unwrap(),
            DEFAULT_ELECTRONIC_TEMPERATURE_AU
        );

        let hydrogen = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        let gfn2_calc = XtbCalculator::new_gfn2(&hydrogen).unwrap();
        assert_eq!(
            effective_electronic_temperature(&gfn2_calc, &default_accuracy).unwrap(),
            DEFAULT_ELECTRONIC_TEMPERATURE_AU
        );
    }

    #[test]
    fn test_run_scf_restores_wavefunction_after_restart_move_error() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.initialize_occupation(structure.nelectrons(), 1);
        wfn.coeff[0][[0, 0]] = 7.0;
        let baseline = wfn.clone();
        let mut runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            false,
            AccuracySettings::default().integral_cutoff,
        )
        .unwrap();

        let env_key = "TB_TEST_FAIL_SCF_AFTER_RESTART_MOVE";
        let prev = std::env::var_os(env_key);
        std::env::set_var(env_key, "1");
        let result = run_scf(
            &structure,
            &calc,
            &mut wfn,
            &AccuracySettings::default(),
            &mut runtime,
        );
        if let Some(value) = prev {
            std::env::set_var(env_key, value);
        } else {
            std::env::remove_var(env_key);
        }

        assert!(result.is_err());
        assert_eq!(wfn.nspin, baseline.nspin);
        assert_eq!(wfn.nel, baseline.nel);
        assert_eq!(wfn.coeff[0], baseline.coeff[0]);
        assert_eq!(wfn.density[0], baseline.density[0]);
    }

    #[test]
    fn test_cecl3_cycle3_frontier_occupation_matches_tblite_reference() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/CeCl3.xyz");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let accuracy = AccuracySettings {
            max_iterations: 3,
            ..AccuracySettings::default()
        };

        let result = xtb_singlepoint(&structure, &calc, &mut wfn, accuracy).unwrap();

        assert!(!result.converged);
        assert_eq!(result.iterations, 3);
        assert!((wfn.focc[0][12] - 6.890_036_871_112_901e-1).abs() < 1.0e-12);
        assert!((wfn.focc[1][12] - 6.890_036_871_112_901e-1).abs() < 1.0e-12);
    }

    #[test]
    fn test_cecl3_sparse_qsh_matches_direct_dense_mulliken_from_same_density() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/CeCl3.xyz");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let accuracy = AccuracySettings {
            max_iterations: 500,
            ..AccuracySettings::default()
        };
        let mut runtime =
            build_singlepoint_runtime(&structure, &calc, false, accuracy.integral_cutoff).unwrap();
        calc.dispersion
            .update(&structure, &mut runtime.dispersion_cache)
            .unwrap();
        calc.interactions
            .update(&structure, &mut runtime.interaction_cache)
            .unwrap();

        let result = run_scf(&structure, &calc, &mut wfn, &accuracy, &mut runtime).unwrap();
        assert!(result.converged);

        let (_, _, _, _, geometry, _, _, _, _, _, _, _, _, _, _) = runtime.scf.borrow_parts();
        let geometry = geometry.expect("expected prepared SCF geometry");
        let direct_qsh = dense_fortran_style_qsh(&wfn, &geometry.integrals.overlap);

        assert_eq!(wfn.qsh.len(), direct_qsh.len());
        for (actual, expected) in wfn.qsh.iter().zip(direct_qsh.iter()) {
            assert_eq!(actual.dim(), expected.dim());
            let max_diff = actual
                .iter()
                .zip(expected.iter())
                .map(|(lhs, rhs)| (lhs - rhs).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1.0e-12,
                "sparse Mulliken shell charges drift from dense contraction: {max_diff:e}"
            );
        }
    }
}
