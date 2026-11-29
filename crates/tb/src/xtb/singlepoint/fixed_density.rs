// Fixed-density g-xTB diagnostic and ownership surface. Keep numerical statement order stable.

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
    CombinedExchange,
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
            Self::CombinedExchange => 6,
            Self::Spin => 7,
        }
    }
}

/// Exactly-one production ownership record for one fixed-density electronic
/// family.
///
/// `CombinedExchange` deliberately owns both its scalar-overlap response and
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
        energy_producer: "gxtb::one_electron::Hamiltonian::h0_acp_energy_for_density_channels",
        fock_producer: "gxtb::one_electron::Hamiltonian::h0_acp_density_derivative_focks",
        normal_runtime_route: "geometry.h0_matrix",
        runtime_weight: 1.0,
        fock_channels: &["one_electron_eht_plus_static_h1_plus_acp"],
        diagnostic_only_routes: &["H0 fixture addition", "molden diagonal repair"],
        diagnostic_fallback_enabled: false,
    },
    GxtbFixedDensityRuntimeOwner {
        component: GxtbFixedDensityOwnerComponent::Tb1,
        energy_producer: "gxtb::charge::Expansion::energy::first_order_onsite",
        fock_producer: "gxtb::charge::Expansion::accumulate_potential_into::first_order_onsite",
        normal_runtime_route: "update_scc_potential_for_fock::gxtb_shell_tb_runtime",
        runtime_weight: 1.0,
        fock_channels: &["atom_scalar_onsite", "shell_scalar_onsite"],
        diagnostic_only_routes: &["paper full-discontinuity TB1 constructor"],
        diagnostic_fallback_enabled: false,
    },
    GxtbFixedDensityRuntimeOwner {
        component: GxtbFixedDensityOwnerComponent::Tb2,
        energy_producer: "gxtb::charge::Expansion::energy::first_order_offsite_plus_second_order",
        fock_producer:
            "gxtb::charge::Expansion::accumulate_potential_into::first_order_offsite_plus_second_order",
        normal_runtime_route: "update_scc_potential_for_fock::gxtb_shell_tb_runtime",
        runtime_weight: 1.0,
        fock_channels: &["shell_scalar_fixed_reference_plus_charge_response"],
        diagnostic_only_routes: &[],
        diagnostic_fallback_enabled: false,
    },
    GxtbFixedDensityRuntimeOwner {
        component: GxtbFixedDensityOwnerComponent::Tb3,
        energy_producer: "gxtb::charge::Expansion::energy::third_order",
        fock_producer: "gxtb::charge::Expansion::accumulate_potential_into::third_order",
        normal_runtime_route: "update_scc_potential_for_fock::gxtb_shell_tb_runtime",
        runtime_weight: 1.0,
        fock_channels: &["shell_scalar"],
        diagnostic_only_routes: &["printed SI Eq. 133 parameter assignment"],
        diagnostic_fallback_enabled: false,
    },
    GxtbFixedDensityRuntimeOwner {
        component: GxtbFixedDensityOwnerComponent::Tb4,
        energy_producer: "gxtb::charge::Expansion::energy::fourth_order",
        fock_producer: "gxtb::charge::Expansion::accumulate_potential_into::fourth_order",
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
        component: GxtbFixedDensityOwnerComponent::CombinedExchange,
        energy_producer: "gxtb::exchange::Fock::energy::released_kfock",
        fock_producer: "gxtb::exchange::Fock::add_fock::released_kfock",
        normal_runtime_route: "ScfRuntime::dense_fock_auto_gxtb",
        runtime_weight: 1.0,
        fock_channels: &["scalar_overlap_response", "dense_kfock_cache"],
        diagnostic_only_routes: &["paper MFX plus OFX owner"],
        diagnostic_fallback_enabled: false,
    },
    GxtbFixedDensityRuntimeOwner {
        component: GxtbFixedDensityOwnerComponent::Spin,
        energy_producer: "gxtb::spin::Polarization::energy",
        fock_producer: "gxtb::spin::Polarization::add_potential_into",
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
    CombinedExchange,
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
            Self::CombinedExchange => 8,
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
            Self::CombinedExchange => "combined_exchange",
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
        component_gate: "eeqbc_qvszp_geometry_matches_central_difference + runtime_qvszp_adjoint_vectors_match_x86_water_writer_sequence",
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
        component_gate: "h0_acp_matches_component_central_difference + h0_anisotropy_field_writer_matches_central_difference + h0_anisotropy_fixed_field_integral_writer_matches_central_difference",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::Tb1,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::Tb1),
        derivative_producer: "gxtb::charge::Expansion::fixed_charge_explicit_gradient::tb1",
        normal_runtime_route: "compute_final_derivatives::gxtb_tb_aes::tb1",
        component_gate: "tb_aes_owners_match_component_central_difference::tb1",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::Tb2,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::Tb2),
        derivative_producer: "gxtb::charge::Expansion::fixed_charge_explicit_gradient::tb2",
        normal_runtime_route: "compute_final_derivatives::gxtb_tb_aes::tb2",
        component_gate: "tb_aes_owners_match_component_central_difference::tb2",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::Tb3,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::Tb3),
        derivative_producer: "gxtb::charge::Expansion::fixed_charge_explicit_gradient::tb3",
        normal_runtime_route: "compute_final_derivatives::gxtb_tb_aes::tb3",
        component_gate: "tb_aes_owners_match_component_central_difference::tb3",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::Tb4,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::Tb4),
        derivative_producer: "gxtb::charge::Expansion::fixed_charge_explicit_gradient::tb4",
        normal_runtime_route: "compute_final_derivatives::gxtb_tb_aes::tb4",
        component_gate: "tb_aes_owners_match_component_central_difference::tb4",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::Aes,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::Aes),
        derivative_producer: "gxtb::multipole::electrostatics::Electrostatics::gradient_sigma_into + dipole_response_scale_energy_adjoint",
        normal_runtime_route: "compute_final_derivatives::gxtb_tb_aes::five_rank_aes",
        component_gate: "tb_aes_owners_match_component_central_difference::aes",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::CombinedExchange,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::CombinedExchange),
        derivative_producer: "released get_kgrad explicit/overlap destinations + KFOCK shell-potential H0 handoff",
        normal_runtime_route: "compute_final_derivatives::dense_exchange",
        component_gate: "released_exchange_matches_component_central_difference",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::Spin,
        fixed_density_owner: Some(GxtbFixedDensityOwnerComponent::Spin),
        derivative_producer: "final-potential Lagrangian spin overlap/Pulay channel",
        normal_runtime_route: "build_h0_derivative_inputs::final_potential",
        component_gate: "spin_matches_component_central_difference",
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
        component_gate: "d4srev_atm_matches_component_central_difference",
        readiness: GxtbDerivativeReadiness::ComponentParityPassed,
        open_obligation: "",
        active_in_normal_runtime: true,
    },
    GxtbFiniteDerivativeOwner {
        component: GxtbFiniteDerivativeOwnerComponent::ChargeDependentRepulsion,
        fixed_density_owner: None,
        derivative_producer: "gxtb::Model::repulsion_gradient_sigma_from_pre_scf_state_fixed_charges",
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
        component_gate: "final_overlap_lagrangian_matches_central_difference",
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
        GxtbFiniteDerivativeOwnerComponent::CombinedExchange => {
            Some(GxtbFixedDensityOwnerComponent::CombinedExchange)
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

pub(crate) fn xtb_gxtb_fixed_density_electronic_ledger(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
    accuracy: ScfOptions,
) -> Result<GxtbFixedDensityElectronicLedger> {
    xtb_gxtb_fixed_density_ledger_impl(mol, calc, wfn, accuracy, false)
}

/// Build the complete normal-runtime fixed-density g-xTB Fock ledger.
///
/// Unlike the electronic-only recovery surface, this explicitly includes the
/// classical atom-potential tail that participates in the released SCF Fock.
/// The choice is an API boundary rather than an environment-selected route.
pub(crate) fn xtb_gxtb_fixed_density_full_ledger(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
    accuracy: ScfOptions,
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
pub(crate) fn xtb_gxtb_fixed_density_full_ledger_from_density(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    density: ArrayView2<'_, Real>,
    accuracy: ScfOptions,
) -> Result<GxtbFixedDensityElectronicLedger> {
    if !calc.h0.is_gxtb() || calc.family() != XtbFamily::Gxtb {
        return Err(Error::UnsupportedProperty(format!(
            "fixed-density g-xTB response requires an exact g-xTB calculator, got {}",
            calc.family()
        )));
    }
    let prepared = calc.prepared_gxtb_components(mol, ResponseLevel::Energy)?
    .ok_or_else(|| {
        Error::InvalidInput(
            "fixed-density g-xTB response requires calculator pre-SCF components for the same structure"
                .to_string(),
        )
    })?;
    let model = Model::from_gxtb_tables(mol)?;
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
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
    accuracy: ScfOptions,
    include_classical_dynamic_hooks: bool,
) -> Result<GxtbFixedDensityElectronicLedger> {
    let xtb_calc = calc;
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

    let mut runtime = SinglepointExecutionRuntime::default();
    prepare_singlepoint_runtime(
        &mut runtime,
        mol,
        xtb_calc,
        false,
        accuracy.integral_cutoff,
        &accuracy.gxtb_execution,
        &accuracy.gxtb_adapter,
    )?;

    if include_classical_dynamic_hooks && calc.has_interactions() {
        calc.interactions.update(mol, &mut runtime.interaction_cache)?;
    }
    fixed_density_ledger_in_runtime(mol, calc, wfn, &accuracy, include_classical_dynamic_hooks, &mut runtime)
}

/// Reuse a private response runtime while rebuilding every density-dependent owner.
/// Scalar-energy and SCF state are deliberately outside this Fock-only boundary.
pub(crate) fn xtb_gxtb_fixed_density_focks_with_runtime(
    mol:&Structure, calc:&impl PreparedXtbSystem, wfn:&ElectronicState,
    accuracy:&ScfOptions, runtime:&mut SinglepointExecutionRuntime,
)->Result<Vec<Array2<Real>>> {
    prepare_singlepoint_runtime(runtime,mol,calc,false,accuracy.integral_cutoff,
        &accuracy.gxtb_execution,&accuracy.gxtb_adapter)?;
    if calc.has_interactions() {
        calc.interactions.update(mol, &mut runtime.interaction_cache)?;
    }
    let ledger=fixed_density_ledger_in_runtime(mol,calc,wfn,accuracy,true,runtime)?;
    ledger.matrices.hamiltonian.ok_or_else(|| Error::Numerical("missing response Fock".into()))
}

// Preserve the final-Fock caches for a derivative consumer of this SAME density.
fn fixed_density_ledger_in_runtime(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
    accuracy: &ScfOptions,
    include_classical_dynamic_hooks: bool,
    runtime: &mut SinglepointExecutionRuntime,
) -> Result<GxtbFixedDensityElectronicLedger> {
    let runtime_owners = gxtb_fixed_density_runtime_owner_inventory()?;
    let xtb_calc = calc;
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
        let prepared = runtime.scf.runtime_view_mut()?;
        let geometry = prepared.geometry.ok_or_else(|| {
            Error::InvalidInput("fixed-density g-xTB Fock build missing geometry cache".to_string())
        })?;
        let PreparedMethodScfRuntimeMut::Gxtb(gxtb) = prepared.method else {
            return Err(Error::InvalidInput(
                "fixed-density g-xTB Fock build requires a prepared g-xTB runtime".to_string(),
            ));
        };
        let cn = prepared.cn;
        let gxtb_dispersion = gxtb.dispersion.as_ref();
        let nspin = wfn.nspin.max(1);
        let nao = xtb_calc.basis.nao();
        let mut scratch = ScfScratch::new(mol, &xtb_calc.basis, nao, nspin);

        let mut method_hooks = crate::xtb::gxtb::scf::hooks::GxtbScfHooks::new(
            &gxtb.aes,
            &mut gxtb.shell_tb_runtime,
            &gxtb.spin_polarization,
            gxtb.pre_scf_components.as_deref(),
            &gxtb.model,
            &mut gxtb.model_cache,
            gxtb::scf::IterationPolicy::CpuF64,
            #[cfg(feature = "webgpu")]
            None,
        );
        if !include_classical_dynamic_hooks {
            method_hooks = method_hooks.without_repulsion();
        }
        update_scc_potential_for_fock_with_method_hooks(
            &xtb_calc.h0,
            wfn,
            mol,
            &xtb_calc.basis,
            None,
            None,
            None,
            &mut method_hooks,
            cn,
            None,
            None,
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

        if let Some(contribution) = gxtb.dense_fock.as_deref_mut() {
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
