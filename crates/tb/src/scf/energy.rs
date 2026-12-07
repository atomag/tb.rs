use crate::basis::BasisSet;
use crate::container::{ContainerCache, InteractionList, ScfContainerScalarHook};
use crate::context::Context;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::coulomb::{
    shell_coulomb_energy as model_shell_coulomb_energy, EffectiveCoulomb, Multipole,
    ShellCoulombCache, ThirdOrderInteraction,
};
use crate::disp::D4Dispersion;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::external::ElectricField;
use crate::scf::coulomb_boundary::{
    uses_generic_shell_coulomb_for_structure, uses_generic_third_order_fallback,
    uses_prepared_shell_coulomb_cache,
};
use crate::scf::model::{ScfMethodHooks, ScfMethodInput};
use crate::spin::SpinPolarization;
use crate::xtb::gfn2;
use crate::xtb::gfn2::charge::shell_hubbard_derivatives;
#[cfg(test)]
use crate::xtb::gxtb::charge::{Energy as ChargeEnergy, Expansion};
#[cfg(test)]
use crate::xtb::gxtb::multipole::Electrostatics;
#[cfg(test)]
use crate::xtb::gxtb::repulsion::Input as RepulsionInput;
#[cfg(test)]
use crate::xtb::gxtb::scf::RuntimeCache;
#[cfg(test)]
use crate::xtb::gxtb::spin;
#[cfg(test)]
use crate::xtb::gxtb::{Model, PreparedSystem};
use crate::xtb::h0::CoreHamiltonian;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

/// Binary-shaped reconstruction of the SCF electronic subtotal trace.
///
/// The released tblite iterator first accumulates an AO-resolved trace
/// `sum_spin sum_jao h0(jao, iao) * P(jao, iao, spin)`, reduces that AO vector
/// to atom slots via `ao2at`, seeds the atom slots with the finite-temperature
/// entropy contribution, and only afterwards lets Coulomb/dispersion/container
/// objects add their scalar contributions.  Keeping this split explicit avoids
/// conflating the physical H1/Fock assembly with the printed electronic scalar.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ScfElectronicSubtotalAssembly {
    pub ao_trace_energies: Array1<f64>,
    pub atom_trace_energies: Array1<f64>,
    pub entropy_per_atom: f64,
    pub trace_total: f64,
    pub seeded_trace_total: f64,
}

impl ScfElectronicSubtotalAssembly {
    pub(crate) fn from_wavefunction(
        h0: &Array2<f64>,
        wfn: &ElectronicState,
        structure: &Structure,
        basis: &BasisSet,
        entropy: f64,
    ) -> Result<Self> {
        let nspin = wfn.nspin.max(1);
        if wfn.density.len() < nspin {
            return Err(Error::InvalidInput(format!(
                "binary electronic subtotal needs {nspin} density channels, got {}",
                wfn.density.len()
            )));
        }
        Self::from_density_channels(h0, &wfn.density[..nspin], structure, basis, entropy)
    }

    pub(crate) fn from_density_channels(
        h0: &Array2<f64>,
        density: &[Array2<f64>],
        structure: &Structure,
        basis: &BasisSet,
        entropy: f64,
    ) -> Result<Self> {
        let ao_trace_energies = columnwise_electronic_trace_ao_energies(h0, density, basis.nao)?;
        let trace_total = ao_trace_energies.sum();
        let mut atom_trace_energies =
            reduce_ao_energies_to_atoms_ordered(&ao_trace_energies, structure, basis)?;
        let entropy_per_atom = if structure.natoms == 0 {
            if entropy.abs() > f64::EPSILON {
                return Err(Error::InvalidInput(format!(
                    "cannot distribute non-zero electronic entropy {entropy:.16e} over zero atoms"
                )));
            }
            0.0
        } else {
            entropy / structure.natoms as f64
        };
        if entropy_per_atom != 0.0 {
            for value in atom_trace_energies.iter_mut() {
                *value += entropy_per_atom;
            }
        }
        let seeded_trace_total = atom_trace_energies.sum();
        Ok(Self {
            ao_trace_energies,
            atom_trace_energies,
            entropy_per_atom,
            trace_total,
            seeded_trace_total,
        })
    }
}

pub(crate) fn columnwise_electronic_trace_ao_energies(
    h0: &Array2<f64>,
    density: &[Array2<f64>],
    nao: usize,
) -> Result<Array1<f64>> {
    if h0.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "binary electronic subtotal H0 shape must be ({nao}, {nao}), got {:?}",
            h0.dim()
        )));
    }
    if density.is_empty() {
        return Ok(Array1::zeros(nao));
    }
    let mut eao = Array1::zeros(nao);
    for (ispin, channel) in density.iter().enumerate() {
        if channel.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "binary electronic subtotal density channel {ispin} shape must be ({nao}, {nao}), got {:?}",
                channel.dim()
            )));
        }
        // Match tblite_scf_iterator::get_electronic_energy exactly:
        //
        //   do iao = 1, size(density, 2)
        //     do spin = 1, size(density, 3)
        //       do jao = 1, size(density, 1)
        //         eiao += h0(jao, iao) * density(jao, iao, spin)
        //       end do
        //     end do
        //     energies(iao) += eiao
        //   end do
        let column_sums = columnwise_product_sums(h0, channel, nao);
        for (energy, eiao) in eao.iter_mut().zip(column_sums) {
            *energy += eiao;
        }
    }
    Ok(eao)
}

/// `sum_jao a(jao, iao) * b(jao, iao)` for every column, each summed over
/// ascending `jao` exactly as the column loop. Row-major storage is read in
/// cache-line column blocks; blocks are independent, so the bits do not
/// depend on the worker count.
fn columnwise_product_sums(a: &Array2<f64>, b: &Array2<f64>, nao: usize) -> Vec<f64> {
    const BLOCK: usize = 64;
    let (Some(a), Some(b)) = (a.as_slice(), b.as_slice()) else {
        return (0..nao)
            .map(|iao| (0..nao).fold(0.0, |sum, jao| sum + a[[jao, iao]] * b[[jao, iao]]))
            .collect();
    };
    let blocks = nao.div_ceil(BLOCK);
    let workers = crate::parallel::thread_count(blocks, nao * nao, 1 << 14);
    crate::parallel::map_chunks(blocks, workers, |block| {
        let start = block * BLOCK;
        let width = BLOCK.min(nao - start);
        let mut sums = [0.0; BLOCK];
        for jao in 0..nao {
            let row = jao * nao + start;
            for ((sum, x), y) in sums[..width]
                .iter_mut()
                .zip(&a[row..row + width])
                .zip(&b[row..row + width])
            {
                *sum += x * y;
            }
        }
        sums[..width].to_vec()
    })
    .concat()
}

pub(crate) fn reduce_ao_energies_to_atoms_ordered(
    ao_energies: &Array1<f64>,
    structure: &Structure,
    basis: &BasisSet,
) -> Result<Array1<f64>> {
    if ao_energies.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "binary AO energy vector length {} does not match basis nao {}",
            ao_energies.len(),
            basis.nao
        )));
    }
    if basis.ao2at.len() < basis.nao {
        return Err(Error::InvalidInput(format!(
            "binary AO to atom map has length {}, expected at least {}",
            basis.ao2at.len(),
            basis.nao
        )));
    }
    let mut atoms = Array1::zeros(structure.natoms);
    for iao in 0..basis.nao {
        let iat = basis.ao2at[iao];
        if iat >= structure.natoms {
            return Err(Error::InvalidInput(format!(
                "binary AO to atom map entry {iao}->{iat} exceeds nat {}",
                structure.natoms
            )));
        }
        atoms[iat] += ao_energies[iao];
    }
    Ok(atoms)
}

/// Post-trace scalar object selected by the recovered binary SCF subtotal path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScfPostTraceScalarObject {
    /// `coulomb%get_energy`, after accepted-density Mulliken refresh.
    Coulomb,
    /// `dispersion%get_energy`, dynamic `next_scf.A` slot 1.
    Dispersion,
    /// `exchange%get_energy_w_overlap`, dynamic `next_scf.A` overlap-aware slot.
    Exchange,
    /// `repulsion%get_energy`, dynamic `next_scf.A` slot 2.
    Repulsion,
    /// `spin%get_energy`, explicit post-trace spin object.
    Spin,
    /// `interactions%get_energy`, final direct interaction-container list.
    Interactions,
}

impl ScfPostTraceScalarObject {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Coulomb => "coulomb",
            Self::Dispersion => "dispersion",
            Self::Exchange => "exchange",
            Self::Repulsion => "repulsion",
            Self::Spin => "spin",
            Self::Interactions => "interactions",
        }
    }
}

/// Scalar callback selected for a post-trace object.
///
/// This is an alias for the container hook vocabulary because the binary uses
/// the same direct and overlap-aware vtable slots for both the interaction list
/// and the classified dynamic objects.
pub type ScfPostTraceScalarHook = ScfContainerScalarHook;

/// Potential callback selected for a `next_scf.A` dynamic object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScfPostTracePotentialHook {
    /// Direct potential callback (`%get_potential`, vtable slot +0x28).
    DirectPotential,
    /// Overlap-aware potential callback (`%get_potential_w_overlap`, vtable slot +0x30).
    PotentialWithOverlap,
}

impl ScfPostTracePotentialHook {
    pub const fn label(self) -> &'static str {
        match self {
            Self::DirectPotential => "direct-potential",
            Self::PotentialWithOverlap => "potential-with-overlap",
        }
    }
}

/// Source state used by post-trace scalar additions in the recovered
/// `next_scf` subtotal sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScfContainerScalarSourceState {
    /// The wavefunction after eigensolve, density update, and Mulliken charge /
    /// shell-charge / multipole refresh in the same macrocycle.
    PostDensityMullikenRefresh,
}

impl ScfContainerScalarSourceState {
    pub const fn label(self) -> &'static str {
        match self {
            Self::PostDensityMullikenRefresh => "post-density-mulliken-refresh",
        }
    }
}

/// Array/source class consumed by a recovered post-trace dynamic scalar slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScfPostTraceSourceArray {
    /// AO density matrix channels from the accepted wavefunction.
    Density,
    /// AO overlap matrix.
    Overlap,
    /// Accepted atomic charge channels.
    AtomCharges,
    /// Accepted shell charge channels.
    ShellCharges,
}

impl ScfPostTraceSourceArray {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Density => "density",
            Self::Overlap => "overlap",
            Self::AtomCharges => "atom-charges",
            Self::ShellCharges => "shell-charges",
        }
    }
}

/// Paper-level state class consumed by a recovered g-xTB scalar or printed
/// component layer.
///
/// The SI writes the total energy as a function of \(\rho_0\), \(\delta\rho\),
/// \(\rho\), and \(\psi\).  Keeping the four source classes explicit is a
/// guardrail for restart replay: a component may be scalar-compatible while
/// still being sourced from the wrong state class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScfTheoryStateClass {
    /// Neutral reference-density state \(\rho_0\).
    ReferenceDensityRho0,
    /// Density-fluctuation state \(\delta\rho\), represented by Mulliken
    /// atomic/shell charges and multipoles.
    DensityFluctuationDeltaRho,
    /// Total valence density \(\rho\), including charge-dependent full-density
    /// corrections such as self-consistent DFT-revD4.
    TotalDensityRho,
    /// Orbital/wavefunction state \(\psi\), including density-matrix based
    /// exchange terms.
    OrbitalWavefunctionPsi,
}

impl ScfTheoryStateClass {
    pub const fn reference_symbol(self) -> &'static str {
        match self {
            Self::ReferenceDensityRho0 => "rho0",
            Self::DensityFluctuationDeltaRho => "delta-rho",
            Self::TotalDensityRho => "rho",
            Self::OrbitalWavefunctionPsi => "psi",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::ReferenceDensityRho0 => "reference-density-rho0",
            Self::DensityFluctuationDeltaRho => "density-fluctuation-delta-rho",
            Self::TotalDensityRho => "total-density-rho",
            Self::OrbitalWavefunctionPsi => "orbital-wavefunction-psi",
        }
    }
}

const STATE_DELTA_RHO: &[ScfTheoryStateClass] = &[ScfTheoryStateClass::DensityFluctuationDeltaRho];
const STATE_RHO: &[ScfTheoryStateClass] = &[ScfTheoryStateClass::TotalDensityRho];
const STATE_PSI: &[ScfTheoryStateClass] = &[ScfTheoryStateClass::OrbitalWavefunctionPsi];
const STATE_RHO0_DELTA_RHO: &[ScfTheoryStateClass] = &[
    ScfTheoryStateClass::ReferenceDensityRho0,
    ScfTheoryStateClass::DensityFluctuationDeltaRho,
];
const STATE_PSI_DELTA_RHO: &[ScfTheoryStateClass] = &[
    ScfTheoryStateClass::OrbitalWavefunctionPsi,
    ScfTheoryStateClass::DensityFluctuationDeltaRho,
];

/// Binary-recovered ownership record for one post-trace scalar object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScfPostTraceObjectScalarOwnership {
    pub object: ScfPostTraceScalarObject,
    pub hook: ScfPostTraceScalarHook,
    pub source_state: ScfContainerScalarSourceState,
}

/// Binary-recovered ownership record for one dynamic object slot in
/// `tblite_scf_iterator_mp_next_scf_.A`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScfNextScfDynamicScalarSlot {
    /// Zero-based dynamic slot ordinal in the binary call sequence.
    pub ordinal: usize,
    /// Concrete object identity recovered from the caller setup/timer strings.
    pub object: ScfPostTraceScalarObject,
    /// Scalar hook used after `get_electronic_energy`.
    pub scalar_hook: ScfPostTraceScalarHook,
    /// Matching potential hook used before diagonalization.
    pub potential_hook: ScfPostTracePotentialHook,
    /// Argument offset in `next_scf.A` frame (`rbp + offset`) for the object pointer.
    pub object_argument_offset: usize,
    /// Cache argument offset in `next_scf.A` frame (`rbp + offset`) for the object cache.
    pub cache_argument_offset: usize,
    /// Source state visible to the scalar callback.
    pub source_state: ScfContainerScalarSourceState,
    /// Arrays/source channels consumed at the recovered component boundary.
    pub source_arrays: &'static [ScfPostTraceSourceArray],
}

/// Binary-recovered ownership record for the container contribution to the
/// printed SCF electronic subtotal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScfPostTraceContainerScalarOwnership {
    pub hook: ScfContainerScalarHook,
    pub source_state: ScfContainerScalarSourceState,
}

/// Per-object post-trace scalar values added after the H0-only electronic trace.
///
/// The released binary's `next_scf` path calls these as separate objects, not
/// by tracing the assembled Fock. Keeping the values named prevents a later
/// component comparison from moving direct-hook scalars into overlap-aware
/// exchange or local-H1 ownership.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ScfPostTraceDirectScalarBreakdown {
    pub coulomb: f64,
    pub dispersion: f64,
    pub interactions: f64,
}

impl ScfPostTraceDirectScalarBreakdown {
    pub(crate) const fn total(self) -> f64 {
        self.coulomb + self.dispersion + self.interactions
    }
}

const SOURCE_ATOM_CHARGE: &[ScfPostTraceSourceArray] = &[ScfPostTraceSourceArray::AtomCharges];
const SOURCE_EXCHANGE_OVERLAP: &[ScfPostTraceSourceArray] = &[
    ScfPostTraceSourceArray::Density,
    ScfPostTraceSourceArray::Overlap,
    ScfPostTraceSourceArray::ShellCharges,
];

/// Binary- and paper-recovered scalar contents owned by a dynamic
/// `next_scf.A` object slot.
///
/// This classification is intentionally more precise than the object identity:
/// the released binary calls only one scalar hook for each dynamic object, but
/// each object can own multiple paper-level terms internally.  Keeping that
/// distinction explicit prevents later parity work from either double-counting
/// a trace scalar or erasing a Hamiltonian contribution that is not printed by
/// the same hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScfDynamicScalarContent {
    /// Self-consistent pairwise DFT-revD4 two-body scalar from SI Eq. 161.
    ///
    /// This is the dynamic dispersion object's direct hook content inside
    /// `next_scf.A`; it is intentionally kept distinct from the small public
    /// summary "dispersion energy" line printed outside the SCF electronic
    /// subtotal.
    D4SRevTwoBodyPair,
    /// Non-self-consistent DFT-revD4 ATM three-body scalar from SI Eq. 161.
    ///
    /// This belongs to the dispersion object but is evaluated through the
    /// non-SCF gradient/energy hook rather than the dynamic post-trace hook.
    D4SRevAtmThreeBody,
    /// Range-separated Mulliken-approximated Fock exchange, SI Eqs. 151--153.
    MullikenFockExchange,
    /// Onsite correction for missing same-center Mulliken exchange integrals.
    OnsiteFockExchange,
    /// Combined density-matrix exchange operator with onsite charge corrections.
    CombinedFockExchange,
    /// Charge-dependent semi-classical g-xTB repulsion, SI Sec. 1.6.
    GxtbChargeDependentRepulsion,
}

impl ScfDynamicScalarContent {
    pub const fn label(self) -> &'static str {
        match self {
            Self::D4SRevTwoBodyPair => "d4srev_two_body_pair",
            Self::D4SRevAtmThreeBody => "d4srev_atm_three_body",
            Self::MullikenFockExchange => "mfx",
            Self::OnsiteFockExchange => "ofx",
            Self::CombinedFockExchange => "combined_exchange",
            Self::GxtbChargeDependentRepulsion => "gxtb_charge_dependent_repulsion",
        }
    }

    pub const fn reference_description(self) -> &'static str {
        match self {
            Self::D4SRevTwoBodyPair => "SI Eq. 161 pairwise DFT-revD4",
            Self::D4SRevAtmThreeBody => "SI Eq. 161 ATM DFT-revD4",
            Self::MullikenFockExchange => "SI Eqs. 151-153 range-separated MFX",
            Self::OnsiteFockExchange => "SI Sec. 1.16 onsite OFX",
            Self::CombinedFockExchange => "combined MFX/OFX density-matrix exchange",
            Self::GxtbChargeDependentRepulsion => "SI Sec. 1.6 charge-dependent repulsion",
        }
    }

    pub const fn state_classes(self) -> &'static [ScfTheoryStateClass] {
        match self {
            Self::D4SRevTwoBodyPair | Self::D4SRevAtmThreeBody => STATE_RHO,
            Self::MullikenFockExchange | Self::OnsiteFockExchange => STATE_PSI,
            Self::CombinedFockExchange => STATE_PSI_DELTA_RHO,
            Self::GxtbChargeDependentRepulsion => STATE_RHO0_DELTA_RHO,
        }
    }
}

/// Concrete scalar contents recovered for one dynamic `next_scf.A` object slot.
///
/// `scalar_hook_contents` are the terms returned by the scalar hook visible in
/// `next_scf.A`.  `object_contents` are the full terms owned by the object,
/// including terms that are evaluated through a separate non-SCF hook rather
/// than the printed subtotal hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScfDynamicScalarContentOwnership {
    pub slot_ordinal: usize,
    pub object: ScfPostTraceScalarObject,
    pub scalar_hook_contents: &'static [ScfDynamicScalarContent],
    pub object_contents: &'static [ScfDynamicScalarContent],
}

const DYNAMIC_CONTENT_DISPERSION_HOOK: &[ScfDynamicScalarContent] =
    &[ScfDynamicScalarContent::D4SRevTwoBodyPair];
const DYNAMIC_CONTENT_DISPERSION_OBJECT: &[ScfDynamicScalarContent] = &[
    ScfDynamicScalarContent::D4SRevTwoBodyPair,
    ScfDynamicScalarContent::D4SRevAtmThreeBody,
];
const DYNAMIC_CONTENT_EXCHANGE: &[ScfDynamicScalarContent] = &[
    ScfDynamicScalarContent::MullikenFockExchange,
    ScfDynamicScalarContent::OnsiteFockExchange,
    ScfDynamicScalarContent::CombinedFockExchange,
];
const DYNAMIC_CONTENT_REPULSION: &[ScfDynamicScalarContent] =
    &[ScfDynamicScalarContent::GxtbChargeDependentRepulsion];

/// Printed component layer requested by the current g-xTB recovery plan.
///
/// These entries reconcile the public stdout summaries with the dynamic
/// `next_scf` object layer.  Several public lines are aggregate summaries, not
/// one-to-one post-trace scalar callbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbPrintedComponentLayer {
    /// Public anisotropic electrostatics aggregate.
    AesSummary,
    /// Public dispersion summary line printed outside the dynamic post-trace hook.
    D4Summary,
    /// Dynamic self-consistent DFT-revD4 pair term carried by the dispersion object.
    D4DynamicPair,
    /// Public exchange aggregate.
    ExchangeSummary,
    /// First-order shell-resolved tight-binding layer.
    Es1,
    /// Combined second- and third-order shell-resolved tight-binding layer.
    Es2Es3,
}

impl GxtbPrintedComponentLayer {
    pub const fn label(self) -> &'static str {
        match self {
            Self::AesSummary => "aes-summary",
            Self::D4Summary => "d4-summary",
            Self::D4DynamicPair => "d4-dynamic-pair",
            Self::ExchangeSummary => "exchange-summary",
            Self::Es1 => "es1",
            Self::Es2Es3 => "es2+3",
        }
    }
}

/// Shell-charge source phase for printed component replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbShellChargePhase {
    /// The line is not directly sourced from shell Mulliken charges.
    NotShellChargeSourced,
    /// Shell charges are reconstructed from the accepted AO density after the
    /// density update: q_lA = p_lA(P S) - p_lA^0.
    AcceptedDensityMullikenRefresh,
}

impl GxtbShellChargePhase {
    pub const fn label(self) -> &'static str {
        match self {
            Self::NotShellChargeSourced => "not-shell-charge-sourced",
            Self::AcceptedDensityMullikenRefresh => "accepted-density-mulliken-refresh",
        }
    }
}

/// Source and dynamic-object ownership for one printed component layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbPrintedComponentLayerSpec {
    pub layer: GxtbPrintedComponentLayer,
    pub label: &'static str,
    pub state_classes: &'static [ScfTheoryStateClass],
    pub dynamic_scalar_contents: &'static [ScfDynamicScalarContent],
    pub shell_charge_phase: GxtbShellChargePhase,
}

const NO_DYNAMIC_SCALAR_CONTENT: &[ScfDynamicScalarContent] = &[];
const PRINTED_LAYER_D4_PAIR_CONTENTS: &[ScfDynamicScalarContent] =
    &[ScfDynamicScalarContent::D4SRevTwoBodyPair];
const PRINTED_LAYER_D4_OBJECT_CONTENTS: &[ScfDynamicScalarContent] = &[
    ScfDynamicScalarContent::D4SRevTwoBodyPair,
    ScfDynamicScalarContent::D4SRevAtmThreeBody,
];
const PRINTED_LAYER_EXCHANGE_CONTENTS: &[ScfDynamicScalarContent] = &[
    ScfDynamicScalarContent::MullikenFockExchange,
    ScfDynamicScalarContent::OnsiteFockExchange,
    ScfDynamicScalarContent::CombinedFockExchange,
];

/// Recovered printed g-xTB component layer ordering and source-state ownership.
pub const fn gxtb_printed_component_layers() -> [GxtbPrintedComponentLayerSpec; 6] {
    [
        GxtbPrintedComponentLayerSpec {
            layer: GxtbPrintedComponentLayer::AesSummary,
            label: "AES summary",
            state_classes: STATE_DELTA_RHO,
            dynamic_scalar_contents: NO_DYNAMIC_SCALAR_CONTENT,
            shell_charge_phase: GxtbShellChargePhase::NotShellChargeSourced,
        },
        GxtbPrintedComponentLayerSpec {
            layer: GxtbPrintedComponentLayer::D4Summary,
            label: "D4 summary",
            state_classes: STATE_RHO,
            dynamic_scalar_contents: PRINTED_LAYER_D4_OBJECT_CONTENTS,
            shell_charge_phase: GxtbShellChargePhase::NotShellChargeSourced,
        },
        GxtbPrintedComponentLayerSpec {
            layer: GxtbPrintedComponentLayer::D4DynamicPair,
            label: "D4 dynamic pair",
            state_classes: STATE_RHO,
            dynamic_scalar_contents: PRINTED_LAYER_D4_PAIR_CONTENTS,
            shell_charge_phase: GxtbShellChargePhase::NotShellChargeSourced,
        },
        GxtbPrintedComponentLayerSpec {
            layer: GxtbPrintedComponentLayer::ExchangeSummary,
            label: "exchange summary",
            state_classes: STATE_PSI,
            dynamic_scalar_contents: PRINTED_LAYER_EXCHANGE_CONTENTS,
            shell_charge_phase: GxtbShellChargePhase::NotShellChargeSourced,
        },
        GxtbPrintedComponentLayerSpec {
            layer: GxtbPrintedComponentLayer::Es1,
            label: "ES1",
            state_classes: STATE_RHO0_DELTA_RHO,
            dynamic_scalar_contents: NO_DYNAMIC_SCALAR_CONTENT,
            shell_charge_phase: GxtbShellChargePhase::AcceptedDensityMullikenRefresh,
        },
        GxtbPrintedComponentLayerSpec {
            layer: GxtbPrintedComponentLayer::Es2Es3,
            label: "ES2+3",
            state_classes: STATE_DELTA_RHO,
            dynamic_scalar_contents: NO_DYNAMIC_SCALAR_CONTENT,
            shell_charge_phase: GxtbShellChargePhase::AcceptedDensityMullikenRefresh,
        },
    ]
}

/// Binary-recovered scalar contents of the three dynamic object slots in
/// `tblite_scf_iterator_mp_next_scf_.A`.
pub const fn scf_next_scf_dynamic_scalar_content_ownership() -> [ScfDynamicScalarContentOwnership; 3]
{
    [
        ScfDynamicScalarContentOwnership {
            slot_ordinal: 0,
            object: ScfPostTraceScalarObject::Dispersion,
            scalar_hook_contents: DYNAMIC_CONTENT_DISPERSION_HOOK,
            object_contents: DYNAMIC_CONTENT_DISPERSION_OBJECT,
        },
        ScfDynamicScalarContentOwnership {
            slot_ordinal: 1,
            object: ScfPostTraceScalarObject::Exchange,
            scalar_hook_contents: DYNAMIC_CONTENT_EXCHANGE,
            object_contents: DYNAMIC_CONTENT_EXCHANGE,
        },
        ScfDynamicScalarContentOwnership {
            slot_ordinal: 2,
            object: ScfPostTraceScalarObject::Repulsion,
            scalar_hook_contents: DYNAMIC_CONTENT_REPULSION,
            object_contents: DYNAMIC_CONTENT_REPULSION,
        },
    ]
}

pub const fn scf_post_trace_per_object_scalar_ownership() -> [ScfPostTraceObjectScalarOwnership; 6]
{
    [
        ScfPostTraceObjectScalarOwnership {
            object: ScfPostTraceScalarObject::Coulomb,
            hook: ScfPostTraceScalarHook::DirectEnergy,
            source_state: ScfContainerScalarSourceState::PostDensityMullikenRefresh,
        },
        ScfPostTraceObjectScalarOwnership {
            object: ScfPostTraceScalarObject::Dispersion,
            hook: ScfPostTraceScalarHook::DirectEnergy,
            source_state: ScfContainerScalarSourceState::PostDensityMullikenRefresh,
        },
        ScfPostTraceObjectScalarOwnership {
            object: ScfPostTraceScalarObject::Exchange,
            hook: ScfPostTraceScalarHook::EnergyWithOverlap,
            source_state: ScfContainerScalarSourceState::PostDensityMullikenRefresh,
        },
        ScfPostTraceObjectScalarOwnership {
            object: ScfPostTraceScalarObject::Repulsion,
            hook: ScfPostTraceScalarHook::DirectEnergy,
            source_state: ScfContainerScalarSourceState::PostDensityMullikenRefresh,
        },
        ScfPostTraceObjectScalarOwnership {
            object: ScfPostTraceScalarObject::Spin,
            hook: ScfPostTraceScalarHook::DirectEnergy,
            source_state: ScfContainerScalarSourceState::PostDensityMullikenRefresh,
        },
        ScfPostTraceObjectScalarOwnership {
            object: ScfPostTraceScalarObject::Interactions,
            hook: ScfPostTraceScalarHook::DirectEnergy,
            source_state: ScfContainerScalarSourceState::PostDensityMullikenRefresh,
        },
    ]
}

pub const fn scf_next_scf_dynamic_scalar_slots() -> [ScfNextScfDynamicScalarSlot; 3] {
    [
        ScfNextScfDynamicScalarSlot {
            ordinal: 0,
            object: ScfPostTraceScalarObject::Dispersion,
            scalar_hook: ScfPostTraceScalarHook::DirectEnergy,
            potential_hook: ScfPostTracePotentialHook::DirectPotential,
            object_argument_offset: 0x18,
            cache_argument_offset: 0x58,
            source_state: ScfContainerScalarSourceState::PostDensityMullikenRefresh,
            source_arrays: SOURCE_ATOM_CHARGE,
        },
        ScfNextScfDynamicScalarSlot {
            ordinal: 1,
            object: ScfPostTraceScalarObject::Exchange,
            scalar_hook: ScfPostTraceScalarHook::EnergyWithOverlap,
            potential_hook: ScfPostTracePotentialHook::PotentialWithOverlap,
            object_argument_offset: 0x20,
            cache_argument_offset: 0x60,
            source_state: ScfContainerScalarSourceState::PostDensityMullikenRefresh,
            source_arrays: SOURCE_EXCHANGE_OVERLAP,
        },
        ScfNextScfDynamicScalarSlot {
            ordinal: 2,
            object: ScfPostTraceScalarObject::Repulsion,
            scalar_hook: ScfPostTraceScalarHook::DirectEnergy,
            potential_hook: ScfPostTracePotentialHook::DirectPotential,
            object_argument_offset: 0x28,
            cache_argument_offset: 0x68,
            source_state: ScfContainerScalarSourceState::PostDensityMullikenRefresh,
            source_arrays: SOURCE_ATOM_CHARGE,
        },
    ]
}

pub const fn scf_post_trace_container_scalar_ownership() -> ScfPostTraceContainerScalarOwnership {
    ScfPostTraceContainerScalarOwnership {
        hook: InteractionList::printed_electronic_subtotal_scalar_hook(),
        source_state: ScfContainerScalarSourceState::PostDensityMullikenRefresh,
    }
}

/// Numeric fingerprint of the source arrays consumed by one recovered dynamic
/// `next_scf.A` scalar slot.
///
/// The fingerprint is deliberately low dimensional.  It is a diagnostics
/// boundary for restart-density replay: it proves which accepted wavefunction
/// arrays are visible to each scalar hook without serializing full dense
/// matrices into every test log.
#[derive(Debug, Clone, PartialEq)]
pub struct ScfDynamicSlotSourceFingerprint {
    pub object: ScfPostTraceScalarObject,
    pub density_sum: Option<f64>,
    pub overlap_trace: Option<f64>,
    pub atom_charge_sum: Option<f64>,
    pub shell_charge_sum: Option<f64>,
}

fn slot_consumes(slot: &ScfNextScfDynamicScalarSlot, source: ScfPostTraceSourceArray) -> bool {
    slot.source_arrays.iter().any(|entry| *entry == source)
}

pub fn scf_dynamic_slot_source_fingerprints(
    wfn: &ElectronicState,
    overlap: Option<&Array2<f64>>,
) -> Result<Vec<ScfDynamicSlotSourceFingerprint>> {
    let mut result = Vec::new();
    for slot in scf_next_scf_dynamic_scalar_slots() {
        let density_sum = slot_consumes(&slot, ScfPostTraceSourceArray::Density).then(|| {
            wfn.density
                .iter()
                .take(wfn.nspin.max(1))
                .map(|matrix| matrix.iter().copied().sum::<f64>())
                .sum::<f64>()
        });
        let overlap_trace = if slot_consumes(&slot, ScfPostTraceSourceArray::Overlap) {
            let overlap = overlap.ok_or_else(|| {
                Error::InvalidInput(
                    "overlap matrix is required to fingerprint an overlap-aware SCF slot"
                        .to_string(),
                )
            })?;
            Some(overlap.diag().iter().copied().sum::<f64>())
        } else {
            None
        };
        let atom_charge_sum = if slot_consumes(&slot, ScfPostTraceSourceArray::AtomCharges) {
            Some(
                wfn.qat
                    .first()
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "SCF scalar fingerprint needs an atomic-charge channel".to_string(),
                        )
                    })?
                    .iter()
                    .copied()
                    .sum::<f64>(),
            )
        } else {
            None
        };
        let shell_charge_sum = if slot_consumes(&slot, ScfPostTraceSourceArray::ShellCharges) {
            Some(
                wfn.qsh
                    .first()
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "SCF scalar fingerprint needs a shell-charge channel".to_string(),
                        )
                    })?
                    .iter()
                    .copied()
                    .sum::<f64>(),
            )
        } else {
            None
        };
        result.push(ScfDynamicSlotSourceFingerprint {
            object: slot.object,
            density_sum,
            overlap_trace,
            atom_charge_sum,
            shell_charge_sum,
        });
    }
    Ok(result)
}

pub(crate) fn compute_post_trace_direct_scalar_breakdown(
    hamiltonian: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    dispersion: Option<&D4Dispersion>,
    dcache: Option<&mut ContainerCache>,
    interactions: Option<&InteractionList>,
    icache: Option<&mut ContainerCache>,
    include_stabilizers: bool,
) -> Result<ScfPostTraceDirectScalarBreakdown> {
    let ownership = scf_post_trace_per_object_scalar_ownership();
    debug_assert!(ownership.iter().all(|entry| {
        entry.source_state == ScfContainerScalarSourceState::PostDensityMullikenRefresh
    }));
    debug_assert_eq!(ownership[0].object, ScfPostTraceScalarObject::Coulomb);
    debug_assert_eq!(ownership[1].object, ScfPostTraceScalarObject::Dispersion);
    debug_assert_eq!(ownership[5].object, ScfPostTraceScalarObject::Interactions);

    let coulomb = match (coulomb, shell_cache) {
        (Some(_), Some(cache)) if uses_prepared_shell_coulomb_cache(hamiltonian) => {
            model_shell_coulomb_energy(cache, wfn)?
        }
        _ if uses_generic_shell_coulomb_for_structure(hamiltonian, structure) => {
            gfn2::charge::shell::energy(structure, basis, wfn)
        }
        _ => 0.0,
    };

    let dispersion = if let (Some(dispersion), Some(dcache)) = (dispersion, dcache) {
        dispersion.scf_energy(structure, dcache, wfn)?
    } else {
        0.0
    };

    let interactions = compute_post_trace_container_scalar(
        interactions,
        icache,
        structure,
        wfn,
        include_stabilizers,
    )?;

    Ok(ScfPostTraceDirectScalarBreakdown {
        coulomb,
        dispersion,
        interactions,
    })
}

pub(crate) fn compute_post_trace_container_scalar(
    interactions: Option<&InteractionList>,
    icache: Option<&mut ContainerCache>,
    structure: &Structure,
    wfn: &ElectronicState,
    include_stabilizers: bool,
) -> Result<f64> {
    let _ownership = scf_post_trace_container_scalar_ownership();
    let (Some(interactions), Some(icache)) = (interactions, icache) else {
        return Ok(0.0);
    };
    let ctx = Context::default();
    interactions.get_energy_for_scf(&ctx, structure, icache, wfn, include_stabilizers)
}

pub(crate) fn compute_scf_energy_with_method_hooks(
    iter: usize,
    h0: &Array2<f64>,
    wfn: &ElectronicState,
    hamiltonian: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    spin_polarization: Option<&SpinPolarization>,
    method_hooks: &mut (impl ScfMethodHooks + ?Sized),
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    interactions: Option<&InteractionList>,
    include_stabilizers: bool,
    kt: f64,
    dispersion: Option<&D4Dispersion>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
    multipole_input: &mut MultipoleInputScratch,
    multipole: Option<&Multipole>,
    external_electric_field: Option<[f64; 3]>,
    e_dense_fock: f64,
) -> Result<f64> {
    #[cfg(not(feature = "runtime-diagnostics"))]
    let _ = iter;

    #[cfg(feature = "runtime-diagnostics")]
    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_SCF_ENERGY_TIMING").is_some();
    #[cfg(feature = "runtime-diagnostics")]
    let total_started = collect_timing.then(crate::time::Instant::now);
    #[cfg(feature = "runtime-diagnostics")]
    let stage_started = collect_timing.then(crate::time::Instant::now);
    let e_entropy = electronic_entropy_correction(wfn, kt);
    let electronic_assembly =
        ScfElectronicSubtotalAssembly::from_wavefunction(h0, wfn, structure, basis, e_entropy)?;
    #[cfg(feature = "runtime-diagnostics")]
    let e_electronic = electronic_assembly.trace_total;
    #[cfg(feature = "runtime-diagnostics")]
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCF_ENERGY_BUCKET name=electronic_trace total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    #[cfg(feature = "runtime-diagnostics")]
    let stage_started = collect_timing.then(crate::time::Instant::now);
    let post_trace_direct_scalars = compute_post_trace_direct_scalar_breakdown(
        hamiltonian,
        structure,
        basis,
        wfn,
        coulomb,
        shell_cache,
        dispersion,
        dcache,
        interactions,
        icache,
        include_stabilizers,
    )?;
    #[cfg(feature = "runtime-diagnostics")]
    let e_coulomb = post_trace_direct_scalars.coulomb;
    #[cfg(feature = "runtime-diagnostics")]
    let e_disp = post_trace_direct_scalars.dispersion;
    #[cfg(feature = "runtime-diagnostics")]
    let e_interactions = post_trace_direct_scalars.interactions;
    #[cfg(feature = "runtime-diagnostics")]
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCF_ENERGY_BUCKET name=post_trace_direct total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    #[cfg(feature = "runtime-diagnostics")]
    let stage_started = collect_timing.then(crate::time::Instant::now);
    let method_energy = method_hooks.energy(
        ScfMethodInput {
            structure,
            basis,
            wavefunction: wfn,
        },
        multipole_input,
    )?;
    let e_shell_tb = method_energy.shell_charge;
    let e_gxtb_spin = method_energy.spin;
    let e_gxtb_repulsion = method_energy.repulsion;
    #[cfg(feature = "runtime-diagnostics")]
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCF_ENERGY_BUCKET name=method_hooks total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    #[cfg(feature = "runtime-diagnostics")]
    let stage_started = collect_timing.then(crate::time::Instant::now);
    let e_3rd = if hamiltonian.is_gfn2() {
        let third_order = third_order.ok_or_else(|| {
            Error::InvalidInput("missing prepared GFN2 third-order interaction".to_string())
        })?;
        third_order.total_energy(wfn, structure)
    } else if uses_generic_third_order_fallback(hamiltonian) {
        compute_third_order_energy(hamiltonian, wfn, structure, basis)
    } else {
        0.0
    };
    let e_spin = spin_polarization
        .map(|interaction| interaction.get_energy(structure, wfn))
        .unwrap_or(0.0);
    let e_field = if let Some(field) = external_electric_field {
        ElectricField::from_vector(field).energy(structure, wfn)?
    } else {
        0.0
    };
    let (mut e_aes, e_axc) = if hamiltonian.is_gfn2() {
        let multipole = multipole.ok_or_else(|| {
            Error::InvalidInput("missing prepared GFN2 multipole model".to_string())
        })?;
        compute_gfn2_multipole_energies(wfn, structure, cn, multipole, multipole_input)?
    } else {
        (0.0, 0.0)
    };
    #[cfg(feature = "runtime-diagnostics")]
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCF_ENERGY_BUCKET name=local_terms total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    #[cfg(feature = "runtime-diagnostics")]
    let stage_started = collect_timing.then(crate::time::Instant::now);
    e_aes += method_energy.anisotropic_electrostatics;
    #[cfg(feature = "runtime-diagnostics")]
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCF_ENERGY_BUCKET name=gxtb_aes total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    #[cfg(feature = "runtime-diagnostics")]
    let debug_energy = diagnostic_env_var_os!("TB_DEBUG_ENERGY").is_some();
    #[cfg(feature = "runtime-diagnostics")]
    let stage_started = collect_timing.then(crate::time::Instant::now);
    #[cfg(feature = "runtime-diagnostics")]
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCF_ENERGY_BUCKET name=gxtb_repulsion total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    let e_post_trace_direct = post_trace_direct_scalars.total();
    let e_post_trace_additions = e_post_trace_direct
        + e_shell_tb
        + e_3rd
        + e_dense_fock
        + e_spin
        + e_gxtb_spin
        + e_gxtb_repulsion
        + e_field
        + e_aes
        + e_axc;
    let total = electronic_assembly.seeded_trace_total + e_post_trace_additions;

    #[cfg(feature = "runtime-diagnostics")]
    if debug_energy {
        eprintln!(
            "DBG_SCF_ENERGY iter={} total={:.16e} e_el={:.16e} e_trace_seeded={:.16e} e_post_trace={:.16e} e_coul={:.16e} e_shell_tb={:.16e} e_3rd={:.16e} e_dense_fock={:.16e} e_disp={:.16e} e_int={:.16e} e_spin={:.16e} e_gxtb_spin={:.16e} e_gxtb_rep={:.16e} e_field={:.16e} e_aes={:.16e} e_axc={:.16e} e_ts={:.16e} container_hook={:?} container_source={:?}",
            iter,
            total,
            e_electronic,
            electronic_assembly.seeded_trace_total,
            e_post_trace_additions,
            e_coulomb,
            e_shell_tb,
            e_3rd,
            e_dense_fock,
            e_disp,
            e_interactions,
            e_spin,
            e_gxtb_spin,
            e_gxtb_repulsion,
            e_field,
            e_aes,
            e_axc,
            e_entropy,
            scf_post_trace_container_scalar_ownership().hook,
            scf_post_trace_container_scalar_ownership().source_state,
        );
        method_hooks.emit_energy_diagnostics(iter, method_energy);
    }

    #[cfg(feature = "runtime-diagnostics")]
    if let Some(started) = total_started {
        eprintln!(
            "DBG_SCF_ENERGY_TIMING total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    Ok(total)
}

#[cfg(test)]
pub(crate) fn compute_scf_energy_fortran(
    iter: usize,
    h0: &Array2<f64>,
    wfn: &ElectronicState,
    hamiltonian: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    shell_tb_runtime: Option<&mut Expansion>,
    spin_polarization: Option<&SpinPolarization>,
    gxtb_spin_polarization: Option<&spin::Polarization>,
    gxtb_aes: Option<&Electrostatics>,
    gxtb_pre_scf_components: Option<&PreparedSystem>,
    gxtb_model: Option<&Model>,
    gxtb_model_cache: Option<&mut RuntimeCache>,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    interactions: Option<&InteractionList>,
    include_stabilizers: bool,
    kt: f64,
    dispersion: Option<&D4Dispersion>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
    multipole_input: &mut MultipoleInputScratch,
    multipole: Option<&Multipole>,
    external_electric_field: Option<[f64; 3]>,
    e_dense_fock: f64,
) -> Result<f64> {
    #[cfg(not(feature = "runtime-diagnostics"))]
    let _ = iter;

    #[cfg(feature = "runtime-diagnostics")]
    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_SCF_ENERGY_TIMING").is_some();
    #[cfg(feature = "runtime-diagnostics")]
    let total_started = collect_timing.then(crate::time::Instant::now);
    #[cfg(feature = "runtime-diagnostics")]
    let stage_started = collect_timing.then(crate::time::Instant::now);
    let e_entropy = electronic_entropy_correction(wfn, kt);
    let electronic_assembly =
        ScfElectronicSubtotalAssembly::from_wavefunction(h0, wfn, structure, basis, e_entropy)?;
    #[cfg(feature = "runtime-diagnostics")]
    let e_electronic = electronic_assembly.trace_total;
    #[cfg(feature = "runtime-diagnostics")]
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCF_ENERGY_BUCKET name=electronic_trace total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    #[cfg(feature = "runtime-diagnostics")]
    let stage_started = collect_timing.then(crate::time::Instant::now);
    let post_trace_direct_scalars = compute_post_trace_direct_scalar_breakdown(
        hamiltonian,
        structure,
        basis,
        wfn,
        coulomb,
        shell_cache,
        dispersion,
        dcache,
        interactions,
        icache,
        include_stabilizers,
    )?;
    #[cfg(feature = "runtime-diagnostics")]
    let e_coulomb = post_trace_direct_scalars.coulomb;
    #[cfg(feature = "runtime-diagnostics")]
    let e_disp = post_trace_direct_scalars.dispersion;
    #[cfg(feature = "runtime-diagnostics")]
    let e_interactions = post_trace_direct_scalars.interactions;
    #[cfg(feature = "runtime-diagnostics")]
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCF_ENERGY_BUCKET name=post_trace_direct total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    #[cfg(feature = "runtime-diagnostics")]
    let stage_started = collect_timing.then(crate::time::Instant::now);
    let gxtb_shell_tb_energy: Option<ChargeEnergy> = match shell_tb_runtime {
        Some(runtime) => Some(runtime.energy(basis, wfn)?),
        None => None,
    };
    let e_shell_tb = gxtb_shell_tb_energy.map_or(0.0, |energy| energy.total);
    #[cfg(feature = "runtime-diagnostics")]
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCF_ENERGY_BUCKET name=shell_tb total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    #[cfg(feature = "runtime-diagnostics")]
    let stage_started = collect_timing.then(crate::time::Instant::now);
    let e_3rd = if hamiltonian.is_gfn2() {
        let third_order = third_order.ok_or_else(|| {
            Error::InvalidInput("missing prepared GFN2 third-order interaction".to_string())
        })?;
        third_order.total_energy(wfn, structure)
    } else if uses_generic_third_order_fallback(hamiltonian) {
        compute_third_order_energy(hamiltonian, wfn, structure, basis)
    } else {
        0.0
    };
    let e_spin = spin_polarization
        .map(|interaction| interaction.get_energy(structure, wfn))
        .unwrap_or(0.0);
    let e_gxtb_spin = match gxtb_spin_polarization {
        Some(interaction) => interaction.energy(wfn)?,
        None => 0.0,
    };
    let e_field = if let Some(field) = external_electric_field {
        ElectricField::from_vector(field).energy(structure, wfn)?
    } else {
        0.0
    };
    let (mut e_aes, e_axc) = if hamiltonian.is_gfn2() {
        let multipole = multipole.ok_or_else(|| {
            Error::InvalidInput("missing prepared GFN2 multipole model".to_string())
        })?;
        compute_gfn2_multipole_energies(wfn, structure, cn, multipole, multipole_input)?
    } else {
        (0.0, 0.0)
    };
    #[cfg(feature = "runtime-diagnostics")]
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCF_ENERGY_BUCKET name=local_terms total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    #[cfg(feature = "runtime-diagnostics")]
    let stage_started = collect_timing.then(crate::time::Instant::now);
    if hamiltonian.is_gxtb() {
        e_aes += compute_gxtb_aes_energy(wfn, structure, gxtb_aes, multipole_input)?;
    }
    #[cfg(feature = "runtime-diagnostics")]
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCF_ENERGY_BUCKET name=gxtb_aes total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    #[cfg(feature = "runtime-diagnostics")]
    let debug_energy = diagnostic_env_var_os!("TB_DEBUG_ENERGY").is_some();
    #[cfg(feature = "runtime-diagnostics")]
    let stage_started = collect_timing.then(crate::time::Instant::now);
    let e_gxtb_repulsion = if hamiltonian.is_gxtb() {
        compute_gxtb_repulsion_energy(wfn, gxtb_pre_scf_components, gxtb_model, gxtb_model_cache)?
    } else {
        0.0
    };
    #[cfg(feature = "runtime-diagnostics")]
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SCF_ENERGY_BUCKET name=gxtb_repulsion total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    let e_post_trace_direct = post_trace_direct_scalars.total();
    let e_post_trace_additions = e_post_trace_direct
        + e_shell_tb
        + e_3rd
        + e_dense_fock
        + e_spin
        + e_gxtb_spin
        + e_gxtb_repulsion
        + e_field
        + e_aes
        + e_axc;
    let total = electronic_assembly.seeded_trace_total + e_post_trace_additions;

    #[cfg(feature = "runtime-diagnostics")]
    if debug_energy {
        eprintln!(
            "DBG_SCF_ENERGY iter={} total={:.16e} e_el={:.16e} e_trace_seeded={:.16e} e_post_trace={:.16e} e_coul={:.16e} e_shell_tb={:.16e} e_3rd={:.16e} e_dense_fock={:.16e} e_disp={:.16e} e_int={:.16e} e_spin={:.16e} e_gxtb_spin={:.16e} e_gxtb_rep={:.16e} e_field={:.16e} e_aes={:.16e} e_axc={:.16e} e_ts={:.16e} container_hook={:?} container_source={:?}",
            iter,
            total,
            e_electronic,
            electronic_assembly.seeded_trace_total,
            e_post_trace_additions,
            e_coulomb,
            e_shell_tb,
            e_3rd,
            e_dense_fock,
            e_disp,
            e_interactions,
            e_spin,
            e_gxtb_spin,
            e_gxtb_repulsion,
            e_field,
            e_aes,
            e_axc,
            e_entropy,
            scf_post_trace_container_scalar_ownership().hook,
            scf_post_trace_container_scalar_ownership().source_state,
        );
        if let Some(shell) = gxtb_shell_tb_energy {
            eprintln!(
                "DBG_GXTB_SHELL_TB iter={} tb1_on={:.16e} tb1_off={:.16e} tb2={:.16e} tb3={:.16e} tb4={:.16e} total={:.16e}",
                iter,
                shell.first_order_onsite,
                shell.first_order_offsite,
                shell.second_order,
                shell.third_order,
                shell.fourth_order,
                shell.total
            );
        }
    }

    #[cfg(feature = "runtime-diagnostics")]
    if let Some(started) = total_started {
        eprintln!(
            "DBG_SCF_ENERGY_TIMING total_ms={:.6}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    Ok(total)
}

#[cfg(test)]
pub(crate) fn compute_gxtb_repulsion_energy(
    wfn: &ElectronicState,
    components: Option<&PreparedSystem>,
    model: Option<&Model>,
    cache: Option<&mut RuntimeCache>,
) -> Result<f64> {
    let (components, model, cache) = match (components, model, cache) {
        (None, _, _) => return Ok(0.0),
        (Some(components), Some(model), Some(cache)) => (components, model, cache),
        _ => {
            return Err(Error::InvalidInput(
                "a configured g-xTB repulsion model requires prepared components and cache"
                    .to_string(),
            ));
        }
    };
    let charges = wfn
        .qat
        .first()
        .and_then(|values| values.as_slice())
        .ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB repulsion energy requires contiguous atom charges".to_string(),
            )
        })?;
    model.repulsion_energy(
        RepulsionInput {
            positions: components.state.positions(),
            translations: components.state.translations(),
            coordination_numbers: components.state.coordination_numbers().internal(),
            charges,
        },
        cache,
    )
}

pub(crate) fn electronic_entropy_correction(wfn: &ElectronicState, kt: f64) -> f64 {
    if kt <= 0.0 {
        return 0.0;
    }

    #[inline]
    fn occ_log_term(occ: f64) -> f64 {
        if occ <= 1.0e-14 || occ >= 1.0 - 1.0e-14 {
            0.0
        } else {
            occ * occ.ln() + (1.0 - occ) * (1.0 - occ).ln()
        }
    }

    let mut sum = 0.0;
    assert_eq!(
        wfn.focc.len(),
        wfn.raw_spin_channels(),
        "entropy occupation-channel count mismatch"
    );
    for spin in 0..wfn.raw_spin_channels() {
        for &f in wfn.focc[spin].iter() {
            let occ = f.clamp(0.0, 1.0);
            sum += occ_log_term(occ);
        }
    }

    sum * kt
}

pub(crate) fn compute_gfn2_multipole_energies(
    wfn: &ElectronicState,
    structure: &Structure,
    _cn: Option<&[f64]>,
    model: &Multipole,
    multipole_input: &mut MultipoleInputScratch,
) -> Result<(f64, f64)> {
    let ispin = 0usize;
    let nat = structure.natoms;
    if nat == 0 {
        return Ok((0.0, 0.0));
    }

    let inputs = multipole_input.prepare(wfn, nat, ispin)?;

    Ok(model.energy_terms(
        inputs.charges.as_ref(),
        inputs.dipoles,
        inputs.quadrupoles_fortran,
    ))
}

#[cfg(test)]
pub(crate) fn compute_gxtb_aes_energy(
    wfn: &ElectronicState,
    structure: &Structure,
    model: Option<&Electrostatics>,
    multipole_input: &mut MultipoleInputScratch,
) -> Result<f64> {
    let model =
        model.ok_or_else(|| Error::InvalidInput("missing prepared g-xTB AES model".to_string()))?;
    let ispin = 0usize;
    let nat = structure.natoms;
    if nat == 0 {
        return Ok(0.0);
    }
    let inputs = multipole_input.prepare(wfn, nat, ispin)?;
    model.energy(
        structure,
        inputs.charges.as_ref(),
        inputs.dipoles,
        inputs.quadrupoles_fortran,
    )
}

pub(crate) fn compute_third_order_energy(
    hamiltonian: &CoreHamiltonian,
    wfn: &ElectronicState,
    structure: &Structure,
    basis: &BasisSet,
) -> f64 {
    if hamiltonian.is_gfn2() {
        let (hubbard_derivs, _) = shell_hubbard_derivatives(structure, basis, hamiltonian.mshell)
            .expect("prepared GFN2 basis must have shell Hubbard derivatives");
        let qsh = wfn
            .qsh
            .first()
            .expect("GFN2 third-order energy needs a shell-charge channel");
        assert_eq!(
            qsh.len(),
            basis.nsh,
            "GFN2 third-order energy needs one charge per shell"
        );

        let mut energy = 0.0;
        for iat in 0..structure.natoms {
            let z = structure.elements[iat].atomic_number() as usize;
            let is = basis.ish_at[iat];
            let nsh = basis.nsh_at[iat];
            for local_ish in 0..nsh {
                let ish = is + local_ish;
                let gamma = hubbard_derivs[z - 1][local_ish];
                if gamma.abs() < 1e-15 {
                    continue;
                }
                energy += gamma * qsh[ish].powi(3) / 3.0;
            }
        }
        return energy;
    }

    if wfn.qat.is_empty() || wfn.qat[0].len() < structure.natoms {
        return 0.0;
    }

    let mut energy = 0.0;
    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let type_i = hamiltonian
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        if type_i >= hamiltonian.kq2.ncols() {
            continue;
        }

        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat].min(hamiltonian.mshell);

        for local_ish in 0..nsh {
            let ish = is + local_ish;
            let gamma = hamiltonian.kq2[[local_ish, type_i]];
            if gamma.abs() < 1e-15 {
                continue;
            }
            let qsh = if !wfn.qsh.is_empty() && wfn.qsh[0].len() > ish {
                wfn.qsh[0][ish]
            } else {
                0.0
            };
            energy += gamma * qsh.powi(3) / 3.0;
        }
    }

    energy
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisSet;
    use crate::container::{ContainerCache, InteractionList, InteractionRole, InteractionType};
    use crate::coulomb::multipole::MultipoleInputScratch;
    use crate::disp::D4Dispersion;
    use crate::scf::geometry::{build_core_hamiltonian, build_integral_bundle_for_structure};
    use crate::scf::potential::ScfPotentialScratch;
    use mctc::env::Real;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;
    use ndarray::array;

    struct ProbeInteraction {
        label: &'static str,
        energy: Real,
        expected_qat0: Real,
        role: InteractionRole,
    }

    impl InteractionType for ProbeInteraction {
        fn label(&self) -> &'static str {
            self.label
        }

        fn role(&self) -> InteractionRole {
            self.role
        }

        fn get_energy(
            &self,
            _ctx: &Context,
            _structure: &Structure,
            _cache: &mut ContainerCache,
            wavefunction: &ElectronicState,
        ) -> Result<Real> {
            assert!(
                (wavefunction.qat[0][0] - self.expected_qat0).abs() < 1.0e-14,
                "interaction scalar must see the accepted post-Mulliken atom-charge source state"
            );
            Ok(self.energy)
        }

        fn get_potential(
            &self,
            _ctx: &Context,
            structure: &Structure,
            _cache: &mut ContainerCache,
            _wavefunction: &ElectronicState,
            potential: &mut ScfPotentialScratch,
        ) -> Result<()> {
            for atom in 0..structure.natoms {
                potential.vat[[atom, 0]] += self.energy;
            }
            Ok(())
        }
    }

    #[test]
    fn binary_electronic_subtotal_uses_released_iterator_ao_column_trace() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        assert_eq!(
            basis.nao, 2,
            "this test relies on the two one-AO hydrogen basis"
        );

        let h0 = array![[1.0, 2.0], [3.0, 4.0]];
        let density_alpha = array![[0.5, 0.25], [0.75, 1.25]];
        let density_beta = array![[1.5, -0.5], [2.0, 0.125]];

        let ao = columnwise_electronic_trace_ao_energies(
            &h0,
            &[density_alpha.clone(), density_beta.clone()],
            basis.nao,
        )
        .unwrap();

        // Match tblite_scf_iterator::get_electronic_energy:
        // eao[iao] = sum_spin sum_jao h0[jao, iao] * density[jao, iao, spin].
        let expected_ao0 = 1.0 * 0.5 + 3.0 * 0.75 + 1.0 * 1.5 + 3.0 * 2.0;
        let expected_ao1 = 2.0 * 0.25 + 4.0 * 1.25 + 2.0 * -0.5 + 4.0 * 0.125;
        assert!((ao[0] - expected_ao0).abs() < 1.0e-14);
        assert!((ao[1] - expected_ao1).abs() < 1.0e-14);

        // The scalar trace is still the full Hadamard trace over all spin channels.
        let total: f64 = ao.sum();
        let explicit_trace = (&h0 * &density_alpha).sum() + (&h0 * &density_beta).sum();
        assert!((total - explicit_trace).abs() < 1.0e-14);
    }

    #[test]
    fn binary_electronic_subtotal_reduces_ao_trace_to_atoms_and_seeds_entropy() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        assert_eq!(basis.nao, 2);

        let h0 = array![[1.0, 2.0], [3.0, 4.0]];
        let density_alpha = array![[0.5, 0.25], [0.75, 1.25]];
        let density_beta = array![[1.5, -0.5], [2.0, 0.125]];
        let assembly = ScfElectronicSubtotalAssembly::from_density_channels(
            &h0,
            &[density_alpha, density_beta],
            &structure,
            &basis,
            0.6,
        )
        .unwrap();

        assert!((assembly.ao_trace_energies[0] - 10.25).abs() < 1.0e-14);
        assert!((assembly.ao_trace_energies[1] - 5.0).abs() < 1.0e-14);
        assert!((assembly.trace_total - 15.25).abs() < 1.0e-14);
        assert!((assembly.entropy_per_atom - 0.3).abs() < 1.0e-14);
        assert!((assembly.atom_trace_energies[0] - 10.55).abs() < 1.0e-14);
        assert!((assembly.atom_trace_energies[1] - 5.3).abs() < 1.0e-14);
        assert!((assembly.seeded_trace_total - 15.85).abs() < 1.0e-14);
    }

    #[test]
    fn post_trace_container_scalar_uses_direct_hook_and_post_mulliken_source_state() {
        let ownership = scf_post_trace_container_scalar_ownership();
        assert_eq!(ownership.hook, ScfContainerScalarHook::DirectEnergy);
        assert_eq!(
            ownership.source_state,
            ScfContainerScalarSourceState::PostDensityMullikenRefresh
        );
    }

    #[test]
    fn post_trace_per_object_scalar_ownership_matches_binary_next_scf_order() {
        let ownership = scf_post_trace_per_object_scalar_ownership();
        assert_eq!(ownership.len(), 6);
        assert_eq!(ownership[0].object, ScfPostTraceScalarObject::Coulomb);
        assert_eq!(ownership[1].object, ScfPostTraceScalarObject::Dispersion);
        assert_eq!(ownership[2].object, ScfPostTraceScalarObject::Exchange);
        assert_eq!(ownership[3].object, ScfPostTraceScalarObject::Repulsion);
        assert_eq!(ownership[4].object, ScfPostTraceScalarObject::Spin);
        assert_eq!(ownership[5].object, ScfPostTraceScalarObject::Interactions);
        assert_eq!(ownership[0].hook, ScfPostTraceScalarHook::DirectEnergy);
        assert_eq!(ownership[1].hook, ScfPostTraceScalarHook::DirectEnergy);
        assert_eq!(ownership[2].hook, ScfPostTraceScalarHook::EnergyWithOverlap);
        assert_eq!(ownership[3].hook, ScfPostTraceScalarHook::DirectEnergy);
        assert_eq!(ownership[4].hook, ScfPostTraceScalarHook::DirectEnergy);
        assert_eq!(ownership[5].hook, ScfPostTraceScalarHook::DirectEnergy);
        for entry in ownership {
            assert_eq!(
                entry.source_state,
                ScfContainerScalarSourceState::PostDensityMullikenRefresh
            );
        }
    }

    #[test]
    fn next_scf_a_dynamic_scalar_slots_classify_concrete_objects_and_sources() {
        let slots = scf_next_scf_dynamic_scalar_slots();
        assert_eq!(slots.len(), 3);

        assert_eq!(slots[0].ordinal, 0);
        assert_eq!(slots[0].object, ScfPostTraceScalarObject::Dispersion);
        assert_eq!(slots[0].scalar_hook, ScfPostTraceScalarHook::DirectEnergy);
        assert_eq!(
            slots[0].potential_hook,
            ScfPostTracePotentialHook::DirectPotential
        );
        assert_eq!(slots[0].object_argument_offset, 0x18);
        assert_eq!(slots[0].cache_argument_offset, 0x58);
        assert_eq!(
            slots[0].source_arrays,
            &[ScfPostTraceSourceArray::AtomCharges]
        );

        assert_eq!(slots[1].ordinal, 1);
        assert_eq!(slots[1].object, ScfPostTraceScalarObject::Exchange);
        assert_eq!(
            slots[1].scalar_hook,
            ScfPostTraceScalarHook::EnergyWithOverlap
        );
        assert_eq!(
            slots[1].potential_hook,
            ScfPostTracePotentialHook::PotentialWithOverlap
        );
        assert_eq!(slots[1].object_argument_offset, 0x20);
        assert_eq!(slots[1].cache_argument_offset, 0x60);
        assert_eq!(
            slots[1].source_arrays,
            &[
                ScfPostTraceSourceArray::Density,
                ScfPostTraceSourceArray::Overlap,
                ScfPostTraceSourceArray::ShellCharges,
            ]
        );

        assert_eq!(slots[2].ordinal, 2);
        assert_eq!(slots[2].object, ScfPostTraceScalarObject::Repulsion);
        assert_eq!(slots[2].scalar_hook, ScfPostTraceScalarHook::DirectEnergy);
        assert_eq!(
            slots[2].potential_hook,
            ScfPostTracePotentialHook::DirectPotential
        );
        assert_eq!(slots[2].object_argument_offset, 0x28);
        assert_eq!(slots[2].cache_argument_offset, 0x68);
        assert_eq!(
            slots[2].source_arrays,
            &[ScfPostTraceSourceArray::AtomCharges]
        );

        for slot in slots {
            assert_eq!(
                slot.source_state,
                ScfContainerScalarSourceState::PostDensityMullikenRefresh
            );
        }
    }

    #[test]
    fn dynamic_scalar_slot_contents_classify_per_object_scalar_terms() {
        let contents = scf_next_scf_dynamic_scalar_content_ownership();
        assert_eq!(contents.len(), 3);

        assert_eq!(contents[0].slot_ordinal, 0);
        assert_eq!(contents[0].object, ScfPostTraceScalarObject::Dispersion);
        assert_eq!(
            contents[0].scalar_hook_contents,
            &[ScfDynamicScalarContent::D4SRevTwoBodyPair]
        );
        assert_eq!(
            contents[0].object_contents,
            &[
                ScfDynamicScalarContent::D4SRevTwoBodyPair,
                ScfDynamicScalarContent::D4SRevAtmThreeBody,
            ]
        );

        assert_eq!(contents[1].slot_ordinal, 1);
        assert_eq!(contents[1].object, ScfPostTraceScalarObject::Exchange);
        assert_eq!(
            contents[1].scalar_hook_contents,
            &[
                ScfDynamicScalarContent::MullikenFockExchange,
                ScfDynamicScalarContent::OnsiteFockExchange,
                ScfDynamicScalarContent::CombinedFockExchange,
            ]
        );
        assert_eq!(
            contents[1].object_contents,
            contents[1].scalar_hook_contents
        );

        assert_eq!(contents[2].slot_ordinal, 2);
        assert_eq!(contents[2].object, ScfPostTraceScalarObject::Repulsion);
        assert_eq!(
            contents[2].scalar_hook_contents,
            &[ScfDynamicScalarContent::GxtbChargeDependentRepulsion]
        );
        assert_eq!(
            contents[2].object_contents,
            contents[2].scalar_hook_contents
        );

        let labels = contents[1]
            .object_contents
            .iter()
            .map(|content| content.label())
            .collect::<Vec<_>>();
        assert_eq!(labels, ["mfx", "ofx", "combined_exchange"]);
        assert!(contents[2].object_contents[0]
            .reference_description()
            .contains("charge-dependent repulsion"));
    }

    #[test]
    fn gxtb_dynamic_scalar_contents_have_paper_state_owner_classes() {
        assert_eq!(
            ScfDynamicScalarContent::D4SRevTwoBodyPair.state_classes(),
            &[ScfTheoryStateClass::TotalDensityRho]
        );
        assert_eq!(
            ScfDynamicScalarContent::D4SRevAtmThreeBody.state_classes(),
            &[ScfTheoryStateClass::TotalDensityRho]
        );
        assert_eq!(
            ScfDynamicScalarContent::MullikenFockExchange.state_classes(),
            &[ScfTheoryStateClass::OrbitalWavefunctionPsi]
        );
        assert_eq!(
            ScfDynamicScalarContent::OnsiteFockExchange.state_classes(),
            &[ScfTheoryStateClass::OrbitalWavefunctionPsi]
        );
        assert_eq!(
            ScfDynamicScalarContent::CombinedFockExchange.state_classes(),
            &[
                ScfTheoryStateClass::OrbitalWavefunctionPsi,
                ScfTheoryStateClass::DensityFluctuationDeltaRho,
            ]
        );
        assert_eq!(
            ScfDynamicScalarContent::GxtbChargeDependentRepulsion.state_classes(),
            &[
                ScfTheoryStateClass::ReferenceDensityRho0,
                ScfTheoryStateClass::DensityFluctuationDeltaRho,
            ]
        );
    }

    #[test]
    fn gxtb_printed_component_layers_reconcile_requested_summary_surface() {
        let layers = gxtb_printed_component_layers();
        assert_eq!(layers.len(), 6);

        let order = layers.iter().map(|entry| entry.layer).collect::<Vec<_>>();
        assert_eq!(
            order,
            vec![
                GxtbPrintedComponentLayer::AesSummary,
                GxtbPrintedComponentLayer::D4Summary,
                GxtbPrintedComponentLayer::D4DynamicPair,
                GxtbPrintedComponentLayer::ExchangeSummary,
                GxtbPrintedComponentLayer::Es1,
                GxtbPrintedComponentLayer::Es2Es3,
            ]
        );

        let d4 = layers
            .iter()
            .find(|entry| entry.layer == GxtbPrintedComponentLayer::D4Summary)
            .unwrap();
        assert_eq!(d4.state_classes, &[ScfTheoryStateClass::TotalDensityRho]);
        assert_eq!(
            d4.dynamic_scalar_contents,
            &[
                ScfDynamicScalarContent::D4SRevTwoBodyPair,
                ScfDynamicScalarContent::D4SRevAtmThreeBody,
            ]
        );
        assert_eq!(
            d4.shell_charge_phase,
            GxtbShellChargePhase::NotShellChargeSourced
        );

        let exchange = layers
            .iter()
            .find(|entry| entry.layer == GxtbPrintedComponentLayer::ExchangeSummary)
            .unwrap();
        assert_eq!(
            exchange.state_classes,
            &[ScfTheoryStateClass::OrbitalWavefunctionPsi]
        );
        assert_eq!(
            exchange.dynamic_scalar_contents,
            &[
                ScfDynamicScalarContent::MullikenFockExchange,
                ScfDynamicScalarContent::OnsiteFockExchange,
                ScfDynamicScalarContent::CombinedFockExchange,
            ]
        );
        assert_eq!(
            exchange.shell_charge_phase,
            GxtbShellChargePhase::NotShellChargeSourced
        );

        let es1 = layers
            .iter()
            .find(|entry| entry.layer == GxtbPrintedComponentLayer::Es1)
            .unwrap();
        assert_eq!(
            es1.state_classes,
            &[
                ScfTheoryStateClass::ReferenceDensityRho0,
                ScfTheoryStateClass::DensityFluctuationDeltaRho,
            ]
        );
        assert_eq!(
            es1.shell_charge_phase,
            GxtbShellChargePhase::AcceptedDensityMullikenRefresh
        );

        let es23 = layers
            .iter()
            .find(|entry| entry.layer == GxtbPrintedComponentLayer::Es2Es3)
            .unwrap();
        assert_eq!(
            es23.state_classes,
            &[ScfTheoryStateClass::DensityFluctuationDeltaRho]
        );
        assert_eq!(
            es23.shell_charge_phase,
            GxtbShellChargePhase::AcceptedDensityMullikenRefresh
        );

        assert_eq!(
            ScfTheoryStateClass::ReferenceDensityRho0.reference_symbol(),
            "rho0"
        );
        assert_eq!(
            ScfTheoryStateClass::TotalDensityRho.label(),
            "total-density-rho"
        );
    }

    #[test]
    fn dynamic_scalar_slot_fingerprints_compare_restart_source_arrays() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        wfn.density[0] = array![[0.6, 0.1], [0.2, 0.8]];
        wfn.qat[0] = array![0.4, -0.1];
        wfn.qsh[0] = array![0.3, 0.2];
        let overlap = array![[1.0, 0.25], [0.25, 1.0]];

        let fingerprints = scf_dynamic_slot_source_fingerprints(&wfn, Some(&overlap)).unwrap();
        assert_eq!(fingerprints.len(), 3);

        assert_eq!(fingerprints[0].object, ScfPostTraceScalarObject::Dispersion);
        assert_eq!(fingerprints[0].density_sum, None);
        assert_eq!(fingerprints[0].overlap_trace, None);
        assert!((fingerprints[0].atom_charge_sum.unwrap() - 0.3).abs() < 1.0e-14);
        assert_eq!(fingerprints[0].shell_charge_sum, None);

        assert_eq!(fingerprints[1].object, ScfPostTraceScalarObject::Exchange);
        assert!((fingerprints[1].density_sum.unwrap() - 1.7).abs() < 1.0e-14);
        assert!((fingerprints[1].overlap_trace.unwrap() - 2.0).abs() < 1.0e-14);
        assert_eq!(fingerprints[1].atom_charge_sum, None);
        assert!((fingerprints[1].shell_charge_sum.unwrap() - 0.5).abs() < 1.0e-14);

        assert_eq!(fingerprints[2].object, ScfPostTraceScalarObject::Repulsion);
        assert_eq!(fingerprints[2].density_sum, None);
        assert_eq!(fingerprints[2].overlap_trace, None);
        assert!((fingerprints[2].atom_charge_sum.unwrap() - 0.3).abs() < 1.0e-14);
        assert_eq!(fingerprints[2].shell_charge_sum, None);
    }

    #[test]
    fn post_trace_breakdown_uses_direct_scalars_and_accepted_source_state() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        wfn.qat[0] = array![0.25, -0.25];
        wfn.qsh[0] = array![0.25, -0.25];

        let expected_coulomb = gfn2::charge::shell::energy(&structure, &basis, &wfn);
        assert!(
            expected_coulomb.abs() > 1.0e-12,
            "legacy Coulomb fixture should make the direct Coulomb scalar observable"
        );

        let dispersion = D4Dispersion::from_gfn2(&structure);
        let mut dcache = ContainerCache::new();
        dispersion.update(&structure, &mut dcache).unwrap();
        let expected_dispersion = dispersion
            .scf_energy(&structure, &mut dcache, &wfn)
            .unwrap();
        assert!(expected_dispersion.is_finite());

        let mut interactions = InteractionList::new();
        interactions.push(Box::new(ProbeInteraction {
            label: "direct-hamiltonian",
            energy: -0.125,
            expected_qat0: 0.25,
            role: InteractionRole::Hamiltonian,
        }));
        interactions.push(Box::new(ProbeInteraction {
            label: "scf-stabilizer",
            energy: 10.0,
            expected_qat0: 0.25,
            role: InteractionRole::ScfStabilizer,
        }));
        let mut icache = ContainerCache::new();

        let breakdown = compute_post_trace_direct_scalar_breakdown(
            &h0,
            &structure,
            &basis,
            &wfn,
            None,
            None,
            Some(&dispersion),
            Some(&mut dcache),
            Some(&interactions),
            Some(&mut icache),
            false,
        )
        .unwrap();

        assert!((breakdown.coulomb - expected_coulomb).abs() < 1.0e-14);
        assert!((breakdown.dispersion - expected_dispersion).abs() < 1.0e-14);
        assert!((breakdown.interactions + 0.125).abs() < 1.0e-14);
        assert!(
            (breakdown.total() - (expected_coulomb + expected_dispersion - 0.125)).abs() < 1.0e-14
        );

        let mut icache = ContainerCache::new();
        let with_stabilizer = compute_post_trace_direct_scalar_breakdown(
            &h0,
            &structure,
            &basis,
            &wfn,
            None,
            None,
            Some(&dispersion),
            Some(&mut dcache),
            Some(&interactions),
            Some(&mut icache),
            true,
        )
        .unwrap();
        assert!((with_stabilizer.interactions - 9.875).abs() < 1.0e-14);
    }

    #[test]
    fn test_compute_scf_energy_fortran_requires_prepared_gfn2_third_order() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let h0_matrix =
            build_core_hamiltonian(&h0, &basis, &structure, &integrals, None, None).unwrap();
        let wfn = ElectronicState::new(&basis, &structure).unwrap();
        let mut multipole_input = MultipoleInputScratch::default();

        let err = compute_scf_energy_fortran(
            1,
            &h0_matrix,
            &wfn,
            &h0,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            true,
            0.0,
            None,
            None,
            None,
            &mut multipole_input,
            None,
            None,
            0.0,
        )
        .expect_err("GFN2 energy should require a prepared third-order interaction");

        assert!(
            err.to_string()
                .contains("prepared GFN2 third-order interaction"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_compute_third_order_energy_gfn2_uses_shell_angular_mapping() {
        let structure =
            Structure::new(vec![Element::Manganese], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();

        wfn.qsh[0].fill(0.0);
        let is = basis.ish_at[0];
        let nsh = basis.nsh_at[0].min(h0.mshell);
        for local_ish in 0..nsh {
            wfn.qsh[0][is + local_ish] = 1.0 + local_ish as f64;
        }

        let computed = compute_third_order_energy(&h0, &wfn, &structure, &basis);
        let z = Element::Manganese.atomic_number() as usize;
        let base = crate::xtb::gfn2::parameters::coulomb::GFN2_HUBBARD_DERIVS[z];
        let ntypes = basis.nsh_id.len();

        let mut expected = 0.0;
        for local_ish in 0..nsh {
            let ish = is + local_ish;
            let shell_type = basis.sh2type[ish];
            let idx = local_ish * ntypes + shell_type;
            let l = basis.cgtos[idx][0].angular;
            let l_idx = l.min(
                crate::xtb::gfn2::parameters::coulomb::GFN2_SHELL_HUBBARD_DERIVS
                    .len()
                    .saturating_sub(1),
            );
            let shell_factor = crate::xtb::gfn2::parameters::coulomb::GFN2_SHELL_HUBBARD_DERIVS[l_idx];
            let gamma = base * shell_factor;
            let q = wfn.qsh[0][ish];
            expected += gamma * q.powi(3) / 3.0;
        }

        assert!((computed - expected).abs() < 1.0e-12);
    }
}
